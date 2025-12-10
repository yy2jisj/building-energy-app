"""
Real model predictions for SAC and DQN algorithms
Loads trained models and provides prediction interface
"""

import numpy as np
from typing import Dict, List
import config
from models.model_loader import initialize_models, predict_with_sac, predict_with_dqn, predict_with_marlisa

# ============================================================================
# LOAD REAL MODELS AT STARTUP
# ============================================================================
print("Loading trained models...")
_sac_model, _dqn_agent, _marlisa_agent = initialize_models()

if _sac_model is None or _dqn_agent is None or _marlisa_agent is None:
    raise RuntimeError(
        "Failed to load trained models! Please ensure:\n"
        "1. SAC model exists at: ../saved_models/sac_model.pth\n"
        "2. DQN model exists at: ../saved_models/dqn_citylearn.pth\n"
        "3. MARLISA model exists at: ../saved_models/comfort_marlisa.pth\n"
        "4. Models are compatible with the architecture"
    )


def generate_neighbor_buildings(user_building: Dict) -> List[Dict]:
    """
    Generate synthetic observations for 4 neighboring buildings
    based on the user's building inputs

    Args:
        user_building: Dictionary with user's building parameters

    Returns:
        List of 5 building dictionaries (user's + 4 neighbors)
    """
    buildings = [user_building]  # Building_1 (user's building)

    for building_name, variations in config.NEIGHBOR_VARIATIONS.items():
        neighbor = {
            'hour': user_building['hour'],
            'day_type': user_building.get('day_type', 0),  # Same day type
            'indoor_temp': np.clip(
                user_building['indoor_temp'] + variations['indoor_temp_offset'],
                15.0, 35.0
            ),
            'setpoint': user_building['setpoint'],  # Same desired comfort
            'outdoor_temp': user_building['outdoor_temp'],  # Same weather
            'heating_demand': user_building['heating_demand'] * variations['cooling_demand_multiplier'] * 0.5,
            'cooling_demand': user_building['cooling_demand'] * variations['cooling_demand_multiplier'],
            'battery_soc': np.clip(
                user_building['battery_soc'] + variations['battery_soc_offset'],
                0.0, 100.0
            ),
            'dhw_soc': user_building['dhw_soc'],
        }
        buildings.append(neighbor)

    return buildings


def buildings_to_sac_observation(buildings: List[Dict]) -> np.ndarray:
    """
    Convert list of 5 buildings to 35-dimensional observation vector for SAC
    SAC uses 7 observations per building:
    1. hour, 2. day_type, 3. indoor_temp, 4. setpoint, 5. battery_soc,
    6. non_shiftable_load (cooling_demand proxy), 7. cooling_demand
    """
    obs = []
    for building in buildings:
        # Normalize hour to [0, 1]
        hour_norm = building['hour'] / 23.0

        # Day type (0 or 1)
        day_type_norm = float(building.get('day_type', 0))

        # Normalize temperatures (typical range 15-35°C)
        indoor_norm = (building['indoor_temp'] - 15.0) / 20.0
        setpoint_norm = (building['setpoint'] - 15.0) / 20.0

        # Normalize battery SOC (0-100%)
        battery_soc_norm = building['battery_soc'] / 100.0

        # Normalize non-shiftable load (use cooling_demand as proxy, 0-10 kWh)
        non_shiftable_norm = building['cooling_demand'] / 10.0

        # Normalize cooling demand (0-10 kWh)
        cooling_norm = building['cooling_demand'] / 10.0

        # Add 7 features per building
        obs.extend([
            hour_norm,
            day_type_norm,
            indoor_norm,
            setpoint_norm,
            battery_soc_norm,
            non_shiftable_norm,
            cooling_norm,
        ])

    return np.array(obs, dtype=np.float32)  # Should be 35 dimensions (7 × 5)


def buildings_to_dqn_observation(buildings: List[Dict]) -> np.ndarray:
    """
    Convert list of 5 buildings to 28-dimensional observation vector for DQN
    DQN uses 7 observations per building but only processes first 5.6 buildings worth (28/5=5.6)
    """
    obs = []
    for building in buildings:
        # Normalize hour to [0, 1]
        hour_norm = building['hour'] / 23.0

        # Normalize temperatures (typical range 15-35°C)
        indoor_norm = (building['indoor_temp'] - 15.0) / 20.0
        setpoint_norm = (building['setpoint'] - 15.0) / 20.0
        outdoor_norm = (building['outdoor_temp'] - 15.0) / 20.0

        # Normalize demands (0-10 kWh range)
        heating_norm = building['heating_demand'] / 10.0
        cooling_norm = building['cooling_demand'] / 10.0

        # Add building observation (6 features)
        obs.extend([
            hour_norm,
            indoor_norm,
            setpoint_norm,
            outdoor_norm,
            heating_norm,
            cooling_norm,
        ])

    # We now have 30 features (5 buildings × 6), trim to 28
    return np.array(obs[:28], dtype=np.float32)


def buildings_to_marlisa_observations(buildings: List[Dict]) -> List[np.ndarray]:
    """
    Convert list of 5 buildings to observation vectors for MARLISA.
    
    MARLISA was trained with CityLearn's FULL 32-feature observation space.
    The features must be in the EXACT order CityLearn provides them.
    
    CityLearn default observation order (32 features):
    0: day_type (cosine encoded)
    1: day_type (sine encoded) 
    2: hour (cosine encoded)
    3: hour (sine encoded)
    4: outdoor_dry_bulb_temperature
    5: outdoor_dry_bulb_temperature_predicted_6h
    6: outdoor_dry_bulb_temperature_predicted_12h
    7: outdoor_dry_bulb_temperature_predicted_24h
    8: diffuse_solar_irradiance
    9: diffuse_solar_irradiance_predicted_6h
    10: diffuse_solar_irradiance_predicted_12h
    11: diffuse_solar_irradiance_predicted_24h
    12: direct_solar_irradiance
    13: direct_solar_irradiance_predicted_6h
    14: direct_solar_irradiance_predicted_12h
    15: direct_solar_irradiance_predicted_24h
    16: carbon_intensity
    17: indoor_dry_bulb_temperature
    18: non_shiftable_load
    19: solar_generation
    20: dhw_storage_soc
    21: electrical_storage_soc
    22: net_electricity_consumption
    23: electricity_pricing
    24: electricity_pricing_predicted_6h
    25: electricity_pricing_predicted_12h
    26: electricity_pricing_predicted_24h
    27: cooling_demand
    28: dhw_demand
    29: occupant_count
    30: indoor_dry_bulb_temperature_set_point
    31: power_outage
    """
    observations = []
    
    for building in buildings:
        hour = building['hour']
        outdoor_temp = building['outdoor_temp']
        day_type = building.get('day_type', 0)

        # Cyclic encoding for time features (as CityLearn does)
        day_type_cos = np.cos(2 * np.pi * day_type / 7.0)  # Weekly cycle
        day_type_sin = np.sin(2 * np.pi * day_type / 7.0)
        hour_cos = np.cos(2 * np.pi * hour / 24.0)
        hour_sin = np.sin(2 * np.pi * hour / 24.0)

        # Build 32-feature observation in EXACT CityLearn order
        obs = np.array([
            day_type_cos,                                    # 0: day_type cos
            day_type_sin,                                    # 1: day_type sin
            hour_cos,                                        # 2: hour cos
            hour_sin,                                        # 3: hour sin
            outdoor_temp,                                    # 4: outdoor_dry_bulb_temperature
            outdoor_temp,                                    # 5: outdoor_dry_bulb_temperature_predicted_6h
            outdoor_temp,                                    # 6: outdoor_dry_bulb_temperature_predicted_12h
            outdoor_temp,                                    # 7: outdoor_dry_bulb_temperature_predicted_24h
            0.3,                                             # 8: diffuse_solar_irradiance
            0.3,                                             # 9: diffuse_solar_irradiance_predicted_6h
            0.3,                                             # 10: diffuse_solar_irradiance_predicted_12h
            0.3,                                             # 11: diffuse_solar_irradiance_predicted_24h
            0.5,                                             # 12: direct_solar_irradiance
            0.5,                                             # 13: direct_solar_irradiance_predicted_6h
            0.5,                                             # 14: direct_solar_irradiance_predicted_12h
            0.5,                                             # 15: direct_solar_irradiance_predicted_24h
            0.5,                                             # 16: carbon_intensity
            building['indoor_temp'],                         # 17: indoor_dry_bulb_temperature
            building['cooling_demand'] * 0.5,                # 18: non_shiftable_load
            0.0,                                             # 19: solar_generation
            building['dhw_soc'] / 100.0,                     # 20: dhw_storage_soc
            building['battery_soc'] / 100.0,                 # 21: electrical_storage_soc
            building['cooling_demand'],                      # 22: net_electricity_consumption
            config.get_electricity_price(hour),              # 23: electricity_pricing
            config.get_electricity_price(min(hour + 6, 23)), # 24: electricity_pricing_predicted_6h
            config.get_electricity_price(min(hour + 12, 23)),# 25: electricity_pricing_predicted_12h
            config.get_electricity_price((hour + 24) % 24),  # 26: electricity_pricing_predicted_24h
            building['cooling_demand'],                      # 27: cooling_demand
            building['heating_demand'],                      # 28: dhw_demand
            1.0,                                             # 29: occupant_count
            building['setpoint'],                            # 30: indoor_dry_bulb_temperature_set_point
            0.0,                                             # 31: power_outage
        ], dtype=np.float32)
        
        observations.append(obs)
    
    return observations


def predict_sac(user_inputs: Dict) -> Dict:
    """
    SAC: Continuous actions using real trained model

    Args:
        user_inputs: Dictionary with user's building parameters

    Returns:
        Dictionary with actions and metadata
    """
    # Generate all 5 buildings
    buildings = generate_neighbor_buildings(user_inputs)

    # Calculate comfort gap for user's building
    comfort_gap = user_inputs['indoor_temp'] - user_inputs['setpoint']

    # Convert buildings to SAC observation vector (35 dimensions)
    observation = buildings_to_sac_observation(buildings)

    # Get prediction from real SAC model
    actions = predict_with_sac(_sac_model, observation)

    # Extract actions (cooling, battery, dhw)
    cooling = float(np.clip(actions[0], -1.0, 1.0))
    battery = float(np.clip(actions[1], -1.0, 1.0))
    dhw = float(np.clip(actions[2], -1.0, 1.0))

    return {
        'cooling': cooling,
        'battery': battery,
        'dhw': dhw,
        'algorithm': 'SAC',
        'buildings': buildings,
        'comfort_gap': comfort_gap,
        'insight': f"Trained SAC model - Continuous optimization balancing comfort ({abs(comfort_gap):.1f}°C gap) with energy cost"
    }


def predict_dqn(user_inputs: Dict) -> Dict:
    """
    DQN: Discrete actions using real trained model

    Args:
        user_inputs: Dictionary with user's building parameters

    Returns:
        Dictionary with actions and metadata
    """
    # Generate all 5 buildings
    buildings = generate_neighbor_buildings(user_inputs)

    # Calculate comfort gap for user's building
    comfort_gap = user_inputs['indoor_temp'] - user_inputs['setpoint']

    # Convert buildings to DQN observation vector (28 dimensions)
    observation = buildings_to_dqn_observation(buildings)

    # Get prediction from real DQN model (for Building 0 - user's building)
    actions = predict_with_dqn(_dqn_agent, observation, building_idx=0)

    # Extract actions (cooling, battery, dhw)
    cooling = float(actions[0])
    battery = float(actions[1])
    dhw = float(actions[2])

    # Determine action level for insight
    action_index = config.DQN_ACTION_BINS.index(cooling) if cooling in config.DQN_ACTION_BINS else 2

    return {
        'cooling': cooling,
        'battery': battery,
        'dhw': dhw,
        'algorithm': 'DQN',
        'buildings': buildings,
        'comfort_gap': comfort_gap,
        'insight': f"Trained DQN model - Selected discrete action level {action_index + 1}/5 based on Q-values"
    }


def predict_marlisa(user_inputs: Dict) -> Dict:
    """
    MARLISA: Multi-agent coordination using real trained model

    Args:
        user_inputs: Dictionary with user's building parameters

    Returns:
        Dictionary with actions and metadata
    """
    # Generate all 5 buildings
    buildings = generate_neighbor_buildings(user_inputs)

    # Calculate comfort gap for user's building
    comfort_gap = user_inputs['indoor_temp'] - user_inputs['setpoint']

    # Convert buildings to MARLISA observation vectors (32 features each)
    observations = buildings_to_marlisa_observations(buildings)

    # Get prediction from real MARLISA model (for all buildings)
    actions = predict_with_marlisa(_marlisa_agent, observations, building_idx=0)

    # Extract actions (cooling, battery, dhw) for user's building
    cooling = float(np.clip(actions[0], -1.0, 1.0))
    battery = float(np.clip(actions[1], -1.0, 1.0))
    dhw = float(np.clip(actions[2], -1.0, 1.0))

    return {
        'cooling': cooling,
        'battery': battery,
        'dhw': dhw,
        'algorithm': 'MARLISA',
        'buildings': buildings,
        'comfort_gap': comfort_gap,
        'insight': f"Comfort-aware MARLISA - Multi-agent coordination prioritizing {abs(comfort_gap):.1f}°C comfort gap with 70% comfort weight"
    }


def calculate_comfort_status(comfort_gap: float) -> Dict:
    """
    Calculate comfort status based on temperature gap

    Args:
        comfort_gap: Difference between indoor temp and setpoint (positive = too hot)

    Returns:
        Dictionary with status, emoji, color, and message
    """
    abs_gap = abs(comfort_gap)

    if abs_gap < config.COMFORT_THRESHOLD_COMFORTABLE:
        return {
            'status': 'Comfortable',
            'emoji': config.EMOJIS['comfortable'],
            'color': config.COLORS['comfortable'],
            'message': f"You are within {abs_gap:.1f}°C of your desired temperature"
        }
    elif comfort_gap > config.COMFORT_THRESHOLD_CRITICAL:
        return {
            'status': 'Too Hot',
            'emoji': config.EMOJIS['hot'],
            'color': config.COLORS['critical_hot'],
            'message': f"You are {comfort_gap:.1f}°C above your desired temperature"
        }
    elif comfort_gap < -config.COMFORT_THRESHOLD_CRITICAL:
        return {
            'status': 'Too Cold',
            'emoji': config.EMOJIS['cold'],
            'color': config.COLORS['cold'],
            'message': f"You are {abs(comfort_gap):.1f}°C below your desired temperature"
        }
    elif comfort_gap > config.COMFORT_THRESHOLD_WARNING:
        return {
            'status': 'Warm',
            'emoji': config.EMOJIS['hot'],
            'color': config.COLORS['warning'],
            'message': f"You are {comfort_gap:.1f}°C above your desired temperature"
        }
    else:  # comfort_gap < -COMFORT_THRESHOLD_WARNING
        return {
            'status': 'Cool',
            'emoji': config.EMOJIS['cold'],
            'color': config.COLORS['warning'],
            'message': f"You are {abs(comfort_gap):.1f}°C below your desired temperature"
        }


def calculate_energy_cost(actions: Dict, user_inputs: Dict) -> float:
    """
    Estimate energy cost based on actions and time-of-use pricing

    Args:
        actions: Dictionary with cooling, battery, and dhw actions
        user_inputs: User's building parameters

    Returns:
        Estimated cost in dollars
    """
    price = config.get_electricity_price(user_inputs['hour'])

    # Estimate energy consumption
    cooling_energy = max(0, actions['cooling']) * user_inputs['cooling_demand']
    battery_discharge = max(0, -actions['battery']) * 2.0  # Assume 2 kWh discharge

    # Battery charging/DHW adds cost
    battery_charge = max(0, actions['battery']) * 2.0
    dhw_energy = max(0, actions['dhw']) * 1.0

    total_consumption = cooling_energy + battery_charge + dhw_energy
    total_generation = battery_discharge  # Offset from battery

    net_cost = (total_consumption - total_generation) * price

    return max(0, net_cost)


def calculate_comfort_score(comfort_gap: float) -> float:
    """
    Calculate comfort score from 0-100

    Args:
        comfort_gap: Difference between indoor temp and setpoint

    Returns:
        Score from 0 (very uncomfortable) to 100 (perfect)
    """
    # Exponential decay based on gap
    score = 100 * np.exp(-0.5 * abs(comfort_gap))
    return max(0, min(100, score))