"""
Configuration file for Building Energy Management Streamlit App
Contains constants, color schemes, input ranges, and algorithm descriptions
"""

# ============================================================================
# COLOR SCHEMES
# ============================================================================
COLORS = {
    'comfortable': '#28a745',  # Green
    'warning': '#ffc107',       # Orange
    'critical_hot': '#dc3545',  # Red
    'cold': '#17a2b8',          # Blue
    'neutral': '#6c757d',       # Gray
    'primary': '#007bff',       # Blue
}

# ============================================================================
# INPUT RANGES (for sliders and defaults)
# ============================================================================

# Time Settings
MONTHS = {
    'June': 6,
    'July': 7,
    'August': 8,
}

HOUR_RANGE = (0, 23)
DEFAULT_HOUR = 14  # 2:00 PM (peak cooling time)

# Temperature & Comfort
INDOOR_TEMP_RANGE = (18.0, 32.0)
DEFAULT_INDOOR_TEMP = 24.0

SETPOINT_RANGE = (18.0, 26.0)
DEFAULT_SETPOINT = 21.0

OUTDOOR_TEMP_RANGE = (20.0, 40.0)
DEFAULT_OUTDOOR_TEMP = 30.0  # Summer heat

# Energy Loads (kWh)
COOLING_DEMAND_RANGE = (0.0, 10.0)
DEFAULT_COOLING_DEMAND = 3.0

HEATING_DEMAND_RANGE = (0.0, 2.0)
DEFAULT_HEATING_DEMAND = 0.0  # Minimal in summer

# Storage States (%)
BATTERY_SOC_RANGE = (0.0, 100.0)
DEFAULT_BATTERY_SOC = 50.0

DHW_SOC_RANGE = (0.0, 100.0)
DEFAULT_DHW_SOC = 50.0

# ============================================================================
# BUILDING CONFIGURATION
# ============================================================================
NUM_BUILDINGS = 5  # Total buildings in the system
NUM_OBSERVATIONS_PER_BUILDING = 6  # Based on ACTIVE_OBSERVATIONS in notebook

# Observation features (from your notebook)
OBSERVATION_FEATURES = [
    'hour',
    'indoor_dry_bulb_temperature',
    'indoor_dry_bulb_temperature_set_point',
    'outdoor_dry_bulb_temperature',
    'heating_demand',
    'cooling_demand',
]

# Action names
ACTION_NAMES = ['cooling_device', 'electrical_storage', 'dhw_storage']

# ============================================================================
# ALGORITHM DESCRIPTIONS
# ============================================================================
ALGORITHMS = {
    'SAC': {
        'name': 'SAC (Soft Actor-Critic)',
        'tagline': 'Best for single building comfort optimization',
        'icon': '🎯',
        'description': """
**Soft Actor-Critic (SAC)** is a state-of-the-art reinforcement learning algorithm
that learns continuous control policies. SAC maximizes both expected reward and
entropy, encouraging exploration while maintaining good performance.

**Key Features:**
- Continuous action space (-1 to +1)
- Balances comfort (60%) vs energy cost (25%)
- Uses stochastic policy for robustness
- Excellent for single-building optimization

**Performance:**
- 29% comfort improvement over baseline
- Smooth, gradual control adjustments
- Best for prioritizing occupant comfort
        """,
        'model_file': '../saved_models/sac_model.pth',
    },
    'DQN': {
        'name': 'Deep Q-Network',
        'tagline': 'Simple and fast discrete control',
        'icon': '⚡',
        'description': """
**Deep Q-Network (DQN)** is a foundational deep reinforcement learning algorithm
that learns discrete action values. It uses a neural network to estimate the
Q-value (expected future reward) for each action.

**Key Features:**
- Discrete action levels: [-1, -0.5, 0, 0.5, 1]
- Fast inference and interpretable decisions
- Multi-head architecture for 5 buildings
- Experience replay for stable learning

**Performance:**
- Simpler than SAC but effective
- Fast decision-making (~10ms)
- Good balance of performance and simplicity
        """,
        'model_file': '../saved_models/dqn_citylearn.pth',
    },
}

# ============================================================================
# TIME-OF-USE ELECTRICITY PRICING ($/kWh)
# ============================================================================
def get_electricity_price(hour):
    """Get time-of-use electricity price based on hour"""
    if 14 <= hour <= 19:  # Peak hours
        return 0.35
    elif 10 <= hour <= 13 or 20 <= hour <= 21:  # Mid-peak
        return 0.20
    else:  # Off-peak
        return 0.10

# ============================================================================
# COMFORT THRESHOLDS
# ============================================================================
COMFORT_THRESHOLD_COMFORTABLE = 1.0  # Within ±1°C is comfortable
COMFORT_THRESHOLD_WARNING = 2.0      # ±2°C is concerning
COMFORT_THRESHOLD_CRITICAL = 3.0     # ±3°C is critical

# ============================================================================
# EMOJIS FOR UI
# ============================================================================
EMOJIS = {
    'comfortable': '😊',
    'hot': '😰',
    'cold': '🥶',
    'cooling': '🌡️',
    'battery': '🔋',
    'water': '💧',
    'solar': '☀️',
    'buildings': '🏘️',
    'target': '🎯',
    'lightning': '⚡',
    'check': '✅',
    'warning': '⚠️',
}

# ============================================================================
# NEIGHBOR BUILDING GENERATION PARAMETERS
# ============================================================================
# For generating synthetic neighbor buildings (Buildings 2-5)
NEIGHBOR_VARIATIONS = {
    'Building_2': {
        'indoor_temp_offset': 2.0,      # 2°C warmer
        'cooling_demand_multiplier': 1.2,
        'battery_soc_offset': 10.0,
    },
    'Building_3': {
        'indoor_temp_offset': -1.5,     # 1.5°C cooler
        'cooling_demand_multiplier': 0.8,
        'battery_soc_offset': -15.0,
    },
    'Building_4': {
        'indoor_temp_offset': 1.0,
        'cooling_demand_multiplier': 1.5,
        'battery_soc_offset': 5.0,
    },
    'Building_5': {
        'indoor_temp_offset': -0.5,
        'cooling_demand_multiplier': 0.9,
        'battery_soc_offset': -10.0,
    },
}

# ============================================================================
# DQN DISCRETE ACTION BINS
# ============================================================================
DQN_ACTION_BINS = [-1.0, -0.5, 0.0, 0.5, 1.0]
