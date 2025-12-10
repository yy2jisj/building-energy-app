"""
ComfortAwareMARLISA class definition for model loading
"""

from citylearn.agents.marlisa import MARLISA
from citylearn.reward_function import RewardFunction
from sklearn.linear_model import LinearRegression
import numpy as np


class HybridComfortEnergyReward(RewardFunction):
    """Stub class for loading - not actually used during inference"""
    def __init__(self, *args, **kwargs):
        # Minimal init - this is just for unpickling
        pass

    def calculate(self, *args, **kwargs):
        return 0.0


class ComfortAwareMARLISA(MARLISA):
    """MARLISA that coordinates on BOTH energy AND comfort, with comfort priority."""

    def __init__(self, *args, comfort_weight=0.7, **kwargs):
        super().__init__(*args, **kwargs)

        self.comfort_weight = comfort_weight
        agent_count = len(self.action_dimension)

        self.comfort_estimator = [LinearRegression() for _ in range(agent_count)]

        from citylearn.rl import RegressionBuffer
        self.comfort_buffer = [
            RegressionBuffer(int(self.regression_buffer_capacity))
            for _ in range(agent_count)
        ]

        self.comfort_flag = [0] * agent_count

        self.indoor_temp_idx = self.observation_names[0].index('indoor_dry_bulb_temperature')
        self.setpoint_idx = self.observation_names[0].index('indoor_dry_bulb_temperature_set_point')

    def select_actions(self, observations):
        """Override to prioritize comfort while coordinating energy."""

        # Get base MARLISA actions (energy-focused)
        energy_actions = super().predict(observations)

        # Calculate comfort gap for each building
        comfort_gaps = []
        for i, obs in enumerate(observations):
            indoor_temp = obs[self.indoor_temp_idx]
            setpoint = obs[self.setpoint_idx]
            comfort_gap = abs(indoor_temp - setpoint)
            comfort_gaps.append(comfort_gap)

        # Adjust actions based on comfort priority
        final_actions = []
        for i, (actions, comfort_gap) in enumerate(zip(energy_actions, comfort_gaps)):

            # If comfort is violated (gap > 1°C), prioritize cooling/heating
            if comfort_gap > 1.0:
                # Increase cooling/heating action
                adjusted_actions = list(actions)

                # Adjust cooling device action (index 0)
                if comfort_gap > 2.0:
                    adjusted_actions[0] = min(1.0, actions[0] + 0.3)
                else:
                    adjusted_actions[0] = min(1.0, actions[0] + 0.15)

                final_actions.append(adjusted_actions)
            else:
                # Comfort is good, use energy-optimized actions
                final_actions.append(list(actions))

        return final_actions

    def add_to_buffer(self, observations, actions, reward, next_observations, done):
        """Override to track both energy and comfort rewards."""

        # Call parent's add_to_buffer
        super().add_to_buffer(observations, actions, reward, next_observations, done)

        # Track comfort for learning
        for i, (obs, next_obs) in enumerate(zip(observations, next_observations)):
            indoor_temp = obs[self.indoor_temp_idx]
            setpoint = obs[self.setpoint_idx]
            comfort_gap = abs(indoor_temp - setpoint)

            # Store comfort data
            if hasattr(self, 'comfort_buffer') and len(self.comfort_buffer) > i:
                comfort_reward = -comfort_gap  # Negative gap is better
                # Simple tracking without actual regression training during inference
                pass
