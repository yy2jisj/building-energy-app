"""
Real model loading for SAC and DQN trained models
"""

import torch
import torch.nn as nn
import streamlit as st
import numpy as np
from pathlib import Path
import sys



# ============================================================================
# NEURAL NETWORK ARCHITECTURES (from your training notebook)
# ============================================================================

class MultiHeadQNetwork(nn.Module):
    """Neural network with separate heads for each building."""

    def __init__(self, state_size, num_buildings, actions_per_building, bins_per_action, hidden_size=128):
        super(MultiHeadQNetwork, self).__init__()

        self.num_buildings = num_buildings
        self.actions_per_building = actions_per_building
        self.bins_per_action = bins_per_action
        self.actions_per_head = bins_per_action ** actions_per_building

        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Linear(hidden_size // 2, self.actions_per_head)
            )
            for _ in range(num_buildings)
        ])

    def forward(self, state):
        shared_features = self.shared(state)
        q_values = [head(shared_features) for head in self.heads]
        return q_values


# ============================================================================
# DQN AGENT (Simplified for inference only)
# ============================================================================

class DQNAgent:
    """Simplified DQN Agent for inference only"""

    def __init__(self, state_size, num_buildings=5, actions_per_building=3,
                 bins_per_action=5, hidden_size=128, device='cpu'):
        self.state_size = state_size
        self.num_buildings = num_buildings
        self.actions_per_building = actions_per_building
        self.bins_per_action = bins_per_action
        self.device = device
        self.action_bins = np.linspace(-1, 1, bins_per_action)

        self.q_network = MultiHeadQNetwork(
            state_size, num_buildings, actions_per_building, bins_per_action, hidden_size
        ).to(device)

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.q_network.eval()
        print(f"[OK] DQN model loaded from {filepath}")

    def predict(self, state, building_idx=0):
        with torch.no_grad():
            if isinstance(state, np.ndarray):
                state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            q_values_list = self.q_network(state)
            q_values = q_values_list[building_idx]
            best_action_idx = q_values.argmax().item()
            actions = self._decode_action_index(best_action_idx)
            return actions

    def _decode_action_index(self, action_idx):
        actions = []
        for _ in range(self.actions_per_building):
            bin_idx = action_idx % self.bins_per_action
            actions.append(self.action_bins[bin_idx])
            action_idx //= self.bins_per_action
        return np.array(actions, dtype=np.float32)


# ============================================================================
# MODEL LOADING FUNCTIONS (Cached)
# ============================================================================

@st.cache_resource
def load_sac_model():
    """Load trained SAC model from stable_baselines3"""
    try:
        from stable_baselines3 import SAC
        model_path = Path(__file__).parent.parent.parent / 'saved_models' / 'sac_model.pth'
        if not model_path.exists():
            raise FileNotFoundError(f"SAC model not found at {model_path}")
        sac_model = SAC.load(str(model_path))
        print(f"[OK] SAC model loaded from {model_path}")
        return sac_model
    except ImportError:
        raise ImportError("stable_baselines3 not installed.")
    except Exception as e:
        raise RuntimeError(f"Error loading SAC model: {str(e)}")


@st.cache_resource
def load_dqn_model():
    """Load trained DQN model"""
    try:
        model_path = Path(__file__).parent.parent.parent / 'saved_models' / 'dqn_citylearn.pth'
        if not model_path.exists():
            raise FileNotFoundError(f"DQN model not found at {model_path}")
        dqn_agent = DQNAgent(
            state_size=28, num_buildings=5, actions_per_building=3,
            bins_per_action=5, hidden_size=256, device='cpu'
        )
        dqn_agent.load(str(model_path))
        return dqn_agent
    except Exception as e:
        raise RuntimeError(f"Error loading DQN model: {str(e)}")


@st.cache_resource
def load_marlisa_model():
    """Load trained ComfortAwareMARLISA model"""
    try:
        import sys
        from pathlib import Path as PathLib
        model_dir = PathLib(__file__).parent
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))

        from comfort_marlisa_class import ComfortAwareMARLISA, HybridComfortEnergyReward

        import __main__
        __main__.ComfortAwareMARLISA = ComfortAwareMARLISA
        __main__.HybridComfortEnergyReward = HybridComfortEnergyReward

        model_path = Path(__file__).parent.parent.parent / 'saved_models' / 'comfort_marlisa.pth'
        if not model_path.exists():
            raise FileNotFoundError(f"MARLISA model not found at {model_path}")

        marlisa_agent = torch.load(str(model_path), map_location='cpu', weights_only=False)

        if hasattr(marlisa_agent, 'device'):
            marlisa_agent.device = torch.device('cpu')

        for attr_name in ['policy_net', 'q_net', 'target_q_net']:
            if hasattr(marlisa_agent, attr_name):
                attr = getattr(marlisa_agent, attr_name)
                if attr is not None and isinstance(attr, list):
                    for i, net in enumerate(attr):
                        if net is not None and hasattr(net, 'to'):
                            attr[i] = net.to('cpu')

        # DEBUG: Print what attributes the agent has
        print(f"[DEBUG] MARLISA agent type: {type(marlisa_agent)}")
        print(f"[DEBUG] MARLISA attributes: {[a for a in dir(marlisa_agent) if not a.startswith('_')]}")
        
        if hasattr(marlisa_agent, 'policy_net'):
            print(f"[DEBUG] policy_net type: {type(marlisa_agent.policy_net)}")
            if isinstance(marlisa_agent.policy_net, list):
                print(f"[DEBUG] policy_net length: {len(marlisa_agent.policy_net)}")
        
        if hasattr(marlisa_agent, 'pca'):
            print(f"[DEBUG] pca: {marlisa_agent.pca}")
            
        if hasattr(marlisa_agent, 'encoders'):
            print(f"[DEBUG] encoders: {type(marlisa_agent.encoders)}")

        print(f"[OK] MARLISA model loaded from {model_path}")
        return marlisa_agent

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"Error loading MARLISA model: {str(e)}")


# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_with_sac(sac_model, observation):
    """Run inference with SAC model"""
    action, _ = sac_model.predict(observation, deterministic=True)
    return action[:3]


def predict_with_dqn(dqn_agent, observation, building_idx=0):
    """Run inference with DQN agent"""
    return dqn_agent.predict(observation, building_idx=building_idx)


def predict_with_marlisa(marlisa_agent, observations, building_idx=0):
    """
    Run inference with MARLISA agent.
    Uses MARLISA's own internal methods for proper preprocessing.
    """
    num_buildings = len(observations)
    device = torch.device('cpu')
    
    # Convert observations to list format
    obs_lists = [obs.tolist() if isinstance(obs, np.ndarray) else list(obs) for obs in observations]
    user_obs = obs_lists[0] if len(obs_lists) > 0 else []
    
    print(f"[DEBUG] Input observations shape: {len(obs_lists)} buildings, {len(obs_lists[0])} features each")

    def _run_policy(policy_idx, obs_vector):
        """Run a single policy head with MARLISA's preprocessing pipeline."""
        obs_proc = np.array(obs_vector, dtype=np.float32)

        # Encode/normalize exactly like training
        if hasattr(marlisa_agent, 'get_encoded_observations'):
            obs_proc = marlisa_agent.get_encoded_observations(policy_idx, obs_proc.tolist())

        if marlisa_agent.information_sharing:
            obs_proc = np.concatenate([obs_proc, [0.0, 0.0]])

        if hasattr(marlisa_agent, 'get_normalized_observations'):
            obs_proc = marlisa_agent.get_normalized_observations(policy_idx, obs_proc)

        if hasattr(marlisa_agent, 'pca') and marlisa_agent.pca is not None:
            pca = marlisa_agent.pca[policy_idx] if isinstance(marlisa_agent.pca, list) else marlisa_agent.pca
            obs_proc = pca.transform(obs_proc.reshape(1, -1))[0]

        obs_tensor = torch.FloatTensor(obs_proc).unsqueeze(0).to(device)
        policy = marlisa_agent.policy_net[policy_idx] if isinstance(marlisa_agent.policy_net, list) else marlisa_agent.policy_net

        with torch.no_grad():
            # policy.sample returns (action, logprob, mean); we want deterministic mean
            _, _, mean_action = policy.sample(obs_tensor)
            return mean_action.detach().cpu().numpy()[0]

    # Build an ensemble action using all policy heads on the USER observation
    ensemble_action = None
    try:
        mean_actions = [_run_policy(i, user_obs) for i in range(len(marlisa_agent.policy_net))]
        ensemble_action = np.mean(mean_actions, axis=0)
    except Exception as e:
        print(f"[DEBUG] MARLISA ensemble inference failed: {e}")
    
    # Try using MARLISA's built-in predict first
    try:
        # MARLISA's predict method
        actions = marlisa_agent.predict(obs_lists, deterministic=True)
        print(f"[DEBUG] MARLISA predict() returned: {actions}")
        
        if actions is not None and len(actions) > building_idx:
            result = np.array(actions[building_idx], dtype=np.float32)
            # If predict returns a static action (observed for policy 0), fall back to ensemble
            if ensemble_action is not None and np.allclose(result, [-0.5, 0.415, 0.5], atol=1e-5):
                print("[DEBUG] MARLISA predict returned static action; using ensemble fallback instead.")
                result = np.array(ensemble_action, dtype=np.float32)

            print(f"[DEBUG] Returning actions: {result}")
            return result
            
    except Exception as e:
        print(f"[DEBUG] MARLISA predict() failed: {e}")
        import traceback
        traceback.print_exc()
    
    # If predict fails, try direct policy inference
    print("[DEBUG] Trying direct policy inference...")
    
    try:
        policy_nets = marlisa_agent.policy_net if hasattr(marlisa_agent, 'policy_net') else None
        
        if policy_nets is None:
            print("[ERROR] No policy_net found")
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        
        all_actions = []
        
        for i in range(num_buildings):
            obs = np.array(obs_lists[i], dtype=np.float32)
            
            # Use MARLISA's encoding method if available
            if hasattr(marlisa_agent, 'get_encoded_observations'):
                try:
                    obs_encoded = marlisa_agent.get_encoded_observations(i, obs_lists[i])
                    obs = np.array(obs_encoded, dtype=np.float32)
                    print(f"[DEBUG] Building {i} encoded obs shape: {obs.shape}")
                except Exception as e:
                    print(f"[DEBUG] Encoding failed for building {i}: {e}")
            
            # Add coordination variables
            coord_vars = [0.0, 0.0]
            obs_with_coord = np.concatenate([obs, coord_vars])
            print(f"[DEBUG] Building {i} obs+coord shape: {obs_with_coord.shape}")
            
            # Normalize if method exists
            if hasattr(marlisa_agent, 'get_normalized_observations'):
                try:
                    obs_with_coord = marlisa_agent.get_normalized_observations(i, obs_with_coord)
                    print(f"[DEBUG] Building {i} normalized shape: {obs_with_coord.shape}")
                except Exception as e:
                    print(f"[DEBUG] Normalization failed: {e}")
            
            # PCA transform
            if hasattr(marlisa_agent, 'pca') and marlisa_agent.pca is not None:
                try:
                    pca = marlisa_agent.pca[i] if isinstance(marlisa_agent.pca, list) else marlisa_agent.pca
                    if pca is not None:
                        obs_with_coord = pca.transform(obs_with_coord.reshape(1, -1))[0]
                        print(f"[DEBUG] Building {i} PCA output shape: {obs_with_coord.shape}")
                except Exception as e:
                    print(f"[DEBUG] PCA failed: {e}")
            
            # Convert to tensor and get action
            obs_tensor = torch.FloatTensor(obs_with_coord).unsqueeze(0).to(device)
            
            with torch.no_grad():
                policy = policy_nets[-1] if isinstance(policy_nets, list) else policy_nets
                print(f"[DEBUG] Policy network type: {type(policy)}")
                
                result = policy.sample(obs_tensor)
                print(f"[DEBUG] Policy sample result types: {[type(r) for r in result]}")
                
                action = result[2].detach().cpu().numpy()[0]  # Mean action
                print(f"[DEBUG] Building {i} action: {action}")
            
            all_actions.append(action)
        
        return np.array(all_actions[building_idx], dtype=np.float32)
        
    except Exception as e:
        print(f"[ERROR] Direct inference failed: {e}")
        import traceback
        traceback.print_exc()
        if ensemble_action is not None:
            return np.array(ensemble_action, dtype=np.float32)
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)


# ============================================================================
# INITIALIZATION
# ============================================================================

def initialize_models():
    """Initialize all three models at startup"""
    try:
        sac_model = load_sac_model()
        dqn_agent = load_dqn_model()
        marlisa_agent = load_marlisa_model()
        print("[OK] All models loaded successfully!")
        return sac_model, dqn_agent, marlisa_agent
    except Exception as e:
        print(f"[WARNING] Could not load models: {str(e)}")
        return None, None, None
