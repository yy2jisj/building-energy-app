# 🏢 Building Energy AI Controller

An interactive web application that demonstrates how reinforcement learning algorithms optimize building energy systems to balance occupant comfort with energy costs.

## 🎯 Features

- **Algorithm Selection**: Choose between SAC (Soft Actor-Critic) and DQN (Deep Q-Network) algorithms
- **Interactive Controls**: Adjust building parameters in real-time with intuitive sliders
- **Visual Feedback**: See recommended actions with progress bars and explanations
- **Comparison Mode**: Compare both algorithms side-by-side
- **Smart Insights**: Get personalized advice based on comfort levels and energy pricing
- **Cost Estimation**: Real-time cost predictions based on time-of-use pricing

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Navigate to the app directory:**
   ```bash
   cd building_energy_app
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv

   # On Windows:
   venv\Scripts\activate

   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

```bash
streamlit run app.py
```

The app will automatically open in your default browser at `http://localhost:8501`

## 📁 Project Structure

```
building_energy_app/
├── app.py                 # Main Streamlit application
├── config.py              # Configuration constants and settings
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── models/
│   ├── __init__.py
│   ├── mock_models.py    # Mock prediction functions
│   └── model_loader.py   # (Future) Real model loading
└── utils/
    ├── __init__.py
    ├── visualization.py   # UI components and charts
    └── explanations.py    # Action interpretation logic
```

## 🎮 How to Use

### Step 1: Select an Algorithm

Choose between:
- **SAC**: Continuous actions, best for comfort optimization
- **DQN**: Discrete actions, simpler and faster

### Step 2: Configure Building Parameters

Adjust the following in the sidebar:

**Time Settings:**
- Month (June/July/August)
- Hour of day (0-23)
- Day type (Weekday/Weekend)

**Temperature & Comfort:**
- Indoor temperature (current)
- Desired setpoint (target)
- Outdoor temperature

**Storage Systems:**
- Battery state of charge (%)
- Hot water storage level (%)

### Step 3: View Recommendations

The app displays:
- ✅ Comfort status (comfortable/hot/cold)
- 🌡️ Cooling device action
- 🔋 Battery storage action
- 💧 Hot water storage action
- 💡 Personalized advice
- 📊 Energy cost estimates

### Step 4: Compare Algorithms (Optional)

Enable "Compare All Algorithms" in the sidebar to see how SAC and DQN differ in their control strategies.

## 🔬 Understanding the Outputs

### Action Values

All actions range from **-1 to +1**:
- **Positive (+)**: Increase/charge (e.g., +0.8 = increase cooling by 80%)
- **Negative (-)**: Decrease/discharge (e.g., -0.5 = discharge battery by 50%)
- **Zero (0)**: Maintain current level

### Comfort Score

Ranges from **0 to 100**:
- 100: Perfect comfort (at setpoint)
- 80-99: Comfortable
- 60-79: Slightly uncomfortable
- < 60: Uncomfortable

### Time-of-Use Pricing

Electricity prices vary by time of day:
- **Peak (2-7 PM)**: $0.35/kWh
- **Mid-peak (10 AM-1 PM, 8-9 PM)**: $0.20/kWh
- **Off-peak (10 PM-6 AM)**: $0.10/kWh

## 🔧 Integrating Real Models

Currently, the app uses **mock prediction functions** for demonstration. To integrate your trained models:

### 1. Create `models/model_loader.py`

```python
import torch
import streamlit as st
from pathlib import Path

@st.cache_resource
def load_sac_model():
    model_path = Path(__file__).parent.parent / 'saved_models' / 'sac_model.pth'
    model = torch.load(model_path)
    model.eval()
    return model

@st.cache_resource
def load_dqn_model():
    model_path = Path(__file__).parent.parent / 'saved_models' / 'dqn_citylearn.pth'
    model = torch.load(model_path)
    model.eval()
    return model

def predict_with_real_model(model, observation):
    """
    Run inference with real trained model

    Args:
        model: Loaded PyTorch model
        observation: Normalized observation vector (28-dim)

    Returns:
        Action vector (3-dim for cooling, battery, dhw)
    """
    with torch.no_grad():
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0)
        action = model(obs_tensor)
    return action.squeeze(0).numpy()
```

### 2. Update `models/mock_models.py`

Add a flag to switch between mock and real models:

```python
USE_REAL_MODELS = True  # Set to True when models are ready

if USE_REAL_MODELS:
    from models.model_loader import load_sac_model, load_dqn_model, predict_with_real_model
    sac_model = load_sac_model()
    dqn_model = load_dqn_model()
```

### 3. Model Input Format

Your models expect a **28-dimensional observation vector**:
- 5 buildings × 6 features each
- Features per building:
  1. `hour` (normalized 0-1)
  2. `indoor_dry_bulb_temperature` (normalized)
  3. `indoor_dry_bulb_temperature_set_point` (normalized)
  4. `outdoor_dry_bulb_temperature` (normalized)
  5. `heating_demand` (normalized)
  6. `cooling_demand` (normalized)

The function `buildings_to_observation_vector()` in `mock_models.py` handles this conversion.

### 4. Model Output Format

Models should output **3 action values** (all in range -1 to 1):
1. `cooling_device` action
2. `electrical_storage` (battery) action
3. `dhw_storage` (hot water) action

## 🌐 Deployment

### Deploy to Streamlit Cloud

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repository
4. Set the main file path to `building_energy_app/app.py`
5. Deploy!

### Deploy with Docker

Create a `Dockerfile`:

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501"]
```

Build and run:
```bash
docker build -t building-energy-app .
docker run -p 8501:8501 building-energy-app
```

## 🎨 Customization

### Modify Color Scheme

Edit `config.py`:
```python
COLORS = {
    'comfortable': '#28a745',  # Change to your preferred colors
    'warning': '#ffc107',
    'critical_hot': '#dc3545',
    'cold': '#17a2b8',
}
```

### Add New Input Parameters

1. Add to `config.py` (ranges and defaults)
2. Add slider/input in `app.py` sidebar
3. Include in `user_inputs` dictionary
4. Update `generate_neighbor_buildings()` in `models/mock_models.py`

### Add New Algorithms

1. Add algorithm info to `config.py`:
   ```python
   ALGORITHMS['MARLISA'] = {
       'name': 'ComfortAware MARLISA',
       'tagline': 'Multi-agent coordination',
       'icon': '🏘️',
       ...
   }
   ```
2. Create prediction function in `models/mock_models.py`
3. Add selection button in `visualization.render_algorithm_selection_cards()`

## 📊 Dataset Information

This app is designed for the **CityLearn dataset**, specifically:
- **Months**: June, July, August (summer cooling season)
- **Buildings**: 5 buildings with varying characteristics
- **Timestep**: Hourly data
- **Location**: Simulated hot climate requiring active cooling

## 🐛 Troubleshooting

### ImportError: No module named 'config'

Make sure you're running the app from the correct directory:
```bash
cd building_energy_app
streamlit run app.py
```

### Model Loading Issues

If you see model loading errors:
1. Ensure model files exist in `../saved_models/`
2. Check PyTorch version compatibility
3. Verify model file paths in `config.py`

### Visualization Issues

If charts don't display:
1. Update Plotly: `pip install --upgrade plotly`
2. Clear Streamlit cache: `streamlit cache clear`
3. Restart the app

## 📝 License

This project is part of the CityLearn building energy optimization research.

## 🤝 Contributing

Feel free to:
- Report bugs
- Suggest features
- Submit pull requests
- Improve documentation

## 📧 Contact

For questions or feedback about this application, please open an issue on GitHub.

---

**Built with ❤️ using Streamlit and Reinforcement Learning**
