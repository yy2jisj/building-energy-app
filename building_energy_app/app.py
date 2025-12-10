"""
Building Energy Management System - Streamlit Application
Compare SAC and DQN reinforcement learning algorithms for HVAC and battery control
"""

import streamlit as st
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

import config
from models import predictions
from utils import visualization, explanations


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Building Energy AI Controller",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        padding: 1rem;
    }
    .stButton>button {
        width: 100%;
        height: 60px;
        font-size: 18px;
        font-weight: bold;
    }
    h1 {
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if 'selected_algorithm' not in st.session_state:
    st.session_state.selected_algorithm = None

if 'compare_mode' not in st.session_state:
    st.session_state.compare_mode = False


# ============================================================================
# MAIN HEADER
# ============================================================================
st.title("🏢 Building Energy AI Controller")
st.markdown("""
Welcome to the **Building Energy Management System**! This app demonstrates how
AI algorithms can optimize your building's HVAC, battery storage, and hot water systems
to **balance comfort with energy costs**.
""")

st.divider()


# ============================================================================
# SIDEBAR - INPUT PARAMETERS
# ============================================================================
with st.sidebar:
    st.header("⚙️ Building Parameters")
    st.markdown("Configure your building's current state:")

    # Time Settings
    with st.expander("🕐 Time Settings", expanded=True):
        month_name = st.selectbox(
            "Month",
            options=list(config.MONTHS.keys()),
            index=1,  # July
            help="Current month (dataset covers summer months)"
        )
        month = config.MONTHS[month_name]

        hour = st.slider(
            "Hour of Day",
            min_value=config.HOUR_RANGE[0],
            max_value=config.HOUR_RANGE[1],
            value=config.DEFAULT_HOUR,
            help="Current hour in 24-hour format"
        )

        # Display formatted time
        if hour == 0:
            time_display = "12:00 AM"
        elif hour < 12:
            time_display = f"{hour}:00 AM"
        elif hour == 12:
            time_display = "12:00 PM"
        else:
            time_display = f"{hour - 12}:00 PM"

        st.info(f"Selected: {time_display}")

        day_type = st.radio(
            "Day Type",
            options=["Weekday", "Weekend"],
            index=0,
            help="Occupancy patterns differ on weekends"
        )

    # Temperature & Comfort
    with st.expander("🌡️ Temperature & Comfort", expanded=True):
        indoor_temp = st.slider(
            "Indoor Temperature (°C)",
            min_value=config.INDOOR_TEMP_RANGE[0],
            max_value=config.INDOOR_TEMP_RANGE[1],
            value=config.DEFAULT_INDOOR_TEMP,
            step=0.5,
            help="Current indoor temperature"
        )

        setpoint = st.slider(
            "Desired Setpoint (°C)",
            min_value=config.SETPOINT_RANGE[0],
            max_value=config.SETPOINT_RANGE[1],
            value=config.DEFAULT_SETPOINT,
            step=0.5,
            help="Your desired comfort temperature"
        )

        outdoor_temp = st.slider(
            "Outdoor Temperature (°C)",
            min_value=config.OUTDOOR_TEMP_RANGE[0],
            max_value=config.OUTDOOR_TEMP_RANGE[1],
            value=config.DEFAULT_OUTDOOR_TEMP,
            step=0.5,
            help="Current outdoor temperature"
        )

        # Show comfort gap
        comfort_gap = indoor_temp - setpoint
        if abs(comfort_gap) < 1.0:
            st.success(f"✅ Comfortable ({comfort_gap:+.1f}°C)")
        elif comfort_gap > 0:
            st.warning(f"🔥 Too hot ({comfort_gap:+.1f}°C)")
        else:
            st.info(f"❄️ Too cold ({comfort_gap:+.1f}°C)")

    # Energy Loads
    with st.expander("⚡ Energy Loads", expanded=False):
        cooling_demand = st.slider(
            "Cooling Demand (kWh)",
            min_value=config.COOLING_DEMAND_RANGE[0],
            max_value=config.COOLING_DEMAND_RANGE[1],
            value=config.DEFAULT_COOLING_DEMAND,
            step=0.5,
            help="Current cooling load"
        )

        heating_demand = st.slider(
            "Heating Demand (kWh)",
            min_value=config.HEATING_DEMAND_RANGE[0],
            max_value=config.HEATING_DEMAND_RANGE[1],
            value=config.DEFAULT_HEATING_DEMAND,
            step=0.1,
            help="Current heating load (typically low in summer)"
        )

    # Storage States
    with st.expander("🔋 Storage Systems", expanded=False):
        battery_soc = st.slider(
            "Battery State of Charge (%)",
            min_value=config.BATTERY_SOC_RANGE[0],
            max_value=config.BATTERY_SOC_RANGE[1],
            value=config.DEFAULT_BATTERY_SOC,
            step=5.0,
            help="Current battery charge level"
        )

        dhw_soc = st.slider(
            "Hot Water Storage (%)",
            min_value=config.DHW_SOC_RANGE[0],
            max_value=config.DHW_SOC_RANGE[1],
            value=config.DEFAULT_DHW_SOC,
            step=5.0,
            help="Current hot water tank level"
        )

    st.divider()

    # Comparison mode toggle
    compare_mode = st.checkbox(
        "🔄 Compare All Algorithms",
        value=st.session_state.compare_mode,
        help="See side-by-side comparison of SAC and DQN"
    )
    st.session_state.compare_mode = compare_mode


# ============================================================================
# BUILD USER INPUTS DICTIONARY
# ============================================================================
user_inputs = {
    'month': month,
    'hour': hour,
    'day_type': 0 if day_type == "Weekday" else 1,
    'indoor_temp': indoor_temp,
    'setpoint': setpoint,
    'outdoor_temp': outdoor_temp,
    'cooling_demand': cooling_demand,
    'heating_demand': heating_demand,
    'battery_soc': battery_soc,
    'dhw_soc': dhw_soc,
}


# ============================================================================
# ALGORITHM SELECTION OR COMPARISON
# ============================================================================

if st.session_state.compare_mode:
    # COMPARISON MODE
    st.markdown("## 🔄 Algorithm Comparison Mode")

    # Show time display
    visualization.render_time_display(hour, month, day_type)

    # Get predictions from both algorithms
    sac_actions = predictions.predict_sac(user_inputs)
    dqn_actions = predictions.predict_dqn(user_inputs)

    # Show comfort status
    comfort_status = predictions.calculate_comfort_status(comfort_gap)
    visualization.render_comfort_banner(comfort_status)

    # Render comparison for both algorithms
    st.markdown("### Algorithm Performance Comparison")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### {config.ALGORITHMS['SAC']['icon']} SAC")
        st.metric("Cooling Action", f"{sac_actions['cooling']:.2f}")
        st.metric("Battery Action", f"{sac_actions['battery']:.2f}")
        st.metric("DHW Action", f"{sac_actions['dhw']:.2f}")
        st.info(sac_actions['insight'])

    with col2:
        st.markdown(f"### {config.ALGORITHMS['DQN']['icon']} DQN")
        st.metric("Cooling Action", f"{dqn_actions['cooling']:.2f}")
        st.metric("Battery Action", f"{dqn_actions['battery']:.2f}")
        st.metric("DHW Action", f"{dqn_actions['dhw']:.2f}")
        st.info(dqn_actions['insight'])

else:
    # SINGLE ALGORITHM MODE
    if st.session_state.selected_algorithm is None:
        # Show algorithm selection
        selected = visualization.render_algorithm_selection_cards()
        if selected:
            st.session_state.selected_algorithm = selected
            st.rerun()

    else:
        # Show results for selected algorithm
        algorithm = st.session_state.selected_algorithm

        # Header with algorithm info
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"## {config.ALGORITHMS[algorithm]['icon']} {config.ALGORITHMS[algorithm]['name']}")
            st.markdown(f"*{config.ALGORITHMS[algorithm]['tagline']}*")
        with col2:
            if st.button("🔄 Change Algorithm"):
                st.session_state.selected_algorithm = None
                st.rerun()

        # Show time display
        visualization.render_time_display(hour, month, day_type)

        st.divider()

        # Get predictions
        if algorithm == 'SAC':
            actions = predictions.predict_sac(user_inputs)
        elif algorithm == 'DQN':
            actions = predictions.predict_dqn(user_inputs)

        # Comfort Status Banner
        comfort_status = predictions.calculate_comfort_status(comfort_gap)
        visualization.render_comfort_banner(comfort_status)

        # Comfort advice
        advice = explanations.get_comfort_advice(comfort_gap, actions['cooling'])
        st.info(f"💡 **Advice:** {advice}")

        st.divider()

        # Action Cards
        st.markdown("## 🎮 Recommended Actions")

        col1, col2, col3 = st.columns(3)

        with col1:
            cooling_explanation = explanations.explain_cooling_action(
                actions['cooling'], comfort_gap
            )
            visualization.render_action_card(
                'cooling_device',
                actions['cooling'],
                cooling_explanation,
                config.EMOJIS['cooling'],
                user_inputs
            )

        with col2:
            price = config.get_electricity_price(hour)
            battery_explanation = explanations.explain_battery_action(
                actions['battery'], hour, battery_soc, price
            )
            visualization.render_action_card(
                'battery',
                actions['battery'],
                battery_explanation,
                config.EMOJIS['battery'],
                user_inputs
            )

        with col3:
            dhw_explanation = explanations.explain_dhw_action(
                actions['dhw'], hour
            )
            visualization.render_action_card(
                'dhw_storage',
                actions['dhw'],
                dhw_explanation,
                config.EMOJIS['water'],
                user_inputs
            )

        st.divider()

        # Algorithm Insights
        visualization.render_algorithm_insight_panel(actions, algorithm)

        st.divider()

        # Energy Summary
        comfort_score = predictions.calculate_comfort_score(comfort_gap)
        estimated_cost = predictions.calculate_energy_cost(actions, user_inputs)
        visualization.render_energy_summary(actions, user_inputs, comfort_score, estimated_cost)

        # Learn More
        visualization.render_learn_more(algorithm)


# ============================================================================
# FOOTER
# ============================================================================
st.divider()
st.markdown("""
<div style="text-align: center; color: #666; padding: 20px;">
    <p>🤖 Built with Streamlit | Powered by Trained RL Models</p>
    <p>Using real SAC and DQN models trained on CityLearn Dataset (Summer months)</p>
</div>
""", unsafe_allow_html=True)
