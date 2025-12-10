"""
Streamlit UI components for visualization
"""

import streamlit as st
import plotly.graph_objects as go
import config
from utils import explanations


def render_algorithm_selection_cards():
    """
    Render clickable cards for algorithm selection

    Returns:
        Selected algorithm name or None
    """
    st.markdown("### Select a Control Algorithm")
    st.markdown("Choose which AI algorithm will optimize your building's energy systems:")

    col1, col2 = st.columns(2)

    with col1:
        with st.container():
            st.markdown(f"""
            <div style="border: 2px solid {config.COLORS['primary']}; border-radius: 10px; padding: 20px; text-align: center;">
                <h2>{config.ALGORITHMS['SAC']['icon']} {config.ALGORITHMS['SAC']['name']}</h2>
                <p style="color: {config.COLORS['neutral']};">{config.ALGORITHMS['SAC']['tagline']}</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select SAC", key="btn_sac", use_container_width=True):
                return 'SAC'

    with col2:
        with st.container():
            st.markdown(f"""
            <div style="border: 2px solid {config.COLORS['warning']}; border-radius: 10px; padding: 20px; text-align: center;">
                <h2>{config.ALGORITHMS['DQN']['icon']} {config.ALGORITHMS['DQN']['name']}</h2>
                <p style="color: {config.COLORS['neutral']};">{config.ALGORITHMS['DQN']['tagline']}</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select DQN", key="btn_dqn", use_container_width=True):
                return 'DQN'

    return None


def render_comfort_banner(comfort_status: dict):
    """
    Render comfort status banner

    Args:
        comfort_status: Dictionary with status, emoji, color, and message
    """
    st.markdown(f"""
    <div style="background-color: {comfort_status['color']};
                color: white;
                padding: 20px;
                border-radius: 10px;
                text-align: center;
                margin: 20px 0;">
        <h1>{comfort_status['emoji']} {comfort_status['status']}</h1>
        <h3>{comfort_status['message']}</h3>
    </div>
    """, unsafe_allow_html=True)


def render_action_card(action_name: str, action_value: float, explanation: str,
                       emoji: str, user_inputs: dict = None):
    """
    Render an action card with progress bar and explanation

    Args:
        action_name: Name of the action (cooling, battery, dhw)
        action_value: Action value from -1 to 1
        explanation: Human-readable explanation
        emoji: Emoji for the action
        user_inputs: Optional user inputs for additional context
    """
    st.markdown(f"### {emoji} {action_name.replace('_', ' ').title()}")

    # Progress bar visualization
    # Convert -1 to 1 range to 0 to 100 for display
    progress_value = (action_value + 1) / 2  # Now 0 to 1
    percentage_display = action_value * 100

    # Color based on action direction
    if action_value > 0.3:
        bar_color = config.COLORS['critical_hot']
    elif action_value < -0.3:
        bar_color = config.COLORS['cold']
    else:
        bar_color = config.COLORS['comfortable']

    # Create custom progress bar with plotly
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=percentage_display,
        domain={'x': [0, 1], 'y': [0, 1]},
        number={'suffix': "%", 'font': {'size': 40}},
        gauge={
            'axis': {'range': [-100, 100], 'tickwidth': 1},
            'bar': {'color': bar_color},
            'bgcolor': "lightgray",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [-100, -50], 'color': config.COLORS['cold']},
                {'range': [-50, 50], 'color': config.COLORS['comfortable']},
                {'range': [50, 100], 'color': config.COLORS['warning']}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': percentage_display
            }
        }
    ))

    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=20, b=20),
    )

    st.plotly_chart(fig, use_container_width=True, key=f"gauge_{action_name}")

    # Explanation
    st.markdown(f"**Action:** {explanations.format_action_percentage(action_value)}")
    st.markdown(f"**Reason:** {explanation}")

    # Additional context for battery
    if action_name == 'battery' and user_inputs:
        battery_state = explanations.get_battery_visual_state(action_value, user_inputs['battery_soc'])
        st.markdown(f"**Status:** {battery_state} (Currently at {user_inputs['battery_soc']:.0f}%)")


def render_algorithm_insight_panel(actions: dict, algorithm: str):
    """
    Render algorithm-specific insights

    Args:
        actions: Dictionary with action values and metadata
        algorithm: Algorithm name (SAC or DQN)
    """
    st.markdown("### Algorithm Insights")

    with st.container():
        st.markdown(f"""
        <div style="border: 1px solid {config.COLORS['primary']};
                    border-radius: 10px;
                    padding: 15px;
                    background-color: #f8f9fa;">
        """, unsafe_allow_html=True)

        st.markdown(f"**{config.ALGORITHMS[algorithm]['icon']} {algorithm} Strategy:**")
        st.markdown(actions['insight'])

        if algorithm == 'DQN':
            st.markdown(f"""
            **Discrete Action Selection:**
            - Cooling: {actions['cooling']} (from {config.DQN_ACTION_BINS})
            - Battery: {actions['battery']}
            - DHW: {actions['dhw']}
            """)

        st.markdown("</div>", unsafe_allow_html=True)


def render_energy_summary(actions: dict, user_inputs: dict, comfort_score: float, estimated_cost: float):
    """
    Render energy and cost summary

    Args:
        actions: Dictionary with action values
        user_inputs: User's building parameters
        comfort_score: Comfort score 0-100
        estimated_cost: Estimated cost in dollars
    """
    st.markdown("### Energy Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label=f"{config.EMOJIS['comfortable']} Comfort Score",
            value=f"{comfort_score:.0f}/100",
            delta=None
        )

    with col2:
        price = config.get_electricity_price(user_inputs['hour'])
        st.metric(
            label="Current Electricity Price",
            value=f"${price:.2f}/kWh",
            delta=None
        )

    with col3:
        st.metric(
            label="Estimated Cost (this hour)",
            value=f"${estimated_cost:.3f}",
            delta=None
        )

    # Cost insight
    cost_insight = explanations.get_cost_insight(estimated_cost, user_inputs['hour'])
    st.info(cost_insight)


def render_comparison_view(sac_actions: dict, dqn_actions: dict, user_inputs: dict):
    """
    Render side-by-side comparison of both algorithms

    Args:
        sac_actions: SAC predictions
        dqn_actions: DQN predictions
        user_inputs: User's building parameters
    """
    st.markdown("## Algorithm Comparison")
    st.markdown("See how each algorithm would control your building:")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### {config.ALGORITHMS['SAC']['icon']} SAC")
        st.markdown(f"**Cooling:** {explanations.format_action_percentage(sac_actions['cooling'])}")
        st.markdown(f"**Battery:** {explanations.format_action_percentage(sac_actions['battery'])}")
        st.markdown(f"**DHW:** {explanations.format_action_percentage(sac_actions['dhw'])}")

        sac_cost = calculate_cost_from_actions(sac_actions, user_inputs)
        st.metric("Estimated Cost", f"${sac_cost:.3f}")

    with col2:
        st.markdown(f"### {config.ALGORITHMS['DQN']['icon']} DQN")
        st.markdown(f"**Cooling:** {explanations.format_action_percentage(dqn_actions['cooling'])}")
        st.markdown(f"**Battery:** {explanations.format_action_percentage(dqn_actions['battery'])}")
        st.markdown(f"**DHW:** {explanations.format_action_percentage(dqn_actions['dhw'])}")

        dqn_cost = calculate_cost_from_actions(dqn_actions, user_inputs)
        st.metric("Estimated Cost", f"${dqn_cost:.3f}")

    # Highlight differences
    st.markdown("### Key Differences")

    cooling_diff = abs(sac_actions['cooling'] - dqn_actions['cooling'])
    battery_diff = abs(sac_actions['battery'] - dqn_actions['battery'])

    if cooling_diff > 0.2:
        st.warning(f"{config.EMOJIS['warning']} **Cooling Strategy Differs:** SAC uses continuous control while DQN uses discrete levels")

    if battery_diff > 0.3:
        st.info(f"{config.EMOJIS['battery']} **Battery Management Differs:** {cooling_diff * 100:.0f}% difference in approach")

    # Badges
    if sac_cost < dqn_cost:
        st.success(f"{config.EMOJIS['check']} SAC is more cost-effective for this scenario")
    else:
        st.success(f"{config.EMOJIS['check']} DQN is more cost-effective for this scenario")


def calculate_cost_from_actions(actions: dict, user_inputs: dict) -> float:
    """Helper to calculate cost from predictions module"""
    from models.predictions import calculate_energy_cost
    return calculate_energy_cost(actions, user_inputs)


def render_learn_more(algorithm: str):
    """
    Render expandable "Learn More" section for algorithm

    Args:
        algorithm: Algorithm name (SAC or DQN)
    """
    with st.expander(f"Learn More About {algorithm}"):
        st.markdown(config.ALGORITHMS[algorithm]['description'])


def render_time_display(hour: int, month: int, day_type: str):
    """
    Render formatted time display

    Args:
        hour: Hour (0-23)
        month: Month number
        day_type: 'Weekday' or 'Weekend'
    """
    # Convert hour to 12-hour format
    if hour == 0:
        time_str = "12:00 AM"
    elif hour < 12:
        time_str = f"{hour}:00 AM"
    elif hour == 12:
        time_str = "12:00 PM"
    else:
        time_str = f"{hour - 12}:00 PM"

    # Get month name
    month_names = {6: 'June', 7: 'July', 8: 'August'}
    month_str = month_names.get(month, 'Unknown')

    st.markdown(f"""
    <div style="text-align: center; padding: 10px; background-color: #e9ecef; border-radius: 5px;">
        <h3>{config.EMOJIS['solar']} {month_str} {day_type} at {time_str}</h3>
    </div>
    """, unsafe_allow_html=True)
