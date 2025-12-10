"""
Generate user-friendly explanations for control actions
"""

import config


def explain_cooling_action(action_value: float, comfort_gap: float) -> str:
    """
    Generate explanation for cooling device action

    Args:
        action_value: Action value from -1 to 1
        comfort_gap: Temperature difference (indoor - setpoint)

    Returns:
        Human-readable explanation
    """
    percentage = abs(action_value) * 100

    if action_value > 0.7:
        return f"Increase cooling by {percentage:.0f}% - You're {comfort_gap:.1f}°C too hot"
    elif action_value > 0.3:
        return f"Increase cooling by {percentage:.0f}% - Gradually reaching setpoint"
    elif action_value > 0.05:
        return f"Slightly increase cooling by {percentage:.0f}% - Fine-tuning comfort"
    elif action_value > -0.05:
        return "Maintain current cooling level - Temperature is comfortable"
    elif action_value > -0.3:
        return f"Reduce cooling by {percentage:.0f}% - Saving energy"
    elif action_value > -0.7:
        return f"Reduce cooling by {percentage:.0f}% - You're {abs(comfort_gap):.1f}°C cooler than needed"
    else:
        return f"Turn off cooling by {percentage:.0f}% - Significant overcooling detected"


def explain_battery_action(action_value: float, hour: int, battery_soc: float, price: float) -> str:
    """
    Generate explanation for battery storage action

    Args:
        action_value: Action value from -1 to 1
        hour: Current hour (0-23)
        battery_soc: Battery state of charge (%)
        price: Current electricity price ($/kWh)

    Returns:
        Human-readable explanation
    """
    percentage = abs(action_value) * 100

    if action_value > 0.5:
        reason = f"electricity is cheap (${price:.2f}/kWh)" if price < 0.15 else "preparing for peak hours"
        return f"Charge battery by {percentage:.0f}% - {reason}"
    elif action_value > 0.05:
        return f"Trickle charge by {percentage:.0f}% - Opportunistic charging"
    elif action_value > -0.05:
        return "Hold battery level - Waiting for price signal"
    elif action_value > -0.5:
        reason = "moderate demand detected" if 10 <= hour <= 13 else "supporting building loads"
        return f"Discharge battery by {percentage:.0f}% - {reason}"
    else:
        reason = f"peak prices (${price:.2f}/kWh)" if price > 0.25 else "high building demand"
        return f"Discharge battery by {percentage:.0f}% - {reason}"


def explain_dhw_action(action_value: float, hour: int) -> str:
    """
    Generate explanation for DHW (domestic hot water) storage action

    Args:
        action_value: Action value from -1 to 1
        hour: Current hour (0-23)

    Returns:
        Human-readable explanation
    """
    percentage = abs(action_value) * 100

    if action_value > 0.5:
        reason = "off-peak hours" if (hour >= 22 or hour <= 6) else "low electricity prices"
        return f"Heat & store water by {percentage:.0f}% - {reason}"
    elif action_value > 0.05:
        return f"Gradually heat water by {percentage:.0f}% - Preparing for demand"
    elif action_value > -0.05:
        return "Maintain hot water temperature - Minimal standby loss"
    elif action_value > -0.5:
        return f"Use stored hot water by {percentage:.0f}% - Avoiding heating during peak"
    else:
        reason = "peak electricity prices" if 14 <= hour <= 19 else "high hot water demand"
        return f"Draw from storage by {percentage:.0f}% - {reason}"


def get_action_direction_emoji(action_value: float) -> str:
    """
    Get emoji representing action direction

    Args:
        action_value: Action value from -1 to 1

    Returns:
        Emoji string
    """
    if action_value > 0.3:
        return "⬆️"  # Up arrow
    elif action_value < -0.3:
        return "⬇️"  # Down arrow
    else:
        return "➡️"  # Right arrow (hold)


def get_battery_visual_state(action_value: float, soc: float) -> str:
    """
    Get visual representation of battery state

    Args:
        action_value: Battery action (-1 to 1)
        soc: Current state of charge (%)

    Returns:
        Emoji representation
    """
    if action_value > 0.3:
        return "🔋⚡ Charging"
    elif action_value < -0.3:
        return "🔋⚡ Discharging"
    else:
        if soc > 80:
            return "🔋 Full"
        elif soc < 20:
            return "🪫 Low"
        else:
            return "🔋 Holding"


def get_comfort_advice(comfort_gap: float, cooling_action: float) -> str:
    """
    Get personalized comfort advice

    Args:
        comfort_gap: Temperature difference (indoor - setpoint)
        cooling_action: Cooling device action

    Returns:
        Advice string
    """
    if abs(comfort_gap) < 1.0:
        return "Your building is at optimal comfort. The system is in maintenance mode."

    if comfort_gap > 2.0 and cooling_action > 0.5:
        return "Aggressive cooling activated. Consider pre-cooling before peak hours tomorrow."

    if comfort_gap < -2.0:
        return "You're overcooling! The system is reducing cooling to save energy and improve comfort."

    if comfort_gap > 0 and cooling_action < 0:
        return "Limited cooling capacity available. Consider load shedding or battery assistance."

    return "The system is optimizing comfort and cost. Changes will take 15-30 minutes to show effect."


def get_cost_insight(estimated_cost: float, hour: int) -> str:
    """
    Get cost-related insights

    Args:
        estimated_cost: Estimated cost for current timestep
        hour: Current hour

    Returns:
        Cost insight string
    """
    price = config.get_electricity_price(hour)

    if 14 <= hour <= 19:
        return f"Peak pricing (${price:.2f}/kWh) - Using battery and storage to minimize grid consumption"
    elif 22 <= hour or hour <= 6:
        return f"Off-peak pricing (${price:.2f}/kWh) - Great time to charge battery and heat water"
    else:
        return f"Mid-peak pricing (${price:.2f}/kWh) - Balancing comfort with moderate costs"


def format_action_percentage(action_value: float) -> str:
    """
    Format action value as a signed percentage string

    Args:
        action_value: Action value from -1 to 1

    Returns:
        Formatted string like "+75%" or "-30%"
    """
    percentage = action_value * 100
    sign = "+" if percentage >= 0 else ""
    return f"{sign}{percentage:.0f}%"
