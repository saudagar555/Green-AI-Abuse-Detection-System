"""
Utility functions for the
EV Battery Intelligence Platform.
"""


# ---------------------------------------------
# Battery Status
# ---------------------------------------------

def battery_status(score):

    if score >= 90:
        return "🟢 Excellent"

    elif score >= 80:
        return "🟢 Healthy"

    elif score >= 70:
        return "🟡 Moderate"

    elif score >= 50:
        return "🟠 Poor"

    else:
        return "🔴 Critical"


# ---------------------------------------------
# Charging Status
# ---------------------------------------------

def charging_status(score):

    if score < 0.30:
        return "🟢 Safe Charging"

    elif score < 0.60:
        return "🟡 Moderate Abuse"

    else:
        return "🔴 Severe Charging Abuse"


# ---------------------------------------------
# Risk Level
# ---------------------------------------------

def risk_level(score):

    if score >= 90:
        return "LOW"

    elif score >= 70:
        return "MEDIUM"

    elif score >= 50:
        return "HIGH"

    else:
        return "VERY HIGH"


# ---------------------------------------------
# Estimated Remaining Battery Life
# ---------------------------------------------

def remaining_life(score):

    """
    Approximate battery life in years.
    """

    years = round((score / 100) * 10, 1)

    return years


# ---------------------------------------------
# AI Recommendation
# ---------------------------------------------

def battery_recommendation(score, abuse):

    if abuse > 0.6:

        return (
            "Reduce fast charging, "
            "avoid charging above 90%, "
            "and keep battery temperature below 40°C."
        )

    elif score < 70:

        return (
            "Battery health is decreasing. "
            "Avoid deep discharge and frequent fast charging."
        )

    elif score >= 85:

        return (
            "Battery condition is excellent. "
            "Continue following current charging practices."
        )

    else:

        return (
            "Maintain charging between 20% and 80% "
            "for longer battery life."
        )

# =====================================================
# CHARGING RECOMMENDATION
# =====================================================

def charging_recommendation(score):

    if score < 0.3:

        return (
            "Charging behavior is within the model's "
            "low-abuse range. Continue maintaining "
            "moderate charging temperature and avoid "
            "unnecessary fast charging."
        )

    elif score < 0.6:

        return (
            "Moderate charging abuse detected. "
            "Consider reducing frequent fast charging, "
            "high discharge rates, and excessive "
            "battery temperature."
        )

    else:

        return (
            "High charging abuse detected. Frequent "
            "fast charging and demanding operating "
            "conditions may contribute to increased "
            "battery degradation."
        )