from src.decision_engine import (
    create_ev_input,
    run_unified_inference,
    standardize_predictions,
    normalize_risk_signals,
    calculate_unified_risk
)


# ============================================================
# CREATE TEST EV PROFILE
# ============================================================

ev = create_ev_input(

    # Battery history
    avg_temperature_c=30,
    total_charging_cycles=500,
    fast_charge_ratio=0.50,
    avg_discharge_rate_c=1.0,
    vehicle_age_months=36,
    internal_resistance_ohm=0.05,
    driving_stress=0.50,

    # Battery telemetry
    current_abs_mean=40,
    battery_current_max=100,
    battery_voltage_min=320,
    soc_drop=10,
    ac_on_fraction=0.40,

    # Driving telemetry
    velocity_kmh=50,
    motor_torque_nm=70,
    longitudinal_acceleration=1.0,
    battery_current=60,
    battery_voltage=350,
    throttle_percent=45
)


# ============================================================
# RUN ALL 5 ML COMPONENTS
# ============================================================

predictions = run_unified_inference(ev)

predictions = standardize_predictions(
    predictions
)


# ============================================================
# NORMALIZE RISK
# ============================================================

risk_signals = normalize_risk_signals(
    predictions
)


# ============================================================
# UNIFIED RISK ASSESSMENT
# ============================================================

assessment = calculate_unified_risk(
    risk_signals
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("PRODUCTION DECISION ENGINE TEST")
print("=" * 70)


print("\nPREDICTIONS")
print("-" * 70)

for key, value in predictions.items():
    print(f"{key}: {value}")


print("\nRISK SIGNALS")
print("-" * 70)

for key, value in risk_signals.items():
    print(f"{key}: {value:.4f}")


print("\nUNIFIED ASSESSMENT")
print("-" * 70)

for key, value in assessment.items():

    if key != "contributions":
        print(f"{key}: {value}")


print("\nRISK CONTRIBUTIONS")
print("-" * 70)

for key, value in assessment[
    "contributions"
].items():

    print(f"{key}: {value:.4f}")


print("\n" + "=" * 70)
print("✅ PRODUCTION DECISION ENGINE TEST COMPLETE")
print("=" * 70)


# ============================================================
# TEST INTERVENTION OPTIMIZER
# ============================================================

from src.decision_engine import optimize_interventions


optimization = optimize_interventions(ev)


print("\n" + "=" * 70)
print("INTERVENTION OPTIMIZATION")
print("=" * 70)

print(
    "\nBaseline Risk:",
    round(
        optimization["baseline_risk"],
        2
    )
)


for rank, intervention in enumerate(
    optimization["interventions"],
    start=1
):

    print(
        f"\n#{rank} {intervention['strategy']}"
    )

    print(
        "New Risk:",
        round(
            intervention["new_risk"],
            2
        )
    )

    print(
        "Reduction:",
        round(
            intervention["risk_reduction"],
            2
        ),
        "points"
    )

    print(
        "Improvement:",
        round(
            intervention["reduction_percent"],
            2
        ),
        "%"
    )

    print(
        "New Risk Level:",
        intervention["risk_level"]
    )

    print(
        "Battery Stress:",
        round(
            intervention["battery_stress"],
            2
        )
    )

    print(
        "Stress Level:",
        intervention["stress_level"]
    )

    print(
        "Driving Behavior:",
        intervention["driving_behavior"]
    )


best = optimization["best_intervention"]


print("\n" + "=" * 70)
print("BEST MODELED INTERVENTION")
print("=" * 70)


if best is not None:

    print(
        "Strategy:",
        best["strategy"]
    )

    print(
        "Risk Before:",
        round(
            best["baseline_risk"],
            2
        )
    )

    print(
        "Risk After:",
        round(
            best["new_risk"],
            2
        )
    )

    print(
        "Risk Reduction:",
        round(
            best["risk_reduction"],
            2
        ),
        "points"
    )

    print(
        "Relative Improvement:",
        round(
            best["reduction_percent"],
            2
        ),
        "%"
    )


print(
    "\n✅ INTERVENTION OPTIMIZER TEST COMPLETE"
)


# ============================================================
# XAI DECISION LAYER TEST
# ============================================================

from src.decision_engine import (
    analyze_ev,
    explain_dominant_risk
)


# Run complete analysis for the existing EV test input
xai_analysis = analyze_ev(ev)


# Explain the dominant risk
xai_result = explain_dominant_risk(
    ev_input=ev,
    analysis=xai_analysis
)


print("\n" + "=" * 70)
print("DOMINANT RISK EXPLANATION")
print("=" * 70)


print(
    "\nDominant Risk:",
    xai_result["dominant_risk"]
)

print(
    "Risk Value:",
    round(
        xai_result["dominant_risk_value"],
        2
    )
)

print(
    "Explaining Model:",
    xai_result["model"]
)


print("\nTOP MODEL-LEVEL FEATURE INFLUENCES")


for rank, feature in enumerate(
    xai_result["features"],
    start=1
):

    print(
        f"\n#{rank} {feature['display_name']}"
    )

    print(
        "Current Value:",
        feature["value"],
        feature["unit"]
    )

    print(
        "Influence:",
        round(
            feature["influence"],
            4
        )
    )

    if feature["direction"] is not None:

        print(
            "Direction:",
            feature["direction"]
        )

    print(
        "Method:",
        feature["method"]
    )


print("\n" + "=" * 70)

print(
    "NOTE: These values represent model-level feature "
    "influence contextualized with the current EV telemetry."
)

print(
    "They are not per-instance SHAP contribution percentages."
)

print(
    "\n✅ XAI DECISION LAYER TEST COMPLETE"
)