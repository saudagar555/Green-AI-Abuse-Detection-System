from src.decision_engine import (
    create_ev_input,
    analyze_ev,
    optimize_interventions,
    explain_dominant_risk
)


# ============================================================
# SCENARIO DEFINITIONS
# ============================================================

scenarios = {

    "Normal EV Operation": create_ev_input(

        avg_temperature_c=25,
        total_charging_cycles=150,
        fast_charge_ratio=0.15,
        avg_discharge_rate_c=0.5,
        vehicle_age_months=12,
        internal_resistance_ohm=0.025,
        driving_stress=0.20,

        current_abs_mean=20,
        battery_current_max=50,
        battery_voltage_min=350,
        soc_drop=4,
        ac_on_fraction=0.20,

        velocity_kmh=40,
        motor_torque_nm=35,
        longitudinal_acceleration=0.5,
        battery_current=25,
        battery_voltage=370,
        throttle_percent=25
    ),


    "High Battery Load": create_ev_input(

        avg_temperature_c=32,
        total_charging_cycles=500,
        fast_charge_ratio=0.45,
        avg_discharge_rate_c=1.2,
        vehicle_age_months=36,
        internal_resistance_ohm=0.05,
        driving_stress=0.60,

        current_abs_mean=55,
        battery_current_max=130,
        battery_voltage_min=310,
        soc_drop=14,
        ac_on_fraction=0.60,

        velocity_kmh=60,
        motor_torque_nm=90,
        longitudinal_acceleration=1.5,
        battery_current=80,
        battery_voltage=340,
        throttle_percent=60
    ),


    "High Fast-Charging Usage": create_ev_input(

        avg_temperature_c=38,
        total_charging_cycles=600,
        fast_charge_ratio=0.90,
        avg_discharge_rate_c=1.4,
        vehicle_age_months=42,
        internal_resistance_ohm=0.055,
        driving_stress=0.35,

        current_abs_mean=25,
        battery_current_max=60,
        battery_voltage_min=345,
        soc_drop=5,
        ac_on_fraction=0.25,

        velocity_kmh=45,
        motor_torque_nm=40,
        longitudinal_acceleration=0.6,
        battery_current=30,
        battery_voltage=365,
        throttle_percent=30
    ),


    "Aggressive Driving": create_ev_input(

        avg_temperature_c=30,
        total_charging_cycles=300,
        fast_charge_ratio=0.25,
        avg_discharge_rate_c=0.8,
        vehicle_age_months=24,
        internal_resistance_ohm=0.04,
        driving_stress=0.85,

        current_abs_mean=30,
        battery_current_max=75,
        battery_voltage_min=340,
        soc_drop=7,
        ac_on_fraction=0.30,

        velocity_kmh=100,
        motor_torque_nm=180,
        longitudinal_acceleration=3.5,
        battery_current=90,
        battery_voltage=350,
        throttle_percent=90
    )
}


# ============================================================
# RUN VALIDATION
# ============================================================

print("=" * 80)
print("EV DECISION INTELLIGENCE — MULTI-SCENARIO VALIDATION")
print("=" * 80)


for scenario_name, ev in scenarios.items():

    print("\n\n" + "=" * 80)
    print("SCENARIO:", scenario_name)
    print("=" * 80)

    try:

        result = analyze_ev(ev)

        assessment = result["assessment"]

        print(
            "\nOverall Risk:",
            round(
                assessment["overall_risk_score"],
                2
            )
        )

        print(
            "Risk Level:",
            assessment["risk_level"]
        )

        print(
            "Dominant Risk:",
            assessment["dominant_risk_factor"]
        )

        print(
            "Dominant Risk Value:",
            round(
                assessment["dominant_risk_value"],
                2
            )
        )


        # ----------------------------------------------------
        # MODEL OUTPUTS
        # ----------------------------------------------------

        print("\nPredictions:")

        for key, value in result[
            "predictions"
        ].items():

            print(
                f"  {key}: {value}"
            )


        # ----------------------------------------------------
        # XAI
        # ----------------------------------------------------

        xai = explain_dominant_risk(
            ev_input=ev,
            analysis=result
        )

        print(
            "\nExplaining Model:",
            xai["model"]
        )

        print("Top Influential Features:")

        for feature in xai["features"][:3]:

            print(
                f"  - {feature['display_name']}: "
                f"{feature['value']} "
                f"{feature['unit']} "
                f"(influence="
                f"{feature['influence']:.4f})"
            )


        # ----------------------------------------------------
        # OPTIMIZATION
        # ----------------------------------------------------

        optimization = optimize_interventions(
            ev
        )

        best = optimization.get(
            "best_intervention"
        )

        if best is not None:

            print(
                "\nBest Intervention:",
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
                "Improvement:",
                round(
                    best["reduction_percent"],
                    2
                ),
                "%"
            )

        else:

            print(
                "\nBest Intervention: None"
            )


    except Exception as error:

        print(
            "\n❌ SCENARIO FAILED"
        )

        print(
            "Error:",
            type(error).__name__,
            error
        )


print("\n\n" + "=" * 80)
print("MULTI-SCENARIO VALIDATION COMPLETE")
print("=" * 80)