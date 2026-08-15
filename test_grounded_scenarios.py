from src.decision_engine import (
    create_ev_input,
    analyze_ev,
    optimize_interventions,
    explain_dominant_risk
)


# ============================================================
# DATASET-GROUNDED EV SCENARIOS
# ============================================================
#
# Battery-history values are based on observed percentiles
# from ev_battery_degradation_v1.csv.
#
# Driving values are based on observed percentiles
# from TripA01.csv.
#
# These are representative validation profiles rather than
# individual original dataset records.
# ============================================================


scenarios = {

    # --------------------------------------------------------
    # 1. TYPICAL / MEDIAN PROFILE
    # --------------------------------------------------------

    "Typical Observed Profile": create_ev_input(

        # Battery-history median values
        avg_temperature_c=25.0,
        total_charging_cycles=400,
        fast_charge_ratio=0.49,
        avg_discharge_rate_c=1.49,
        vehicle_age_months=48,
        internal_resistance_ohm=0.029,
        driving_stress=0.50,

        # Battery-stress telemetry
        current_abs_mean=20,
        battery_current_max=50,
        battery_voltage_min=385,
        soc_drop=5,
        ac_on_fraction=0.30,

        # TripA01 median driving values
        velocity_kmh=29.55,
        motor_torque_nm=4.63,
        longitudinal_acceleration=0.02,
        battery_current=-8.57,
        battery_voltage=388.54,
        throttle_percent=31.10
    ),


    # --------------------------------------------------------
    # 2. HIGH BATTERY-DEGRADATION PROFILE
    # --------------------------------------------------------

    "High Battery Degradation Profile": create_ev_input(

        # Approximately P90 degradation-related conditions
        avg_temperature_c=35.3,
        total_charging_cycles=914,
        fast_charge_ratio=0.90,
        avg_discharge_rate_c=2.30,
        vehicle_age_months=86,
        internal_resistance_ohm=0.045,
        driving_stress=0.50,

        current_abs_mean=20,
        battery_current_max=50,
        battery_voltage_min=385,
        soc_drop=5,
        ac_on_fraction=0.30,

        velocity_kmh=29.55,
        motor_torque_nm=4.63,
        longitudinal_acceleration=0.02,
        battery_current=-8.57,
        battery_voltage=388.54,
        throttle_percent=31.10
    ),


    # --------------------------------------------------------
    # 3. HIGH DRIVING-DEMAND PROFILE
    # --------------------------------------------------------

    "High Driving Demand Profile": create_ev_input(

        # Median battery-history conditions
        avg_temperature_c=25.0,
        total_charging_cycles=400,
        fast_charge_ratio=0.49,
        avg_discharge_rate_c=1.49,
        vehicle_age_months=48,
        internal_resistance_ohm=0.029,
        driving_stress=0.80,

        current_abs_mean=35,
        battery_current_max=70,
        battery_voltage_min=380,
        soc_drop=8,
        ac_on_fraction=0.30,

        # Approximately P95 TripA01 driving values
        velocity_kmh=47.25,
        motor_torque_nm=89.96,
        longitudinal_acceleration=1.36,
        battery_current=24.05,
        battery_voltage=391.74,
        throttle_percent=47.05
    ),


    # --------------------------------------------------------
    # 4. EXTREME OBSERVED DRIVING PROFILE
    # --------------------------------------------------------

    "Extreme Observed Driving Profile": create_ev_input(

        avg_temperature_c=25.0,
        total_charging_cycles=400,
        fast_charge_ratio=0.49,
        avg_discharge_rate_c=1.49,
        vehicle_age_months=48,
        internal_resistance_ohm=0.029,
        driving_stress=0.90,

        current_abs_mean=45,
        battery_current_max=85,
        battery_voltage_min=380,
        soc_drop=10,
        ac_on_fraction=0.30,

        # Approximately P99 TripA01 values
        velocity_kmh=50.45,
        motor_torque_nm=125.20,
        longitudinal_acceleration=1.96,
        battery_current=46.32,
        battery_voltage=393.34,
        throttle_percent=52.48
    )
}


# ============================================================
# VALIDATION
# ============================================================

print("=" * 80)
print("DATASET-GROUNDED EV DECISION VALIDATION")
print("=" * 80)


for scenario_name, ev in scenarios.items():

    print("\n\n" + "=" * 80)
    print("SCENARIO:", scenario_name)
    print("=" * 80)

    try:

        analysis = analyze_ev(ev)

        assessment = analysis[
            "assessment"
        ]

        predictions = analysis[
            "predictions"
        ]

        print(
            "\nOverall Risk:",
            round(
                assessment[
                    "overall_risk_score"
                ],
                2
            )
        )

        print(
            "Risk Level:",
            assessment[
                "risk_level"
            ]
        )

        print(
            "Dominant Risk:",
            assessment[
                "dominant_risk_factor"
            ]
        )

        print(
            "Dominant Risk Value:",
            round(
                assessment[
                    "dominant_risk_value"
                ],
                2
            )
        )


        print("\nPredictions:")

        for key, value in predictions.items():

            print(
                f"  {key}: {value}"
            )


        # ----------------------------------------------------
        # XAI
        # ----------------------------------------------------

        xai = explain_dominant_risk(
            ev_input=ev,
            analysis=analysis
        )

        print(
            "\nExplaining Model:",
            xai["model"]
        )

        print(
            "Top Influential Features:"
        )

        for feature in xai[
            "features"
        ][:3]:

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

        best = optimization[
            "best_intervention"
        ]


        if best is None:

            print(
                "\nBest Intervention: None"
            )

            print(
                "No intervention produced at least "
                "1 point of modeled risk reduction."
            )

        else:

            print(
                "\nBest Intervention:",
                best[
                    "strategy"
                ]
            )

            print(
                "Risk Before:",
                round(
                    best[
                        "baseline_risk"
                    ],
                    2
                )
            )

            print(
                "Risk After:",
                round(
                    best[
                        "new_risk"
                    ],
                    2
                )
            )

            print(
                "Improvement:",
                round(
                    best[
                        "reduction_percent"
                    ],
                    2
                ),
                "%"
            )


    except Exception as error:

        print(
            "\n❌ SCENARIO FAILED"
        )

        print(
            type(error).__name__,
            error
        )


print("\n\n" + "=" * 80)
print("DATASET-GROUNDED VALIDATION COMPLETE")
print("=" * 80)