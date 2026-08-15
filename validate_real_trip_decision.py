import pandas as pd

from src.preprocessing import create_battery_stress_windows
from src.decision_engine import analyze_real_trip_window


# ============================================================
# CONFIGURATION
# ============================================================

TRIP_FILE = r"data\Measurement Data\TripA01 (1).csv"
BATTERY_HISTORY_FILE = r"data\ev_battery_degradation_v1.csv"


# ============================================================
# LOAD REAL TRIP
# ============================================================

trip_df = pd.read_csv(
    TRIP_FILE,
    sep=";",
    encoding="cp1252"
)


# ============================================================
# CREATE 180-SECOND WINDOWS
# ============================================================

windows = create_battery_stress_windows(
    trip_df
)

print("=" * 70)
print("REAL TRIP — COMPLETE DECISION ENGINE VALIDATION")
print("=" * 70)

print("\nTrip file:")
print(TRIP_FILE)

print("\nTotal windows:", len(windows))


# ============================================================
# LOAD BATTERY HISTORY
# ============================================================

battery_df = pd.read_csv(
    BATTERY_HISTORY_FILE
)


# ------------------------------------------------------------
# IMPORTANT:
# This is only a representative battery-history profile
# for integration testing.
# ------------------------------------------------------------

battery_row = battery_df.iloc[0]

battery_history = {
    "avg_temperature_c":
        float(battery_row["Avg_Temperature_C"]),

    "total_charging_cycles":
        float(battery_row["Total_Charging_Cycles"]),

    "fast_charge_ratio":
        float(battery_row["Fast_Charge_Ratio"]),

    "avg_discharge_rate_c":
        float(battery_row["Avg_Discharge_Rate_C"]),

    "vehicle_age_months":
        float(battery_row["Vehicle_Age_Months"]),

    "internal_resistance_ohm":
        float(battery_row["Internal_Resistance_Ohm"]),

    # Temporary validation value.
    # We will later derive this more appropriately.
    "driving_stress":
        0.0
}


print("\nBattery history used for validation:")

for key, value in battery_history.items():
    print(f"{key}: {value}")


# ============================================================
# RUN COMPLETE DECISION ENGINE
# ============================================================

results = []

for _, window in windows.iterrows():

    result = analyze_real_trip_window(
        window_row=window,
        battery_history=battery_history
    )

    results.append(result)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("WINDOW-BY-WINDOW DECISION RESULTS")
print("=" * 70)


for i, result in enumerate(results, start=1):

    predictions = result["predictions"]
    assessment = result["assessment"]

    print("\n" + "-" * 70)
    print(f"WINDOW {i}")
    print("-" * 70)

    print(
        "Battery Health:",
        round(predictions["battery_health"], 2)
    )

    print(
        "Charging Abuse:",
        round(predictions["charging_abuse"], 4)
    )

    print(
        "Battery Stress Score:",
        round(predictions["battery_stress_score"], 2)
    )

    print(
        "Battery Stress Level:",
        predictions["battery_stress_level"]
    )

    print(
        "Driving Behavior:",
        predictions["driving_behavior"]
    )

    print(
        "Overall Risk:",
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

    print("\nRecommendations:")

    for recommendation in result["recommendations"]:

        print(
            f"- [{recommendation['severity']}] "
            f"{recommendation['action']}"
        )


# ============================================================
# SAVE RESULTS
# ============================================================

rows = []

for i, result in enumerate(results):

    predictions = result["predictions"]
    assessment = result["assessment"]

    rows.append({

        "window_id":
            i,

        "battery_health":
            predictions["battery_health"],

        "charging_abuse":
            predictions["charging_abuse"],

        "battery_stress_score":
            predictions["battery_stress_score"],

        "battery_stress_level":
            predictions["battery_stress_level"],

        "driving_behavior":
            predictions["driving_behavior"],

        "overall_risk":
            assessment["overall_risk_score"],

        "risk_level":
            assessment["risk_level"],

        "dominant_risk":
            assessment["dominant_risk_factor"],

        "dominant_risk_value":
            assessment["dominant_risk_value"]
    })


output_df = pd.DataFrame(rows)


output_file = (
    r"results\real_trip_decision_validation.csv"
)


output_df.to_csv(
    output_file,
    index=False
)


print("\n")
print("=" * 70)
print("COMPLETE")
print("=" * 70)

print(
    "\nSaved:",
    output_file
)