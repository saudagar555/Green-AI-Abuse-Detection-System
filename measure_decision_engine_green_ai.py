# ============================================================
# STEP 7.2
# GREEN AI — ACTUAL DECISION ENGINE MEASUREMENT
# EV BATTERY INTELLIGENCE PLATFORM
# ============================================================

import os
import time
import pandas as pd
import psutil

from src.preprocessing import create_battery_stress_windows
from src.decision_engine import analyze_real_trip_window

from src.green_ai import (
    start_measurement,
    end_measurement,
    calculate_green_ai_score
)


# ============================================================
# CONFIGURATION
# ============================================================

TRIP_FILE = (
    r"data\Measurement Data\TripA01 (1).csv"
)

BATTERY_HISTORY_FILE = (
    r"data\ev_battery_degradation_v1.csv"
)

OUTPUT_FILE = (
    r"results\green_ai_decision_engine_measurement.csv"
)


# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs(
    "results",
    exist_ok=True
)


# ============================================================
# LOAD REAL TRIP DATA
# ============================================================

print("=" * 70)
print("GREEN AI — ACTUAL DECISION ENGINE MEASUREMENT")
print("=" * 70)

print("\nLoading trip data...")

trip_df = pd.read_csv(
    TRIP_FILE,
    sep=";",
    encoding="cp1252"
)


# ============================================================
# CREATE REAL 180-SECOND WINDOWS
# ============================================================

windows = create_battery_stress_windows(
    trip_df
)

print(
    "Total real-trip windows:",
    len(windows)
)


# ============================================================
# LOAD BATTERY HISTORY
# ============================================================

print("\nLoading battery history...")

battery_df = pd.read_csv(
    BATTERY_HISTORY_FILE
)


# ============================================================
# USE SAME BATTERY PROFILE AS EXISTING VALIDATION
# ============================================================

battery_row = battery_df.iloc[0]


battery_history = {

    "avg_temperature_c":
        float(
            battery_row[
                "Avg_Temperature_C"
            ]
        ),

    "total_charging_cycles":
        float(
            battery_row[
                "Total_Charging_Cycles"
            ]
        ),

    "fast_charge_ratio":
        float(
            battery_row[
                "Fast_Charge_Ratio"
            ]
        ),

    "avg_discharge_rate_c":
        float(
            battery_row[
                "Avg_Discharge_Rate_C"
            ]
        ),

    "vehicle_age_months":
        float(
            battery_row[
                "Vehicle_Age_Months"
            ]
        ),

    "internal_resistance_ohm":
        float(
            battery_row[
                "Internal_Resistance_Ohm"
            ]
        ),

    # Same value currently used by
    # validate_real_trip_decision.py
    "driving_stress":
        0.0
}


# ============================================================
# DISPLAY INPUT PROFILE
# ============================================================

print("\nBattery history used:")

for key, value in battery_history.items():

    print(
        f"{key}: {value}"
    )


# ============================================================
# PROCESS INFORMATION
# ============================================================

process = psutil.Process(
    os.getpid()
)

print("\nProcess information:")

print(
    "CPU count:",
    psutil.cpu_count()
)

print(
    "Initial memory:",
    round(
        process.memory_info().rss
        / (1024 * 1024),
        2
    ),
    "MB"
)


# ============================================================
# START COMPLETE DECISION ENGINE MEASUREMENT
# ============================================================

print("\n")
print("=" * 70)
print("STARTING ACTUAL DECISION ENGINE")
print("=" * 70)


measurement = start_measurement()


# ============================================================
# RUN ACTUAL DECISION ENGINE
# ============================================================

results = []


for index, window in windows.iterrows():

    result = analyze_real_trip_window(

        window_row=window,

        battery_history=battery_history
    )

    results.append(result)


# ============================================================
# END MEASUREMENT
# ============================================================

metrics = end_measurement(

    measurement,

    predictions_count=len(windows)
)


# ============================================================
# GREEN AI SCORE
# ============================================================

green_ai_score = (
    calculate_green_ai_score(

        metrics[
            "inference_time_seconds"
        ],

        metrics[
            "energy_per_prediction_wh"
        ]
    )
)


metrics[
    "green_ai_score"
] = green_ai_score


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("ACTUAL DECISION ENGINE RESULTS")
print("=" * 70)


print(
    "\nWindows processed:",
    len(windows)
)


print(
    "\nInference time:",
    round(
        metrics[
            "inference_time_seconds"
        ],
        6
    ),
    "seconds"
)


print(
    "CPU usage:",
    round(
        metrics[
            "cpu_usage_percent"
        ],
        2
    ),
    "%"
)


print(
    "Memory before:",
    round(
        metrics[
            "memory_before_mb"
        ],
        2
    ),
    "MB"
)


print(
    "Memory after:",
    round(
        metrics[
            "memory_after_mb"
        ],
        2
    ),
    "MB"
)


print(
    "Memory change:",
    round(
        metrics[
            "memory_delta_mb"
        ],
        2
    ),
    "MB"
)


print(
    "\nEstimated power:",
    round(
        metrics[
            "estimated_power_watts"
        ],
        6
    ),
    "W"
)


print(
    "Estimated energy:",
    "{:.10f}".format(
        metrics[
            "estimated_energy_wh"
        ]
    ),
    "Wh"
)


print(
    "Energy per prediction:",
    "{:.10f}".format(
        metrics[
            "energy_per_prediction_wh"
        ]
    ),
    "Wh"
)


print(
    "Estimated carbon:",
    "{:.10f}".format(
        metrics[
            "estimated_carbon_g"
        ]
    ),
    "g CO2"
)


print(
    "Carbon per prediction:",
    "{:.10f}".format(
        metrics[
            "carbon_per_prediction_g"
        ]
    ),
    "g CO2"
)


print(
    "\nGreen AI efficiency score:",
    metrics[
        "green_ai_score"
    ],
    "/100"
)


# ============================================================
# DISPLAY DECISION RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("DECISION ENGINE OUTPUT SUMMARY")
print("=" * 70)


for i, result in enumerate(
    results,
    start=1
):

    predictions = result[
        "predictions"
    ]

    assessment = result[
        "assessment"
    ]

    print(
        f"\nWindow {i}"
    )

    print(
        "  Battery Health:",
        round(
            predictions[
                "battery_health"
            ],
            2
        )
    )

    print(
        "  Battery Stress:",
        round(
            predictions[
                "battery_stress_score"
            ],
            2
        )
    )

    print(
        "  Charging Abuse:",
        round(
            predictions[
                "charging_abuse"
            ],
            4
        )
    )

    print(
        "  Driving Behavior:",
        predictions[
            "driving_behavior"
        ]
    )

    print(
        "  Overall Risk:",
        round(
            assessment[
                "overall_risk_score"
            ],
            2
        )
    )

    print(
        "  Risk Level:",
        assessment[
            "risk_level"
        ]
    )


# ============================================================
# SAVE GREEN AI MEASUREMENT
# ============================================================

measurement_row = {

    "trip_file":
        TRIP_FILE,

    "windows_processed":
        len(windows),

    "inference_time_seconds":
        metrics[
            "inference_time_seconds"
        ],

    "cpu_usage_percent":
        metrics[
            "cpu_usage_percent"
        ],

    "memory_before_mb":
        metrics[
            "memory_before_mb"
        ],

    "memory_after_mb":
        metrics[
            "memory_after_mb"
        ],

    "memory_delta_mb":
        metrics[
            "memory_delta_mb"
        ],

    "estimated_power_watts":
        metrics[
            "estimated_power_watts"
        ],

    "estimated_energy_wh":
        metrics[
            "estimated_energy_wh"
        ],

    "energy_per_prediction_wh":
        metrics[
            "energy_per_prediction_wh"
        ],

    "estimated_carbon_g":
        metrics[
            "estimated_carbon_g"
        ],

    "carbon_per_prediction_g":
        metrics[
            "carbon_per_prediction_g"
        ],

    "carbon_intensity_g_per_kwh":
        metrics[
            "carbon_intensity_g_per_kwh"
        ],

    "green_ai_score":
        metrics[
            "green_ai_score"
        ]
}


output_df = pd.DataFrame(
    [measurement_row]
)


output_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 70)
print("GREEN AI MEASUREMENT COMPLETE")
print("=" * 70)

print(
    "\nSaved:",
    OUTPUT_FILE
)