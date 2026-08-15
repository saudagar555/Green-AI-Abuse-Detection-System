from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data" / "Measurement Data"
MODELS_DIR = PROJECT_ROOT / "models"

WINDOW_SIZE = 180  # seconds — SAME AS TRAINING


# ============================================================
# LOAD PRODUCTION MODELS
# ============================================================

stress_score_model = joblib.load(
    MODELS_DIR / "stress_score_pipeline.pkl"
)

stress_classifier = joblib.load(
    MODELS_DIR / "stress_classification_pipeline.pkl"
)

label_encoder = joblib.load(
    MODELS_DIR / "label_encoder.pkl"
)


FEATURES = [
    "current_abs_mean",
    "Battery Current [A]_max",
    "Battery Voltage [V]_min",
    "soc_drop",
    "ac_on_fraction",
]


# ============================================================
# LOAD REAL TRIP
# ============================================================

def load_trip(path):

    return pd.read_csv(
        path,
        sep=";",
        encoding="cp1252"
    )


# ============================================================
# CREATE 180-SECOND WINDOWS
# ============================================================

def create_windows(df):

    df = df.copy()

    df["window_id"] = (
        df["Time [s]"] // WINDOW_SIZE
    ).astype(int)

    return df


# ============================================================
# EXTRACT EXACT STRESS FEATURES
# ============================================================

def extract_window_features(df):

    rows = []

    for window_id, window in df.groupby("window_id"):

        if len(window) < 2:
            continue

        row = {
            "window_id":
                int(window_id),

            "current_abs_mean":
                window[
                    "Battery Current [A]"
                ].abs().mean(),

            "Battery Current [A]_max":
                window[
                    "Battery Current [A]"
                ].max(),

            "Battery Voltage [V]_min":
                window[
                    "Battery Voltage [V]"
                ].min(),

            "soc_drop":
                window[
                    "SoC [%]"
                ].iloc[0]
                -
                window[
                    "SoC [%]"
                ].iloc[-1],

            "ac_on_fraction":
                (
                    window[
                        "AirCon Power [kW]"
                    ] > 0
                ).mean(),
        }

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# VALIDATE ALL REAL TRIPS
# ============================================================

all_results = []


for path in sorted(DATA_DIR.glob("TripA*.csv")):

    try:

        trip = load_trip(path)

        trip = create_windows(trip)

        features = extract_window_features(
            trip
        )

        if features.empty:
            continue

        X = features[FEATURES]

        # ----------------------------------------------------
        # Stress score prediction
        # ----------------------------------------------------

        score_predictions = (
            stress_score_model.predict(X)
        )

        # ----------------------------------------------------
        # Stress class prediction
        # ----------------------------------------------------

        raw_predictions = (
            stress_classifier.predict(X)
        )

        decoded_predictions = (
            label_encoder.inverse_transform(
                raw_predictions.astype(int)
            )
        )

        # ----------------------------------------------------
        # Save each window
        # ----------------------------------------------------

        for i in range(len(features)):

            all_results.append({

                "trip":
                    path.name,

                "window_id":
                    int(
                        features.iloc[i][
                            "window_id"
                        ]
                    ),

                "current_abs_mean":
                    round(
                        features.iloc[i][
                            "current_abs_mean"
                        ],
                        4
                    ),

                "peak_current":
                    round(
                        features.iloc[i][
                            "Battery Current [A]_max"
                        ],
                        4
                    ),

                "min_voltage":
                    round(
                        features.iloc[i][
                            "Battery Voltage [V]_min"
                        ],
                        4
                    ),

                "soc_drop":
                    round(
                        features.iloc[i][
                            "soc_drop"
                        ],
                        4
                    ),

                "ac_on_fraction":
                    round(
                        features.iloc[i][
                            "ac_on_fraction"
                        ],
                        4
                    ),

                "stress_score":
                    round(
                        float(
                            score_predictions[i]
                        ),
                        4
                    ),

                "stress_class":
                    decoded_predictions[i],
            })

    except Exception as error:

        print(
            f"ERROR {path.name}: {error}"
        )


# ============================================================
# RESULTS
# ============================================================

results = pd.DataFrame(all_results)


print("\n" + "=" * 70)
print("REAL TRIP — 180 SECOND WINDOW VALIDATION")
print("=" * 70)


print(
    "\nTotal windows:",
    len(results)
)


print(
    "\nStress Class Distribution:"
)

print(
    results[
        "stress_class"
    ].value_counts()
)


print(
    "\nStress Class Percentage:"
)

print(
    (
        results[
            "stress_class"
        ].value_counts(
            normalize=True
        ) * 100
    ).round(2)
)


print(
    "\nStress Score Statistics:"
)

print(
    results[
        "stress_score"
    ].describe().round(2)
)


print(
    "\nFeature Statistics:"
)

print(
    results[
        [
            "current_abs_mean",
            "peak_current",
            "min_voltage",
            "soc_drop",
            "ac_on_fraction",
        ]
    ].describe().round(2)
)


# ============================================================
# PER-TRIP CLASS DISTRIBUTION
# ============================================================

print(
    "\nPer-Trip Stress Distribution:"
)

trip_summary = pd.crosstab(
    results["trip"],
    results["stress_class"]
)

print(
    trip_summary.to_string()
)


# ============================================================
# SAVE RESULTS
# ============================================================

output_path = (
    PROJECT_ROOT
    / "results"
    / "real_trip_window_validation.csv"
)

results.to_csv(
    output_path,
    index=False
)


print(
    "\nSaved:",
    output_path
)

print(
    "\n✅ WINDOW-BASED REAL TRIP VALIDATION COMPLETE"
)