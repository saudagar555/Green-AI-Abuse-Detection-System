# ============================================================
# EV UNIFIED RISK & DECISION ENGINE
# ============================================================

"""
Unified decision-support layer for the
EV Battery Intelligence Platform.

Responsibilities
------------------------------------------------------------

1. Load production ML models
2. Validate model feature contracts
3. Run multi-model inference
4. Normalize independent risk signals
5. Calculate unified EV risk
6. Rank risk factors
7. Generate corrective recommendations
8. Simulate candidate interventions
9. Rank modeled intervention outcomes

NOTE:
Risk-policy weights, severity thresholds and intervention
scenarios are configurable decision-support parameters.
They are not OEM-certified safety limits.
"""

from pathlib import Path
import copy
import json

import joblib
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================================
# PRODUCTION MODEL REGISTRY
# ============================================================

MODEL_PATHS = {

    "Battery Health":
        MODELS_DIR / "bhi_model.pkl",

    "Charging Abuse":
        MODELS_DIR / "abuse_model_green.pkl",

    "Battery Stress Score":
        MODELS_DIR / "stress_score_pipeline.pkl",

    "Battery Stress Classification":
        MODELS_DIR / "stress_classification_pipeline.pkl",

    "Driving Abuse":
        MODELS_DIR / "driving_abuse_model.pkl"
}


# ============================================================
# LOAD MODELS
# ============================================================

def load_production_models():

    models = {}

    for name, path in MODEL_PATHS.items():

        if not path.exists():

            raise FileNotFoundError(
                f"Required production model missing:\n"
                f"{path}"
            )

        models[name] = joblib.load(
            path
        )

    return models


# ============================================================
# LOAD STRESS LABEL ENCODER
# ============================================================

def load_stress_encoder():

    path = MODELS_DIR / "label_encoder.pkl"

    if not path.exists():

        raise FileNotFoundError(
            f"Stress label encoder missing:\n"
            f"{path}"
        )

    return joblib.load(path)


# ============================================================
# INITIALIZE PRODUCTION ARTIFACTS
# ============================================================

PRODUCTION_MODELS = load_production_models()

STRESS_LABEL_ENCODER = (
    load_stress_encoder()
)


# ============================================================
# FEATURE CONTRACTS
# ============================================================

MODEL_FEATURE_CONTRACTS = {}

for model_name, model in (
    PRODUCTION_MODELS.items()
):

    if hasattr(
        model,
        "feature_names_in_"
    ):

        MODEL_FEATURE_CONTRACTS[
            model_name
        ] = list(
            model.feature_names_in_
        )

    else:

        raise ValueError(
            f"{model_name} does not contain "
            f"stored feature names."
        )


# ============================================================
# UTILITY
# ============================================================

def clamp(
    value,
    minimum=0.0,
    maximum=100.0
):

    return max(
        minimum,
        min(
            maximum,
            float(value)
        )
    )


print(
    "EV Decision Engine initialized:",
    len(PRODUCTION_MODELS),
    "production models loaded."
)

# ============================================================
# UNIFIED EV INPUT SCHEMA
# ============================================================

def create_ev_input(
    avg_temperature_c,
    total_charging_cycles,
    fast_charge_ratio,
    avg_discharge_rate_c,
    vehicle_age_months,
    internal_resistance_ohm,
    driving_stress,

    current_abs_mean,
    battery_current_max,
    battery_voltage_min,
    soc_drop,
    ac_on_fraction,

    velocity_kmh,
    motor_torque_nm,
    longitudinal_acceleration,
    battery_current,
    battery_voltage,
    throttle_percent
):
    """
    Create the standardized input structure used by
    the EV Decision Intelligence Engine.
    """

    return {

        "battery_history": {
            "Avg_Temperature_C": float(avg_temperature_c),
            "Total_Charging_Cycles": float(total_charging_cycles),
            "Fast_Charge_Ratio": float(fast_charge_ratio),
            "Avg_Discharge_Rate_C": float(avg_discharge_rate_c),
            "Vehicle_Age_Months": float(vehicle_age_months),
            "Internal_Resistance_Ohm": float(internal_resistance_ohm),
            "driving_stress": float(driving_stress)
        },

        "battery_telemetry": {
            "current_abs_mean": float(current_abs_mean),
            "Battery Current [A]_max": float(battery_current_max),
            "Battery Voltage [V]_min": float(battery_voltage_min),
            "soc_drop": float(soc_drop),
            "ac_on_fraction": float(ac_on_fraction)
        },

        "driving_telemetry": {
            "Velocity [km/h]": float(velocity_kmh),
            "Motor Torque [Nm]": float(motor_torque_nm),
            "Longitudinal Acceleration [m/s^2]":
                float(longitudinal_acceleration),
            "Battery Current [A]": float(battery_current),
            "Battery Voltage [V]": float(battery_voltage),
            "Throttle [%]": float(throttle_percent)
        }
    }


# ============================================================
# FEATURE-SAFE MODEL INPUT ADAPTER
# ============================================================

def build_model_input(
    model_name,
    ev_input
):
    """
    Convert the unified EV input into the exact feature
    order required by a production model.
    """

    if model_name not in MODEL_FEATURE_CONTRACTS:

        raise KeyError(
            f"Unknown production model: {model_name}"
        )


    required_features = (
        MODEL_FEATURE_CONTRACTS[
            model_name
        ]
    )


    # Combine the three input domains
    available_values = {}

    for section in ev_input.values():

        available_values.update(
            section
        )


    # Check for missing model inputs
    missing_features = [

        feature

        for feature in required_features

        if feature not in available_values
    ]


    if missing_features:

        raise ValueError(
            f"{model_name} missing required features: "
            f"{missing_features}"
        )


    # Preserve exact training order
    row = {

        feature:
            available_values[feature]

        for feature in required_features
    }


    return pd.DataFrame(
        [row],
        columns=required_features
    )

# ============================================================
# UNIFIED MULTI-MODEL INFERENCE
# ============================================================

def run_unified_inference(ev_input):
    """
    Execute all production ML components for one
    standardized EV profile.
    """

    predictions = {}

    # Battery Health
    X = build_model_input(
        "Battery Health",
        ev_input
    )

    predictions["battery_health"] = float(
        PRODUCTION_MODELS[
            "Battery Health"
        ].predict(X)[0]
    )


    # Charging Abuse
    X = build_model_input(
        "Charging Abuse",
        ev_input
    )

    predictions["charging_abuse"] = float(
        PRODUCTION_MODELS[
            "Charging Abuse"
        ].predict(X)[0]
    )


    # Battery Stress Score
    X = build_model_input(
        "Battery Stress Score",
        ev_input
    )

    predictions["battery_stress_score"] = float(
        PRODUCTION_MODELS[
            "Battery Stress Score"
        ].predict(X)[0]
    )


    # Battery Stress Classification
    X = build_model_input(
        "Battery Stress Classification",
        ev_input
    )

    raw_stress_class = PRODUCTION_MODELS[
        "Battery Stress Classification"
    ].predict(X)[0]

    predictions[
        "battery_stress_class_raw"
    ] = int(raw_stress_class)


    # Driving Abuse
    X = build_model_input(
        "Driving Abuse",
        ev_input
    )

    driving_behavior = PRODUCTION_MODELS[
        "Driving Abuse"
    ].predict(X)[0]

    predictions[
        "driving_behavior"
    ] = str(driving_behavior)


    return predictions


# ============================================================
# REAL TRIP BATTERY STRESS INFERENCE
# ============================================================

def predict_battery_stress_windows(window_df):
    """
    Run the production Battery Stress Score and
    Battery Stress Classification models on
    already-aggregated real-trip windows.

    Expected columns:
        current_abs_mean
        Battery Current [A]_max
        Battery Voltage [V]_min
        soc_drop
        ac_on_fraction
    """

    if window_df is None or window_df.empty:
        return []

    required_features = [
        "current_abs_mean",
        "Battery Current [A]_max",
        "Battery Voltage [V]_min",
        "soc_drop",
        "ac_on_fraction"
    ]

    missing_features = [
        feature
        for feature in required_features
        if feature not in window_df.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing battery stress features: "
            f"{missing_features}"
        )

    # --------------------------------------------------------
    # Prepare exact model input
    # --------------------------------------------------------

    X = window_df[
        required_features
    ].copy()

    # --------------------------------------------------------
    # Regression model
    # --------------------------------------------------------

    stress_score_model = PRODUCTION_MODELS[
        "Battery Stress Score"
    ]

    stress_scores = (
        stress_score_model.predict(X)
    )

    # --------------------------------------------------------
    # Classification model
    # --------------------------------------------------------

    stress_classifier = PRODUCTION_MODELS[
    "Battery Stress Classification"
    ]

    raw_classes = (
        stress_classifier.predict(X)
    )

    # --------------------------------------------------------
    # Decode class labels
    # --------------------------------------------------------

    stress_encoder = load_stress_encoder()

    decoded_classes = (
        stress_encoder.inverse_transform(
            raw_classes.astype(int)
        )
    )

    results = []

    for index, row in window_df.iterrows():

        score = float(
            stress_scores[
                window_df.index.get_loc(index)
            ]
        )

        raw_class = int(
            raw_classes[
                window_df.index.get_loc(index)
            ]
        )

        decoded_class = str(
            decoded_classes[
                window_df.index.get_loc(index)
            ]
        )

        results.append({
            "window_id":
                int(row["window_id"])
                if "window_id" in row
                else int(index),

            # ------------------------------------------------
            # Battery Stress Results
            # ------------------------------------------------

            "battery_stress_score":
                score,

            "battery_stress_class_raw":
                raw_class,

            "battery_stress_level":
                decoded_class,

            # ------------------------------------------------
            # Battery Stress Features
            # ------------------------------------------------

            "current_abs_mean":
                float(row["current_abs_mean"]),

            "Battery Current [A]_max":
                float(
                    row["Battery Current [A]_max"]
                ),

            "Battery Voltage [V]_min":
                float(
                    row["Battery Voltage [V]_min"]
                ),

            "soc_drop":
                float(row["soc_drop"]),

            "ac_on_fraction":
                float(row["ac_on_fraction"]),

            # ------------------------------------------------
            # Driving Telemetry
            # Required by create_ev_input()
            # ------------------------------------------------

            "Velocity [km/h]":
                float(row["Velocity [km/h]"]),

            "Motor Torque [Nm]":
                float(row["Motor Torque [Nm]"]),

            "Longitudinal Acceleration [m/s^2]":
                float(
                    row[
                        "Longitudinal Acceleration [m/s^2]"
                    ]
                ),

            "Battery Current [A]":
                float(
                    row["Battery Current [A]"]
                ),

            "Battery Voltage [V]":
                float(
                    row["Battery Voltage [V]"]
                ),

            "Throttle [%]":
                float(
                    row["Throttle [%]"]
                )
        })
    return results
# ============================================================
# REAL TRIP -> COMPLETE DECISION ENGINE ADAPTER
# ============================================================

def analyze_real_trip_window(
    window_row,
    battery_history
):
    """
    Convert one 180-second real-trip window into the
    standardized EV input structure and run the complete
    Decision Intelligence Engine.

    battery_history must contain:
        avg_temperature_c
        total_charging_cycles
        fast_charge_ratio
        avg_discharge_rate_c
        vehicle_age_months
        internal_resistance_ohm
        driving_stress

    window_row must contain the telemetry features generated
    by create_battery_stress_windows().
    """

    ev_input = create_ev_input(

        # ----------------------------------------------------
        # Battery history
        # ----------------------------------------------------

        avg_temperature_c=
            battery_history["avg_temperature_c"],

        total_charging_cycles=
            battery_history["total_charging_cycles"],

        fast_charge_ratio=
            battery_history["fast_charge_ratio"],

        avg_discharge_rate_c=
            battery_history["avg_discharge_rate_c"],

        vehicle_age_months=
            battery_history["vehicle_age_months"],

        internal_resistance_ohm=
            battery_history["internal_resistance_ohm"],

        driving_stress=
            battery_history["driving_stress"],

        # ----------------------------------------------------
        # Battery stress telemetry
        # ----------------------------------------------------

        current_abs_mean=
            window_row["current_abs_mean"],

        battery_current_max=
            window_row["Battery Current [A]_max"],

        battery_voltage_min=
            window_row["Battery Voltage [V]_min"],

        soc_drop=
            window_row["soc_drop"],

        ac_on_fraction=
            window_row["ac_on_fraction"],

        # ----------------------------------------------------
        # Driving telemetry
        # ----------------------------------------------------

        velocity_kmh=
            window_row["Velocity [km/h]"],

        motor_torque_nm=
            window_row["Motor Torque [Nm]"],

        longitudinal_acceleration=
            window_row["Longitudinal Acceleration [m/s^2]"],

        battery_current=
            window_row["Battery Current [A]"],

        battery_voltage=
            window_row["Battery Voltage [V]"],

        throttle_percent=
            window_row["Throttle [%]"]
    )

    return analyze_ev(ev_input)


# ============================================================
# STANDARDIZE MODEL OUTPUTS
# ============================================================
# ============================================================
# STANDARDIZE MODEL OUTPUTS
# ============================================================

def standardize_predictions(predictions):
    """
    Convert raw classifier outputs into human-readable
    decision-engine outputs.
    """

    result = predictions.copy()

    raw_class = int(
        predictions[
            "battery_stress_class_raw"
        ]
    )

    decoded_class = (
        STRESS_LABEL_ENCODER.inverse_transform(
            [raw_class]
        )[0]
    )

    result[
        "battery_stress_level"
    ] = str(decoded_class)

    return result


# ============================================================
# RISK SIGNAL NORMALIZATION
# ============================================================

DRIVING_RISK_MAPPING = {
    "Safe": 0.0,
    "Moderate": 50.0,
    "Aggressive": 100.0
}


def normalize_risk_signals(predictions):
    """
    Convert heterogeneous ML outputs into comparable
    0–100 decision-support risk signals.

    Battery Stress Classification is intentionally not
    counted separately because it represents the same
    underlying stress construct as Battery Stress Score.
    """

    health_risk = clamp(
        100.0 -
        predictions["battery_health"]
    )

    charging_risk = clamp(
        predictions["charging_abuse"]
        * 100.0
    )

    stress_risk = clamp(
        predictions["battery_stress_score"]
    )

    driving_behavior = predictions[
        "driving_behavior"
    ]

    if driving_behavior not in DRIVING_RISK_MAPPING:

        raise ValueError(
            "Unknown driving behavior class: "
            f"{driving_behavior}"
        )

    driving_risk = DRIVING_RISK_MAPPING[
        driving_behavior
    ]

    return {
        "health_degradation_risk":
            health_risk,

        "charging_abuse_risk":
            charging_risk,

        "battery_stress_risk":
            stress_risk,

        "driving_behavior_risk":
            driving_risk
    }


# ============================================================
# CONFIGURABLE DECISION POLICY
# ============================================================

RISK_POLICY = {
    "battery_stress_risk": 0.35,
    "health_degradation_risk": 0.25,
    "charging_abuse_risk": 0.20,
    "driving_behavior_risk": 0.20
}


# ============================================================
# UNIFIED RISK FUSION
# ============================================================

def calculate_unified_risk(risk_signals):
    """
    Fuse independent risk indicators into an overall
    decision-support score.

    Policy weights and thresholds are configurable and
    are not learned ML parameters or OEM safety limits.
    """

    weight_sum = sum(
        RISK_POLICY.values()
    )

    if not np.isclose(
        weight_sum,
        1.0
    ):
        raise ValueError(
            "RISK_POLICY weights must sum to 1.0."
        )


    contributions = {
        signal:
            risk_signals[signal] * weight

        for signal, weight
        in RISK_POLICY.items()
    }


    base_risk = sum(
        contributions.values()
    )


    # --------------------------------------------------------
    # Dominant risk signal
    # --------------------------------------------------------

    dominant_signal = max(
        risk_signals,
        key=risk_signals.get
    )

    dominant_value = risk_signals[
        dominant_signal
    ]


    # --------------------------------------------------------
    # Severity safeguard
    # --------------------------------------------------------

    final_risk = base_risk
    severity_override = False

    if dominant_value >= 85:

        final_risk = max(
            final_risk,
            70.0
        )

        severity_override = True


    final_risk = clamp(
        final_risk
    )


    # --------------------------------------------------------
    # Decision-support risk category
    # --------------------------------------------------------

    if final_risk < 30:

        risk_level = "Low"

    elif final_risk < 60:

        risk_level = "Moderate"

    elif final_risk < 80:

        risk_level = "High"

    else:

        risk_level = "Critical"


    return {
        "base_risk_score":
            float(base_risk),

        "overall_risk_score":
            float(final_risk),

        "risk_level":
            risk_level,

        "dominant_risk_factor":
            dominant_signal,

        "dominant_risk_value":
            float(dominant_value),

        "severity_override":
            severity_override,

        "contributions":
            contributions
    }


# ============================================================
# RISK FACTOR RANKING
# ============================================================

RISK_DISPLAY_NAMES = {

    "battery_stress_risk":
        "Battery Operating Stress",

    "health_degradation_risk":
        "Battery Health Degradation",

    "charging_abuse_risk":
        "Charging Behavior",

    "driving_behavior_risk":
        "Driving Behavior"
}


def rank_risk_factors(risk_signals):
    """
    Rank independent EV risk signals from highest
    to lowest modeled severity.
    """

    ranked = sorted(
        risk_signals.items(),
        key=lambda item: item[1],
        reverse=True
    )

    results = []

    for rank, (signal, value) in enumerate(
        ranked,
        start=1
    ):

        if value >= 80:
            severity = "Severe"

        elif value >= 60:
            severity = "High"

        elif value >= 30:
            severity = "Moderate"

        else:
            severity = "Low"


        results.append({

            "rank":
                rank,

            "signal":
                signal,

            "name":
                RISK_DISPLAY_NAMES[signal],

            "value":
                float(value),

            "severity":
                severity
        })


    return results

# ============================================================
# CORRECTIVE ACTION RECOMMENDATION ENGINE
# ============================================================

def generate_recommendations(
    risk_signals,
    predictions
):
    """
    Generate prioritized decision-support recommendations
    from modeled EV risk indicators.

    Recommendations are operational guidance generated
    from the prototype decision policy. They are not
    manufacturer-certified safety instructions.
    """

    recommendations = []


    # ========================================================
    # BATTERY OPERATING STRESS
    # ========================================================

    stress = risk_signals[
        "battery_stress_risk"
    ]


    if stress >= 80:

        recommendations.append({

            "priority": 1,

            "domain": "Battery",

            "severity": "High",

            "action":
                "Reduce sustained high-current "
                "battery operation.",

            "reason":
                "Battery operating stress is "
                "currently severe."
        })


        recommendations.append({

            "priority": 1,

            "domain": "Battery",

            "severity": "High",

            "action":
                "Avoid repeated high-power acceleration "
                "until modeled battery stress decreases.",

            "reason":
                "High traction demand can increase "
                "battery loading."
        })


    elif stress >= 60:

        recommendations.append({

            "priority": 2,

            "domain": "Battery",

            "severity": "Moderate",

            "action":
                "Reduce prolonged high-load operation.",

            "reason":
                "Battery operating stress is elevated."
        })


    # ========================================================
    # DRIVING
    # ========================================================

    driving = predictions[
        "driving_behavior"
    ]


    if driving == "Aggressive":

        recommendations.append({

            "priority": 1,

            "domain": "Driving",

            "severity": "High",

            "action":
                "Reduce rapid acceleration and "
                "high throttle demand.",

            "reason":
                "Driving behavior is classified "
                "as Aggressive."
        })


    elif driving == "Moderate":

        recommendations.append({

            "priority": 2,

            "domain": "Driving",

            "severity": "Moderate",

            "action":
                "Use smoother acceleration and "
                "moderate throttle input.",

            "reason":
                "Driving behavior is classified "
                "as Moderate."
        })


    # ========================================================
    # CHARGING
    # ========================================================

    charging = risk_signals[
        "charging_abuse_risk"
    ]


    if charging >= 60:

        recommendations.append({

            "priority": 1,

            "domain": "Charging",

            "severity": "High",

            "action":
                "Reduce unnecessary frequent "
                "fast-charging sessions.",

            "reason":
                "Charging-related modeled risk "
                "is elevated."
        })


    elif charging >= 30:

        recommendations.append({

            "priority": 2,

            "domain": "Charging",

            "severity": "Moderate",

            "action":
                "Prefer normal charging when fast "
                "charging is not operationally necessary.",

            "reason":
                "Charging behavior shows moderate "
                "modeled stress."
        })


    # ========================================================
    # LONG-TERM BATTERY HEALTH
    # ========================================================

    health = risk_signals[
        "health_degradation_risk"
    ]


    if health >= 50:

        recommendations.append({

            "priority": 1,

            "domain": "Battery Health",

            "severity": "High",

            "action":
                "Review long-term battery condition "
                "and degradation indicators.",

            "reason":
                "Estimated battery-health degradation "
                "risk is elevated."
        })


    elif health >= 30:

        recommendations.append({

            "priority": 2,

            "domain": "Battery Health",

            "severity": "Moderate",

            "action":
                "Monitor battery-health trend and "
                "internal resistance.",

            "reason":
                "Battery-health degradation risk "
                "is moderate."
        })


    # ========================================================
    # SORT
    # ========================================================

    recommendations = sorted(
        recommendations,
        key=lambda item: item["priority"]
    )


    return recommendations
# ============================================================
# COMPLETE EV DECISION INTELLIGENCE API
# ============================================================

def analyze_ev(ev_input):
    """
    Execute the complete EV Decision Intelligence pipeline.

    This function acts as the main production API connecting:

    1. Production ML inference
    2. Prediction standardization
    3. Risk normalization
    4. Unified risk fusion
    5. Risk-factor ranking
    6. Corrective recommendations
    """

    # --------------------------------------------------------
    # STEP 1 — RUN ALL PRODUCTION ML MODELS
    # --------------------------------------------------------

    predictions = run_unified_inference(
        ev_input
    )


    # --------------------------------------------------------
    # STEP 2 — STANDARDIZE MODEL OUTPUTS
    # --------------------------------------------------------

    predictions = standardize_predictions(
        predictions
    )


    # --------------------------------------------------------
    # STEP 3 — NORMALIZE INDEPENDENT RISK SIGNALS
    # --------------------------------------------------------

    risk_signals = normalize_risk_signals(
        predictions
    )


    # --------------------------------------------------------
    # STEP 4 — UNIFIED RISK ASSESSMENT
    # --------------------------------------------------------

    assessment = calculate_unified_risk(
        risk_signals
    )


    # --------------------------------------------------------
    # STEP 5 — RANK RISK FACTORS
    # --------------------------------------------------------

    ranked_risks = rank_risk_factors(
        risk_signals
    )


    # --------------------------------------------------------
    # STEP 6 — GENERATE CORRECTIVE RECOMMENDATIONS
    # --------------------------------------------------------

    recommendations = generate_recommendations(
        risk_signals,
        predictions
    )


    # --------------------------------------------------------
    # COMPLETE DECISION INTELLIGENCE RESPONSE
    # --------------------------------------------------------

    return {

        "predictions":
            predictions,

        "risk_signals":
            risk_signals,

        "assessment":
            assessment,

        "ranked_risks":
            ranked_risks,

        "recommendations":
            recommendations
    }

# ============================================================
# INTERVENTION SCENARIO LIBRARY
# ============================================================

INTERVENTION_LIBRARY = {

    "Smoother Driving": {

        "driving_telemetry": {
            "Motor Torque [Nm]": 45.0,
            "Longitudinal Acceleration [m/s^2]": 0.6,
            "Battery Current [A]": 40.0,
            "Throttle [%]": 30.0
        }
    },

    "Reduce Battery Load": {

        "battery_telemetry": {
            "current_abs_mean": 30.0,
            "Battery Current [A]_max": 75.0,
            "soc_drop": 7.0
        }
    },

    "Combined Load + Driving": {

        "battery_telemetry": {
            "current_abs_mean": 30.0,
            "Battery Current [A]_max": 75.0,
            "soc_drop": 7.0
        },

        "driving_telemetry": {
            "Motor Torque [Nm]": 45.0,
            "Longitudinal Acceleration [m/s^2]": 0.6,
            "Battery Current [A]": 40.0,
            "Throttle [%]": 30.0
        }
    },

    "Reduce Fast Charging": {

        "battery_history": {
            "Fast_Charge_Ratio": 0.30
        }
    }
}

# ============================================================
# INTERVENTION SIMULATOR
# ============================================================

def simulate_intervention(
    original_ev,
    changes
):
    """
    Create a modified copy of an EV profile without
    changing the original input.
    """

    modified_ev = copy.deepcopy(
        original_ev
    )

    applied_changes = []


    for section, section_changes in changes.items():

        if section not in modified_ev:

            raise KeyError(
                f"Unknown EV section: {section}"
            )


        for feature, new_value in section_changes.items():

            if feature not in modified_ev[section]:

                raise KeyError(
                    f"Unknown feature '{feature}' "
                    f"in section '{section}'"
                )


            old_value = modified_ev[
                section
            ][feature]


            modified_ev[
                section
            ][feature] = float(
                new_value
            )


            applied_changes.append({

                "section":
                    section,

                "feature":
                    feature,

                "old_value":
                    float(old_value),

                "new_value":
                    float(new_value)
            })


    return modified_ev, applied_changes

# ============================================================
# SINGLE INTERVENTION EVALUATION
# ============================================================

def evaluate_intervention(
    original_ev,
    strategy_name,
    changes,
    baseline_result=None
):
    """
    Run one intervention scenario through the complete
    production Decision Intelligence pipeline.
    """

    if baseline_result is None:

        baseline_result = analyze_ev(
            original_ev
        )


    baseline_risk = baseline_result[
        "assessment"
    ][
        "overall_risk_score"
    ]


    # --------------------------------------------------------
    # Create modified EV scenario
    # --------------------------------------------------------

    modified_ev, applied_changes = (
        simulate_intervention(
            original_ev,
            changes
        )
    )


    # --------------------------------------------------------
    # Re-run complete production pipeline
    # --------------------------------------------------------

    intervention_result = analyze_ev(
        modified_ev
    )


    new_risk = intervention_result[
        "assessment"
    ][
        "overall_risk_score"
    ]


    # --------------------------------------------------------
    # Calculate modeled improvement
    # --------------------------------------------------------

    risk_reduction = (
        baseline_risk -
        new_risk
    )


    if baseline_risk > 0:

        reduction_percent = (
            risk_reduction /
            baseline_risk
        ) * 100.0

    else:

        reduction_percent = 0.0


    predictions = intervention_result[
        "predictions"
    ]


    return {

        "strategy":
            strategy_name,

        "baseline_risk":
            float(baseline_risk),

        "new_risk":
            float(new_risk),

        "risk_reduction":
            float(risk_reduction),

        "reduction_percent":
            float(reduction_percent),

        "risk_level":
            intervention_result[
                "assessment"
            ][
                "risk_level"
            ],

        "battery_stress":
            float(
                predictions[
                    "battery_stress_score"
                ]
            ),

        "stress_level":
            predictions[
                "battery_stress_level"
            ],

        "driving_behavior":
            predictions[
                "driving_behavior"
            ],

        "applied_changes":
            applied_changes,

        "analysis":
            intervention_result
    }


# ============================================================
# INTERVENTION OPTIMIZATION ENGINE
# ============================================================

def optimize_interventions(ev_input):
    """
    Evaluate all configured intervention scenarios and
    rank them according to modeled risk reduction.
    """

    baseline_result = analyze_ev(
        ev_input
    )


    baseline_risk = baseline_result[
        "assessment"
    ][
        "overall_risk_score"
    ]


    results = []


    for strategy_name, changes in (
        INTERVENTION_LIBRARY.items()
    ):

        result = evaluate_intervention(

            original_ev=ev_input,

            strategy_name=strategy_name,

            changes=changes,

            baseline_result=baseline_result
        )


        results.append(
            result
        )


    # --------------------------------------------------------
    # Best modeled risk reduction first
    # --------------------------------------------------------

    results = sorted(

        results,

        key=lambda item:
            item["risk_reduction"],

        reverse=True
    )


    # --------------------------------------------------------
# Meaningful intervention filter
# --------------------------------------------------------

    MIN_RISK_REDUCTION = 1.0

    best_intervention = None

    if results:

        candidate = results[0]

        if candidate["risk_reduction"] >= MIN_RISK_REDUCTION:

            best_intervention = candidate

    return {

        "baseline_risk":
            float(baseline_risk),

        "baseline_level":
            baseline_result[
                "assessment"
            ][
                "risk_level"
            ],

        "interventions":
            results,

        "best_intervention":
            best_intervention
    }

# ============================================================
# EXPLAINABLE DECISION INTELLIGENCE
# ============================================================

EXPLAINABILITY_FILE = (
    RESULTS_DIR / "model_explainability.json"
)


def load_model_explainability():
    """
    Load explainability metadata generated during
    model analysis.

    The file contains global model coefficients or
    feature importances for each production model.
    """

    if not EXPLAINABILITY_FILE.exists():
        return {}

    with open(
        EXPLAINABILITY_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ------------------------------------------------------------
# FEATURE DISPLAY INFORMATION
# ------------------------------------------------------------

FEATURE_DISPLAY_INFO = {

    "Battery Current [A]_max": {
        "name": "Peak Battery Current",
        "unit": "A"
    },

    "current_abs_mean": {
        "name": "Mean Battery Current",
        "unit": "A"
    },

    "Battery Voltage [V]_min": {
        "name": "Minimum Battery Voltage",
        "unit": "V"
    },

    "soc_drop": {
        "name": "SOC Drop",
        "unit": "%"
    },

    "ac_on_fraction": {
        "name": "AC Usage Fraction",
        "unit": "ratio"
    },

    "Fast_Charge_Ratio": {
        "name": "Fast Charge Ratio",
        "unit": "ratio"
    },

    "Avg_Discharge_Rate_C": {
        "name": "Average Discharge Rate",
        "unit": "C"
    },

    "Avg_Temperature_C": {
        "name": "Average Battery Temperature",
        "unit": "°C"
    },

    "Internal_Resistance_Ohm": {
        "name": "Internal Resistance",
        "unit": "Ohm"
    },

    "Vehicle_Age_Months": {
        "name": "Vehicle Age",
        "unit": "months"
    },

    "Total_Charging_Cycles": {
        "name": "Charging Cycles",
        "unit": "cycles"
    },

    "driving_stress": {
        "name": "Historical Driving Stress",
        "unit": "ratio"
    },

    "Motor Torque [Nm]": {
        "name": "Motor Torque",
        "unit": "Nm"
    },

    "Longitudinal Acceleration [m/s^2]": {
        "name": "Longitudinal Acceleration",
        "unit": "m/s²"
    },

    "Velocity [km/h]": {
        "name": "Vehicle Velocity",
        "unit": "km/h"
    },

    "Throttle [%]": {
        "name": "Throttle Demand",
        "unit": "%"
    },

    "Battery Current [A]": {
        "name": "Battery Current",
        "unit": "A"
    },

    "Battery Voltage [V]": {
        "name": "Battery Voltage",
        "unit": "V"
    }
}


# ------------------------------------------------------------
# MODEL → INPUT SECTION MAPPING
# ------------------------------------------------------------

MODEL_INPUT_SECTIONS = {

    "battery_health":
        "battery_history",

    "charging_abuse":
        "battery_history",

    "battery_stress_score":
        "battery_telemetry",

    "battery_stress_classification":
        "battery_telemetry",

    "driving_abuse":
        "driving_telemetry"
}


def _extract_influence(feature_data):
    """
    Normalize different explainability formats into
    one comparable influence value.

    This does NOT make influence values comparable
    across different model families. It is used only
    for ranking features inside the same model.
    """

    possible_keys = [

        "Absolute Influence",

        "Importance",

        "Mean Absolute Coefficient",

        "Coefficient",

        "Standardized Effect"
    ]

    for key in possible_keys:

        if key in feature_data:

            return abs(
                float(
                    feature_data[key]
                )
            )

    return 0.0


def explain_model_prediction(
    model_key,
    ev_input,
    top_n=5
):
    """
    Connect global model explainability metadata with
    the current EV input.

    IMPORTANT:
    This is model-level explainability contextualized
    using the current vehicle values. It is not a
    SHAP-style local contribution calculation.
    """

    explainability = (
        load_model_explainability()
    )

    if model_key not in explainability:

        return []


    section_name = MODEL_INPUT_SECTIONS.get(
        model_key
    )

    if section_name is None:

        return []


    current_values = ev_input.get(
        section_name,
        {}
    )


    model_info = explainability[
        model_key
    ]


    explained_features = []


    for feature_data in model_info.get(
        "features",
        []
    ):

        feature = feature_data[
            "Feature"
        ]


        if feature not in current_values:
            continue


        influence = _extract_influence(
            feature_data
        )


        display_info = (
            FEATURE_DISPLAY_INFO.get(
                feature,
                {
                    "name": feature,
                    "unit": ""
                }
            )
        )


        direction = None


        if "Coefficient" in feature_data:

            coefficient = float(
                feature_data["Coefficient"]
            )

            direction = (
                "positive"
                if coefficient > 0
                else "negative"
            )


        elif "Standardized Effect" in feature_data:

            coefficient = float(
                feature_data[
                    "Standardized Effect"
                ]
            )

            direction = (
                "positive"
                if coefficient > 0
                else "negative"
            )


        explained_features.append({

            "feature":
                feature,

            "display_name":
                display_info["name"],

            "value":
                float(
                    current_values[
                        feature
                    ]
                ),

            "unit":
                display_info["unit"],

            "influence":
                influence,

            "direction":
                direction,

            "method":
                model_info.get(
                    "method",
                    "unknown"
                )
        })


    explained_features.sort(
        key=lambda item:
            item["influence"],
        reverse=True
    )


    return explained_features[
        :top_n
    ]


def explain_dominant_risk(
    ev_input,
    analysis
):
    """
    Explain the model associated with the dominant
    risk identified by the unified decision engine.
    """

    assessment = analysis[
        "assessment"
    ]


    dominant_risk = assessment[
        "dominant_risk_factor"
    ]


    risk_to_model = {

        "battery_stress_risk":
            "battery_stress_score",

        "health_degradation_risk":
            "battery_health",

        "charging_abuse_risk":
            "charging_abuse",

        "driving_behavior_risk":
            "driving_abuse"
    }


    model_key = risk_to_model.get(
        dominant_risk
    )


    if model_key is None:

        return {
            "dominant_risk":
                dominant_risk,

            "model":
                None,

            "features":
                []
        }


    features = explain_model_prediction(
        model_key=model_key,
        ev_input=ev_input,
        top_n=5
    )


    return {

        "dominant_risk":
            dominant_risk,

        "dominant_risk_value":
            assessment[
                "dominant_risk_value"
            ],

        "model":
            model_key,

        "features":
            features
    }

