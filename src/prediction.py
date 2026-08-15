import logging
import joblib
import pandas as pd

# ----------------------------------------------------
# Configure Logging
# ----------------------------------------------------
logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# ----------------------------------------------------

# ----------------------------------------------------
logger.info("Loading ML models...")

bhi_model = joblib.load("models/bhi_model.pkl")

abuse_model = joblib.load("models/abuse_model.pkl")

stress_score_pipeline = joblib.load("models/stress_score_pipeline.pkl")

stress_classification_pipeline = joblib.load(
    "models/stress_classification_pipeline.pkl"
)

label_encoder = joblib.load("models/label_encoder.pkl")

driving_abuse_model = joblib.load(
    "models/driving_abuse_model.pkl"
)

logger.info("Models loaded successfully.")

# ----------------------------------------------------
# Battery Health Prediction
# ----------------------------------------------------

def predict_battery_health(input_df: pd.DataFrame):
    """
    Predict Battery Health Index and Charging Abuse.

    Parameters
    ----------
    input_df : pandas.DataFrame

    Returns
    -------
    tuple
        (battery_health, abuse_score)
    """

    try:

        # -------------------------------------------------
        # Battery Health Prediction
        # -------------------------------------------------

        bhi = bhi_model.predict(input_df)[0]


        # -------------------------------------------------
        # Charging Abuse Input
        # IMPORTANT:
        # Order must exactly match abuse_model training
        # -------------------------------------------------

        abuse_input = input_df[[
            "Fast_Charge_Ratio",
            "Avg_Discharge_Rate_C",
            "Avg_Temperature_C",
            "Vehicle_Age_Months",
            "Internal_Resistance_Ohm"
        ]]


        # -------------------------------------------------
        # Charging Abuse Prediction
        # -------------------------------------------------

        abuse = abuse_model.predict(
            abuse_input
        )[0]


        # -------------------------------------------------
        # Adjust Battery Health
        # -------------------------------------------------

        bhi_adjusted = bhi * (
            1 - 0.25 * abuse
        )


        return bhi_adjusted, abuse


    except Exception:

        logger.exception(
            "Battery health prediction failed."
        )

        raise

# ----------------------------------------------------
# Battery Stress Prediction
# ----------------------------------------------------

def predict_battery_stress(input_df: pd.DataFrame):

    """
    Predict battery stress score.

    """

    try:

        score = stress_score_pipeline.predict(input_df)[0]

        encoded = stress_classification_pipeline.predict(input_df)[0]

        label = label_encoder.inverse_transform([encoded])[0]

        return score, label

    except Exception as e:

        logger.error(e)

        raise

    # =====================================================
# DRIVING ABUSE PREDICTION
# =====================================================

def predict_driving_abuse(input_df: pd.DataFrame):
    """
    Predict driving behavior.

    Returns:
        Safe / Moderate / Aggressive
    """

    try:

        prediction = driving_abuse_model.predict(
            input_df
        )[0]

        logger.info(
            "Driving behavior prediction: %s",
            prediction
        )

        return prediction

    except Exception as e:

        logger.exception(
            "Driving abuse prediction failed."
        )

        raise

# =====================================================
# CHARGING ABUSE PREDICTION
# =====================================================

def predict_charging_abuse(
    input_df: pd.DataFrame
):
    """
    Predict charging abuse score.

    Returns
    -------
    float
        Charging abuse score.
    """

    try:

        abuse_score = abuse_model.predict(
            input_df
        )[0]

        abuse_score = float(abuse_score)

        logger.info(
            "Charging abuse score: %.4f",
            abuse_score
        )

        return abuse_score

    except Exception:

        logger.exception(
            "Charging abuse prediction failed."
        )

        raise