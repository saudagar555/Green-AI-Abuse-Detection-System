from pathlib import Path
from datetime import datetime

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

HISTORY_DIR = PROJECT_ROOT / "data"

HISTORY_FILE = HISTORY_DIR / "prediction_history.csv"


# ============================================================
# CREATE STORAGE
# ============================================================

def initialize_history():
    """
    Create prediction history CSV if it does not exist.
    """

    HISTORY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not HISTORY_FILE.exists():

        columns = [
            "timestamp",
            "module",
            "prediction",
            "status"
        ]

        pd.DataFrame(
            columns=columns
        ).to_csv(
            HISTORY_FILE,
            index=False
        )


# ============================================================
# SAVE PREDICTION
# ============================================================

def log_prediction(
    module,
    prediction,
    status
):
    """
    Save one model prediction to prediction history.
    """

    initialize_history()

    new_record = pd.DataFrame([{

        "timestamp":
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

        "module":
            str(module),

        "prediction":
            str(prediction),

        "status":
            str(status)

    }])

    new_record.to_csv(
        HISTORY_FILE,
        mode="a",
        header=False,
        index=False
    )


# ============================================================
# LOAD HISTORY
# ============================================================

def load_prediction_history():
    """
    Load prediction history.
    """

    initialize_history()

    return pd.read_csv(
        HISTORY_FILE
    )


# ============================================================
# CLEAR HISTORY
# ============================================================

def clear_prediction_history():
    """
    Delete all prediction history records.
    """

    columns = [
        "timestamp",
        "module",
        "prediction",
        "status"
    ]

    pd.DataFrame(
        columns=columns
    ).to_csv(
        HISTORY_FILE,
        index=False
    )