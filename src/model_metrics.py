# ============================================================
# MODEL METRICS UTILITIES
# ============================================================

import json
from pathlib import Path


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"

METRICS_FILE = (
    RESULTS_DIR / "model_evaluation_metrics.json"
)


# ------------------------------------------------------------
# Save model metrics
# ------------------------------------------------------------

def save_model_metrics(metrics):
    """
    Save evaluated ML model metrics to the project's
    results directory.
    """

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )


# ------------------------------------------------------------
# Load model metrics
# ------------------------------------------------------------

def load_model_metrics():
    """
    Load saved model evaluation metrics.
    """

    if not METRICS_FILE.exists():
        return {}

    with open(
        METRICS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)