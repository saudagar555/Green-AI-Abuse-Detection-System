import streamlit as st

from src.model_metrics import (
    load_model_metrics
)


# ============================================================
# HEADER
# ============================================================

st.title("🤖 ML Model Performance")

st.markdown(
    """
    Evaluation dashboard for the Machine Learning models
    powering the EV Battery Intelligence Platform.
    """
)

st.divider()


# ============================================================
# LOAD METRICS
# ============================================================

metrics = load_model_metrics()


if not metrics:

    st.warning(
        """
        Model evaluation metrics have not been generated yet.

        Run the model evaluation notebook before using
        this dashboard.
        """
    )

    st.stop()


# ============================================================
# BATTERY HEALTH
# ============================================================

st.subheader(
    "🔋 Battery Health Model"
)


health = metrics.get(
    "battery_health",
    {}
)


c1, c2, c3 = st.columns(3)


with c1:

    st.metric(
        "R² Score",
        health.get(
            "r2",
            "N/A"
        )
    )


with c2:

    st.metric(
        "MAE",
        health.get(
            "mae",
            "N/A"
        )
    )


with c3:

    st.metric(
        "RMSE",
        health.get(
            "rmse",
            "N/A"
        )
    )


# ============================================================
# CHARGING ABUSE
# ============================================================

st.divider()

st.subheader(
    "🔌 Charging Abuse Model"
)


charging = metrics.get(
    "charging_abuse",
    {}
)


c1, c2, c3 = st.columns(3)


with c1:

    st.metric(
        "R² Score",
        charging.get(
            "r2",
            "N/A"
        )
    )


with c2:

    st.metric(
        "MAE",
        charging.get(
            "mae",
            "N/A"
        )
    )


with c3:

    st.metric(
        "RMSE",
        charging.get(
            "rmse",
            "N/A"
        )
    )


# ============================================================
# BATTERY STRESS REGRESSION
# ============================================================

st.divider()

st.subheader(
    "⚡ Battery Stress Score Model"
)


stress_reg = metrics.get(
    "battery_stress",
    {}
)


c1, c2, c3 = st.columns(3)


with c1:

    st.metric(
        "R² Score",
        stress_reg.get(
            "r2",
            "N/A"
        )
    )


with c2:

    st.metric(
        "MAE",
        stress_reg.get(
            "mae",
            "N/A"
        )
    )


with c3:

    st.metric(
        "RMSE",
        stress_reg.get(
            "rmse",
            "N/A"
        )
    )


# ============================================================
# STRESS CLASSIFICATION
# ============================================================

st.divider()

st.subheader(
    "🚦 Battery Stress Classification"
)


stress_class = metrics.get(
    "battery_stress_classification",
    {}
)


c1, c2, c3, c4 = st.columns(4)


with c1:

    st.metric(
        "Accuracy",
        stress_class.get(
            "accuracy",
            "N/A"
        )
    )


with c2:

    st.metric(
        "Precision",
        stress_class.get(
            "precision",
            "N/A"
        )
    )


with c3:

    st.metric(
        "Recall",
        stress_class.get(
            "recall",
            "N/A"
        )
    )


with c4:

    st.metric(
        "F1 Score",
        stress_class.get(
            "f1",
            "N/A"
        )
    )


# ============================================================
# DRIVING CLASSIFICATION
# ============================================================

st.divider()

st.subheader(
    "🚗 Driving Abuse Classification"
)


driving = metrics.get(
    "driving_abuse",
    {}
)


c1, c2, c3, c4 = st.columns(4)


with c1:

    st.metric(
        "Accuracy",
        driving.get(
            "accuracy",
            "N/A"
        )
    )


with c2:

    st.metric(
        "Precision",
        driving.get(
            "precision",
            "N/A"
        )
    )


with c3:

    st.metric(
        "Recall",
        driving.get(
            "recall",
            "N/A"
        )
    )


with c4:

    st.metric(
        "F1 Score",
        driving.get(
            "f1",
            "N/A"
        )
    )


# ============================================================
# NOTE
# ============================================================

st.divider()

st.info(
    """
    Metrics shown here are generated from model evaluation
    data and are intended to measure predictive performance
    on the available evaluation dataset.
    """
)


st.caption(
    "EV Battery Intelligence Platform | "
    "ML Model Evaluation"
)