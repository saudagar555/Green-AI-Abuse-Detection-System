import streamlit as st
from src.history import log_prediction

from src.preprocessing import (
    create_charging_abuse_input
)

from src.prediction import (
    predict_charging_abuse
)

from src.utils import (
    charging_status,
    charging_recommendation
)


# =====================================================
# HEADER
# =====================================================

st.title("🔌 EV Charging Abuse Intelligence")

st.markdown(
    """
    Analyze EV charging and battery operating conditions
    using machine learning to identify potentially
    stressful charging behavior.
    """
)

st.divider()


# =====================================================
# INPUTS
# =====================================================

st.subheader("📥 Charging & Battery Inputs")


temperature = st.slider(
    "Average Battery Temperature (°C)",
    min_value=10,
    max_value=50,
    value=30
)


fast_charge_ratio = st.slider(
    "Fast Charge Ratio",
    min_value=0.0,
    max_value=1.0,
    value=0.30,
    step=0.05,
    help="0 = no fast charging, 1 = predominantly fast charging"
)


discharge_rate = st.slider(
    "Average Discharge Rate (C)",
    min_value=0.5,
    max_value=3.0,
    value=1.2,
    step=0.1
)


vehicle_age = st.slider(
    "Vehicle Age (Months)",
    min_value=0,
    max_value=120,
    value=24
)


internal_resistance = st.slider(
    "Internal Resistance (Ohm)",
    min_value=0.01,
    max_value=0.10,
    value=0.03,
    step=0.01
)


# =====================================================
# PREDICTION
# =====================================================

if st.button(
    "🔍 Analyze Charging Behavior",
    use_container_width=True
):

    input_data = create_charging_abuse_input(
        fast_charge_ratio=fast_charge_ratio,
        discharge_rate=discharge_rate,
        temperature=temperature,
        vehicle_age=vehicle_age,
        internal_resistance=internal_resistance
    )


    abuse_score = predict_charging_abuse(
        input_data
    )


    status = charging_status(
        abuse_score
    )

    log_prediction(
    module="Charging Intelligence",
    prediction=f"{abuse_score:.3f}",
    status=status
    )


    recommendation = charging_recommendation(
        abuse_score
    )


    # =================================================
    # RESULTS
    # =================================================

    st.divider()

    st.subheader("📊 Charging Analysis")


    st.metric(
        "Charging Abuse Score",
        f"{abuse_score:.2f}"
    )


    if abuse_score < 0.3:

        st.success(
            f"Charging Behavior: {status}"
        )

    elif abuse_score < 0.6:

        st.warning(
            f"Charging Behavior: {status}"
        )

    else:

        st.error(
            f"Charging Behavior: {status}"
        )


    st.subheader(
        "💡 Recommendation"
    )

    st.info(
        recommendation
    )


st.divider()

st.caption(
    "EV Battery Intelligence Platform | "
    "Charging Intelligence Module"
)