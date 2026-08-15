import streamlit as st

from src.visualization import (
    battery_health_gauge,
    abuse_gauge
)
from src.preprocessing import create_battery_health_input
from src.prediction import predict_battery_health
from src.utils import (
    battery_status,
    charging_status,
    remaining_life,
    risk_level,
    battery_recommendation
)


st.set_page_config(
    page_title="EV Battery Health AI",
    layout="centered"
)

st.title("🔋 EV Battery Health & Charging Abuse Detection")

st.markdown(
    "Green AI powered battery intelligence system"
)

# User inputs

temp = st.slider("Average Battery Temperature (°C)", 10, 50, 30)

cycles = st.slider("Total Charging Cycles", 0, 3000, 500)

fast_charge = st.slider("Fast Charge Ratio", 0.0, 1.0, 0.3)

discharge = st.slider("Discharge Rate (C)", 0.5, 3.0, 1.2)

age = st.slider("Vehicle Age (Months)", 0, 120, 24)

resistance = st.slider("Internal Resistance (Ohm)", 0.01, 0.1, 0.03)

driving = st.radio(
    "Driving Style",
    [
        "Conservative",
        "Moderate",
        "Aggressive"
    ]
)

driving_map = {
    "Conservative":0.2,
    "Moderate":0.5,
    "Aggressive":1.0
}
if st.button("Predict Battery Health"):

    # -----------------------------------------
    # Create model input
    # -----------------------------------------
    input_data = create_battery_health_input(
        temperature=temp,
        charging_cycles=cycles,
        fast_charge_ratio=fast_charge,
        discharge_rate=discharge,
        vehicle_age=age,
        internal_resistance=resistance,
        driving_stress=driving_map[driving]
    )

    # -----------------------------------------
    # Make Prediction
    # -----------------------------------------
    bhi_adj, abuse = predict_battery_health(input_data)

    # -----------------------------------------
    # Generate Results
    # -----------------------------------------
    status = battery_status(bhi_adj)

    abuse_status = charging_status(abuse)

    life = remaining_life(bhi_adj)

    risk = risk_level(bhi_adj)

    recommendation = battery_recommendation(
        bhi_adj,
        abuse
    )

    # -----------------------------------------
    # Display Results
    # -----------------------------------------
    st.subheader("🔍 Results")
    # -----------------------------------------
    # Dashboard Metrics
    # -----------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "🔋 Battery Health",
            f"{bhi_adj:.2f}%"
        )

    with col2:
        st.metric(
            "🟢 Battery Status",
            status
        )

    col3, col4 = st.columns(2)

    with col3:
        st.metric(
            "⏳ Estimated Battery Life",
            f"{life} Years"
        )

    with col4:
        st.metric(
            "⚠ Risk Level",
            risk
        )

    col5, col6 = st.columns(2)

    with col5:
        st.metric(
            "⚡ Charging Abuse",
            f"{abuse:.2f}"
        )

    with col6:
        st.metric(
            "🔌 Charging Behavior",
            abuse_status
        )
        
    gauge1, gauge2 = st.columns(2)

    with gauge1:
        st.plotly_chart(
            battery_health_gauge(bhi_adj),
            use_container_width=True
        )

    with gauge2:
        st.plotly_chart(
            abuse_gauge(abuse),
            use_container_width=True
        )

    st.info(
        recommendation
    )

    if abuse > 0.6:
        st.error(
            "⚠ Severe fast charging is damaging the battery"
        )

    elif abuse > 0.3:
        st.warning(
            "⚠ Frequent fast charging reducing battery life"
        )

    else:
        st.success(
            "✅ Charging behavior is safe"
        )