import streamlit as st
from src.history import log_prediction

from src.preprocessing import create_battery_stress_input
from src.prediction import predict_battery_stress


# ============================================================
# PAGE HEADER
# ============================================================

st.title("⚡ EV Battery Stress Analyzer")

st.markdown("""
Analyze EV battery electrical stress using Machine Learning.

The model evaluates electrical load and energy consumption
patterns to estimate:

- **Battery Stress Score**
- **Stress Level — Low / Moderate / High**
""")

st.divider()


# ============================================================
# INPUT SECTION
# ============================================================

st.subheader("📥 Driving & Electrical Inputs")


current_abs_mean = st.slider(
    "Average Absolute Battery Current (A)",
    min_value=5.0,
    max_value=100.0,
    value=30.0,
    step=1.0,
    help="Higher sustained current represents heavier battery load."
)


battery_current_max = st.slider(
    "Maximum Battery Current (A)",
    min_value=20.0,
    max_value=250.0,
    value=120.0,
    step=5.0,
    help="Peak battery current during acceleration or high-load events."
)


battery_voltage_min = st.slider(
    "Minimum Battery Voltage (V)",
    min_value=340.0,
    max_value=395.0,
    value=380.0,
    step=1.0,
    help="Lower minimum voltage can indicate increased electrical stress."
)


soc_drop = st.slider(
    "State of Charge Drop (%)",
    min_value=0.0,
    max_value=10.0,
    value=1.5,
    step=0.1,
    help="Battery percentage consumed during the driving window."
)


ac_on_fraction = st.slider(
    "Air Conditioning Usage Fraction",
    min_value=0.0,
    max_value=1.0,
    value=0.4,
    step=0.05,
    help="0 = AC always OFF, 1 = AC always ON."
)


# ============================================================
# PREDICTION
# ============================================================

if st.button(
    "🔍 Analyze Battery Stress",
    use_container_width=True
):

    # --------------------------------------------------------
    # Prepare model input
    # --------------------------------------------------------

    input_data = create_battery_stress_input(
        current_abs_mean=current_abs_mean,
        battery_current_max=battery_current_max,
        battery_voltage_min=battery_voltage_min,
        soc_drop=soc_drop,
        ac_on_fraction=ac_on_fraction
    )


    # --------------------------------------------------------
    # ML Prediction
    # --------------------------------------------------------

    stress_score, stress_label = predict_battery_stress(
        input_data
    )

    log_prediction(
    module="Battery Stress",
    prediction=f"{stress_score:.2f}",
    status=stress_label
   )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    st.divider()

    st.subheader("📊 Stress Analysis")

    st.metric(
        "Battery Stress Score",
        f"{stress_score:.2f}"
    )


    if stress_label == "Low Stress":

        st.success(
            "🟢 Stress Level: Low Stress"
        )

        st.write(
            "Battery operating conditions indicate relatively low electrical stress."
        )


    elif stress_label == "Moderate Stress":

        st.warning(
            "🟡 Stress Level: Moderate Stress"
        )

        st.write(
            "Battery is experiencing increased electrical demand."
        )


    else:

        st.error(
            "🔴 Stress Level: High Stress"
        )

        st.write(
            "Battery is operating under demanding electrical conditions."
        )


    # --------------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------------

    st.markdown("""
### 🔍 Interpretation

- Higher current draw increases battery stress
- Large current peaks indicate demanding operating conditions
- Lower minimum voltage indicates electrical strain
- Larger SOC drop reflects higher energy consumption
- AC usage contributes additional auxiliary load
""")


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "EV Battery Intelligence Platform | Battery Stress ML Module"
)