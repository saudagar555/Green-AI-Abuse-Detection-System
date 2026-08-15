import streamlit as st
from src.history import log_prediction

from src.preprocessing import create_driving_abuse_input
from src.prediction import predict_driving_abuse


# =====================================================
# PAGE HEADER
# =====================================================

st.title("🚗 EV Driving Abuse Detection")

st.write(
    """
    Analyze EV driving telemetry using Machine Learning
    to identify Safe, Moderate, or Aggressive driving.
    """
)

st.divider()


# =====================================================
# USER INPUTS
# =====================================================

st.subheader("📥 Driving Telemetry")

velocity = st.slider(
    "Vehicle Speed (km/h)",
    0.0,
    150.0,
    30.0,
    1.0
)

motor_torque = st.slider(
    "Motor Torque (Nm)",
    0.0,
    400.0,
    30.0,
    5.0
)

acceleration = st.slider(
    "Longitudinal Acceleration (m/s²)",
    -8.0,
    8.0,
    0.5,
    0.1
)

battery_current = st.slider(
    "Battery Current (A)",
    -150.0,
    200.0,
    20.0,
    5.0
)

battery_voltage = st.slider(
    "Battery Voltage (V)",
    350.0,
    420.0,
    388.0,
    1.0
)

throttle = st.slider(
    "Throttle (%)",
    0.0,
    100.0,
    20.0,
    1.0
)


# =====================================================
# PREDICTION
# =====================================================

if st.button(
    "🔍 Analyze Driving Behavior",
    use_container_width=True
):

    input_data = create_driving_abuse_input(
        velocity=velocity,
        motor_torque=motor_torque,
        acceleration=acceleration,
        battery_current=battery_current,
        battery_voltage=battery_voltage,
        throttle=throttle
    )

    prediction = predict_driving_abuse(
        input_data
    )

    log_prediction(
    module="Driving Intelligence",
    prediction=prediction,
    status=prediction
    )

    st.divider()

    st.subheader("📊 Analysis Result")

    # SAFE
    if prediction == "Safe":

        st.success(
            "🟢 Driving Behavior: SAFE"
        )

        st.write(
            """
            Vehicle telemetry indicates smooth
            and controlled driving behavior.
            """
        )

        st.markdown("""
        **Recommendations**
        - Maintain smooth acceleration
        - Maintain gradual throttle control
        - Avoid unnecessary torque spikes
        - Continue efficient driving
        """)

    # MODERATE
    elif prediction == "Moderate":

        st.warning(
            "🟡 Driving Behavior: MODERATE"
        )

        st.write(
            """
            Some driving parameters indicate
            elevated vehicle demand.
            """
        )

        st.markdown("""
        **Recommendations**
        - Reduce sudden acceleration
        - Avoid excessive throttle
        - Reduce high torque demand
        - Maintain smoother speed changes
        """)

    # AGGRESSIVE
    else:

        st.error(
            "🔴 Driving Behavior: AGGRESSIVE"
        )

        st.write(
            """
            Multiple telemetry parameters indicate
            aggressive driving behavior.
            """
        )

        st.markdown("""
        **Possible Impact**
        - Increased battery current demand
        - Increased energy consumption
        - Higher drivetrain stress
        - Increased battery degradation risk

        **Recommendations**
        - Reduce rapid acceleration
        - Avoid extreme torque demand
        - Reduce heavy throttle usage
        - Drive more smoothly
        """)


st.divider()

st.caption(
    "EV Battery Intelligence Platform | "
    "Driving Behavior ML Module"
)