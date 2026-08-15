import os
import joblib
import pandas as pd
import streamlit as st

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_PATH, "models")

stress_score_pipeline = joblib.load(
    os.path.join(MODEL_PATH, "stress_score_pipeline.pkl")
)

stress_class_pipeline = joblib.load(
    os.path.join(MODEL_PATH, "stress_classification_pipeline.pkl")
)

label_encoder = joblib.load(
    os.path.join(MODEL_PATH, "label_encoder.pkl")
)

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="EV Battery Abuse Detection System",
    layout="centered"
)

st.title("🔋 EV Battery Abuse Detection System")

st.markdown("""
This application analyzes **driving behavior and battery usage**
to detect **battery stress and abuse risk** using Machine Learning.

### 📌 Outputs
- **Battery Stress Score**
- **Battery Abuse Level (Low / Moderate / High)**
""")

st.divider()

# --------------------------------------------------
# User Inputs
# --------------------------------------------------
st.subheader("📥 Enter Battery & Driving Parameters")

current_abs_mean = st.slider(
    "Average Battery Current Draw (A)",
    5.0, 100.0, 30.0, 1.0,
    help="Higher current means heavier battery load"
)

battery_current_max = st.slider(
    "Peak Battery Current (A)",
    20.0, 250.0, 120.0, 5.0,
    help="Maximum current during acceleration or stress"
)

battery_voltage_min = st.slider(
    "Minimum Battery Voltage (V)",
    340.0, 395.0, 380.0, 1.0,
    help="Low voltage indicates deep discharge stress"
)

soc_drop = st.slider(
    "Battery SOC Drop (%)",
    0.0, 10.0, 1.5, 0.1,
    help="Battery percentage consumed during the trip"
)

ac_on_fraction = st.slider(
    "AC Usage Ratio",
    0.0, 1.0, 0.4, 0.05,
    help="0 = AC always OFF, 1 = AC always ON"
)

# --------------------------------------------------
# Create Input DataFrame
# --------------------------------------------------
input_data = pd.DataFrame([{
    "current_abs_mean": current_abs_mean,
    "Battery Current [A]_max": battery_current_max,
    "Battery Voltage [V]_min": battery_voltage_min,
    "soc_drop": soc_drop,
    "ac_on_fraction": ac_on_fraction
}])

# --------------------------------------------------
# Prediction Button
# --------------------------------------------------
if st.button("🔍 Analyze Battery Abuse"):

    stress_score = stress_score_pipeline.predict(input_data)[0]
    stress_class_encoded = stress_class_pipeline.predict(input_data)[0]
    stress_label = label_encoder.inverse_transform([stress_class_encoded])[0]

    st.divider()
    st.subheader("📊 Battery Health Report")

    # Display Stress Score
    st.metric("Battery Stress Score", f"{round(stress_score, 2)}")

    # Display Abuse Level
    if stress_label == "Low Stress":
        st.success("🟢 Low Abuse Risk")
        st.write("Battery is operating under safe conditions.")
    elif stress_label == "Moderate Stress":
        st.warning("🟡 Moderate Abuse Risk")
        st.write("Battery is experiencing noticeable load and stress.")
    else:
        st.error("🔴 High Abuse Risk")
        st.write("Battery is under heavy stress and potential long-term damage.")

    # Explanation
    st.markdown("""
    ### 🔍 Why this result?
    - High **current draw** increases heating and degradation  
    - Low **voltage** indicates deep discharge stress  
    - Higher **SOC drop** means more energy drain  
    - **AC usage** adds auxiliary electrical load  
    - ML model combines all these factors to detect abuse
    """)

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.divider()
st.caption("EV Battery Abuse Detection using Machine Learning | Final Year Project")
