# ============================================================
# GREEN AI — DECISION ENGINE EFFICIENCY
# ============================================================

import os
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Green AI | EV Intelligence",
    page_icon="🌱",
    layout="wide"
)


# ============================================================
# PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MEASUREMENT_FILE = os.path.join(
    BASE_DIR,
    "results",
    "green_ai_decision_engine_measurement.csv"
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("🌱 Green AI Efficiency")

st.caption(
    "Actual computational efficiency measurement "
    "of the EV Decision Intelligence Engine"
)

st.divider()


# ============================================================
# LOAD MEASUREMENT
# ============================================================

if not os.path.exists(MEASUREMENT_FILE):

    st.error(
        "Green AI measurement file was not found."
    )

    st.info(
        "Run this command from the project root:"
    )

    st.code(
        "python measure_decision_engine_green_ai.py",
        language="bash"
    )

    st.stop()


try:

    df = pd.read_csv(
        MEASUREMENT_FILE
    )

except Exception as e:

    st.error(
        f"Unable to read Green AI measurement file: {e}"
    )

    st.stop()


# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [

    "trip_file",
    "windows_processed",
    "inference_time_seconds",
    "cpu_usage_percent",
    "memory_before_mb",
    "memory_after_mb",
    "memory_delta_mb",
    "estimated_power_watts",
    "estimated_energy_wh",
    "energy_per_prediction_wh",
    "estimated_carbon_g",
    "carbon_per_prediction_g",
    "carbon_intensity_g_per_kwh",
    "green_ai_score"

]


missing_columns = [

    column
    for column in required_columns
    if column not in df.columns

]


if missing_columns:

    st.error(
        "The Green AI measurement file is missing "
        "required columns."
    )

    st.write(
        "Missing columns:"
    )

    st.write(
        missing_columns
    )

    st.stop()


# ============================================================
# USE LATEST MEASUREMENT
# ============================================================

measurement = df.iloc[-1]


# ============================================================
# EXTRACT ACTUAL VALUES
# ============================================================

windows_processed = int(
    measurement["windows_processed"]
)

inference_time = float(
    measurement["inference_time_seconds"]
)

cpu_usage = float(
    measurement["cpu_usage_percent"]
)

memory_before = float(
    measurement["memory_before_mb"]
)

memory_after = float(
    measurement["memory_after_mb"]
)

memory_delta = float(
    measurement["memory_delta_mb"]
)

estimated_power = float(
    measurement["estimated_power_watts"]
)

estimated_energy = float(
    measurement["estimated_energy_wh"]
)

energy_per_prediction = float(
    measurement["energy_per_prediction_wh"]
)

estimated_carbon = float(
    measurement["estimated_carbon_g"]
)

carbon_per_prediction = float(
    measurement["carbon_per_prediction_g"]
)

carbon_intensity = float(
    measurement["carbon_intensity_g_per_kwh"]
)

green_ai_score = float(
    measurement["green_ai_score"]
)

trip_file = str(
    measurement["trip_file"]
)


# ============================================================
# GREEN AI SCORE
# ============================================================

st.subheader("🌱 Green AI Efficiency Score")

score_col1, score_col2 = st.columns(
    [1, 2]
)


with score_col1:

    st.metric(
        "Efficiency Score",
        f"{green_ai_score:.2f} / 100"
    )


with score_col2:

    st.progress(
        min(
            max(
                green_ai_score / 100,
                0.0
            ),
            1.0
        )
    )

    if green_ai_score >= 80:

        st.success(
            "High computational efficiency"
        )

    elif green_ai_score >= 60:

        st.warning(
            "Moderate computational efficiency"
        )

    else:

        st.error(
            "Low computational efficiency"
        )


st.caption(
    "Higher score indicates better computational "
    "efficiency according to the project's Green AI "
    "measurement method."
)


st.divider()


# ============================================================
# COMPUTATIONAL PERFORMANCE
# ============================================================

st.subheader("⚡ Computational Performance")


c1, c2, c3, c4 = st.columns(4)


with c1:

    st.metric(
        "Inference Time",
        f"{inference_time:.6f} s"
    )


with c2:

    st.metric(
        "CPU Usage",
        f"{cpu_usage:.1f}%"
    )


with c3:

    st.metric(
        "Memory Change",
        f"{memory_delta:.2f} MB"
    )


with c4:

    st.metric(
        "Estimated Power",
        f"{estimated_power:.3f} W"
    )


st.divider()


# ============================================================
# ENERGY & CARBON
# ============================================================

st.subheader("🌍 Energy & Carbon Footprint")


e1, e2, e3, e4 = st.columns(4)


with e1:

    st.metric(
        "Estimated Energy",
        f"{estimated_energy:.6f} Wh"
    )


with e2:

    st.metric(
        "Energy / Prediction",
        f"{energy_per_prediction:.6f} Wh"
    )


with e3:

    st.metric(
        "Estimated Carbon",
        f"{estimated_carbon:.6f} g CO₂"
    )


with e4:

    st.metric(
        "Carbon / Prediction",
        f"{carbon_per_prediction:.6f} g CO₂"
    )


st.divider()


# ============================================================
# SYSTEM INFORMATION
# ============================================================

st.subheader("🖥️ System Information")


s1, s2, s3, s4 = st.columns(4)


with s1:

    st.metric(
        "Trip Windows",
        windows_processed
    )


with s2:

    st.metric(
        "Memory Before",
        f"{memory_before:.2f} MB"
    )


with s3:

    st.metric(
        "Memory After",
        f"{memory_after:.2f} MB"
    )


with s4:

    st.metric(
        "Carbon Intensity",
        f"{carbon_intensity:.1f} g/kWh"
    )


st.divider()


# ============================================================
# TRIP INFORMATION
# ============================================================

st.subheader("🚗 Measurement Source")


st.write(
    f"**Trip file:** `{trip_file}`"
)

st.write(
    f"**Real-trip windows processed:** "
    f"{windows_processed}"
)


# ============================================================
# GREEN AI INTERPRETATION
# ============================================================

st.divider()

st.subheader("🧠 Green AI Interpretation")


if green_ai_score >= 80:

    st.success(
        "The Decision Engine demonstrates high "
        "computational efficiency for the measured "
        "real-trip workload."
    )

elif green_ai_score >= 60:

    st.warning(
        "The Decision Engine demonstrates moderate "
        "computational efficiency for the measured "
        "real-trip workload."
    )

else:

    st.error(
        "The Decision Engine currently shows low "
        "computational efficiency for the measured "
        "real-trip workload."
    )


st.write(
    f"""
The Decision Engine processed **{windows_processed} real-trip
windows** in **{inference_time:.6f} seconds**.

The measured execution consumed an estimated
**{estimated_energy:.6f} Wh** of energy and produced an
estimated **{estimated_carbon:.6f} g CO₂**.

The estimated energy requirement per prediction was
**{energy_per_prediction:.6f} Wh**, while the estimated
carbon footprint per prediction was
**{carbon_per_prediction:.6f} g CO₂**.
"""
)


# ============================================================
# RAW MEASUREMENT DATA
# ============================================================

with st.expander(
    "🔍 View Raw Green AI Measurement"
):

    st.dataframe(
        df,
        width="stretch"
    )


# ============================================================
# REFRESH INSTRUCTIONS
# ============================================================

st.divider()

st.info(
    "To update this page with a new measurement, "
    "run `python measure_decision_engine_green_ai.py` "
    "again and then refresh the Streamlit page."
)


# ============================================================
# DISCLAIMER
# ============================================================

st.caption(
    "Green AI measurements are estimates based on the "
    "project's computational measurement methodology "
    "and should be interpreted as experimental research "
    "metrics rather than laboratory-grade energy measurements."
)