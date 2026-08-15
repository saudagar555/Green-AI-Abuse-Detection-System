# ============================================================
# EV BATTERY INTELLIGENCE PLATFORM
# MAIN APPLICATION
# ============================================================

import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EV Battery Intelligence Platform",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROFESSIONAL UI
# ============================================================
# This version intentionally uses native Streamlit components
# for the visible cards. No raw HTML is used for cards/hero,
# so HTML source cannot appear in the application.
# ============================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }

        .section-title {
            font-size: 1.8rem;
            font-weight: 750;
            margin-top: 1rem;
            margin-bottom: 1.2rem;
        }

        [data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.20);
            border-radius: 16px;
            padding: 1rem;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.title("🔋 EV Intelligence")
    st.caption("Green AI powered EV analytics")
    st.divider()

    st.markdown("### Available Modules")
    st.markdown(
        """
        🔋 Battery Health

        ⚡ Battery Stress

        🚗 Driving Intelligence

        🔌 Charging Intelligence
        """
    )

    st.divider()
    st.success("4 ML Modules Operational")


# ============================================================
# HERO
# ============================================================

st.title("🔋 EV Battery Intelligence Platform")

st.write(
    "Multi-model Machine Learning platform for battery health "
    "monitoring, electrical stress analysis, driving behavior "
    "detection and charging intelligence."
)


# ============================================================
# PLATFORM KPI
# ============================================================

st.markdown(
    '<div class="section-title">📊 Intelligence Overview</div>',
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)

with k1:
    with st.container(border=True):
        st.caption("ML MODULES")
        st.metric("Modules", "4")

with k2:
    with st.container(border=True):
        st.caption("DECISION ENGINE")
        st.metric("Status", "Active")

with k3:
    with st.container(border=True):
        st.caption("GREEN AI")
        st.metric("Status", "Enabled")

with k4:
    with st.container(border=True):
        st.caption("ANALYTICS")
        st.metric("Status", "Interactive")


# ============================================================
# PLATFORM OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">⚡ Platform Overview</div>',
    unsafe_allow_html=True,
)

st.write(
    "The EV Battery Intelligence Platform combines multiple "
    "Machine Learning models to analyze battery health, "
    "electrical stress, driving behavior and charging behavior."
)

st.write(
    "The platform transforms raw EV telemetry into "
    "**predictions → risk signals → recommendations → decision support**."
)


# ============================================================
# INTELLIGENCE MODULES
# ============================================================

st.markdown(
    '<div class="section-title">🧠 Intelligence Modules</div>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("🔋 Battery Health Intelligence")
        st.write(
            "Estimate battery health, degradation condition, "
            "remaining battery life and charging behavior using "
            "battery and vehicle characteristics."
        )
        st.caption("ML Module • Battery Health")

with col2:
    with st.container(border=True):
        st.subheader("⚡ Battery Stress Analyzer")
        st.write(
            "Analyze electrical battery stress using current, "
            "voltage, SOC consumption and auxiliary electrical "
            "load information."
        )
        st.caption("ML Module • Electrical Stress")

st.write("")

col3, col4 = st.columns(2)

with col3:
    with st.container(border=True):
        st.subheader("🚗 Driving Intelligence")
        st.write(
            "Detect Safe, Moderate or Aggressive driving behavior "
            "using vehicle speed, motor torque, acceleration, "
            "battery current, voltage and throttle."
        )
        st.caption("ML Module • Driving Behavior")

with col4:
    with st.container(border=True):
        st.subheader("🔌 Charging Intelligence")
        st.write(
            "Analyze charging behavior using fast-charge ratio, "
            "battery temperature, discharge rate, vehicle age "
            "and internal resistance."
        )
        st.caption("ML Module • Charging Behavior")


# ============================================================
# SYSTEM STATUS
# ============================================================

st.divider()
st.subheader("🟢 System Status")

status1, status2, status3, status4 = st.columns(4)

with status1:
    st.metric("Battery Health", "Operational")

with status2:
    st.metric("Battery Stress", "Operational")

with status3:
    st.metric("Driving AI", "Operational")

with status4:
    st.metric("Charging AI", "Operational")


# ============================================================
# ARCHITECTURE
# ============================================================

st.divider()
st.subheader("🏗️ ML System Architecture")

st.code(
    """
EV / Battery Input Data
          │
          ▼
   Preprocessing Layer
          │
          ▼
 ┌────────┼────────┬───────────┐
 │        │        │           │
 ▼        ▼        ▼           ▼
Health   Stress   Driving    Charging
Model    Models    Model       Model
 │        │        │           │
 └────────┴────────┴───────────┘
          │
          ▼
    Prediction Layer
          │
          ▼
   Streamlit Platform
          │
          ▼
 Decision Support & Analytics
""",
    language="text",
)


# ============================================================
# TECHNOLOGY
# ============================================================

st.divider()
st.subheader("🧠 Technology Stack")

t1, t2, t3, t4 = st.columns(4)

with t1:
    st.metric("ML", "Scikit-learn")

with t2:
    st.metric("Deep Learning", "PyTorch")

with t3:
    st.metric("Application", "Streamlit")

with t4:
    st.metric("Analytics", "Plotly")


# ============================================================
# INTELLIGENCE PIPELINE
# ============================================================

st.divider()
st.subheader("🔄 Intelligence Pipeline")

flow1, flow2, flow3, flow4, flow5 = st.columns(5)

with flow1:
    st.info("**1 — EV Telemetry**")

with flow2:
    st.info("**2 — ML Predictions**")

with flow3:
    st.info("**3 — Risk Signals**")

with flow4:
    st.info("**4 — Recommendations**")

with flow5:
    st.info("**5 — Decision Support**")


# ============================================================
# PROJECT NOTE
# ============================================================

st.divider()

st.info(
    "This platform is an ML-based analytical and educational "
    "system developed for EV battery intelligence research. "
    "Predictions depend on the available training data and "
    "should not be treated as certified vehicle diagnostic "
    "or safety decisions."
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "EV Battery Intelligence Platform • "
    "Green AI • Machine Learning • EV Analytics"
)
