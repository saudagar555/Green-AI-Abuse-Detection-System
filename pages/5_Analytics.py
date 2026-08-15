# ============================================================
# EV BATTERY INTELLIGENCE PLATFORM
# ANALYTICS — TRIP CHARTS + DECISION TIMELINE
# ============================================================

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import create_battery_stress_windows
from src.decision_engine import analyze_real_trip_window


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Trip Analytics | EV Intelligence",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MEASUREMENT_DIR = (
    BASE_DIR
    / "data"
    / "Measurement Data"
)

BATTERY_HISTORY_FILE = (
    BASE_DIR
    / "data"
    / "ev_battery_degradation_v1.csv"
)


# ============================================================
# BASIC STYLING
# ============================================================

st.markdown(
    """
    <style>

    .analytics-hero {
        padding: 1.8rem 2rem;
        border-radius: 18px;
        border: 1px solid rgba(128,128,128,0.25);
        background: rgba(128,128,128,0.05);
        margin-bottom: 1.5rem;
    }

    .analytics-title {
        font-size: 2.4rem;
        font-weight: 750;
        margin-bottom: 0.3rem;
    }

    .analytics-subtitle {
        opacity: 0.75;
        font-size: 1rem;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="analytics-hero">

        <div class="analytics-title">
            📊 Trip Analytics
        </div>

        <div class="analytics-subtitle">
            Analyze real EV telemetry, battery stress,
            risk progression and decision-engine outputs.
        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# CHECK DATA DIRECTORY
# ============================================================

if not MEASUREMENT_DIR.exists():

    st.error(
        f"Measurement Data directory not found:\n\n"
        f"{MEASUREMENT_DIR}"
    )

    st.stop()


# ============================================================
# FIND TRIP FILES
# ============================================================

trip_files = sorted(
    MEASUREMENT_DIR.glob("*.csv")
)

if not trip_files:

    st.warning(
        "No trip CSV files were found in "
        "data/Measurement Data."
    )

    st.stop()


trip_names = [
    file.name
    for file in trip_files
]


# ============================================================
# TRIP SELECTOR
# ============================================================

st.subheader("🚗 Select Real Trip")

selected_trip_name = st.selectbox(
    "Choose a measurement trip",
    trip_names,
    index=(
        trip_names.index("TripA01 (1).csv")
        if "TripA01 (1).csv" in trip_names
        else 0
    )
)

selected_trip_file = (
    MEASUREMENT_DIR
    / selected_trip_name
)


# ============================================================
# LOAD TRIP
# ============================================================

try:

    trip_df = pd.read_csv(
        selected_trip_file,
        sep=";",
        encoding="cp1252"
    )

except Exception as exc:

    st.error(
        f"Unable to load trip file:\n\n{exc}"
    )

    st.stop()


# ============================================================
# CREATE REAL TRIP WINDOWS
# ============================================================

try:

    windows = create_battery_stress_windows(
        trip_df
    )

except Exception as exc:

    st.error(
        f"Unable to create trip windows:\n\n{exc}"
    )

    st.stop()


if windows is None or windows.empty:

    st.warning(
        "No valid 180-second windows were generated "
        "for this trip."
    )

    st.stop()


# ============================================================
# LOAD BATTERY HISTORY
# ============================================================

if not BATTERY_HISTORY_FILE.exists():

    st.error(
        "Battery history file not found:\n\n"
        f"{BATTERY_HISTORY_FILE}"
    )

    st.stop()


try:

    battery_df = pd.read_csv(
        BATTERY_HISTORY_FILE
    )

except Exception as exc:

    st.error(
        f"Unable to load battery history:\n\n{exc}"
    )

    st.stop()


if battery_df.empty:

    st.error(
        "Battery history dataset is empty."
    )

    st.stop()


# ============================================================
# BATTERY HISTORY PROFILE
# ============================================================
#
# Same representative integration profile currently
# used by validate_real_trip_decision.py.
#
# ============================================================

battery_row = battery_df.iloc[0]


required_history_columns = [
    "Avg_Temperature_C",
    "Total_Charging_Cycles",
    "Fast_Charge_Ratio",
    "Avg_Discharge_Rate_C",
    "Vehicle_Age_Months",
    "Internal_Resistance_Ohm"
]


missing_history = [
    column
    for column in required_history_columns
    if column not in battery_df.columns
]


if missing_history:

    st.error(
        "Missing battery-history columns:\n\n"
        + "\n".join(
            f"- {column}"
            for column in missing_history
        )
    )

    st.stop()


battery_history = {

    "avg_temperature_c":
        float(
            battery_row["Avg_Temperature_C"]
        ),

    "total_charging_cycles":
        float(
            battery_row["Total_Charging_Cycles"]
        ),

    "fast_charge_ratio":
        float(
            battery_row["Fast_Charge_Ratio"]
        ),

    "avg_discharge_rate_c":
        float(
            battery_row["Avg_Discharge_Rate_C"]
        ),

    "vehicle_age_months":
        float(
            battery_row["Vehicle_Age_Months"]
        ),

    "internal_resistance_ohm":
        float(
            battery_row["Internal_Resistance_Ohm"]
        ),

    "driving_stress":
        0.0
}


# ============================================================
# RUN DECISION ENGINE
# ============================================================

results = []

progress = st.progress(
    0,
    text="Running EV decision engine..."
)


total_windows = len(windows)


for position, (_, window) in enumerate(
    windows.iterrows(),
    start=1
):

    try:

        result = analyze_real_trip_window(
            window_row=window,
            battery_history=battery_history
        )

        results.append(result)

    except Exception as exc:

        progress.empty()

        st.error(
            f"Decision engine failed on window "
            f"{position}:\n\n{exc}"
        )

        st.stop()

    progress.progress(
        position / total_windows,
        text=(
            f"Analyzing window "
            f"{position}/{total_windows}"
        )
    )


progress.empty()


# ============================================================
# BUILD ANALYTICS DATAFRAME
# ============================================================

analytics_rows = []


for position, result in enumerate(
    results,
    start=1
):

    predictions = result["predictions"]
    assessment = result["assessment"]

    analytics_rows.append({

        "Window":
            position,

        "Battery Health":
            float(
                predictions["battery_health"]
            ),

        "Charging Abuse":
            float(
                predictions["charging_abuse"]
            ) * 100,

        "Battery Stress":
            float(
                predictions["battery_stress_score"]
            ),

        "Stress Level":
            predictions[
                "battery_stress_level"
            ],

        "Driving Behavior":
            predictions[
                "driving_behavior"
            ],

        "Overall Risk":
            float(
                assessment[
                    "overall_risk_score"
                ]
            ),

        "Risk Level":
            assessment[
                "risk_level"
            ],

        "Dominant Risk":
            assessment[
                "dominant_risk_factor"
            ],

        "Dominant Risk Value":
            float(
                assessment[
                    "dominant_risk_value"
                ]
            )
    })


analytics_df = pd.DataFrame(
    analytics_rows
)


# ============================================================
# KPI CALCULATIONS
# ============================================================

total_window_count = len(
    analytics_df
)

average_stress = (
    analytics_df[
        "Battery Stress"
    ].mean()
)

average_risk = (
    analytics_df[
        "Overall Risk"
    ].mean()
)

average_health = (
    analytics_df[
        "Battery Health"
    ].mean()
)

dominant_risk = (
    analytics_df[
        "Dominant Risk"
    ].value_counts()
    .idxmax()
)


dominant_display = {
    "battery_stress_risk":
        "Battery Operating Stress",

    "health_degradation_risk":
        "Battery Health Degradation",

    "charging_abuse_risk":
        "Charging Behavior",

    "driving_behavior_risk":
        "Driving Behavior"
}.get(
    dominant_risk,
    dominant_risk
)


# ============================================================
# KPI SECTION
# ============================================================

st.divider()

st.subheader(
    "⚡ Trip Intelligence Overview"
)


k1, k2, k3, k4 = st.columns(4)


with k1:

    st.metric(
        "Trip Windows",
        total_window_count
    )


with k2:

    st.metric(
        "Average Battery Stress",
        f"{average_stress:.1f}/100"
    )


with k3:

    st.metric(
        "Average Overall Risk",
        f"{average_risk:.1f}/100"
    )


with k4:

    st.metric(
        "Average Battery Health",
        f"{average_health:.1f}%"
    )


st.info(
    f"Dominant modeled risk across this trip: "
    f"**{dominant_display}**"
)


# ============================================================
# BATTERY STRESS + OVERALL RISK
# ============================================================

st.divider()

st.subheader(
    "📈 Battery Stress & Risk Timeline"
)


chart1, chart2 = st.columns(2)


# ------------------------------------------------------------
# BATTERY STRESS
# ------------------------------------------------------------

with chart1:

    stress_fig = go.Figure()

    stress_fig.add_trace(
        go.Scatter(
            x=analytics_df["Window"],
            y=analytics_df["Battery Stress"],
            mode="lines+markers",
            name="Battery Stress",
            hovertemplate=(
                "Window %{x}"
                "<br>Stress: %{y:.2f}"
                "<extra></extra>"
            )
        )
    )

    stress_fig.add_hline(
        y=30,
        line_dash="dash",
        annotation_text="Moderate threshold"
    )

    stress_fig.update_layout(
        title="Battery Stress Score",
        xaxis_title="Window",
        yaxis_title="Stress Score",
        yaxis=dict(
            range=[0, 100]
        ),
        height=400,
        hovermode="x unified"
    )

    st.plotly_chart(
        stress_fig,
        width="stretch"
    )


# ------------------------------------------------------------
# OVERALL RISK
# ------------------------------------------------------------

with chart2:

    risk_fig = go.Figure()

    risk_fig.add_trace(
        go.Scatter(
            x=analytics_df["Window"],
            y=analytics_df["Overall Risk"],
            mode="lines+markers",
            name="Overall Risk",
            hovertemplate=(
                "Window %{x}"
                "<br>Risk: %{y:.2f}"
                "<extra></extra>"
            )
        )
    )

    risk_fig.add_hline(
        y=30,
        line_dash="dash",
        annotation_text="Moderate threshold"
    )

    risk_fig.update_layout(
        title="Overall Risk Score",
        xaxis_title="Window",
        yaxis_title="Risk Score",
        yaxis=dict(
            range=[0, 100]
        ),
        height=400,
        hovermode="x unified"
    )

    st.plotly_chart(
        risk_fig,
        width="stretch"
    )


# ============================================================
# BATTERY TELEMETRY
# ============================================================

st.divider()

st.subheader(
    "🔋 Battery Telemetry"
)


telemetry_columns = [
    "current_abs_mean",
    "Battery Current [A]_max",
    "Battery Voltage [V]_min",
    "soc_drop",
    "ac_on_fraction"
]


missing_telemetry = [
    column
    for column in telemetry_columns
    if column not in windows.columns
]


if missing_telemetry:

    st.warning(
        "Some battery telemetry fields are "
        "not available in the generated windows."
    )

else:

    telemetry_df = pd.DataFrame({

        "Window":
            windows["window_id"]
            if "window_id" in windows.columns
            else range(
                1,
                len(windows) + 1
            ),

        "Average Current":
            windows[
                "current_abs_mean"
            ],

        "Maximum Current":
            windows[
                "Battery Current [A]_max"
            ],

        "Minimum Voltage":
            windows[
                "Battery Voltage [V]_min"
            ],

        "SOC Drop":
            windows[
                "soc_drop"
            ]
    })


    battery_fig = go.Figure()


    battery_fig.add_trace(
        go.Scatter(
            x=telemetry_df["Window"],
            y=telemetry_df["Average Current"],
            mode="lines+markers",
            name="Average Current"
        )
    )


    battery_fig.add_trace(
        go.Scatter(
            x=telemetry_df["Window"],
            y=telemetry_df["Maximum Current"],
            mode="lines+markers",
            name="Maximum Current"
        )
    )


    battery_fig.update_layout(
        title="Battery Current by Window",
        xaxis_title="Window",
        yaxis_title="Current (A)",
        height=400,
        hovermode="x unified"
    )


    st.plotly_chart(
        battery_fig,
        width="stretch"
    )


    battery_fig2 = go.Figure()


    battery_fig2.add_trace(
        go.Scatter(
            x=telemetry_df["Window"],
            y=telemetry_df["Minimum Voltage"],
            mode="lines+markers",
            name="Minimum Voltage"
        )
    )


    battery_fig2.update_layout(
        title="Minimum Battery Voltage",
        xaxis_title="Window",
        yaxis_title="Voltage (V)",
        height=350,
        hovermode="x unified"
    )


    st.plotly_chart(
        battery_fig2,
        width="stretch"
    )


    soc_fig = go.Figure()


    soc_fig.add_trace(
        go.Bar(
            x=telemetry_df["Window"],
            y=telemetry_df["SOC Drop"],
            name="SOC Drop"
        )
    )


    soc_fig.update_layout(
        title="SOC Drop by Window",
        xaxis_title="Window",
        yaxis_title="SOC Drop",
        height=350
    )


    st.plotly_chart(
        soc_fig,
        width="stretch"
    )


# ============================================================
# DRIVING TELEMETRY
# ============================================================

st.divider()

st.subheader(
    "🚗 Driving Telemetry"
)


driving_columns = [
    "Velocity [km/h]",
    "Motor Torque [Nm]",
    "Longitudinal Acceleration [m/s^2]",
    "Battery Current [A]",
    "Battery Voltage [V]",
    "Throttle [%]"
]


missing_driving = [
    column
    for column in driving_columns
    if column not in windows.columns
]


if missing_driving:

    st.warning(
        "Some driving telemetry fields are "
        "not available in the generated windows."
    )

else:

    driving_df = pd.DataFrame({

        "Window":
            windows["window_id"]
            if "window_id" in windows.columns
            else range(
                1,
                len(windows) + 1
            ),

        "Velocity":
            windows[
                "Velocity [km/h]"
            ],

        "Motor Torque":
            windows[
                "Motor Torque [Nm]"
            ],

        "Acceleration":
            windows[
                "Longitudinal Acceleration [m/s^2]"
            ],

        "Throttle":
            windows[
                "Throttle [%]"
            ]
    })


    driving_fig = go.Figure()


    driving_fig.add_trace(
        go.Scatter(
            x=driving_df["Window"],
            y=driving_df["Velocity"],
            mode="lines+markers",
            name="Velocity"
        )
    )


    driving_fig.add_trace(
        go.Scatter(
            x=driving_df["Window"],
            y=driving_df["Throttle"],
            mode="lines+markers",
            name="Throttle"
        )
    )


    driving_fig.update_layout(
        title="Velocity & Throttle",
        xaxis_title="Window",
        yaxis_title="Value",
        height=400,
        hovermode="x unified"
    )


    st.plotly_chart(
        driving_fig,
        width="stretch"
    )


    torque_fig = go.Figure()


    torque_fig.add_trace(
        go.Scatter(
            x=driving_df["Window"],
            y=driving_df["Motor Torque"],
            mode="lines+markers",
            name="Motor Torque"
        )
    )


    torque_fig.update_layout(
        title="Motor Torque",
        xaxis_title="Window",
        yaxis_title="Torque (Nm)",
        height=350
    )


    st.plotly_chart(
        torque_fig,
        width="stretch"
    )


    acceleration_fig = go.Figure()


    acceleration_fig.add_trace(
        go.Scatter(
            x=driving_df["Window"],
            y=driving_df["Acceleration"],
            mode="lines+markers",
            name="Acceleration"
        )
    )


    acceleration_fig.update_layout(
        title="Longitudinal Acceleration",
        xaxis_title="Window",
        yaxis_title="Acceleration (m/s²)",
        height=350
    )


    st.plotly_chart(
        acceleration_fig,
        width="stretch"
    )


# ============================================================
# DECISION TIMELINE
# ============================================================

st.divider()

st.subheader(
    "🧠 Decision Timeline"
)

st.caption(
    "Window-by-window output from the complete EV "
    "Decision Intelligence Engine."
)


timeline_df = analytics_df[
    [
        "Window",
        "Battery Health",
        "Battery Stress",
        "Stress Level",
        "Overall Risk",
        "Risk Level",
        "Driving Behavior",
        "Dominant Risk",
        "Dominant Risk Value"
    ]
].copy()


timeline_df["Battery Health"] = (
    timeline_df["Battery Health"]
    .round(2)
)

timeline_df["Battery Stress"] = (
    timeline_df["Battery Stress"]
    .round(2)
)

timeline_df["Overall Risk"] = (
    timeline_df["Overall Risk"]
    .round(2)
)

timeline_df["Dominant Risk Value"] = (
    timeline_df["Dominant Risk Value"]
    .round(2)
)


timeline_df["Dominant Risk"] = (
    timeline_df["Dominant Risk"]
    .map({
        "battery_stress_risk":
            "Battery Operating Stress",

        "health_degradation_risk":
            "Battery Health Degradation",

        "charging_abuse_risk":
            "Charging Behavior",

        "driving_behavior_risk":
            "Driving Behavior"
    })
    .fillna(
        timeline_df["Dominant Risk"]
    )
)


st.dataframe(
    timeline_df,
    width="stretch",
    hide_index=True
)


# ============================================================
# RAW WINDOW FEATURES
# ============================================================

with st.expander(
    "🔍 View Generated 180-Second Window Features"
):

    st.dataframe(
        windows,
        width="stretch",
        hide_index=True
    )


# ============================================================
# DOWNLOAD REPORT
# ============================================================

st.divider()

st.subheader(
    "⬇️ Export Analytics"
)


csv_data = timeline_df.to_csv(
    index=False
).encode("utf-8")


st.download_button(
    label="Download Trip Decision Report",
    data=csv_data,
    file_name=(
        selected_trip_file.stem
        + "_decision_report.csv"
    ),
    mime="text/csv"
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "EV Battery Intelligence Platform • "
    "Trip Analytics • Machine Learning • Green AI"
)

st.caption(
    "Analytics are model-based and intended for "
    "research and decision-support purposes."
)