# ============================================================
# EV DECISION INTELLIGENCE
# PROFESSIONAL DECISION SUPPORT UI
# ============================================================
import pandas as pd
import plotly.express as px
from pathlib import Path
import streamlit as st

from src.decision_engine import (
    create_ev_input,
    analyze_ev,
    optimize_interventions,
    explain_dominant_risk,
)


# ============================================================
# PAGE / UI CONFIGURATION
# ============================================================

st.markdown(
    """
    <style>
    .section-title {
        font-size: 1.8rem;
        font-weight: 750;
        margin-top: 1rem;
        margin-bottom: 1.2rem;
    }

    .decision-note {
        padding: 14px 18px;
        border-radius: 14px;
        border: 1px solid rgba(128,128,128,0.20);
        background: rgba(128,128,128,0.035);
        margin-bottom: 18px;
    }

    .small-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        opacity: 0.65;
    }

    .big-value {
        font-size: 2rem;
        font-weight: 800;
        margin-top: 4px;
    }

    .risk-badge {
        font-size: 0.82rem;
        font-weight: 700;
        margin-top: 4px;
    }

    .recommendation-title {
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 1px;
        opacity: 0.65;
    }

    .recommendation-action {
        font-size: 1.08rem;
        font-weight: 700;
        line-height: 1.5;
        margin-top: 8px;
    }

    .recommendation-meta {
        font-size: 0.85rem;
        opacity: 0.68;
        margin-top: 7px;
    }

    .decision-chain {
        padding: 18px;
        border-radius: 16px;
        border: 1px solid rgba(128,128,128,0.20);
        background: rgba(128,128,128,0.035);
        line-height: 1.8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("EV Decision Intelligence")

st.markdown(
    """
    Multi-model EV decision-support system for identifying
    battery and operational risks, explaining dominant risk
    factors, and evaluating corrective interventions.
    """
)

st.info(
    """
    This prototype provides model-based decision support.
    Risk thresholds, policy weights and intervention scenarios
    are configurable research parameters and are not
    manufacturer-certified safety limits.
    """
)

st.divider()


# ============================================================
# INPUT SECTION
# ============================================================

st.header("EV Operating Profile")


# ------------------------------------------------------------
# BATTERY HISTORY
# ------------------------------------------------------------

with st.expander("Battery History", expanded=True):

    c1, c2 = st.columns(2)

    with c1:
        avg_temperature = st.number_input(
            "Average Temperature (°C)",
            value=30.0,
        )

        charging_cycles = st.number_input(
            "Total Charging Cycles",
            value=500,
        )

        fast_charge_ratio = st.slider(
            "Fast Charge Ratio",
            0.0,
            1.0,
            0.50,
        )

        discharge_rate = st.number_input(
            "Average Discharge Rate (C)",
            value=1.0,
        )

    with c2:
        vehicle_age = st.number_input(
            "Vehicle Age (Months)",
            value=36,
        )

        resistance = st.number_input(
            "Internal Resistance (Ohm)",
            value=0.05,
            format="%.4f",
        )

        driving_stress = st.slider(
            "Historical Driving Stress",
            0.0,
            1.0,
            0.50,
        )


# ------------------------------------------------------------
# BATTERY TELEMETRY
# ------------------------------------------------------------

with st.expander("Battery Telemetry", expanded=True):

    c1, c2 = st.columns(2)

    with c1:
        current_mean = st.number_input(
            "Mean Absolute Current (A)",
            value=40.0,
        )

        current_max = st.number_input(
            "Peak Battery Current (A)",
            value=100.0,
        )

        voltage_min = st.number_input(
            "Minimum Battery Voltage (V)",
            value=320.0,
        )

    with c2:
        soc_drop = st.number_input(
            "SOC Drop (%)",
            value=10.0,
        )

        ac_fraction = st.slider(
            "AC Usage Fraction",
            0.0,
            1.0,
            0.40,
        )


# ------------------------------------------------------------
# DRIVING TELEMETRY
# ------------------------------------------------------------

with st.expander("Driving Telemetry", expanded=True):

    c1, c2 = st.columns(2)

    with c1:
        velocity = st.number_input(
            "Velocity (km/h)",
            value=50.0,
        )

        torque = st.number_input(
            "Motor Torque (Nm)",
            value=70.0,
        )

        acceleration = st.number_input(
            "Longitudinal Acceleration (m/s²)",
            value=1.0,
        )

    with c2:
        battery_current = st.number_input(
            "Instantaneous Battery Current (A)",
            value=60.0,
        )

        battery_voltage = st.number_input(
            "Battery Voltage (V)",
            value=350.0,
        )

        throttle = st.number_input(
            "Throttle (%)",
            value=45.0,
        )


st.divider()


# ============================================================
# ANALYZE
# ============================================================

if st.button(
    "Analyze EV Condition",
    type="primary",
    width="stretch",
):

    ev = create_ev_input(

        avg_temperature_c=avg_temperature,
        total_charging_cycles=charging_cycles,
        fast_charge_ratio=fast_charge_ratio,
        avg_discharge_rate_c=discharge_rate,
        vehicle_age_months=vehicle_age,
        internal_resistance_ohm=resistance,
        driving_stress=driving_stress,

        current_abs_mean=current_mean,
        battery_current_max=current_max,
        battery_voltage_min=voltage_min,
        soc_drop=soc_drop,
        ac_on_fraction=ac_fraction,

        velocity_kmh=velocity,
        motor_torque_nm=torque,
        longitudinal_acceleration=acceleration,
        battery_current=battery_current,
        battery_voltage=battery_voltage,
        throttle_percent=throttle,
    )

    result = analyze_ev(ev)

    optimization = optimize_interventions(ev)

    xai_result = explain_dominant_risk(
        ev_input=ev,
        analysis=result,
    )

    st.session_state["decision_result"] = result
    st.session_state["decision_optimization"] = optimization
    st.session_state["decision_xai"] = xai_result


# ============================================================
# DISPLAY STORED DECISION RESULT
# ============================================================

if "decision_result" in st.session_state:

    result = st.session_state["decision_result"]
    optimization = st.session_state["decision_optimization"]
    xai_result = st.session_state["decision_xai"]

    predictions = result["predictions"]
    assessment = result["assessment"]


    # ========================================================
    # PROFESSIONAL RISK ASSESSMENT
    # ========================================================

    st.markdown(
        '<div class="section-title">Risk Assessment</div>',
        unsafe_allow_html=True,
    )

    overall_risk = float(assessment["overall_risk_score"])
    risk_level = assessment["risk_level"]

    battery_health = float(predictions["battery_health"])
    battery_stress = float(predictions["battery_stress_score"])
    charging_abuse = float(predictions["charging_abuse"])
    charging_risk = charging_abuse * 100

    # --------------------------------------------------------
    # NATIVE STREAMLIT CARDS
    #
    # IMPORTANT:
    # These intentionally use st.container(border=True)
    # instead of putting HTML inside st.code().
    # Therefore the user sees real cards, not HTML source.
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        with st.container(border=True):
            st.markdown(
                '<div class="small-label">Overall Risk</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="big-value">{overall_risk:.1f}<span style="font-size:14px;">/100</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="risk-badge">{risk_level} Risk</div>',
                unsafe_allow_html=True,
            )

    with c2:
        with st.container(border=True):
            st.markdown(
                '<div class="small-label">Battery Health</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="big-value">{battery_health:.1f}%</div>',
                unsafe_allow_html=True,
            )
            st.caption("Model Estimated")

    with c3:
        with st.container(border=True):
            st.markdown(
                '<div class="small-label">Battery Stress</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="big-value">{battery_stress:.1f}<span style="font-size:14px;">/100</span></div>',
                unsafe_allow_html=True,
            )
            st.caption(str(predictions["battery_stress_level"]))

    with c4:
        with st.container(border=True):
            st.markdown(
                '<div class="small-label">Charging Risk</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="big-value">{charging_risk:.1f}<span style="font-size:14px;">/100</span></div>',
                unsafe_allow_html=True,
            )
            st.caption("Charging Behavior")



    # ============================================================
    # PHASE 6 — TRIP TIMELINE + RISK TREND
    # ============================================================

    st.divider()

    st.subheader("📈 Trip Timeline & Risk Trend")

    VALIDATION_FILE = (
        Path(__file__).resolve().parent.parent
        / "results"
        / "real_trip_decision_validation.csv"
    )

    if VALIDATION_FILE.exists():

        trip_df = pd.read_csv(VALIDATION_FILE)

        # --------------------------------------------------------
        # USER-FRIENDLY WINDOW NUMBER
        # --------------------------------------------------------

        trip_df["Window"] = trip_df["window_id"] + 1

        # --------------------------------------------------------
        # TOP TRIP SUMMARY
        # --------------------------------------------------------

        total_windows = len(trip_df)

        average_risk = trip_df["overall_risk"].mean()

        maximum_risk = trip_df["overall_risk"].max()

        minimum_risk = trip_df["overall_risk"].min()

        highest_risk_window = int(
            trip_df.loc[
                trip_df["overall_risk"].idxmax(),
                "Window"
            ]
        )

        s1, s2, s3, s4 = st.columns(4)

        with s1:
            st.metric(
                "Trip Windows",
                total_windows
            )

        with s2:
            st.metric(
                "Average Risk",
                f"{average_risk:.2f}/100"
            )

        with s3:
            st.metric(
                "Maximum Risk",
                f"{maximum_risk:.2f}/100"
            )

        with s4:
            st.metric(
                "Highest Risk Window",
                f"Window {highest_risk_window}"
            )

        st.write("")

        # ========================================================
        # RISK TREND
        # ========================================================

        st.markdown("### ⚠️ Overall Risk Trend")

        risk_fig = px.line(
            trip_df,
            x="Window",
            y="overall_risk",
            markers=True,
            title="Overall Risk Across Trip Windows",
            labels={
                "Window": "Trip Window",
                "overall_risk": "Overall Risk Score"
            }
        )

        risk_fig.update_layout(
            xaxis=dict(
                dtick=1
            ),
            yaxis=dict(
                range=[
                    0,
                    max(100, maximum_risk + 10)
                ]
            ),
            height=400
        )

        st.plotly_chart(
            risk_fig,
            use_container_width=True
        )

        # ========================================================
        # BATTERY STRESS TREND
        # ========================================================

        st.markdown("### 🔋 Battery Stress Trend")

        stress_fig = px.line(
            trip_df,
            x="Window",
            y="battery_stress_score",
            markers=True,
            title="Battery Stress Across Trip Windows",
            labels={
                "Window": "Trip Window",
                "battery_stress_score": "Battery Stress Score"
            }
        )

        stress_fig.update_layout(
            xaxis=dict(
                dtick=1
            ),
            yaxis=dict(
                range=[
                    0,
                    max(
                        100,
                        trip_df["battery_stress_score"].max() + 10
                    )
                ]
            ),
            height=400
        )

        st.plotly_chart(
            stress_fig,
            use_container_width=True
        )

        # ============================================================
        # PHASE 6.2 — BATTERY, CHARGING & DRIVING INTELLIGENCE
        # ============================================================

        st.divider()

        st.subheader("🔋 Battery, Charging & Driving Intelligence")

        # ============================================================
        # BATTERY HEALTH TREND
        # ============================================================

        st.markdown("### 🔋 Battery Health Across Trip")

        health_fig = px.line(
            trip_df,
            x="Window",
            y="battery_health",
            markers=True,
            title="Battery Health Across Trip Windows",
            labels={
                "Window": "Trip Window",
                "battery_health": "Battery Health (%)"
            }
        )

        health_fig.update_layout(
            xaxis=dict(dtick=1),
            yaxis=dict(
                range=[
                    max(0, trip_df["battery_health"].min() - 5),
                    min(100, trip_df["battery_health"].max() + 5)
                ]
            ),
            height=400
        )

        st.plotly_chart(
            health_fig,
            use_container_width=True
        )

        # ============================================================
        # CHARGING ABUSE TREND
        # ============================================================

        st.markdown("### ⚡ Charging Abuse Across Trip")

        charging_chart_df = trip_df.copy()

        charging_chart_df["charging_abuse_percent"] = (
            charging_chart_df["charging_abuse"] * 100
        )

        charging_fig = px.line(
            charging_chart_df,
            x="Window",
            y="charging_abuse_percent",
            markers=True,
            title="Charging Abuse Across Trip Windows",
            labels={
                "Window": "Trip Window",
                "charging_abuse_percent": "Charging Abuse (%)"
            }
        )

        charging_fig.update_layout(
            xaxis=dict(dtick=1),
            yaxis=dict(
                range=[
                    0,
                    max(
                        100,
                        charging_chart_df["charging_abuse_percent"].max() + 10
                    )
                ]
            ),
            height=400
        )

        st.plotly_chart(
            charging_fig,
            use_container_width=True
        )

        # ============================================================
        # DRIVING BEHAVIOR
        # ============================================================

        st.markdown("### 🚗 Driving Behavior Across Trip")

        driving_counts = (
            trip_df["driving_behavior"]
            .value_counts()
            .reset_index()
        )

        driving_counts.columns = [
            "Driving Behavior",
            "Windows"
        ]

        driving_fig = px.bar(
            driving_counts,
            x="Driving Behavior",
            y="Windows",
            title="Driving Behavior Distribution",
            labels={
                "Windows": "Number of Windows"
            }
        )

        driving_fig.update_layout(
            height=350
        )

        st.plotly_chart(
            driving_fig,
            use_container_width=True
        )

        # ============================================================
        # TRIP INTELLIGENCE SUMMARY
        # ============================================================

        st.markdown("### 🧠 Trip Intelligence Summary")

        average_health = trip_df["battery_health"].mean()

        average_charging_abuse = (
            trip_df["charging_abuse"].mean() * 100
        )

        safe_windows = (
            trip_df["driving_behavior"]
            .eq("Safe")
            .sum()
        )

        driving_safety_percentage = (
            safe_windows / len(trip_df) * 100
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Average Battery Health",
                f"{average_health:.2f}%"
            )

        with c2:
            st.metric(
                "Average Charging Abuse",
                f"{average_charging_abuse:.2f}%"
            )

        with c3:
            st.metric(
                "Safe Driving Windows",
                f"{driving_safety_percentage:.1f}%"
            )

        # ========================================================
        # TRIP TIMELINE TABLE
        # ========================================================

        st.markdown("### 🧭 Window-by-Window Trip Timeline")

        timeline_df = trip_df[
            [
                "Window",
                "battery_health",
                "battery_stress_score",
                "battery_stress_level",
                "charging_abuse",
                "driving_behavior",
                "overall_risk",
                "risk_level",
                "dominant_risk",
                "dominant_risk_value"
            ]
        ].copy()

        timeline_df = timeline_df.rename(
            columns={
                "Window": "Window",
                "battery_health": "Battery Health (%)",
                "battery_stress_score": "Battery Stress",
                "battery_stress_level": "Stress Level",
                "charging_abuse": "Charging Abuse",
                "driving_behavior": "Driving Behavior",
                "overall_risk": "Overall Risk",
                "risk_level": "Risk Level",
                "dominant_risk": "Dominant Risk",
                "dominant_risk_value": "Dominant Risk Value"
            }
        )

        timeline_df["Battery Health (%)"] = (
            timeline_df["Battery Health (%)"].round(2)
        )

        timeline_df["Battery Stress"] = (
            timeline_df["Battery Stress"].round(2)
        )

        timeline_df["Charging Abuse"] = (
            timeline_df["Charging Abuse"] * 100
        ).round(2)

        timeline_df["Overall Risk"] = (
            timeline_df["Overall Risk"].round(2)
        )

        timeline_df["Dominant Risk Value"] = (
            timeline_df["Dominant Risk Value"].round(2)
        )

        st.dataframe(
            timeline_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Trip validation results not found."
        )

        st.info(
            "Run validate_real_trip_decision.py first "
            "to generate the trip validation data."
        )
    
    # ========================================================
    # PHASE 6.3 — DOMINANT RISK ANALYSIS
    # ========================================================

    st.divider()

    st.subheader("🎯 Dominant Risk Analysis")

    # Real-trip dominant risk summary
    dominant_trip_risk_key = trip_df["dominant_risk"].mode().iloc[0]
    dominant_trip_risk_value = float(
        trip_df["dominant_risk_value"].mean()
    )

    risk_display_names = {
        "charging_abuse_risk": "Charging Abuse Risk",
        "battery_stress_risk": "Battery Stress Risk",
        "health_degradation_risk": "Health Degradation Risk",
        "driving_behavior_risk": "Driving Behavior Risk",
    }

    dominant_trip_risk_name = risk_display_names.get(
        dominant_trip_risk_key,
        dominant_trip_risk_key.replace("_", " ").title(),
    )

    d1, d2 = st.columns(2)

    with d1:
        with st.container(border=True):
            st.markdown(
                '<div class="small-label">Dominant Risk Factor</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="big-value" style="font-size:1.55rem;">'
                f'{dominant_trip_risk_name}'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Most frequently identified risk across the validated trip"
            )

    with d2:
        with st.container(border=True):
            st.markdown(
                '<div class="small-label">Dominant Risk Signal</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="big-value">'
                f'{dominant_trip_risk_value:.2f}'
                f'<span style="font-size:14px;">/100</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Average signal across validated trip windows"
            )

    # --------------------------------------------------------
    # DOMINANT RISK TREND
    # --------------------------------------------------------

    st.markdown("### 📊 Dominant Risk Signal Across Trip")

    dominant_risk_fig = px.line(
        trip_df,
        x="Window",
        y="dominant_risk_value",
        markers=True,
        title="Dominant Risk Signal Across Trip Windows",
        labels={
            "Window": "Trip Window",
            "dominant_risk_value": "Risk Signal",
        },
    )

    dominant_risk_fig.update_layout(
        xaxis=dict(dtick=1),
        yaxis=dict(
            range=[
                0,
                max(
                    100,
                    float(trip_df["dominant_risk_value"].max()) + 10,
                ),
            ]
        ),
        height=400,
    )

    st.plotly_chart(
        dominant_risk_fig,
        width="stretch",
    )

    # --------------------------------------------------------
    # RISK LEVEL DISTRIBUTION
    # --------------------------------------------------------

    st.markdown("### 🚦 Risk Level Distribution")

    risk_counts = (
        trip_df["risk_level"]
        .value_counts()
        .reindex(
            ["Low", "Moderate", "High"],
            fill_value=0,
        )
        .reset_index()
    )

    risk_counts.columns = [
        "Risk Level",
        "Windows",
    ]

    risk_level_fig = px.bar(
        risk_counts,
        x="Risk Level",
        y="Windows",
        title="Risk Level Distribution Across Trip",
        labels={
            "Windows": "Number of Windows",
        },
    )

    risk_level_fig.update_layout(
        height=350,
    )

    st.plotly_chart(
        risk_level_fig,
        width="stretch",
    )

    # --------------------------------------------------------
    # DECISION EXPLANATION
    # --------------------------------------------------------

    st.markdown("### 💡 Decision Explanation")

    if dominant_trip_risk_key == "charging_abuse_risk":
        st.info(
            "Charging abuse is the dominant risk identified across "
            "the validated trip windows. The decision engine recommends "
            "reducing unnecessary frequent fast-charging sessions."
        )

    elif dominant_trip_risk_key == "battery_stress_risk":
        st.warning(
            "Battery operating stress is the dominant risk factor. "
            "Reducing excessive battery load is recommended."
        )

    elif dominant_trip_risk_key == "driving_behavior_risk":
        st.warning(
            "Driving behavior is the dominant risk factor. "
            "Smoother driving is recommended."
        )

    elif dominant_trip_risk_key == "health_degradation_risk":
        st.warning(
            "Battery health degradation is the dominant risk factor. "
            "Battery usage and charging conditions should be reviewed."
        )

    else:
        st.info(
            f"The dominant risk factor is {dominant_trip_risk_name}."
        )


    # ========================================================
    # DOMINANT RISK
    # ========================================================

    dominant_name_map = {
        "battery_stress_risk": "Battery Operating Stress",
        "health_degradation_risk": "Battery Health Degradation",
        "charging_abuse_risk": "Charging Behavior",
        "driving_behavior_risk": "Driving Behavior",
    }

    dominant_risk_key = xai_result.get(
        "dominant_risk",
        assessment.get("dominant_risk_factor", "Unknown"),
    )

    dominant_risk_name = dominant_name_map.get(
        dominant_risk_key,
        dominant_risk_key,
    )

    dominant_risk_value = float(
        xai_result.get(
            "dominant_risk_value",
            assessment.get("dominant_risk_value", 0),
        )
    )

    st.markdown(
        '<div class="section-title">⚠ Dominant Risk Factor</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader(dominant_risk_name)
        st.metric(
            "Risk Signal",
            f"{dominant_risk_value:.1f}/100",
        )


    # ========================================================
    # MODEL INTELLIGENCE
    # ========================================================

    st.header("Multi-Model Intelligence")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Stress Classification",
            predictions["battery_stress_level"],
        )

    with c2:
        st.metric(
            "Driving Behavior",
            predictions["driving_behavior"],
        )

    with c3:
        st.metric(
            "Charging Abuse",
            f"{predictions['charging_abuse']:.3f}",
        )


    # ========================================================
    # RANKED RISKS
    # ========================================================

    st.subheader("Ranked Risk Factors")

    for risk in result["ranked_risks"]:

        value = float(risk["value"])

        r1, r2 = st.columns([4, 1])

        with r1:
            st.markdown(
                f"**#{risk['rank']} {risk['name']}**"
            )
            st.progress(
                min(max(value / 100, 0.0), 1.0)
            )

        with r2:
            st.metric(
                "Risk",
                f"{value:.1f}/100",
            )


    # ========================================================
    # EXPLAINABLE AI
    # ========================================================

    st.divider()

    st.header("Why Did the System Flag This Risk?")

    st.markdown(
        """
        The explanation below connects the dominant risk with
        the operating features that the decision engine considers
        influential.
        """
    )

    xai_features = xai_result.get("features", [])

    if xai_features:

        for feature in xai_features:

            display_name = feature.get(
                "display_name",
                feature.get("feature", "Unknown Feature"),
            )

            influence = float(
                feature.get("influence", 0)
            )

            direction = feature.get(
                "direction",
                "unknown",
            )

            unit = feature.get(
                "unit",
                "",
            )

            feature_col1, feature_col2 = st.columns([4, 1])

            with feature_col1:

                st.markdown(
                    f"**{display_name}**"
                )

                st.progress(
                    min(abs(influence), 1.0)
                )

                if direction == "positive":
                    st.caption(
                        "Positive model relationship — higher feature contribution "
                        "increases the modeled risk signal."
                    )

                elif direction == "negative":
                    st.caption(
                        "Negative model relationship — interpretation depends on "
                        "the direction of the simulated change."
                    )

                else:
                    st.caption(
                        f"Model influence: {influence:.4f}"
                    )

            with feature_col2:

                st.metric(
                    "Influence",
                    f"{influence:.4f}",
                )

    else:

        st.info(
            "No feature-level explanation was returned by the decision engine."
        )


    # ========================================================
    # CORRECTIVE RECOMMENDATIONS
    # ========================================================

    st.markdown(
        '<div class="section-title">🛠️ Corrective Recommendations</div>',
        unsafe_allow_html=True,
    )

    recommendations = result.get(
        "recommendations",
        [],
    )

    if recommendations:

        for index, recommendation in enumerate(
            recommendations,
            start=1,
        ):

            action = recommendation.get(
                "action",
                "Review the identified risk.",
            )

            domain = recommendation.get(
                "domain",
                "EV Operation",
            )

            priority = recommendation.get(
                "priority",
                "Normal",
            )

            reason = recommendation.get(
                "reason",
                "",
            )

            # Native Streamlit container:
            # no raw HTML block is used here.
            with st.container(border=True):

                st.markdown(
                    f"**RECOMMENDATION {index}  •  PRIORITY {priority}**"
                )

                st.markdown(
                    f"### {action}"
                )

                st.caption(
                    f"Domain: {domain}"
                )

                if reason:
                    st.caption(
                        f"Reason: {reason}"
                    )

    else:

        st.success(
            "No elevated modeled risk requiring corrective action "
            "was identified."
        )


    # ========================================================
    # INTERVENTION OPTIMIZATION
    # ========================================================

    st.header("What-If Intervention Analysis")

    best = optimization.get(
        "best_intervention"
    )


    # ========================================================
    # BEST MEANINGFUL INTERVENTION
    # ========================================================

    if best is not None:

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Current Risk",
                f"{best['baseline_risk']:.1f}",
            )

        with c2:
            st.metric(
                "After Intervention",
                f"{best['new_risk']:.1f}",
                delta=f"-{best['risk_reduction']:.1f}",
            )

        with c3:
            st.metric(
                "Modeled Improvement",
                f"{best['reduction_percent']:.1f}%",
            )

        st.success(
            "Best modeled intervention: "
            f"**{best['strategy']}**"
        )


        # ----------------------------------------------------
        # PROPOSED CHANGES
        # ----------------------------------------------------

        st.subheader("Proposed Changes")

        for change in best["applied_changes"]:

            st.write(
                f"**{change['feature']}**: "
                f"{change['old_value']} → "
                f"{change['new_value']}"
            )


        # ====================================================
        # XAI → INTERVENTION EVIDENCE BRIDGE
        # ====================================================

        st.divider()

        st.header("Decision Evidence")

        st.markdown(
            """
            This section connects the model explanation with the
            selected corrective intervention and its simulated impact.
            """
        )

        xai_features = {
            feature["feature"]: feature
            for feature in xai_result.get("features", [])
            if "feature" in feature
        }

        intervention_changes = {
            change["feature"]: change
            for change in best.get("applied_changes", [])
            if "feature" in change
        }

        matched_features = []

        for feature_name in xai_features:

            if feature_name in intervention_changes:

                matched_features.append(
                    {
                        "xai": xai_features[feature_name],
                        "change": intervention_changes[feature_name],
                    }
                )


        # ----------------------------------------------------
        # WHY THIS INTERVENTION?
        # ----------------------------------------------------

        st.subheader(
            "Why This Intervention Was Selected"
        )

        if matched_features:

            st.write(
                "The selected intervention directly modifies "
                "features that are also influential in the "
                "dominant-risk model."
            )

            for item in matched_features:

                feature = item["xai"]
                change = item["change"]

                st.markdown(
                    f"""
                    **{feature['display_name']}**

                    Model influence magnitude:  
                    `{feature['influence']:.4f}`

                    Current value:  
                    `{change['old_value']:.2f} {feature['unit']}`

                    Simulated value:  
                    `{change['new_value']:.2f} {feature['unit']}`
                    """
                )

                if feature["direction"] == "positive":

                    st.caption(
                        "The model has a positive relationship "
                        "with this feature. The intervention "
                        "reduces its value."
                    )

                elif feature["direction"] == "negative":

                    st.caption(
                        "The model has a negative relationship "
                        "with this feature. Interpretation should "
                        "consider the direction of the simulated change."
                    )

        else:

            st.info(
                "The selected intervention does not directly "
                "modify one of the currently displayed top "
                "model-level features."
            )


        # ----------------------------------------------------
        # HUMAN-READABLE DOMINANT RISK
        # ----------------------------------------------------

        dominant_name_map = {
            "battery_stress_risk": "Battery Operating Stress",
            "health_degradation_risk": "Battery Health Degradation",
            "charging_abuse_risk": "Charging Behavior",
            "driving_behavior_risk": "Driving Behavior",
        }

        dominant_risk_key = xai_result.get(
            "dominant_risk",
            "Unknown",
        )

        dominant_name = dominant_name_map.get(
            dominant_risk_key,
            dominant_risk_key,
        )


        # ----------------------------------------------------
        # MODELED DECISION CHAIN
        # ----------------------------------------------------

        st.subheader(
            "Modeled Decision Chain"
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Risk Before",
                f"{best['baseline_risk']:.1f}/100",
            )

        with c2:
            st.metric(
                "Risk After",
                f"{best['new_risk']:.1f}/100",
            )

        with c3:
            st.metric(
                "Relative Improvement",
                f"{best['reduction_percent']:.1f}%",
            )

        with st.container(border=True):

            st.markdown("### Decision Path")

            st.write(
                f"**Dominant risk →** {dominant_name}"
            )

            st.write(
                "**Model explanation →** influential operating "
                "features identified"
            )

            st.write(
                f"**Selected intervention →** {best['strategy']}"
            )

            st.write(
                f"**Simulated outcome →** risk changes from "
                f"**{best['baseline_risk']:.1f}** to "
                f"**{best['new_risk']:.1f}**"
            )

        st.caption(
            "The intervention result is a model-based "
            "counterfactual simulation. It demonstrates the "
            "predicted response of the decision pipeline and "
            "does not represent a guaranteed physical outcome."
        )


    # ========================================================
    # NO MEANINGFUL INTERVENTION
    # ========================================================

    else:

        st.info(
            """
            No meaningful corrective intervention was identified
            for the current EV condition.

            The evaluated interventions did not reduce the modeled
            overall risk by at least 1 risk point.

            Continue monitoring the vehicle condition and maintain
            normal operating practices.
            """
        )


    # ========================================================
    # ALL INTERVENTIONS
    # ========================================================

    st.subheader(
        "Intervention Comparison"
    )

    intervention_table = []

    for intervention in optimization.get(
        "interventions",
        [],
    ):

        intervention_table.append(
            {
                "Strategy":
                    intervention["strategy"],

                "New Risk":
                    round(
                        intervention["new_risk"],
                        2,
                    ),

                "Risk Reduction":
                    round(
                        intervention["risk_reduction"],
                        2,
                    ),

                "Improvement (%)":
                    round(
                        intervention["reduction_percent"],
                        2,
                    ),

                "Resulting Level":
                    intervention["risk_level"],
            }
        )

    st.dataframe(
        intervention_table,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Intervention results represent modeled "
        "counterfactual scenarios and should not be "
        "interpreted as guaranteed physical outcomes."
    )
else:

    st.info(
        "Enter the EV operating profile above and click "
        "**Analyze EV Condition** to generate the decision analysis."
    )
