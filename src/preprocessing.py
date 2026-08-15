import pandas as pd


def create_battery_health_input(
    temperature,
    charging_cycles,
    fast_charge_ratio,
    discharge_rate,
    vehicle_age,
    internal_resistance,
    driving_stress
):
    """
    Creates the exact input format expected
    by the Battery Health model.
    """

    return pd.DataFrame([{

        "Avg_Temperature_C": temperature,

        "Total_Charging_Cycles": charging_cycles,

        "Fast_Charge_Ratio": fast_charge_ratio,

        "Avg_Discharge_Rate_C": discharge_rate,

        "Vehicle_Age_Months": vehicle_age,

        "Internal_Resistance_Ohm": internal_resistance,

        "driving_stress": driving_stress

    }])


# =====================================================
# DRIVING ABUSE INPUT PREPROCESSING
# =====================================================

def create_driving_abuse_input(
    velocity,
    motor_torque,
    acceleration,
    battery_current,
    battery_voltage,
    throttle
):
    """
    Creates the exact input format expected by
    the Driving Abuse Detection model.
    """

    return pd.DataFrame([{
        "Velocity [km/h]": velocity,
        "Motor Torque [Nm]": motor_torque,
        "Longitudinal Acceleration [m/s^2]": acceleration,
        "Battery Current [A]": battery_current,
        "Battery Voltage [V]": battery_voltage,
        "Throttle [%]": throttle
    }])

# =====================================================
# CHARGING ABUSE INPUT PREPROCESSING
# =====================================================

def create_charging_abuse_input(
    fast_charge_ratio,
    discharge_rate,
    temperature,
    vehicle_age,
    internal_resistance
):
    """
    Creates the exact feature structure expected
    by the Charging Abuse model.
    """

    return pd.DataFrame([{
        "Fast_Charge_Ratio": fast_charge_ratio,
        "Avg_Discharge_Rate_C": discharge_rate,
        "Avg_Temperature_C": temperature,
        "Vehicle_Age_Months": vehicle_age,
        "Internal_Resistance_Ohm": internal_resistance
    }])

# =====================================================
# BATTERY STRESS INPUT PREPROCESSING
# =====================================================

def create_battery_stress_input(
    current_abs_mean,
    battery_current_max,
    battery_voltage_min,
    soc_drop,
    ac_on_fraction
):
    """
    Creates the exact input structure expected by
    the Battery Stress ML pipelines.
    """

    return pd.DataFrame([{

        "current_abs_mean":
            current_abs_mean,

        "Battery Current [A]_max":
            battery_current_max,

        "Battery Voltage [V]_min":
            battery_voltage_min,

        "soc_drop":
            soc_drop,

        "ac_on_fraction":
            ac_on_fraction

    }])

# =====================================================
# RAW TRIP -> BATTERY STRESS WINDOW PREPROCESSING
# =====================================================

BATTERY_STRESS_WINDOW_SIZE = 180  # seconds (3 minutes)

BATTERY_STRESS_FEATURES = [
    "current_abs_mean",
    "Battery Current [A]_max",
    "Battery Voltage [V]_min",
    "soc_drop",
    "ac_on_fraction"
]


def create_battery_stress_windows(
    trip_df,
    window_size=BATTERY_STRESS_WINDOW_SIZE
):
    """
    Convert raw EV trip telemetry into the same
    180-second feature windows used during training
    of the Battery Stress models.

    Required raw columns:
        Time [s]
        Battery Current [A]
        Battery Voltage [V]
        SoC [%]
        AirCon Power [kW]

    Returns
    -------
    pandas.DataFrame
        One row per time window containing the exact
        five features expected by the Battery Stress
        regression and classification pipelines.
    """

    required_columns = [
    "Time [s]",
    "Battery Current [A]",
    "Battery Voltage [V]",
    "SoC [%]",
    "AirCon Power [kW]",
    "Velocity [km/h]",
    "Motor Torque [Nm]",
    "Longitudinal Acceleration [m/s^2]",
    "Throttle [%]"
   ]

    missing_columns = [
        column
        for column in required_columns
        if column not in trip_df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Raw trip data is missing required columns: "
            f"{missing_columns}"
        )

    if trip_df.empty:
       return pd.DataFrame(
        columns=[
            "window_id",
            *BATTERY_STRESS_FEATURES,
            "Velocity [km/h]",
            "Motor Torque [Nm]",
            "Longitudinal Acceleration [m/s^2]",
            "Battery Current [A]",
            "Battery Voltage [V]",
            "Throttle [%]"
        ]
    )
    df = trip_df.copy()

    # -------------------------------------------------
    # Ensure required values are numeric
    # -------------------------------------------------

    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove rows that cannot be used
    df = df.dropna(
        subset=required_columns
    ).copy()

    if df.empty:
     return pd.DataFrame(
        columns=[
            "window_id",
            *BATTERY_STRESS_FEATURES,
            "Velocity [km/h]",
            "Motor Torque [Nm]",
            "Longitudinal Acceleration [m/s^2]",
            "Battery Current [A]",
            "Battery Voltage [V]",
            "Throttle [%]"
        ]
    )

    # -------------------------------------------------
    # Keep chronological ordering
    # -------------------------------------------------

    df = df.sort_values(
        "Time [s]"
    ).reset_index(drop=True)

    # -------------------------------------------------
    # SAME WINDOW DEFINITION USED DURING TRAINING
    # -------------------------------------------------

    df["window_id"] = (
        df["Time [s]"] // window_size
    ).astype(int)

    # -------------------------------------------------
    # Window-level feature extraction
    # -------------------------------------------------

    rows = []

    for window_id, window in df.groupby(
        "window_id",
        sort=True
    ):

        if len(window) < 2:
            continue

        current_abs_mean = (
            window["Battery Current [A]"]
            .abs()
            .mean()
        )

        battery_current_max = (
            window["Battery Current [A]"]
            .max()
        )

        battery_voltage_min = (
            window["Battery Voltage [V]"]
            .min()
        )

        soc_drop = (
            window["SoC [%]"].iloc[0]
            -
            window["SoC [%]"].iloc[-1]
        )

        # -------------------------------------------------
        # Driving telemetry required by Decision Engine
        # -------------------------------------------------

        velocity_kmh = (
            window["Velocity [km/h]"].mean()
        )

        motor_torque_nm = (
            window["Motor Torque [Nm]"].mean()
        )

        longitudinal_acceleration = (
            window["Longitudinal Acceleration [m/s^2]"].mean()
        )

        battery_current = (
            window["Battery Current [A]"].mean()
        )

        battery_voltage = (
            window["Battery Voltage [V]"].mean()
        )

        throttle_percent = (
            window["Throttle [%]"].mean()
        )

        ac_on_fraction = (
            (
                window["AirCon Power [kW]"] > 0
            )
            .mean()
        )
        rows.append({
            # Window identifier
            "window_id": window_id,

            # Battery Stress features
            "current_abs_mean": current_abs_mean,
            "Battery Current [A]_max": battery_current_max,
            "Battery Voltage [V]_min": battery_voltage_min,
            "soc_drop": soc_drop,
            "ac_on_fraction": ac_on_fraction,

            # Driving telemetry
            "Velocity [km/h]": velocity_kmh,
            "Motor Torque [Nm]": motor_torque_nm,
            "Longitudinal Acceleration [m/s^2]":
                longitudinal_acceleration,
            "Battery Current [A]": battery_current,
            "Battery Voltage [V]": battery_voltage,
            "Throttle [%]": throttle_percent
        })

    return pd.DataFrame(
     rows,
     columns=[
        "window_id",
        *BATTERY_STRESS_FEATURES,
        "Velocity [km/h]",
        "Motor Torque [Nm]",
        "Longitudinal Acceleration [m/s^2]",
        "Battery Current [A]",
        "Battery Voltage [V]",
        "Throttle [%]"
     ]
   )  


def get_battery_stress_model_features(
    window_df
):
    """
    Return only the exact feature columns expected
    by the Battery Stress ML pipelines.

    window_id is intentionally excluded.
    """

    missing_columns = [
        column
        for column in BATTERY_STRESS_FEATURES
        if column not in window_df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Battery stress window data is missing "
            f"required features: {missing_columns}"
        )

    return window_df[
        BATTERY_STRESS_FEATURES
    ].copy()