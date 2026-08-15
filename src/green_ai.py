# ============================================================
# GREEN AI RESOURCE MEASUREMENT
# EV BATTERY INTELLIGENCE PLATFORM
# ============================================================
#
# Purpose:
# Measure the computational resources used by the ML
# decision engine during inference.
#
# Metrics:
#   1. Inference time
#   2. CPU usage
#   3. Memory usage
#   4. Estimated power
#   5. Estimated energy
#   6. Estimated carbon emission
#   7. Energy per prediction
#   8. Green AI efficiency score
#
# IMPORTANT:
# Energy and carbon values are SOFTWARE-LEVEL ESTIMATES.
# They are not direct hardware power-meter measurements.
#
# ============================================================


import os
import time

import psutil


# ============================================================
# PROCESS INITIALIZATION
# ============================================================

_PROCESS = psutil.Process(os.getpid())


# ============================================================
# START GREEN AI MEASUREMENT
# ============================================================

def start_measurement():
    """
    Start measuring computational resources.

    Returns
    -------
    dict
        Measurement state required by end_measurement().
    """

    # Prime CPU measurement.
    _PROCESS.cpu_percent(None)

    # Memory before inference.
    memory_before_mb = (
        _PROCESS.memory_info().rss
        / (1024 * 1024)
    )

    # High-resolution timer.
    start_time = time.perf_counter()

    return {
        "start_time": start_time,
        "memory_before_mb": memory_before_mb
    }


# ============================================================
# END GREEN AI MEASUREMENT
# ============================================================

def end_measurement(
    measurement,
    predictions_count=1
):
    """
    Stop measurement and calculate Green AI metrics.

    Parameters
    ----------
    measurement : dict
        Object returned by start_measurement().

    predictions_count : int
        Number of predictions performed during the
        measured operation.

    Returns
    -------
    dict
        Green AI resource metrics.
    """

    # --------------------------------------------------------
    # INFERENCE TIME
    # --------------------------------------------------------

    end_time = time.perf_counter()

    inference_time_seconds = (
        end_time
        - measurement["start_time"]
    )


    # --------------------------------------------------------
    # CPU USAGE
    # --------------------------------------------------------

    cpu_usage_percent = (
        _PROCESS.cpu_percent(None)
    )


    # --------------------------------------------------------
    # MEMORY USAGE
    # --------------------------------------------------------

    memory_after_mb = (
        _PROCESS.memory_info().rss
        / (1024 * 1024)
    )

    memory_before_mb = (
        measurement["memory_before_mb"]
    )

    memory_delta_mb = (
        memory_after_mb
        - memory_before_mb
    )


    # --------------------------------------------------------
    # PREDICTION COUNT
    # --------------------------------------------------------

    predictions_count = max(
        int(predictions_count),
        1
    )


    # ========================================================
    # ENERGY ESTIMATION
    # ========================================================
    #
    # This project does not currently use a physical
    # power meter.
    #
    # Therefore we estimate power using a configurable
    # software assumption.
    #
    # Reference assumed system power:
    # 65 Watts
    #
    # CPU utilization is used to scale the estimate.
    #
    # This should be clearly described as an estimate
    # during project presentation.
    # ========================================================

    BASE_SYSTEM_POWER_WATTS = 65.0

    effective_cpu_usage = max(
        cpu_usage_percent,
        1.0
    )

    estimated_power_watts = (
        BASE_SYSTEM_POWER_WATTS
        * effective_cpu_usage
        / 100.0
    )


    # --------------------------------------------------------
    # ENERGY
    # --------------------------------------------------------
    #
    # Energy (Wh) =
    # Power (W) × Time (hours)
    #
    # --------------------------------------------------------

    elapsed_hours = (
        inference_time_seconds
        / 3600.0
    )

    estimated_energy_wh = (
        estimated_power_watts
        * elapsed_hours
    )


    # --------------------------------------------------------
    # ENERGY PER PREDICTION
    # --------------------------------------------------------

    energy_per_prediction_wh = (
        estimated_energy_wh
        / predictions_count
    )


    # ========================================================
    # CARBON ESTIMATION
    # ========================================================
    #
    # Carbon estimate:
    #
    # kWh × carbon intensity (g CO2/kWh)
    #
    # The value below is a configurable prototype
    # assumption rather than a live grid measurement.
    # ========================================================

    CARBON_INTENSITY_G_PER_KWH = 442.0

    estimated_carbon_g = (
        estimated_energy_wh
        / 1000.0
        * CARBON_INTENSITY_G_PER_KWH
    )


    # --------------------------------------------------------
    # CARBON PER PREDICTION
    # --------------------------------------------------------

    carbon_per_prediction_g = (
        estimated_carbon_g
        / predictions_count
    )


    # ========================================================
    # RETURN METRICS
    # ========================================================

    return {

        # ----------------------------------------------------
        # Execution
        # ----------------------------------------------------

        "inference_time_seconds":
            float(
                inference_time_seconds
            ),

        "predictions_count":
            int(
                predictions_count
            ),


        # ----------------------------------------------------
        # CPU
        # ----------------------------------------------------

        "cpu_usage_percent":
            float(
                cpu_usage_percent
            ),


        # ----------------------------------------------------
        # Memory
        # ----------------------------------------------------

        "memory_before_mb":
            float(
                memory_before_mb
            ),

        "memory_after_mb":
            float(
                memory_after_mb
            ),

        "memory_delta_mb":
            float(
                memory_delta_mb
            ),


        # ----------------------------------------------------
        # Power
        # ----------------------------------------------------

        "estimated_power_watts":
            float(
                estimated_power_watts
            ),


        # ----------------------------------------------------
        # Energy
        # ----------------------------------------------------

        "estimated_energy_wh":
            float(
                estimated_energy_wh
            ),

        "energy_per_prediction_wh":
            float(
                energy_per_prediction_wh
            ),


        # ----------------------------------------------------
        # Carbon
        # ----------------------------------------------------

        "estimated_carbon_g":
            float(
                estimated_carbon_g
            ),

        "carbon_per_prediction_g":
            float(
                carbon_per_prediction_g
            ),

        "carbon_intensity_g_per_kwh":
            float(
                CARBON_INTENSITY_G_PER_KWH
            )
    }


# ============================================================
# GREEN AI EFFICIENCY SCORE
# ============================================================

def calculate_green_ai_score(
    inference_time_seconds,
    energy_per_prediction_wh
):
    """
    Calculate a simple Green AI efficiency score.

    Score range:
        0   = poor computational efficiency
        100 = high computational efficiency

    NOTE:
    This is a project-level comparative metric.
    It is not a standardized industry Green AI score.
    """

    # --------------------------------------------------------
    # TIME SCORE
    # --------------------------------------------------------
    #
    # Lower inference time produces a better score.
    #
    # --------------------------------------------------------

    time_score = (
        100.0
        - (
            float(
                inference_time_seconds
            )
            * 100.0
        )
    )

    time_score = max(
        0.0,
        min(
            time_score,
            100.0
        )
    )


    # --------------------------------------------------------
    # ENERGY SCORE
    # --------------------------------------------------------
    #
    # Lower energy per prediction produces a better score.
    #
    # The scaling factor is intentionally simple and should
    # be treated as a project-specific normalization.
    #
    # --------------------------------------------------------

    energy_score = (
        100.0
        - (
            float(
                energy_per_prediction_wh
            )
            * 100000.0
        )
    )

    energy_score = max(
        0.0,
        min(
            energy_score,
            100.0
        )
    )


    # --------------------------------------------------------
    # FINAL SCORE
    # --------------------------------------------------------

    green_ai_score = (
        (time_score * 0.50)
        +
        (energy_score * 0.50)
    )


    return round(
        min(
            max(
                green_ai_score,
                0.0
            ),
            100.0
        ),
        2
    )


# ============================================================
# COMPLETE GREEN AI MEASUREMENT
# ============================================================

def measure_green_ai(
    function,
    *args,
    predictions_count=1,
    **kwargs
):
    """
    Convenience wrapper for measuring an ML function.

    Example
    -------
    result, metrics = measure_green_ai(
        model.predict,
        X
    )

    Returns
    -------
    result
        Original function output.

    metrics : dict
        Green AI measurements.
    """

    measurement = start_measurement()


    # --------------------------------------------------------
    # Execute target function
    # --------------------------------------------------------

    result = function(
        *args,
        **kwargs
    )


    # --------------------------------------------------------
    # Measure resources
    # --------------------------------------------------------

    metrics = end_measurement(
        measurement,
        predictions_count=predictions_count
    )


    # --------------------------------------------------------
    # Calculate Green AI score
    # --------------------------------------------------------

    metrics["green_ai_score"] = (
        calculate_green_ai_score(
            metrics[
                "inference_time_seconds"
            ],
            metrics[
                "energy_per_prediction_wh"
            ]
        )
    )


    return result, metrics


# ============================================================
# SIMPLE SYSTEM INFORMATION
# ============================================================

def get_system_info():
    """
    Return basic information about the system running
    the ML application.
    """

    return {

        "cpu_count":
            int(
                psutil.cpu_count(
                    logical=True
                )
                or 1
            ),

        "physical_cpu_count":
            int(
                psutil.cpu_count(
                    logical=False
                )
                or 1
            ),

        "total_memory_gb":
            float(
                psutil.virtual_memory().total
                / (
                    1024
                    * 1024
                    * 1024
                )
            )
    }


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("GREEN AI MEASUREMENT TEST")
    print("=" * 60)


    # --------------------------------------------------------
    # System information
    # --------------------------------------------------------

    system_info = get_system_info()

    print("\nSystem Information:")

    for key, value in system_info.items():

        print(
            f"{key}: {value}"
        )


    # --------------------------------------------------------
    # Test measurement
    # --------------------------------------------------------

    measurement = start_measurement()


    # Simulated ML workload.
    total = 0

    for i in range(1000000):

        total += i * i


    metrics = end_measurement(
        measurement,
        predictions_count=1
    )


    # --------------------------------------------------------
    # Green AI score
    # --------------------------------------------------------

    metrics["green_ai_score"] = (
        calculate_green_ai_score(
            metrics[
                "inference_time_seconds"
            ],
            metrics[
                "energy_per_prediction_wh"
            ]
        )
    )


    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print("\nGreen AI Metrics:")

    for key, value in metrics.items():

        print(
            f"{key}: {value}"
        )


    print("\n" + "=" * 60)
    print("GREEN AI TEST COMPLETE")
    print("=" * 60)