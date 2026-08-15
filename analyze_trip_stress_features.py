from pathlib import Path
import pandas as pd


DATA_DIR = Path("data") / "Measurement Data"

trip_results = []


for path in sorted(DATA_DIR.glob("*.csv")):

    try:

        df = pd.read_csv(
            path,
            sep=";",
            encoding="cp1252"
        )

        required = [
            "Battery Current [A]",
            "Battery Voltage [V]",
            "SoC [%]",
            "AirCon Power [kW]"
        ]

        missing = [
            col
            for col in required
            if col not in df.columns
        ]

        if missing:

            print(
                f"SKIPPED {path.name}: "
                f"missing {missing}"
            )

            continue


        current_abs_mean = (
            df["Battery Current [A]"]
            .abs()
            .mean()
        )

        current_max = (
            df["Battery Current [A]"]
            .max()
        )

        voltage_min = (
            df["Battery Voltage [V]"]
            .min()
        )

        soc_drop = (
            df["SoC [%]"].iloc[0]
            -
            df["SoC [%]"].iloc[-1]
        )

        ac_on_fraction = (
            df["AirCon Power [kW]"] > 0
        ).mean()


        trip_results.append(
            {
                "trip": path.name,

                "current_abs_mean":
                    current_abs_mean,

                "Battery Current [A]_max":
                    current_max,

                "Battery Voltage [V]_min":
                    voltage_min,

                "soc_drop":
                    soc_drop,

                "ac_on_fraction":
                    ac_on_fraction
            }
        )


    except Exception as error:

        print(
            f"ERROR {path.name}: "
            f"{type(error).__name__}: {error}"
        )


results = pd.DataFrame(
    trip_results
)


print("\n" + "=" * 80)
print("TRIP-LEVEL BATTERY STRESS FEATURES")
print("=" * 80)

print(
    results.round(4).to_string(
        index=False
    )
)


print("\n" + "=" * 80)
print("BATTERY STRESS FEATURE DISTRIBUTION")
print("=" * 80)

features = [
    "current_abs_mean",
    "Battery Current [A]_max",
    "Battery Voltage [V]_min",
    "soc_drop",
    "ac_on_fraction"
]

print(
    results[
        features
    ].describe(
        percentiles=[
            .10,
            .25,
            .50,
            .75,
            .90
        ]
    ).round(4).to_string()
)


print("\nTrips successfully processed:", len(results))