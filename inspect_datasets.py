from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"


files = [
    DATA_DIR / "ev_battery_degradation_v1.csv",
    DATA_DIR / "ev_charging_patterns.csv",
    DATA_DIR / "TripA01.csv",
    DATA_DIR / "TripA01_HARSH_EVENTS.csv",
    DATA_DIR / "Measurement Data" / "TripA01 (1).csv",
]


print("=" * 80)
print("EV PROJECT DATASET INSPECTION")
print("=" * 80)


for path in files:

    print("\n\n" + "=" * 80)
    print("FILE:", path.name)
    print("=" * 80)

    if not path.exists():

        print("❌ FILE NOT FOUND")
        continue

    try:

        df = pd.read_csv(path)

        print("\nShape:")
        print(df.shape)

        print("\nColumns:")

        for index, column in enumerate(
            df.columns,
            start=1
        ):
            print(
                f"{index}. {column}"
            )

        print("\nData types:")
        print(df.dtypes)

        print("\nMissing values:")
        missing = df.isna().sum()

        missing = missing[
            missing > 0
        ]

        if len(missing) == 0:
            print("No missing values")
        else:
            print(missing)

        print("\nFirst 3 rows:")
        print(
            df.head(3).to_string()
        )

    except Exception as error:

        print("❌ Could not read dataset")
        print(
            type(error).__name__,
            error
        )


print("\n\n" + "=" * 80)
print("DATASET INSPECTION COMPLETE")
print("=" * 80)