import glob
from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "Measurement Data"
MODEL = BASE / "models" / "stress_classification_pipeline.pkl"
ENCODER = BASE / "models" / "label_encoder.pkl"
FEATURES = ["current_abs_mean","Battery Current [A]_max","Battery Voltage [V]_min","soc_drop","ac_on_fraction"]
WEIGHTS = [0.30,0.25,0.20,0.15,0.10]

print("="*75)
print("BATTERY STRESS CLASSIFIER — EXACT NOTEBOOK VALIDATION")
print("="*75)

model = joblib.load(MODEL)
production_encoder = joblib.load(ENCODER)

files = sorted(DATA.glob("*.csv"))
print("\nMeasurement files:", len(files))
if not files:
    raise FileNotFoundError(DATA)

dfs = []
for f in files:
    d = pd.read_csv(f, sep=";", encoding="latin1")
    d["trip_id"] = f.name
    dfs.append(d)

final_df = pd.concat(dfs, ignore_index=True)
final_df = final_df.rename(columns={"max. SoC [%)":"max. SoC [%]"})
if "Unnamed: 23" in final_df.columns:
    final_df = final_df.drop(columns=["Unnamed: 23"])

drop_cols = [
"Heating Power LIN [W]","Heater Voltage [V]","Heater Current [A]",
"Coolant Temperature Heatercore [°C]","Coolant Temperature Inlet [°C]",
"Requested Coolant Temperature [°C]","Cabin Temperature Sensor [°C]","Heater Signal",
"Heating Power CAN [kW]","Requested Heating Power [W]","Heat Exchanger Temperature [°C]",
"displayed SoC [%]","Ambient Temperature [°C]","Elevation [m]"
]
final_df = final_df.drop(columns=[c for c in drop_cols if c in final_df.columns])

WINDOW_SIZE = 180
final_df["window_id"] = final_df.groupby("trip_id")["Time [s]"].transform(lambda x:(x//WINDOW_SIZE).astype(int))
final_df = final_df.sort_values(["trip_id","Time [s]"])

regen = "Regenerative Braking Signal "
if regen in final_df.columns:
    final_df[regen] = (final_df[regen] > 0).astype(int)

agg_dict = {
"Velocity [km/h]":["mean","max","std"], "Throttle [%]":["mean","max"],
"Motor Torque [Nm]":["mean","max"],
"Longitudinal Acceleration [m/s^2]":["mean","min","max","std"],
"Regenerative Braking Signal ":lambda x:x.mean(),
"Battery Current [A]":["mean","min","max",lambda x:x.abs().mean()],
"Battery Voltage [V]":["mean","min"], "SoC [%]":["first","last"],
"min. SoC [%]":"min","max. SoC [%]":"max",
"Battery Temperature [°C]":["mean","max"],
"max. Battery Temperature [°C]":"max",
"AirCon Power [kW]":["mean",lambda x:(x>0).mean(),"sum"]
}

agg_df = final_df.groupby(["trip_id","window_id"]).agg(agg_dict)
agg_df.columns = ["_".join(c).strip() if isinstance(c,tuple) else c for c in agg_df.columns]
agg_df = agg_df.rename(columns={
"Regenerative Braking Signal _<lambda>":"regen_fraction",
"Battery Current [A]_<lambda_0>":"current_abs_mean",
"AirCon Power [kW]_<lambda_0>":"ac_on_fraction"
})
for c in list(agg_df.columns):
    if "Battery Current [A]_" in c and "lambda" in c: agg_df=agg_df.rename(columns={c:"current_abs_mean"})
    if "AirCon Power [kW]_" in c and "lambda" in c: agg_df=agg_df.rename(columns={c:"ac_on_fraction"})
    if "Regenerative Braking Signal " in c and "lambda" in c: agg_df=agg_df.rename(columns={c:"regen_fraction"})

agg_df["soc_drop"] = agg_df["SoC [%]_first"] - agg_df["SoC [%]_last"]

drop_stress = [
"min. SoC [%]_min","max. SoC [%]_max","Velocity [km/h]_mean","Velocity [km/h]_max","Velocity [km/h]_std",
"Throttle [%]_mean","Throttle [%]_max","Motor Torque [Nm]_mean","Motor Torque [Nm]_max",
"Longitudinal Acceleration [m/s^2]_mean","Longitudinal Acceleration [m/s^2]_min",
"Longitudinal Acceleration [m/s^2]_max","Longitudinal Acceleration [m/s^2]_std","regen_fraction",
"Battery Current [A]_mean","Battery Current [A]_min","SoC [%]_first","SoC [%]_last",
"Battery Temperature [°C]_mean","Battery Temperature [°C]_max","max. Battery Temperature [°C]_max",
"AirCon Power [kW]_mean","AirCon Power [kW]_sum"
]
agg_df = agg_df.drop(columns=[c for c in drop_stress if c in agg_df.columns])

missing=[c for c in FEATURES if c not in agg_df.columns]
if missing: raise ValueError(f"Missing stress features: {missing}")

scaler=MinMaxScaler()
xn=scaler.fit_transform(agg_df[FEATURES])
agg_df["battery_stress_score"]=(WEIGHTS[0]*xn[:,0]+WEIGHTS[1]*xn[:,1]+WEIGHTS[2]*(1-xn[:,2])+WEIGHTS[3]*xn[:,3]+WEIGHTS[4]*xn[:,4])*100

low=agg_df["battery_stress_score"].quantile(.33)
high=agg_df["battery_stress_score"].quantile(.66)
agg_df["stress_level"]=agg_df["battery_stress_score"].apply(lambda s:"Low Stress" if s<=low else ("Moderate Stress" if s<=high else "High Stress"))

X=agg_df[FEATURES]
y=agg_df["stress_level"]
enc=LabelEncoder()
y_encoded=enc.fit_transform(y)

X_train,X_test,y_train,y_test=train_test_split(X,y_encoded,test_size=.2,random_state=42,stratify=y_encoded)
pred=model.predict(X_test)

metrics={
"accuracy":accuracy_score(y_test,pred),
"precision":precision_score(y_test,pred,average="weighted",zero_division=0),
"recall":recall_score(y_test,pred,average="weighted",zero_division=0),
"f1":f1_score(y_test,pred,average="weighted",zero_division=0)
}

print("\nAggregated windows:",len(agg_df))
print("Stress thresholds:",round(low,6),round(high,6))
print("Classes:",enc.classes_)
print("Train samples:",len(X_train)," Test samples:",len(X_test))
print("\nRESULTS")
for k,v in metrics.items(): print(f"{k.capitalize():10}: {v:.6f} ({v*100:.2f}%)")
print("\nConfusion Matrix")
print(confusion_matrix(y_test,pred))
print("\nClassification Report")
print(classification_report(y_test,pred,target_names=enc.classes_,zero_division=0))

expected={"accuracy":.945455,"precision":.946299,"recall":.945455,"f1":.945412}
print("\nCOMPARISON WITH NOTEBOOK")
for k,v in expected.items(): print(f"{k.capitalize():10}: expected={v:.6f} actual={metrics[k]:.6f} difference={metrics[k]-v:+.6f}")
print("Samples    : expected=55 actual=",len(y_test))
print("\nValidation complete.")
