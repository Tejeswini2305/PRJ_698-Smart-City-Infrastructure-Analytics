
import polars as pl
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from pathlib import Path


# ============================================================
# CHRONOLOGICAL TRAFFIC MODEL EVALUATION
# Keeps the existing trained model untouched
# ============================================================

DATA_PATH = Path(
    r"C:\PRJ_698_DATA\traffic\processed\traffic_prediction.csv"
)

OUTPUT_PATH = Path(
    r"C:\PRJ_698_DATA\traffic\predictions\traffic_chronological_test.csv"
)

FEATURES = [
    "Junction",
    "Hour",
    "DayOfWeek",
    "Month",
    "IsWeekend",
    "IsPeakHour",
    "PreviousHourVehicles",
    "TwoHoursAgoVehicles",
    "SameHourPreviousDay"
]

TARGET = "Vehicles"


# 1. Load and sort the data

print("=" * 60)
print("CHRONOLOGICAL TRAFFIC MODEL EVALUATION")
print("=" * 60)

df = pl.read_csv(DATA_PATH, try_parse_dates=True)
data = df.to_pandas()

data = data.sort_values(["DateTime", "Junction"]).reset_index(drop=True)


# 2. Find the chronological 80/20 cutoff

unique_dates = sorted(data["DateTime"].unique())

cutoff_index = int(len(unique_dates) * 0.8)
cutoff_date = unique_dates[cutoff_index]

train_data = data[data["DateTime"] < cutoff_date].copy()
test_data = data[data["DateTime"] >= cutoff_date].copy()

X_train = train_data[FEATURES]
y_train = train_data[TARGET]

X_test = test_data[FEATURES]
y_test = test_data[TARGET]

print("\nTraining ends before:", cutoff_date)
print("Training rows:", len(train_data))
print("Testing rows:", len(test_data))
print("Test starts:", test_data["DateTime"].min())
print("Test ends:", test_data["DateTime"].max())


# 3. Train a fresh evaluation model

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

print("\nTraining evaluation model...")
model.fit(X_train, y_train)


# 4. Predict the later period

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)


# 5. Display evaluation metrics

print("\n" + "=" * 60)
print("CHRONOLOGICAL TEST RESULTS")
print("=" * 60)

print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")


# 6. Save test predictions separately

results = test_data[
    ["DateTime", "Junction", TARGET]
].copy()

results["PredictedVehicles"] = predictions
results["PredictionError"] = (
    results[TARGET] - results["PredictedVehicles"]
).abs()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT_PATH, index=False)

print("\nTest predictions saved to:")
print(OUTPUT_PATH)

print("\nExisting model file was not changed.")
print("=" * 60)
