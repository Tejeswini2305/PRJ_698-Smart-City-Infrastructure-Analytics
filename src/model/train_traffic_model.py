import polars as pl
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import numpy as np


# ============================================================
# TRAFFIC PREDICTION MODEL TRAINING
# ============================================================

DATA_PATH = r"C:\PRJ_698_DATA\traffic\processed\traffic_prediction.csv"
MODEL_DIR = r"C:\PRJ_698\models"
MODEL_PATH = os.path.join(MODEL_DIR, "traffic_random_forest.pkl")


print("=" * 60)
print("TRAFFIC PREDICTION MODEL TRAINING")
print("=" * 60)


# ------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------

df = pl.read_csv(
    DATA_PATH,
    try_parse_dates=True
)

print("\nDataset loaded!")
print("Rows:", df.height)
print("Columns:", df.columns)


# ------------------------------------------------------------
# 2. Convert to pandas
# ------------------------------------------------------------

data = df.to_pandas()


# ------------------------------------------------------------
# 3. Select features
# ------------------------------------------------------------

features = [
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

target = "Vehicles"


X = data[features]
y = data[target]


print("\nFeatures used:")
for feature in features:
    print("-", feature)

print("\nTarget:", target)


# ------------------------------------------------------------
# 4. Train/Test Split
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ------------------------------------------------------------
# 5. Create Random Forest model
# ------------------------------------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)


# ------------------------------------------------------------
# 6. Train model
# ------------------------------------------------------------

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ------------------------------------------------------------
# 7. Predictions
# ------------------------------------------------------------

predictions = model.predict(X_test)


# ------------------------------------------------------------
# 8. Evaluation
# ------------------------------------------------------------

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)


print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")


# ------------------------------------------------------------
# 9. Save model
# ------------------------------------------------------------

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nModel saved to:")
print(MODEL_PATH)

print("\n" + "=" * 60)
print("TRAFFIC MODEL TRAINING COMPLETED")
print("=" * 60)