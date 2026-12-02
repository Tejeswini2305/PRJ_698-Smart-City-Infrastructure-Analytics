import polars as pl
import joblib
from pathlib import Path


# ============================================================
# TRAFFIC PREDICTION
# ============================================================

print("=" * 60)
print("TRAFFIC PREDICTION")
print("=" * 60)


# Paths
DATA_PATH = Path(r"C:\PRJ_698_DATA\traffic\processed\traffic_prediction.csv")
MODEL_PATH = Path(r"C:\PRJ_698\models\traffic_random_forest.pkl")
OUTPUT_PATH = Path(r"C:\PRJ_698_DATA\traffic\predictions")


# Create output folder
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------

df = pl.read_csv(
    DATA_PATH,
    try_parse_dates=True
)

print()
print("Dataset loaded!")
print("Rows:", df.height)


# ------------------------------------------------------------
# Load trained model
# ------------------------------------------------------------

model = joblib.load(MODEL_PATH)

print("Traffic model loaded successfully!")


# ------------------------------------------------------------
# Features used during training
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


# ------------------------------------------------------------
# Prepare input
# ------------------------------------------------------------

X = df.select(features).to_pandas()


# ------------------------------------------------------------
# Generate predictions
# ------------------------------------------------------------

predictions = model.predict(X)


# ------------------------------------------------------------
# Add predictions to dataset
# ------------------------------------------------------------

result = df.with_columns(
    pl.Series(
        "PredictedVehicles",
        predictions
    )
)


# ------------------------------------------------------------
# Calculate prediction error
# ------------------------------------------------------------

result = result.with_columns(
    (
        (pl.col("Vehicles") - pl.col("PredictedVehicles"))
        .abs()
    ).alias("PredictionError")
)


# ------------------------------------------------------------
# Save predictions
# ------------------------------------------------------------

output_file = OUTPUT_PATH / "traffic_predictions.csv"

result.write_csv(output_file)


# ------------------------------------------------------------
# Display sample
# ------------------------------------------------------------

print()
print("Sample predictions:")

print(
    result.select(
        [
            "DateTime",
            "Junction",
            "Vehicles",
            "PredictedVehicles",
            "PredictionError"
        ]
    ).head(10)
)


print()
print("=" * 60)
print("TRAFFIC PREDICTION COMPLETED")
print("=" * 60)

print()
print("Prediction file saved to:")
print(output_file)