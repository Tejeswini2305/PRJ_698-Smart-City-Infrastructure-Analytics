import polars as pl
from pathlib import Path


# ==============================
# PATHS
# ==============================

input_file = Path(
    r"C:\PRJ_698_DATA\traffic\processed\traffic_features.csv"
)

output_file = Path(
    r"C:\PRJ_698_DATA\traffic\processed\traffic_prediction.csv"
)


# ==============================
# LOAD DATA
# ==============================

df = pl.read_csv(
    input_file,
    try_parse_dates=True
)


# ==============================
# SORT BY JUNCTION AND TIME
# ==============================

df = df.sort(["Junction", "DateTime"])


# ==============================
# CREATE LAG FEATURES
# ==============================

df = df.with_columns([
    pl.col("Vehicles")
    .shift(1)
    .over("Junction")
    .alias("PreviousHourVehicles"),

    pl.col("Vehicles")
    .shift(2)
    .over("Junction")
    .alias("TwoHoursAgoVehicles"),

    pl.col("Vehicles")
    .shift(24)
    .over("Junction")
    .alias("SameHourPreviousDay")
])


# ==============================
# CREATE TARGET
# ==============================

df = df.with_columns(
    pl.col("Vehicles")
    .shift(-1)
    .over("Junction")
    .alias("NextHourVehicles")
)


# ==============================
# REMOVE ROWS WITH MISSING LAGS
# ==============================

df = df.drop_nulls([
    "PreviousHourVehicles",
    "TwoHoursAgoVehicles",
    "SameHourPreviousDay",
    "NextHourVehicles"
])


# ==============================
# SAVE
# ==============================

df.write_csv(output_file)


# ==============================
# DISPLAY INFORMATION
# ==============================

print("=" * 60)
print("TRAFFIC PREDICTION DATA PREPARATION COMPLETED")
print("=" * 60)

print("Rows:", df.height)
print("Columns:", df.columns)

print("\nSample:")
print(df.head(10))

print("\nSaved to:")
print(output_file)