import polars as pl
import os

INPUT_FILE = r"C:\PRJ_698_DATA\traffic\traffic.csv"
OUTPUT_DIR = r"C:\PRJ_698_DATA\traffic\processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 50)
print("TRAFFIC DATA PREPROCESSING")
print("=" * 50)

# Load data
df = pl.read_csv(INPUT_FILE)

print("\nOriginal shape:", df.shape)
print("\nColumns:", df.columns)

# Convert DateTime
df = df.with_columns(
    pl.col("DateTime").str.to_datetime().alias("DateTime")
)

# Sort by junction and time
df = df.sort(["Junction", "DateTime"])

# Create useful time features
df = df.with_columns([
    pl.col("DateTime").dt.year().alias("Year"),
    pl.col("DateTime").dt.month().alias("Month"),
    pl.col("DateTime").dt.day().alias("Day"),
    pl.col("DateTime").dt.hour().alias("Hour"),
    pl.col("DateTime").dt.weekday().alias("DayOfWeek")
])

# Weekend indicator
df = df.with_columns(
    (pl.col("DayOfWeek") >= 6).cast(pl.Int8).alias("IsWeekend")
)

# Traffic level
df = df.with_columns(
    pl.when(pl.col("Vehicles") < 20)
    .then(pl.lit("Low"))
    .when(pl.col("Vehicles") < 50)
    .then(pl.lit("Medium"))
    .otherwise(pl.lit("High"))
    .alias("TrafficLevel")
)

# Save processed data
output_file = os.path.join(OUTPUT_DIR, "traffic_processed.csv")

df.write_csv(output_file)

print("\nProcessed shape:", df.shape)
print("\nJunction counts:")
print(df.group_by("Junction").len().sort("Junction"))

print("\nTraffic level counts:")
print(df.group_by("TrafficLevel").len().sort("TrafficLevel"))

print("\nProcessed file saved to:")
print(output_file)

print("\n" + "=" * 50)
print("TRAFFIC PREPROCESSING COMPLETED")
print("=" * 50)