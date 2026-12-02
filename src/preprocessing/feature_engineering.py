import polars as pl

input_file = r"C:\PRJ_698_DATA\traffic\processed\traffic_processed.csv"
output_file = r"C:\PRJ_698_DATA\traffic\processed\traffic_features.csv"

df = pl.read_csv(
    input_file,
    try_parse_dates=True
)

# Create time-based features
df = df.with_columns([
    pl.col("DateTime").dt.hour().alias("Hour"),
    pl.col("DateTime").dt.weekday().alias("DayOfWeek"),
    pl.col("DateTime").dt.month().alias("Month"),
])

# Weekend feature
df = df.with_columns(
    (pl.col("DayOfWeek") >= 6).cast(pl.Int8).alias("IsWeekend")
)

# Peak-hour feature
df = df.with_columns(
    (
        pl.col("Hour").is_in([7, 8, 9, 17, 18, 19, 20])
    ).cast(pl.Int8).alias("IsPeakHour")
)

# Traffic category based on vehicle count
df = df.with_columns(
    pl.when(pl.col("Vehicles") < 15)
    .then(pl.lit("Low"))
    .when(pl.col("Vehicles") < 40)
    .then(pl.lit("Medium"))
    .otherwise(pl.lit("High"))
    .alias("TrafficLevel")
)

# Save
df.write_csv(output_file)

print("=" * 50)
print("TRAFFIC FEATURE ENGINEERING COMPLETED")
print("=" * 50)

print("Rows:", df.height)
print("Columns:", df.columns)

print("\nTraffic levels:")
print(
    df.group_by("TrafficLevel")
    .len()
    .sort("TrafficLevel")
)

print("\nJunction summary:")
print(
    df.group_by("Junction")
    .agg([
        pl.col("Vehicles").mean().alias("AverageVehicles"),
        pl.col("Vehicles").max().alias("MaximumVehicles"),
        pl.col("Vehicles").min().alias("MinimumVehicles"),
    ])
    .sort("Junction")
)

print("\nSaved to:")
print(output_file)