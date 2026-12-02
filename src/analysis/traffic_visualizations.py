import polars as pl
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# TRAFFIC VISUALIZATIONS
# ============================================================

print("=" * 60)
print("TRAFFIC VISUALIZATION")
print("=" * 60)


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

input_file = Path(
    r"C:\PRJ_698_DATA\traffic\predictions\traffic_predictions.csv"
)

output_folder = Path(
    r"C:\PRJ_698_DATA\traffic\analysis"
)

output_folder.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

df = pl.read_csv(
    input_file,
    try_parse_dates=True
)

print()
print("Prediction dataset loaded!")
print("Rows:", df.height)


# ============================================================
# 1. ACTUAL VS PREDICTED TRAFFIC
# ============================================================

sample = df.head(200)

plt.figure(figsize=(12, 6))

plt.plot(
    sample["DateTime"].to_list(),
    sample["Vehicles"].to_list(),
    label="Actual Vehicles"
)

plt.plot(
    sample["DateTime"].to_list(),
    sample["PredictedVehicles"].to_list(),
    label="Predicted Vehicles"
)

plt.xlabel("Date and Time")
plt.ylabel("Number of Vehicles")
plt.title("Actual vs Predicted Traffic")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

file_path = output_folder / "actual_vs_predicted.png"
plt.savefig(file_path, dpi=150)
plt.close()

print("Saved:", file_path)


# ============================================================
# 2. AVERAGE TRAFFIC BY JUNCTION
# ============================================================

junction_data = (
    df
    .group_by("Junction")
    .agg(
        pl.col("Vehicles").mean().alias("AverageVehicles")
    )
    .sort("Junction")
)

plt.figure(figsize=(8, 5))

plt.bar(
    junction_data["Junction"].cast(pl.String).to_list(),
    junction_data["AverageVehicles"].to_list()
)

plt.xlabel("Junction")
plt.ylabel("Average Vehicles")
plt.title("Average Traffic by Junction")

plt.tight_layout()

file_path = output_folder / "traffic_by_junction.png"
plt.savefig(file_path, dpi=150)
plt.close()

print("Saved:", file_path)


# ============================================================
# 3. HOURLY TRAFFIC PATTERN
# ============================================================

hourly_data = (
    df
    .group_by("Hour")
    .agg(
        pl.col("Vehicles").mean().alias("AverageVehicles")
    )
    .sort("Hour")
)

plt.figure(figsize=(10, 5))

plt.plot(
    hourly_data["Hour"].to_list(),
    hourly_data["AverageVehicles"].to_list(),
    marker="o"
)

plt.xlabel("Hour of Day")
plt.ylabel("Average Vehicles")
plt.title("Average Traffic by Hour")

plt.xticks(range(0, 24))
plt.grid(True, alpha=0.3)

plt.tight_layout()

file_path = output_folder / "hourly_traffic_pattern.png"
plt.savefig(file_path, dpi=150)
plt.close()

print("Saved:", file_path)


# ============================================================
# 4. WEEKDAY VS WEEKEND
# ============================================================

weekday_data = (
    df
    .with_columns(
        pl.when(pl.col("IsWeekend") == 1)
        .then(pl.lit("Weekend"))
        .otherwise(pl.lit("Weekday"))
        .alias("DayType")
    )
    .group_by("DayType")
    .agg(
        pl.col("Vehicles").mean().alias("AverageVehicles")
    )
)

plt.figure(figsize=(7, 5))

plt.bar(
    weekday_data["DayType"].to_list(),
    weekday_data["AverageVehicles"].to_list()
)

plt.xlabel("Day Type")
plt.ylabel("Average Vehicles")
plt.title("Weekday vs Weekend Traffic")

plt.tight_layout()

file_path = output_folder / "weekday_vs_weekend.png"
plt.savefig(file_path, dpi=150)
plt.close()

print("Saved:", file_path)


# ============================================================
# 5. TRAFFIC LEVEL DISTRIBUTION
# ============================================================

level_data = (
    df
    .group_by("TrafficLevel")
    .agg(
        pl.len().alias("Count")
    )
    .sort("TrafficLevel")
)

plt.figure(figsize=(7, 5))

plt.bar(
    level_data["TrafficLevel"].to_list(),
    level_data["Count"].to_list()
)

plt.xlabel("Traffic Level")
plt.ylabel("Number of Records")
plt.title("Traffic Level Distribution")

plt.tight_layout()

file_path = output_folder / "traffic_level_distribution.png"
plt.savefig(file_path, dpi=150)
plt.close()


# ============================================================
# COMPLETED
# ============================================================

print("Saved:", file_path)

print()
print("=" * 60)
print("TRAFFIC VISUALIZATION COMPLETED")
print("=" * 60)

print()
print("Visualization files saved to:")
print(output_folder)