import polars as pl
import matplotlib.pyplot as plt
from pathlib import Path


# ==============================
# PATHS
# ==============================

input_file = Path(r"C:\PRJ_698_DATA\traffic\processed\traffic_features.csv")

output_folder = Path(r"C:\PRJ_698_DATA\traffic\analysis")
output_folder.mkdir(parents=True, exist_ok=True)


# ==============================
# LOAD DATA
# ==============================

df = pl.read_csv(
    input_file,
    try_parse_dates=True
)


print("=" * 60)
print("TRAFFIC DATA ANALYSIS")
print("=" * 60)

print("Rows:", df.height)
print("Columns:", df.columns)


# ==============================
# 1. TRAFFIC BY JUNCTION
# ==============================

junction_summary = (
    df.group_by("Junction")
    .agg([
        pl.col("Vehicles").mean().alias("AverageVehicles"),
        pl.col("Vehicles").max().alias("MaximumVehicles"),
        pl.col("Vehicles").min().alias("MinimumVehicles"),
        pl.col("Vehicles").sum().alias("TotalVehicles")
    ])
    .sort("Junction")
)

print("\nTraffic by Junction:")
print(junction_summary)

junction_summary.write_csv(
    output_folder / "junction_summary.csv"
)


# ==============================
# 2. HOURLY TRAFFIC PATTERN
# ==============================

hourly_summary = (
    df.group_by("Hour")
    .agg(
        pl.col("Vehicles").mean().alias("AverageVehicles")
    )
    .sort("Hour")
)

print("\nHourly Traffic Pattern:")
print(hourly_summary)

hourly_summary.write_csv(
    output_folder / "hourly_traffic.csv"
)


plt.figure(figsize=(10, 5))

plt.plot(
    hourly_summary["Hour"].to_list(),
    hourly_summary["AverageVehicles"].to_list(),
    marker="o"
)

plt.xlabel("Hour of Day")
plt.ylabel("Average Vehicles")
plt.title("Average Traffic by Hour")
plt.xticks(range(0, 24))
plt.grid(True)

plt.savefig(
    output_folder / "hourly_traffic.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ==============================
# 3. PEAK VS NON-PEAK
# ==============================

peak_summary = (
    df.group_by("IsPeakHour")
    .agg(
        pl.col("Vehicles").mean().alias("AverageVehicles")
    )
    .sort("IsPeakHour")
)

print("\nPeak vs Non-Peak Traffic:")
print(peak_summary)

peak_summary.write_csv(
    output_folder / "peak_vs_nonpeak.csv"
)


# ==============================
# 4. WEEKDAY VS WEEKEND
# ==============================

weekend_summary = (
    df.group_by("IsWeekend")
    .agg(
        pl.col("Vehicles").mean().alias("AverageVehicles")
    )
    .sort("IsWeekend")
)

print("\nWeekday vs Weekend Traffic:")
print(weekend_summary)

weekend_summary.write_csv(
    output_folder / "weekday_vs_weekend.csv"
)


# ==============================
# 5. TRAFFIC LEVEL DISTRIBUTION
# ==============================

level_summary = (
    df.group_by("TrafficLevel")
    .agg(
        pl.len().alias("Count")
    )
    .sort("TrafficLevel")
)

print("\nTraffic Level Distribution:")
print(level_summary)

level_summary.write_csv(
    output_folder / "traffic_level_distribution.csv"
)


# ==============================
# 6. JUNCTION-WISE HOURLY TRAFFIC
# ==============================

junction_hourly = (
    df.group_by(["Junction", "Hour"])
    .agg(
        pl.col("Vehicles").mean().alias("AverageVehicles")
    )
    .sort(["Junction", "Hour"])
)

print("\nJunction-wise hourly analysis created.")

junction_hourly.write_csv(
    output_folder / "junction_hourly_traffic.csv"
)


# ==============================
# COMPLETED
# ==============================

print("\n" + "=" * 60)
print("TRAFFIC ANALYSIS COMPLETED")
print("=" * 60)

print("\nAnalysis files saved to:")
print(output_folder)