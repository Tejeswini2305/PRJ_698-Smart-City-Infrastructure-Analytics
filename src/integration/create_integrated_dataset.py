import polars as pl
from pathlib import Path

print("=" * 60)
print("CREATING INTEGRATED SMART CITY DATASET")
print("=" * 60)

# ============================================================
# 1. FILE PATHS
# ============================================================

road_file = Path(
    r"C:\PRJ_698_DATA\rdd_small\analysis\road_damage_results.csv"
)

traffic_file = Path(
    r"C:\PRJ_698_DATA\traffic\predictions\traffic_predictions.csv"
)

output_dir = Path(
    r"C:\PRJ_698_DATA\integration"
)

output_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD ROAD DAMAGE DATA
# ============================================================

print("\nLoading road damage data...")

road_df = pl.read_csv(road_file)

print("Road records:", road_df.shape)
print("Road columns:", road_df.columns)


# ============================================================
# 3. LOAD TRAFFIC DATA
# ============================================================

print("\nLoading traffic data...")

traffic_df = pl.read_csv(
    traffic_file,
    try_parse_dates=True
)

print("Traffic records:", traffic_df.shape)
print("Traffic columns:", traffic_df.columns)


# ============================================================
# 4. CREATE ROAD DAMAGE SUMMARY
# ============================================================

print("\nCreating road damage summary...")

road_summary = (
    road_df
    .group_by("DamageType")
    .agg([
        pl.len().alias("DamageCount"),
        pl.col("Confidence").mean().alias("AverageConfidence"),
        pl.col("Confidence").max().alias("MaxConfidence")
    ])
    .sort("DamageCount", descending=True)
)

print("\nRoad damage summary:")
print(road_summary)


# ============================================================
# 5. SAVE ROAD SUMMARY
# ============================================================

road_summary_file = output_dir / "road_damage_summary.csv"

road_summary.write_csv(road_summary_file)

print("\nRoad summary saved:")
print(road_summary_file)


# ============================================================
# 6. CREATE TRAFFIC SUMMARY
# ============================================================

print("\nCreating traffic summary...")

traffic_summary = (
    traffic_df
    .group_by("Junction")
    .agg([
        pl.len().alias("RecordCount"),
        pl.col("Vehicles").mean().alias("AverageVehicles"),
        pl.col("Vehicles").max().alias("MaximumVehicles"),
        pl.col("PredictedVehicles").mean().alias("AveragePredictedVehicles"),
        pl.col("PredictionError").mean().alias("AveragePredictionError")
    ])
    .sort("Junction")
)

print("\nTraffic summary:")
print(traffic_summary)


# ============================================================
# 7. SAVE TRAFFIC SUMMARY
# ============================================================

traffic_summary_file = output_dir / "traffic_summary.csv"

traffic_summary.write_csv(traffic_summary_file)

print("\nTraffic summary saved:")
print(traffic_summary_file)


# ============================================================
# 8. CREATE PROJECT SUMMARY
# ============================================================

print("\nCreating project summary...")

project_summary = pl.DataFrame(
    {
        "Metric": [
            "Total Road Records",
            "Total Road Damage Detections",
            "Total Traffic Records",
            "Number of Junctions",
            "Average Traffic Vehicles",
            "Maximum Traffic Vehicles",
            "Average Prediction Error"
        ],
        "Value": [
            float(road_df.height),
            float(road_df.height),
            float(traffic_df.height),
            float(traffic_df["Junction"].n_unique()),
            float(traffic_df["Vehicles"].mean()),
            float(traffic_df["Vehicles"].max()),
            float(traffic_df["PredictionError"].mean())
        ]
    }
)

print("\nProject summary:")
print(project_summary)


# ============================================================
# 9. SAVE PROJECT SUMMARY
# ============================================================

project_summary_file = output_dir / "project_summary.csv"

project_summary.write_csv(project_summary_file)

print("\nProject summary saved:")
print(project_summary_file)


# ============================================================
# 10. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("INTEGRATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nCreated files:")

print(f"1. {road_summary_file}")
print(f"2. {traffic_summary_file}")
print(f"3. {project_summary_file}")

print("\nThe integrated smart city dataset is ready.")
