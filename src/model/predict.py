
from pathlib import Path
import csv
from collections import defaultdict
from ultralytics import YOLO

# =========================
# PATHS
# =========================

MODEL_PATH = Path(r"C:\PRJ_698\models\rdd2022_yolo11s.pt")

IMAGE_DIR = Path(r"C:\PRJ_698_DATA\rdd_small\val\images")

OUTPUT_DIR = Path(r"C:\PRJ_698\results\predictions")

ANALYSIS_DIR = Path(r"C:\PRJ_698_DATA\rdd_small\analysis")
RESULTS_CSV = ANALYSIS_DIR / "road_damage_results.csv"

INTEGRATION_DIR = Path(r"C:\PRJ_698_DATA\integration")
SUMMARY_CSV = INTEGRATION_DIR / "road_damage_summary.csv"

# =========================
# CHECK PATHS
# =========================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Pretrained model not found: {MODEL_PATH}")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Validation image folder not found: {IMAGE_DIR}")

image_files = [
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
]

if not image_files:
    raise FileNotFoundError(f"No images found in: {IMAGE_DIR}")

ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
INTEGRATION_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# LOAD PRETRAINED MODEL
# =========================

print("=" * 55)
print("ROAD DAMAGE DETECTION - PRETRAINED MODEL")
print("=" * 55)

print(f"\nImages to process: {len(image_files)}")
print("Loading pretrained model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")
print("Classes:", model.names)

# =========================
# RUN INFERENCE
# =========================

print("\nRunning CPU inference on validation images...")

results = model.predict(
    source=str(IMAGE_DIR),
    imgsz=320,
    conf=0.25,
    device="cpu",
    save=True,
    project=str(OUTPUT_DIR.parent),
    name=OUTPUT_DIR.name,
    exist_ok=True,
    verbose=False
)

# =========================
# COLLECT DETECTIONS
# =========================

rows = []
summary = defaultdict(list)
images_with_detections = 0

for result in results:
    image_name = Path(result.path).name
    detections_found = 0

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            damage_type = model.names[class_id]

            # Convert model labels into readable dashboard labels.
            damage_type = damage_type.replace("_", " ").title()

            rows.append({
                "Image": image_name,
                "DamageType": damage_type,
                "Confidence": round(confidence, 4)
            })

            summary[damage_type].append(confidence)
            detections_found += 1

    if detections_found:
        images_with_detections += 1
    else:
        rows.append({
            "Image": image_name,
            "DamageType": "No damage",
            "Confidence": 0
        })

# =========================
# SAVE DETECTION CSV
# =========================

with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["Image", "DamageType", "Confidence"]
    )
    writer.writeheader()
    writer.writerows(rows)

# =========================
# SAVE DAMAGE SUMMARY
# =========================

with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "DamageType",
            "DamageCount",
            "AverageConfidence",
            "MaxConfidence"
        ]
    )
    writer.writeheader()

    for damage_type, confidences in sorted(summary.items()):
        writer.writerow({
            "DamageType": damage_type,
            "DamageCount": len(confidences),
            "AverageConfidence": round(
                sum(confidences) / len(confidences), 4
            ),
            "MaxConfidence": round(max(confidences), 4)
        })

# =========================
# REPORT
# =========================

total_detections = sum(len(values) for values in summary.values())

print("\n" + "=" * 55)
print("ROAD DAMAGE INFERENCE COMPLETED")
print("=" * 55)

print(f"Images processed: {len(results)}")
print(f"Images with detections: {images_with_detections}")
print(f"Images without detections: {len(results) - images_with_detections}")
print(f"Total detections: {total_detections}")

print("\nDetections by damage type:")
for damage_type, confidences in sorted(summary.items()):
    print(f"  {damage_type}: {len(confidences)}")

print("\nOutput files:")
print(f"Annotated images: {OUTPUT_DIR}")
print(f"Detection results: {RESULTS_CSV}")
print(f"Damage summary: {SUMMARY_CSV}")
