from ultralytics import YOLO
from pathlib import Path
import csv


# ============================================================
# ROAD DAMAGE ANALYSIS
# ============================================================

print("=" * 60)
print("ROAD DAMAGE ANALYSIS")
print("=" * 60)


# Paths
MODEL_PATH = r"C:\PRJ_698\models\rdd2022_yolo11s.pt"
IMAGE_FOLDER = Path(r"C:\PRJ_698_DATA\rdd_small\train\images")
OUTPUT_FOLDER = Path(r"C:\PRJ_698_DATA\rdd_small\analysis")

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# Load model
print("\nLoading pretrained road damage model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully!")
print("Classes:", model.names)


# Select 20 sample images
images = list(IMAGE_FOLDER.glob("*.jpg"))[:20]

print("\nImages selected:", len(images))


# Store results
results_data = []


print("\nRunning road damage analysis...")


for image_path in images:

    result = model.predict(
        source=str(image_path),
        conf=0.25,
        verbose=False
    )[0]

    detected_classes = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = model.names[class_id]

            detected_classes.append(class_name)

            results_data.append({
                "Image": image_path.name,
                "DamageType": class_name,
                "Confidence": round(confidence, 4)
            })

    if not detected_classes:

        results_data.append({
            "Image": image_path.name,
            "DamageType": "No damage",
            "Confidence": 0
        })

    print(
        f"{image_path.name}: "
        f"{detected_classes if detected_classes else 'No damage'}"
    )


# Save CSV
output_csv = OUTPUT_FOLDER / "road_damage_results.csv"

with open(output_csv, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["Image", "DamageType", "Confidence"]
    )

    writer.writeheader()
    writer.writerows(results_data)


# Summary
print("\n" + "=" * 60)
print("ROAD DAMAGE ANALYSIS SUMMARY")
print("=" * 60)


damage_counts = {}

for row in results_data:

    damage_type = row["DamageType"]

    if damage_type != "No damage":

        damage_counts[damage_type] = (
            damage_counts.get(damage_type, 0) + 1
        )


for damage_type, count in damage_counts.items():

    print(f"{damage_type}: {count}")


print("\nTotal damage detections:", sum(damage_counts.values()))

print("\nResults saved to:")
print(output_csv)

print("\n" + "=" * 60)
print("ROAD DAMAGE ANALYSIS COMPLETED")
print("=" * 60)
