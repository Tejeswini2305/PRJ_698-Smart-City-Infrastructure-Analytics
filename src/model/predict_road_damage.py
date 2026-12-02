from ultralytics import YOLO
from pathlib import Path
from collections import Counter


# ============================================================
# ROAD DAMAGE DETECTION
# ============================================================

print("=" * 60)
print("ROAD DAMAGE DETECTION")
print("=" * 60)


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

model_path = Path(
    r"C:\PRJ_698\models\rdd2022_yolo11s.pt"
)

input_folder = Path(
    r"C:\PRJ_698_DATA\rdd_small\train\images"
)

output_folder = Path(
    r"C:\PRJ_698_DATA\rdd_small\predictions"
)

output_folder.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------

print()
print("Loading YOLO model...")

model = YOLO(model_path)

print("Model loaded successfully!")

print()
print("Classes:")
print(model.names)


# ------------------------------------------------------------
# SELECT SAMPLE IMAGES
# ------------------------------------------------------------

image_files = sorted(
    list(input_folder.glob("*.jpg"))
    + list(input_folder.glob("*.jpeg"))
    + list(input_folder.glob("*.png"))
)

# Use only the first 10 images for this initial test
image_files = image_files[:10]

print()
print("Images selected:", len(image_files))


# ------------------------------------------------------------
# RUN DETECTION
# ------------------------------------------------------------

all_detections = []

print()
print("Running road damage detection...")

for image_path in image_files:

    results = model.predict(
        source=str(image_path),
        conf=0.25,
        save=True,
        project=str(output_folder),
        name="annotated",
        exist_ok=True,
        verbose=False
    )

    for result in results:

        detected_classes = []

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = model.names[class_id]

            detected_classes.append(class_name)

            all_detections.append(
                {
                    "image": image_path.name,
                    "class": class_name,
                    "confidence": confidence
                }
            )

        print()
        print("Image:", image_path.name)

        if detected_classes:
            print("Detected:", detected_classes)
        else:
            print("Detected: No damage")


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

print()
print("=" * 60)
print("DETECTION SUMMARY")
print("=" * 60)

if all_detections:

    class_counts = Counter(
        detection["class"]
        for detection in all_detections
    )

    print()
    print("Total detections:", len(all_detections))

    print()
    print("Damage classes detected:")

    for class_name, count in class_counts.items():

        print(
            f"- {class_name}: {count}"
        )

else:

    print()
    print("No damage detections found in the selected images.")


# ------------------------------------------------------------
# COMPLETED
# ------------------------------------------------------------

print()
print("=" * 60)
print("ROAD DAMAGE DETECTION COMPLETED")
print("=" * 60)

print()
print("Annotated images saved to:")

print(
    output_folder / "annotated"
) 