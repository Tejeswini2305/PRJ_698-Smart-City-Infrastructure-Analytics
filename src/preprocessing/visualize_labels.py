from pathlib import Path
import cv2

# Dataset location
DATASET = Path(r"C:\PRJ_698_DATA\rdd_split")

# Use training images
IMAGE_DIR = DATASET / "train" / "images"
LABEL_DIR = DATASET / "train" / "labels"

# Output folder
OUTPUT_DIR = Path("results") / "annotated_samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

class_names = {
    0: "longitudinal crack",
    1: "transverse crack",
    2: "alligator crack",
    3: "other corruption",
    4: "Pothole"
}

# Take first 10 images
image_files = list(IMAGE_DIR.glob("*.jpg"))[:10]

for image_path in image_files:

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    if label_path.exists():

        with open(label_path, "r") as file:

            for line in file:

                parts = line.strip().split()

                if len(parts) != 5:
                    continue

                class_id = int(parts[0])

                x_center = float(parts[1])
                y_center = float(parts[2])
                box_width = float(parts[3])
                box_height = float(parts[4])

                # Convert YOLO coordinates to pixels
                x1 = int((x_center - box_width / 2) * width)
                y1 = int((y_center - box_height / 2) * height)

                x2 = int((x_center + box_width / 2) * width)
                y2 = int((y_center + box_height / 2) * height)

                label = class_names[class_id]

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    output_path = OUTPUT_DIR / image_path.name

    cv2.imwrite(str(output_path), image)

    print(f"Saved: {output_path}")

print("\nAnnotation visualization completed!")