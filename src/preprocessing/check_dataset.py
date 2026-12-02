from pathlib import Path
from collections import Counter

# Dataset location
DATASET = Path(r"C:\PRJ_698_DATA\rdd_split")

splits = ["train", "val", "test"]

class_names = {
    0: "longitudinal crack",
    1: "transverse crack",
    2: "alligator crack",
    3: "other corruption",
    4: "Pothole"
}

for split in splits:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = list(image_dir.glob("*"))
    labels = list(label_dir.glob("*.txt"))

    image_stems = {x.stem for x in images}
    label_stems = {x.stem for x in labels}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    class_counts = Counter()

    for label_file in labels:
        with open(label_file, "r") as f:
            for line in f:
                parts = line.strip().split()

                if parts:
                    class_id = int(parts[0])
                    class_counts[class_id] += 1

    print("\n" + "=" * 50)
    print(f"{split.upper()} DATASET")
    print("=" * 50)

    print(f"Images : {len(images)}")
    print(f"Labels : {len(labels)}")

    print(f"Images without labels : {len(missing_labels)}")
    print(f"Labels without images : {len(missing_images)}")

    print("\nClass distribution:")

    for class_id in range(5):
        print(
            f"{class_id} - "
            f"{class_names[class_id]}: "
            f"{class_counts[class_id]}"
        )
        