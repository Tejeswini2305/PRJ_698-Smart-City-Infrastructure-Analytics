from pathlib import Path
import random
import shutil

# =========================
# SETTINGS
# =========================
SOURCE = Path(r"C:\PRJ_698_DATA\rdd_split")
DEST = Path(r"C:\PRJ_698_DATA\rdd_small")

TRAIN_COUNT = 500
VAL_COUNT = 100
SEED = 42

random.seed(SEED)

CLASSES = {
    0: "longitudinal crack",
    1: "transverse crack",
    2: "alligator crack",
    3: "other corruption",
    4: "Pothole"
}


def get_images_with_classes(image_dir, label_dir):
    data = []

    for image_path in image_dir.glob("*.jpg"):
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        classes_found = set()

        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()

                if parts:
                    classes_found.add(int(parts[0]))

        data.append((image_path, label_path, classes_found))

    return data


def select_images(data, target_count):
    selected = []

    # First guarantee representation of every class
    for class_id in CLASSES:
        candidates = [
            item for item in data
            if class_id in item[2] and item not in selected
        ]

        if candidates:
            selected.append(random.choice(candidates))

    # Fill the remaining slots randomly
    remaining = [item for item in data if item not in selected]
    random.shuffle(remaining)

    selected.extend(remaining[:target_count - len(selected)])

    return selected


def copy_dataset(split, count):
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    dest_image_dir = DEST / split / "images"
    dest_label_dir = DEST / split / "labels"

    dest_image_dir.mkdir(parents=True, exist_ok=True)
    dest_label_dir.mkdir(parents=True, exist_ok=True)

    data = get_images_with_classes(image_dir, label_dir)

    print(f"\n{split.upper()} dataset found: {len(data)} images")

    selected = select_images(data, count)

    class_counts = {i: 0 for i in CLASSES}

    for image_path, label_path, classes_found in selected:
        shutil.copy2(image_path, dest_image_dir / image_path.name)
        shutil.copy2(label_path, dest_label_dir / label_path.name)

        for class_id in classes_found:
            if class_id in class_counts:
                class_counts[class_id] += 1

    print(f"Copied: {len(selected)} images")

    print("Class coverage:")
    for class_id, name in CLASSES.items():
        print(f"  {class_id} - {name}: {class_counts[class_id]} images")


# =========================
# MAIN
# =========================

print("=" * 50)
print("CREATING SMALL RDD2022 DATASET")
print("=" * 50)

copy_dataset("train", TRAIN_COUNT)
copy_dataset("val", VAL_COUNT)

print("\n" + "=" * 50)
print("SMALL DATASET CREATED SUCCESSFULLY")
print("=" * 50)
print(f"Location: {DEST}")