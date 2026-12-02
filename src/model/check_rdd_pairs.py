
from pathlib import Path

root = Path(r"C:\PRJ_698_DATA\RDD_SPLIT")

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "val", "test"]:
    image_folder = root / split / "images"
    label_folder = root / split / "labels"

    if not image_folder.exists() or not label_folder.exists():
        print(f"{split.upper()}: Missing images or labels folder")
        continue

    images = {
        file.stem
        for file in image_folder.iterdir()
        if file.is_file() and file.suffix.lower() in image_extensions
    }

    labels = {
        file.stem
        for file in label_folder.glob("*.txt")
    }

    missing_labels = images - labels
    missing_images = labels - images

    print(f"\n--- {split.upper()} ---")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Images without labels:", len(missing_labels))
    print("Labels without images:", len(missing_images))

    if missing_labels:
        print("Image examples without labels:", list(missing_labels)[:5])

    if missing_images:
        print("Label examples without images:", list(missing_images)[:5])
