
from pathlib import Path
from collections import Counter

root = Path(r"C:\PRJ_698_DATA\RDD_SPLIT")

for split in ["train", "val", "test"]:
    folder = root / split / "labels"

    class_counts = Counter()
    field_counts = Counter()
    examples = []

    if not folder.exists():
        print(f"\n{split.upper()}: Folder not found: {folder}")
        continue

    total_files = 0
    total_lines = 0

    print(f"\nScanning {split.upper()} labels...")

    for file in folder.glob("*.txt"):
        total_files += 1

        try:
            with file.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.split()

                    if not parts:
                        continue

                    class_counts[parts[0]] += 1
                    field_counts[len(parts)] += 1
                    total_lines += 1

                    if len(examples) < 3:
                        examples.append(line.strip())

        except OSError as e:
            print(f"Could not read {file.name}: {e}")
            continue

        if total_files % 2000 == 0:
            print(f"  Processed {total_files} files...")

    print(f"\n--- {split.upper()} ---")
    print("Label files:", total_files)
    print("Annotation lines:", total_lines)
    print("Object counts by class ID:",
          dict(sorted(class_counts.items())))
    print("Fields per annotation line:",
          dict(sorted(field_counts.items())))
    print("Example annotations:")

    for example in examples:
        print(example)

print("\nLabel check completed.")
