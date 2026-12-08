# src/rebuild_dataset.py

import shutil
from pathlib import Path
import pandas as pd

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OLD_DATASET = BASE_DIR / "dataset"

ROAD_CROPS = BASE_DIR / "dataset" / "road_crops_split"

NEW_DATASET = BASE_DIR / "dataset" / "rebuilt"

ROAD_MANIFEST = (
    BASE_DIR / "outputs" / "road_crops" /
    "road_crop_split_manifest.csv"
)

CLASSES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

SPLITS = [
    "train",
    "validation",
    "test"
]

# =========================================================
# INITIALIZE
# =========================================================

print("=" * 60)
print("REBUILDING COMPLETE DATASET")
print("=" * 60)

if NEW_DATASET.exists():

    print("Removing previous rebuilt dataset...")

    shutil.rmtree(NEW_DATASET)

for split in SPLITS:

    for class_name in CLASSES:

        destination = (
            NEW_DATASET / split / class_name
        )

        destination.mkdir(
            parents=True,
            exist_ok=True
        )

# =========================================================
# COPY NON-ROAD CLASSES
# =========================================================

print("\nCopying non-road classes...")

for split in SPLITS:

    for class_name in CLASSES:

        if class_name == "road_damage":
            continue

        source = OLD_DATASET / split / class_name

        destination = NEW_DATASET / split / class_name

        if not source.exists():

            raise FileNotFoundError(
                f"Missing source directory: {source}"
            )

        files = [
            f for f in source.iterdir()
            if f.is_file()
        ]

        for file in files:

            shutil.copy2(
                file,
                destination / file.name
            )

        print(
            f"{split}/{class_name}: "
            f"{len(files)} copied"
        )

# =========================================================
# COPY ROAD CROPS
# =========================================================

print("\nCopying road crops...")

for split in SPLITS:

    source = ROAD_CROPS / split / "road_damage"

    destination = NEW_DATASET / split / "road_damage"

    if not source.exists():

        raise FileNotFoundError(
            f"Missing road crop directory: {source}"
        )

    files = [
        f for f in source.iterdir()
        if f.is_file()
    ]

    for file in files:

        shutil.copy2(
            file,
            destination / file.name
        )

    print(
        f"{split}/road_damage: "
        f"{len(files)} copied"
    )

# =========================================================
# VERIFY DATASET
# =========================================================

print("\n" + "=" * 60)
print("REBUILT DATASET SUMMARY")
print("=" * 60)

records = []

for split in SPLITS:

    print(f"\n{split.upper()}")

    split_total = 0

    for class_name in CLASSES:

        folder = NEW_DATASET / split / class_name

        files = [
            f for f in folder.iterdir()
            if f.is_file()
        ]

        count = len(files)

        split_total += count

        print(f"{class_name}: {count}")

        records.append({

            "split": split,

            "class": class_name,

            "count": count

        })

    print("TOTAL:", split_total)

# =========================================================
# SAVE MANIFEST
# =========================================================

manifest = pd.DataFrame(records)

manifest_path = (
    BASE_DIR / "outputs" / "rebuilt_dataset_summary.csv"
)

manifest.to_csv(
    manifest_path,
    index=False
)

# =========================================================
# FINAL
# =========================================================

print("\n" + "=" * 60)
print("DATASET REBUILD COMPLETED")
print("=" * 60)

print("Dataset location:")
print(NEW_DATASET)

print("\nSummary saved:")
print(manifest_path)