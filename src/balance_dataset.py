
import random
import csv
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"

MANIFEST_PATH = OUTPUT_DIR / "dataset_manifest.csv"

TARGET_OTHER = 1500
SEED = 42

SPLITS = ["train", "validation", "test"]

random.seed(SEED)

# ============================================================
# TARGET SPLIT DISTRIBUTION
# Approximately 70% / 15% / 15%
# ============================================================

TARGET_SPLITS = {
    "train": int(TARGET_OTHER * 0.70),
    "validation": int(TARGET_OTHER * 0.15),
    "test": TARGET_OTHER
    - int(TARGET_OTHER * 0.70)
    - int(TARGET_OTHER * 0.15),
}

print("=" * 55)
print("BALANCING OTHER CLASS")
print("=" * 55)

print("Target:", TARGET_OTHER)
print("Target split:", TARGET_SPLITS)

# ============================================================
# SELECT IMAGES AND DELETE EXCESS
# ============================================================

selected_files = set()

for split in SPLITS:

    folder = DATASET_DIR / split / "other"

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder missing: {folder}"
        )

    files = [
        file for file in folder.iterdir()
        if file.is_file()
    ]

    target = TARGET_SPLITS[split]

    if len(files) < target:

        raise ValueError(
            f"{split} contains only {len(files)} images, "
            f"but target is {target}"
        )

    random.shuffle(files)

    selected = files[:target]

    selected_files.update(
        (split, file.name)
        for file in selected
    )

    # Delete unselected images
    for file in files[target:]:

        file.unlink()

    print(
        f"{split}: kept {len(selected)}, "
        f"removed {len(files) - len(selected)}"
    )


# ============================================================
# UPDATE MANIFEST
# ============================================================

if not MANIFEST_PATH.exists():

    raise FileNotFoundError(
        f"Manifest missing: {MANIFEST_PATH}"
    )

with open(
    MANIFEST_PATH,
    "r",
    newline="",
    encoding="utf-8"
) as f:

    reader = csv.DictReader(f)

    fieldnames = reader.fieldnames
    rows = list(reader)


updated_rows = []

for row in rows:

    # Keep all classes except removed Other images
    if row["class"] != "other":

        updated_rows.append(row)

    else:

        key = (
            row["split"],
            row["new_filename"]
        )

        if key in selected_files:

            updated_rows.append(row)


# Rewrite manifest
with open(
    MANIFEST_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(updated_rows)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("BALANCING COMPLETE")
print("=" * 55)

for split in SPLITS:

    print(f"\n{split.upper()}")

    total = 0

    for class_name in [
        "road_damage",
        "garbage",
        "waterlogging",
        "damaged_infrastructure",
        "other",
    ]:

        folder = DATASET_DIR / split / class_name

        count = sum(
            1 for file in folder.iterdir()
            if file.is_file()
        )

        total += count

        print(f"{class_name}: {count}")

    print("TOTAL:", total)


print("\nManifest updated:", MANIFEST_PATH)
print("=" * 55)
