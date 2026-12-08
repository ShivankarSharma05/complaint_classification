# src/build_road_crop_dataset.py

import os
import shutil
import pandas as pd

from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MANIFEST_PATH = BASE_DIR / "outputs" / "dataset_manifest.csv"

CROP_REPORT_PATH = (
    BASE_DIR / "outputs" / "road_crops" / "crop_report.csv"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "road_crops_split"

MIN_DIMENSION = 64

SPLITS = ["train", "validation", "test"]

# =========================================================
# LOAD FILES
# =========================================================

print("=" * 60)
print("BUILDING ROAD CROP DATASET")
print("=" * 60)

manifest = pd.read_csv(MANIFEST_PATH)

crop_report = pd.read_csv(CROP_REPORT_PATH)

# =========================================================
# SOURCE FILENAME MATCHING
# =========================================================

manifest["source_basename"] = (
    manifest["source_filename"]
    .astype(str)
    .apply(lambda x: Path(x.replace("\\", "/")).name)
)

crop_report["source_basename"] = (
    crop_report["source_image"]
    .astype(str)
    .apply(lambda x: Path(x.replace("\\", "/")).name)
)

road_manifest = manifest[
    manifest["class"] == "road_damage"
].copy()

# Mapping source filename -> original split

source_split_map = {}

for _, row in road_manifest.iterrows():

    source_basename = row["source_basename"]

    split = row["split"]

    source_split_map[source_basename] = split

# =========================================================
# FILTER CROPS
# =========================================================

crop_report["min_dimension"] = crop_report[
    ["crop_width", "crop_height"]
].min(axis=1)

filtered = crop_report[
    crop_report["min_dimension"] >= MIN_DIMENSION
].copy()

print("Total crops:", len(crop_report))
print("Crops passing size filter:", len(filtered))

# =========================================================
# MATCH ORIGINAL SPLITS
# =========================================================

filtered["split"] = filtered["source_basename"].map(
    source_split_map
)

unmatched = filtered[
    filtered["split"].isna()
]

print("Unmatched crops:", len(unmatched))

if len(unmatched) > 0:

    print("\nUnmatched source images:")

    print(
        unmatched["source_basename"]
        .head(20)
        .to_list()
    )

# Only retain crops whose source image has a split

filtered = filtered[
    filtered["split"].notna()
].copy()

# =========================================================
# CREATE OUTPUT DATASET
# =========================================================

if OUTPUT_DIR.exists():

    print("\nRemoving previous crop-split output...")

    shutil.rmtree(OUTPUT_DIR)

for split in SPLITS:

    split_dir = OUTPUT_DIR / split / "road_damage"

    split_dir.mkdir(
        parents=True,
        exist_ok=True
    )

# =========================================================
# COPY CROPS
# =========================================================

records = []

copied = 0
missing_crop_files = 0

for _, row in filtered.iterrows():

    split = row["split"]

    source_crop = Path(row["crop_path"])

    if not source_crop.exists():

        missing_crop_files += 1
        continue

    destination_dir = (
        OUTPUT_DIR / split / "road_damage"
    )

    destination_name = (
        f"{source_crop.stem}.jpg"
    )

    destination = destination_dir / destination_name

    shutil.copy2(
        source_crop,
        destination
    )

    records.append({

        "split": split,

        "class": "road_damage",

        "crop_filename": destination_name,

        "original_source": row["source_basename"],

        "crop_source_path": str(source_crop),

        "crop_width": row["crop_width"],

        "crop_height": row["crop_height"],

        "min_dimension": row["min_dimension"]

    })

    copied += 1

# =========================================================
# SAVE REPORT
# =========================================================

report_df = pd.DataFrame(records)

report_path = (
    BASE_DIR / "outputs" / "road_crops" /
    "road_crop_split_manifest.csv"
)

report_df.to_csv(
    report_path,
    index=False
)

# =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 60)
print("DATASET BUILD SUMMARY")
print("=" * 60)

print("Crops copied:", copied)
print("Missing crop files:", missing_crop_files)

print("\nSplit counts:")

for split in SPLITS:

    count = len(
        report_df[report_df["split"] == split]
    )

    print(f"{split}: {count}")

print("\nOutput dataset:")
print(OUTPUT_DIR)

print("\nSplit manifest:")
print(report_path)

print("\nBUILD COMPLETED")