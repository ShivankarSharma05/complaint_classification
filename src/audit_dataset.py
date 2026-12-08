import os
import zipfile
import hashlib
import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

SPLITS = ["train", "validation", "test"]

CLASSES = [
    "road_damage",
    "garbage",
    "waterlogging",
    "damaged_infrastructure",
    "other",
]

ROAD_ZIP = DATA_DIR / "archive(road).zip"

# ============================================================
# DATASET AUDIT
# ============================================================

print("=" * 60)
print("DATASET AUDIT")
print("=" * 60)

counts = {}
corrupt_images = []
duplicate_images = []
hashes = {}

total_images = 0

for split in SPLITS:

    counts[split] = {}

    print(f"\n{split.upper()}")

    for class_name in CLASSES:

        folder = DATASET_DIR / split / class_name

        if not folder.exists():
            print(f"{class_name}: FOLDER MISSING")
            counts[split][class_name] = 0
            continue

        files = [
            f for f in folder.iterdir()
            if f.is_file()
        ]

        counts[split][class_name] = len(files)
        total_images += len(files)

        print(f"{class_name}: {len(files)}")

        for file in files:

            try:

                with Image.open(file) as img:
                    img.verify()

            except Exception:

                corrupt_images.append(str(file))
                continue

            digest = hashlib.md5(
                file.read_bytes()
            ).hexdigest()

            if digest in hashes:

                duplicate_images.append({
                    "file": str(file),
                    "duplicate_of": hashes[digest]
                })

            else:

                hashes[digest] = str(file)


# ============================================================
# CLASS TOTALS
# ============================================================

class_totals = {}

for class_name in CLASSES:

    class_totals[class_name] = sum(
        counts[split].get(class_name, 0)
        for split in SPLITS
    )


print("\n" + "=" * 60)
print("CLASS TOTALS")
print("=" * 60)

for class_name, count in class_totals.items():

    percentage = (
        count / total_images * 100
        if total_images else 0
    )

    print(
        f"{class_name}: {count} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# IMBALANCE RATIO
# ============================================================

non_zero_counts = [
    count for count in class_totals.values()
    if count > 0
]

if non_zero_counts:

    imbalance_ratio = (
        max(non_zero_counts) / min(non_zero_counts)
    )

    print(
        "\nImbalance ratio (largest/smallest):",
        round(imbalance_ratio, 2)
    )


# ============================================================
# IMAGE VALIDITY AND DUPLICATES
# ============================================================

print("\n" + "=" * 60)
print("IMAGE QUALITY CHECK")
print("=" * 60)

print("Total images:", total_images)
print("Corrupt images:", len(corrupt_images))
print("Exact duplicates:", len(duplicate_images))


if corrupt_images:

    print("\nCorrupt files:")

    for file in corrupt_images[:20]:
        print(file)


if duplicate_images:

    print("\nDuplicate files:")

    for item in duplicate_images[:20]:

        print(
            item["file"],
            "==",
            item["duplicate_of"]
        )


# ============================================================
# ROAD XML LABEL AUDIT
# ============================================================

print("\n" + "=" * 60)
print("ROAD XML LABEL AUDIT")
print("=" * 60)

if ROAD_ZIP.exists():

    label_counts = {}
    xml_count = 0
    xml_with_d40 = 0
    xml_with_objects = 0

    with zipfile.ZipFile(ROAD_ZIP, "r") as zf:

        xml_files = [
            name for name in zf.namelist()
            if name.lower().endswith(".xml")
        ]

        xml_count = len(xml_files)

        for xml_name in xml_files:

            try:

                root = ET.fromstring(
                    zf.read(xml_name)
                )

                labels = []

                for element in root.iter():

                    if element.tag.lower() == "name":

                        if element.text:

                            labels.append(
                                element.text.strip().upper()
                            )

                if labels:
                    xml_with_objects += 1

                for label in labels:

                    label_counts[label] = (
                        label_counts.get(label, 0) + 1
                    )

                if "D40" in labels:
                    xml_with_d40 += 1

            except Exception as e:

                print(
                    "XML error:",
                    xml_name,
                    e
                )

    print("Total XML files:", xml_count)
    print("XML files containing labels:", xml_with_objects)
    print("XML files containing D40:", xml_with_d40)

    print("\nLabel frequency:")

    for label, count in sorted(
        label_counts.items(),
        key=lambda x: x[1],
        reverse=True
    ):

        print(f"{label}: {count}")

else:

    print("Road ZIP not found:", ROAD_ZIP)


# ============================================================
# CSV REPORT
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

report_path = OUTPUT_DIR / "audit_report.csv"

with open(
    report_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "split",
        "class",
        "image_count"
    ])

    for split in SPLITS:

        for class_name in CLASSES:

            writer.writerow([
                split,
                class_name,
                counts[split].get(class_name, 0)
            ])


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 60)
print("AUDIT COMPLETE")
print("=" * 60)

print("Audit CSV:", report_path)