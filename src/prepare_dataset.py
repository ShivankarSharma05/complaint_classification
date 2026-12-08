
import os
import zipfile
import xml.etree.ElementTree as ET
import hashlib
import random
import csv
import shutil
from pathlib import Path
from PIL import Image
from io import BytesIO

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"

SEED = 42
random.seed(SEED)

ZIP_FILES = {
    "damaged": "archive (damaged).zip",
    "flood": "archive (flood).zip",
    "garbage": "archive (garbage).zip",
    "other": "archive (other).zip",
    "road": "archive(road).zip",
}

CLASSES = [
    "road_damage",
    "garbage",
    "waterlogging",
    "damaged_infrastructure",
    "other",
]

SPLITS = ["train", "validation", "test"]

# ============================================================
# CLEAN PREVIOUS GENERATED DATASET
# ============================================================

print("Clearing previously generated dataset splits...")

for split in SPLITS:
    split_path = DATASET_DIR / split

    if split_path.exists():
        shutil.rmtree(split_path)

print("Previous dataset splits cleared.")

# ============================================================
# HELPERS
# ============================================================

def get_zip_path(key):
    path = DATA_DIR / ZIP_FILES[key]

    if not path.exists():
        raise FileNotFoundError(
            f"ZIP file not found: {path}\n"
            "Check the filename inside your data folder."
        )

    return path


def is_image(filename):
    return filename.lower().endswith(
        (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    )


def valid_image(data):
    try:
        with Image.open(BytesIO(data)) as img:
            img.verify()
        return True
    except Exception:
        return False


def image_hash(data):
    return hashlib.md5(data).hexdigest()


def normalized_path(path):
    return path.replace("\\", "/").lower()


def read_zip_image(zf, name):
    try:
        data = zf.read(name)

        if valid_image(data):
            return data

    except Exception:
        pass

    return None


# ============================================================
# CANDIDATE COLLECTION
# ============================================================

candidates = []
seen_hashes = set()


def add_candidate(class_name, data, source, filename):

    if data is None:
        return

    if not valid_image(data):
        return

    digest = image_hash(data)

    # Remove exact duplicate images globally
    if digest in seen_hashes:
        print(f"Duplicate skipped: {filename}")
        return

    seen_hashes.add(digest)

    candidates.append({
        "class": class_name,
        "data": data,
        "source": source,
        "filename": filename,
        "hash": digest,
    })


# ============================================================
# 1. ROAD DAMAGE
# FILTER XML ANNOTATIONS CONTAINING D40
# ============================================================

print("\n[1/5] Processing Road Damage...")

road_zip = get_zip_path("road")

with zipfile.ZipFile(road_zip, "r") as zf:

    xml_files = [
        name for name in zf.namelist()
        if name.lower().endswith(".xml")
    ]

    road_count = 0

    for xml_name in xml_files:

        try:
            xml_data = zf.read(xml_name)
            root = ET.fromstring(xml_data)

            labels = []

            for element in root.iter():

                if element.tag.lower() == "name":

                    if element.text:
                        labels.append(element.text.strip().upper())

            # Keep images containing D40
            if "D40" not in labels:
                continue

            base_name = Path(xml_name).stem

            possible_images = [
                name for name in zf.namelist()
                if Path(name).stem == base_name
                and is_image(name)
            ]

            if not possible_images:
                continue

            image_name = possible_images[0]
            data = read_zip_image(zf, image_name)

            if data:

                add_candidate(
                    "road_damage",
                    data,
                    ZIP_FILES["road"],
                    image_name
                )

                road_count += 1

        except Exception as e:

            print(f"Skipped XML: {xml_name} | {e}")

    print(f"Road damage candidates: {road_count}")


# ============================================================
# 2. GARBAGE
# ============================================================

print("\n[2/5] Processing Garbage...")

garbage_zip = get_zip_path("garbage")

with zipfile.ZipFile(garbage_zip, "r") as zf:

    garbage_count = 0

    for name in zf.namelist():

        path = normalized_path(name)

        if not is_image(name):
            continue

        # Select img directory
        if "/img/" not in path and not path.startswith("img/"):
            continue

        data = read_zip_image(zf, name)

        if data:

            add_candidate(
                "garbage",
                data,
                ZIP_FILES["garbage"],
                name
            )

            garbage_count += 1

    print(f"Garbage candidates: {garbage_count}")


# ============================================================
# 3. WATERLOGGING
# ============================================================

print("\n[3/5] Processing Waterlogging...")

flood_zip = get_zip_path("flood")

with zipfile.ZipFile(flood_zip, "r") as zf:

    flood_count = 0

    for name in zf.namelist():

        path = normalized_path(name)

        if not is_image(name):
            continue

        # Only images folder
        if "/images/" not in path:
            continue

        if "/labels/" in path:
            continue

        data = read_zip_image(zf, name)

        if data:

            add_candidate(
                "waterlogging",
                data,
                ZIP_FILES["flood"],
                name
            )

            flood_count += 1

    print(f"Waterlogging candidates: {flood_count}")


# ============================================================
# 4. DAMAGED INFRASTRUCTURE
# DAMAGED BUILDINGS ONLY
# ============================================================

print("\n[4/5] Processing Damaged Infrastructure...")

damaged_zip = get_zip_path("damaged")

DAMAGED_FOLDER_KEYWORDS = [
    "damaged_buildings",
    "damaged_building",
]

with zipfile.ZipFile(damaged_zip, "r") as zf:

    damaged_count = 0

    for name in zf.namelist():

        path = normalized_path(name)

        if not is_image(name):
            continue

        # Only damaged building folders
        if not any(
            keyword in path
            for keyword in DAMAGED_FOLDER_KEYWORDS
        ):
            continue

        # Exclude non-damaged images
        if "non-damaged" in path or "non_damaged" in path:
            continue

        # Exclude highways
        if "highway" in path:
            continue

        # Exclude debris-only images
        if "debris" in path:
            continue

        data = read_zip_image(zf, name)

        if data:

            add_candidate(
                "damaged_infrastructure",
                data,
                ZIP_FILES["damaged"],
                name
            )

            damaged_count += 1

    print(f"Damaged infrastructure candidates: {damaged_count}")


# ============================================================
# 5. OTHER
# NORMAL BUILDINGS AND STREETS
# ============================================================

print("\n[5/5] Processing Other...")

other_zip = get_zip_path("other")

OTHER_FOLDER_KEYWORDS = [
    "buildings",
    "street",
]

with zipfile.ZipFile(other_zip, "r") as zf:

    other_count = 0

    for name in zf.namelist():

        path = normalized_path(name)

        if not is_image(name):
            continue

        # Ignore segmentation prediction folders
        if "seg_pred" in path:
            continue

        # Match exact folder names in the path
        if not any(
            keyword in path.split("/")
            for keyword in OTHER_FOLDER_KEYWORDS
        ):
            continue

        data = read_zip_image(zf, name)

        if data:

            add_candidate(
                "other",
                data,
                ZIP_FILES["other"],
                name
            )

            other_count += 1

    print(f"Other candidates: {other_count}")


# ============================================================
# DATASET SPLITTING
# 70% TRAIN | 15% VALIDATION | 15% TEST
# ============================================================

print("\nSplitting dataset...")

# Create all directories
for split in SPLITS:

    for class_name in CLASSES:

        folder = DATASET_DIR / split / class_name
        folder.mkdir(parents=True, exist_ok=True)


# Group images by class
class_data = {
    class_name: []
    for class_name in CLASSES
}

for candidate in candidates:

    class_data[candidate["class"]].append(candidate)


manifest = []

for class_name in CLASSES:

    items = class_data[class_name]

    random.shuffle(items)

    total = len(items)

    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    split_data = {
        "train": items[:train_end],
        "validation": items[train_end:val_end],
        "test": items[val_end:],
    }

    for split_name, split_items in split_data.items():

        destination = DATASET_DIR / split_name / class_name

        for index, item in enumerate(split_items):

            extension = Path(item["filename"]).suffix.lower()

            if extension not in [
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".webp"
            ]:
                extension = ".jpg"

            new_name = f"{class_name}_{index:05d}{extension}"

            destination_path = destination / new_name

            with open(destination_path, "wb") as f:
                f.write(item["data"])

            manifest.append({
                "split": split_name,
                "class": class_name,
                "new_filename": new_name,
                "source_zip": item["source"],
                "source_filename": item["filename"],
                "hash": item["hash"],
            })


# ============================================================
# GENERATE CSV MANIFEST
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

manifest_path = OUTPUT_DIR / "dataset_manifest.csv"

with open(
    manifest_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    fieldnames = [
        "split",
        "class",
        "new_filename",
        "source_zip",
        "source_filename",
        "hash",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(manifest)


# ============================================================
# FINAL DATASET SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("DATASET PREPARATION COMPLETE")
print("=" * 55)

for split_name in SPLITS:

    print(f"\n{split_name.upper()}")

    total_split = 0

    for class_name in CLASSES:

        folder = DATASET_DIR / split_name / class_name

        count = sum(
            1 for file in folder.iterdir()
            if file.is_file()
        )

        total_split += count

        print(f"{class_name}: {count}")

    print(f"TOTAL: {total_split}")


print("\nTotal unique images:", len(manifest))
print("Manifest:", manifest_path)

print("=" * 55)
