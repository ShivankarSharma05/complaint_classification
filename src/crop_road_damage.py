# src/crop_road_damage.py

import os
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from io import BytesIO
import csv

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ZIP_PATH = BASE_DIR / "data" / "archive(road).zip"

OUTPUT_DIR = BASE_DIR / "outputs" / "road_crops"

REPORT_PATH = OUTPUT_DIR / "crop_report.csv"

TARGET_LABEL = "D40"

MIN_CROP_SIZE = 40

PADDING_RATIO = 0.10

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# HELPERS
# =========================================================

def find_image_in_zip(zip_file, image_name):

    image_name = image_name.replace("\\", "/")

    candidates = [
        image_name,
        image_name.split("/")[-1]
    ]

    zip_names = zip_file.namelist()

    for candidate in candidates:

        for zip_name in zip_names:

            if zip_name.replace("\\", "/").endswith(candidate):
                return zip_name

    return None


def extract_bbox(obj):

    bbox = obj.find("bndbox")

    if bbox is None:
        return None

    try:

        xmin = int(float(bbox.findtext("xmin")))
        ymin = int(float(bbox.findtext("ymin")))
        xmax = int(float(bbox.findtext("xmax")))
        ymax = int(float(bbox.findtext("ymax")))

        return xmin, ymin, xmax, ymax

    except (TypeError, ValueError):

        return None


def expand_bbox(bbox, image_width, image_height):

    xmin, ymin, xmax, ymax = bbox

    width = xmax - xmin
    height = ymax - ymin

    pad_x = int(width * PADDING_RATIO)
    pad_y = int(height * PADDING_RATIO)

    xmin = max(0, xmin - pad_x)
    ymin = max(0, ymin - pad_y)

    xmax = min(image_width, xmax + pad_x)
    ymax = min(image_height, ymax + pad_y)

    return xmin, ymin, xmax, ymax


# =========================================================
# PROCESS ZIP
# =========================================================

print("=" * 60)
print("ROAD DAMAGE D40 CROP EXTRACTION")
print("=" * 60)

if not ZIP_PATH.exists():

    raise FileNotFoundError(
        f"Road dataset ZIP not found: {ZIP_PATH}"
    )

records = []

total_xml = 0
total_d40 = 0
saved_crops = 0
invalid_boxes = 0
small_crops = 0
missing_images = 0
failed_images = 0

with zipfile.ZipFile(ZIP_PATH, "r") as zip_file:

    xml_files = [
        name for name in zip_file.namelist()
        if name.lower().endswith(".xml")
    ]

    print("XML files found:", len(xml_files))

    for xml_path in xml_files:

        total_xml += 1

        try:

            xml_data = zip_file.read(xml_path)

            root = ET.fromstring(xml_data)

        except Exception:

            continue

        filename = root.findtext("filename")

        if not filename:

            filename = os.path.basename(xml_path)
            filename = os.path.splitext(filename)[0]

        image_name = root.findtext("filename")

        if not image_name:

            image_name = (
                os.path.splitext(
                    os.path.basename(xml_path)
                )[0] + ".jpg"
            )

        image_zip_path = find_image_in_zip(
            zip_file,
            image_name
        )

        if image_zip_path is None:

            # Try common alternate extensions

            base_name = os.path.splitext(image_name)[0]

            alternatives = [
                base_name + ".jpg",
                base_name + ".jpeg",
                base_name + ".png",
                base_name + ".bmp"
            ]

            for alternative in alternatives:

                image_zip_path = find_image_in_zip(
                    zip_file,
                    alternative
                )

                if image_zip_path:
                    break

        if image_zip_path is None:

            missing_images += 1
            continue

        try:

            image_bytes = zip_file.read(image_zip_path)

            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

        except Exception:

            failed_images += 1
            continue

        image_width, image_height = image.size

        objects = root.findall("object")

        for obj in objects:

            label = obj.findtext("name")

            if label != TARGET_LABEL:
                continue

            total_d40 += 1

            bbox = extract_bbox(obj)

            if bbox is None:

                invalid_boxes += 1
                continue

            xmin, ymin, xmax, ymax = bbox

            # Validate original coordinates

            if (
                xmax <= xmin or
                ymax <= ymin
            ):

                invalid_boxes += 1
                continue

            # Expand crop slightly

            bbox = expand_bbox(
                bbox,
                image_width,
                image_height
            )

            xmin, ymin, xmax, ymax = bbox

            crop_width = xmax - xmin
            crop_height = ymax - ymin

            if (
                crop_width < MIN_CROP_SIZE or
                crop_height < MIN_CROP_SIZE
            ):

                small_crops += 1
                continue

            crop = image.crop(
                (xmin, ymin, xmax, ymax)
            )

            # Save crop

            crop_filename = (
                f"{Path(xml_path).stem}_"
                f"D40_{saved_crops:05d}.jpg"
            )

            crop_path = OUTPUT_DIR / crop_filename

            crop.save(
                crop_path,
                quality=95
            )

            records.append({

                "crop_path": str(crop_path),

                "source_image": image_zip_path,

                "xml_file": xml_path,

                "label": TARGET_LABEL,

                "xmin": xmin,

                "ymin": ymin,

                "xmax": xmax,

                "ymax": ymax,

                "crop_width": crop_width,

                "crop_height": crop_height

            })

            saved_crops += 1

# =========================================================
# REPORT
# =========================================================

with open(
    REPORT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    if records:

        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()

        writer.writerows(records)

# =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 60)
print("EXTRACTION SUMMARY")
print("=" * 60)

print("XML files processed:", total_xml)
print("D40 annotations found:", total_d40)
print("Crops saved:", saved_crops)
print("Invalid boxes:", invalid_boxes)
print("Small crops skipped:", small_crops)
print("Missing images:", missing_images)
print("Failed images:", failed_images)

print("\nCrop directory:")
print(OUTPUT_DIR)

print("\nReport:")
print(REPORT_PATH)

print("\nExtraction completed.")