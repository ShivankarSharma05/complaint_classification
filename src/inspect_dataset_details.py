import os
import zipfile
from collections import Counter
from PIL import Image
from io import BytesIO

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# --------------------------------------------------
# DAMAGED DATASET INSPECTION
# --------------------------------------------------

def inspect_damaged():
    path = os.path.join(DATA_DIR, "archive (damaged).zip")

    print("\n" + "=" * 60)
    print("DAMAGED DATASET")
    print("=" * 60)

    with zipfile.ZipFile(path, "r") as z:
        image_files = [
            f for f in z.namelist()
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        counts = Counter()

        for f in image_files:
            parts = f.split("/")

            # Identify the dataset category folder
            category = None

            for part in parts:
                if part.lower() in {
                    "damaged_building",
                    "damaged_buildings",
                    "damaged_highway",
                    "non-damaged_building",
                    "non-damaged_highway",
                    "debris"
                }:
                    category = part
                    break

            counts[category or "unknown"] += 1

        for category, count in counts.items():
            print(f"{category}: {count}")


# --------------------------------------------------
# FLOOD MASK INSPECTION
# --------------------------------------------------

def inspect_flood():
    path = os.path.join(DATA_DIR, "archive (flood).zip")

    print("\n" + "=" * 60)
    print("FLOOD DATASET")
    print("=" * 60)

    with zipfile.ZipFile(path, "r") as z:
        files = z.namelist()

        masks = [
            f for f in files
            if f.lower().endswith(".png")
        ]

        print("Total masks:", len(masks))

        for mask_path in masks[:5]:
            try:
                image = Image.open(
                    BytesIO(z.read(mask_path))
                )

                print("\nMask:", mask_path)
                print("Size:", image.size)
                print("Mode:", image.mode)

                print("Unique pixel values:")
                print(image.getcolors(maxcolors=1000000))

            except Exception as e:
                print("Error:", e)


# --------------------------------------------------
# OTHER DATASET INSPECTION
# --------------------------------------------------

def inspect_other():
    path = os.path.join(DATA_DIR, "archive (other).zip")

    print("\n" + "=" * 60)
    print("OTHER DATASET")
    print("=" * 60)

    with zipfile.ZipFile(path, "r") as z:
        files = z.namelist()

        categories = [
            "buildings",
            "street",
            "forest",
            "glacier",
            "mountain",
            "sea"
        ]

        for category in categories:
            count = sum(
                1 for f in files
                if f.lower().endswith(".jpg")
                and f"/{category}/" in f.lower()
            )

            print(f"{category}: {count}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    inspect_damaged()
    inspect_flood()
    inspect_other()