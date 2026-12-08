import os
import zipfile
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def inspect_zip(zip_path):
    print("\n" + "=" * 70)
    print(f"DATASET: {os.path.basename(zip_path)}")
    print("=" * 70)

    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            files = z.namelist()

            images = [
                f for f in files
                if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
            ]

            print(f"Total files: {len(files)}")
            print(f"Total images: {len(images)}")

            folder_counts = Counter()

            for image in images:
                parts = image.split("/")

                # Count images in their nearest containing folder
                if len(parts) >= 2:
                    folder = parts[-2]
                else:
                    folder = "root"

                folder_counts[folder] += 1

            print("\nImages by folder:")

            for folder, count in folder_counts.most_common():
                print(f"  {folder}: {count}")

            print("\nSample image paths:")

            for image in images[:10]:
                print(f"  {image}")

            print("\nOther file types:")

            other_files = [
                f for f in files
                if os.path.splitext(f)[1].lower() not in IMAGE_EXTENSIONS
                and not f.endswith("/")
            ]

            for file in other_files[:15]:
                print(f"  {file}")

    except zipfile.BadZipFile:
        print("ERROR: This ZIP file is corrupted or invalid.")

def main():
    if not os.path.exists(DATA_DIR):
        print(f"Data folder not found: {DATA_DIR}")
        return

    zip_files = [
        os.path.join(DATA_DIR, f)
        for f in os.listdir(DATA_DIR)
        if f.lower().endswith(".zip")
    ]

    if not zip_files:
        print("No ZIP files found in data folder.")
        return

    print(f"Found {len(zip_files)} ZIP datasets.")

    for zip_path in zip_files:
        inspect_zip(zip_path)

if __name__ == "__main__":
    main()
    