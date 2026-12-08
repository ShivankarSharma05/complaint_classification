import hashlib
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "rebuilt"

SPLITS = ["train", "validation"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

hash_map = defaultdict(list)

for split in SPLITS:
    split_dir = DATASET_DIR / split

    for class_dir in split_dir.iterdir():
        if not class_dir.is_dir():
            continue

        for img in class_dir.iterdir():
            if img.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                digest = hashlib.sha256(img.read_bytes()).hexdigest()
                hash_map[digest].append(
                    (split, class_dir.name, img.name)
                )
            except Exception as e:
                print("ERROR:", img, e)

print("=" * 60)
print("TRAIN-VALIDATION DUPLICATE AUDIT")
print("=" * 60)

duplicates = 0

for digest, files in hash_map.items():
    splits_found = {f[0] for f in files}

    if len(splits_found) > 1:
        duplicates += 1

        print("\nDuplicate across splits:")
        for item in files:
            print(item)

print("\nCross-split duplicate groups:", duplicates)
print("TEST SET WAS NOT CHECKED.")
