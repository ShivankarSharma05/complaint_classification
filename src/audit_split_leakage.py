from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import csv

BASE = Path("dataset/rebuilt")
SPLITS = ["train", "validation", "test"]

hash_map = defaultdict(list)

for split in SPLITS:
    folder = BASE / split

    if not folder.exists():
        print("Missing split:", folder)
        continue

    for img in folder.rglob("*"):
        if not img.is_file():
            continue

        try:
            digest = sha256(img.read_bytes()).hexdigest()
            hash_map[digest].append((split, img))
        except Exception as e:
            print("Error reading:", img, e)

cross_split_duplicates = []

for digest, entries in hash_map.items():
    splits_present = set(split for split, _ in entries)

    if len(splits_present) > 1:
        cross_split_duplicates.append(entries)

print("=" * 60)
print("EXACT DUPLICATE LEAKAGE AUDIT")
print("=" * 60)
print("Cross-split duplicate groups:", len(cross_split_duplicates))

for i, entries in enumerate(cross_split_duplicates, 1):
    print(f"\nDuplicate group {i}:")
    for split, path in entries:
        print(f"  [{split}] {path}")

OUT = Path("outputs/split_leakage_audit.csv")
OUT.parent.mkdir(exist_ok=True)

with OUT.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["duplicate_group", "split", "image_path", "sha256"])

    for i, entries in enumerate(cross_split_duplicates, 1):
        for split, path in entries:
            digest = sha256(path.read_bytes()).hexdigest()
            writer.writerow([i, split, str(path), digest])

print("\nReport saved:", OUT)
