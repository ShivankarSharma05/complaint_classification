from pathlib import Path
import csv

output = Path("outputs/remaining_duplicate_audit")
output.mkdir(parents=True, exist_ok=True)

groups = [
    {
        "group_id": "G1",
        "status": "confirmed",
        "image_1": "dataset/rebuilt/train/waterlogging/waterlogging_00082.jpg",
        "image_2": "dataset/rebuilt/test/waterlogging/waterlogging_00059.jpg",
        "reason": "Visually confirmed same photograph",
    },
    {
        "group_id": "G2",
        "status": "confirmed",
        "image_1": "dataset/rebuilt/train/other/other_03274.jpg",
        "image_2": "dataset/rebuilt/test/other/other_00063.jpg",
        "reason": "Visually confirmed same photograph",
    },
    {
        "group_id": "G3",
        "status": "confirmed",
        "image_1": "dataset/rebuilt/validation/waterlogging/waterlogging_00001.jpg",
        "image_2": "dataset/rebuilt/test/waterlogging/waterlogging_00058.jpg",
        "reason": "Visually confirmed same photograph",
    },
    {
        "group_id": "G4",
        "status": "provisional",
        "image_1": "dataset/rebuilt/train/road_damage/India_000209_D40_00042.jpg",
        "image_2": "dataset/rebuilt/validation/road_damage/India_000914_D40_00205.jpg",
        "reason": "Visually suspicious similarity; not conclusively confirmed",
    },
]

csv_path = output / "verified_duplicate_groups.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=groups[0].keys())
    writer.writeheader()
    writer.writerows(groups)

print(f"Created: {csv_path}")
print("\nFile existence check:")

for group in groups:
    for key in ("image_1", "image_2"):
        p = Path(group[key])
        print(f"{'OK' if p.exists() else 'MISSING'} | {p}")

print("\nNo dataset files were modified.")
