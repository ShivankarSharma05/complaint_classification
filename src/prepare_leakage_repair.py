from pathlib import Path
import csv

base = Path("dataset/rebuilt")
quarantine = Path("dataset/leakage_quarantine")

pairs_to_quarantine = [
    {
        "group": "G1",
        "source": base / "test/waterlogging/waterlogging_00059.jpg",
        "reason": "Confirmed duplicate of train waterlogging_00082.jpg",
    },
    {
        "group": "G2",
        "source": base / "test/other/other_00063.jpg",
        "reason": "Confirmed duplicate of train other_03274.jpg",
    },
    {
        "group": "G3",
        "source": base / "test/waterlogging/waterlogging_00058.jpg",
        "reason": "Confirmed duplicate of validation waterlogging_00001.jpg",
    },
]

print("LEAKAGE REPAIR DRY RUN")
print("=" * 60)

rows = []

for item in pairs_to_quarantine:
    src = item["source"]
    dst = quarantine / item["group"] / src.name

    status = "READY" if src.exists() else "MISSING"
    print(f"{status}: {src}")
    print(f"  Planned destination: {dst}")

    rows.append({
        "group": item["group"],
        "source": str(src),
        "destination": str(dst),
        "reason": item["reason"],
        "status": status,
    })

report = Path("outputs/remaining_duplicate_audit/repair_plan.csv")
report.parent.mkdir(parents=True, exist_ok=True)

with report.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nRepair plan saved:", report)
print("\nDRY RUN ONLY. No images were moved.")
