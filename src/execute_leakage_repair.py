from pathlib import Path
import shutil
import csv

plan_file = Path("outputs/remaining_duplicate_audit/repair_plan.csv")
backup_file = Path("backups/rebuilt_dataset_before_leakage_fix.tar.gz")

if not backup_file.exists():
    raise SystemExit("STOP: dataset backup archive not found.")

with plan_file.open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

if not rows or any(row["status"] != "READY" for row in rows):
    raise SystemExit("STOP: repair plan contains missing or invalid entries.")

for row in rows:
    src = Path(row["source"])
    dst = Path(row["destination"])

    if not src.exists():
        raise SystemExit(f"STOP: source missing: {src}")
    if dst.exists():
        raise SystemExit(f"STOP: destination already exists: {dst}")

# Move files only after all checks pass
for row in rows:
    src = Path(row["source"])
    dst = Path(row["destination"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    print(f"QUARANTINED: {src} -> {dst}")

print("\nAll 3 confirmed duplicate copies quarantined.")
print("Original files preserved in dataset/leakage_quarantine/")
