# src/audit_road_crops.py

import os
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = BASE_DIR / "outputs" / "road_crops" / "crop_report.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "road_crops"

df = pd.read_csv(CSV_PATH)

# =========================================================
# SIZE AUDIT
# =========================================================

df["area"] = df["crop_width"] * df["crop_height"]
df["min_dimension"] = df[["crop_width", "crop_height"]].min(axis=1)

print("=" * 60)
print("ROAD CROP SIZE AUDIT")
print("=" * 60)

print("Total crops:", len(df))

print("\nDimension statistics:")
print(df[["crop_width", "crop_height"]].describe())

# =========================================================
# SIZE FILTER COUNTS
# =========================================================

thresholds = [40, 64, 96, 128, 160, 224]

print("\nCrops retained by minimum dimension:")

for threshold in thresholds:

    count = (df["min_dimension"] >= threshold).sum()

    print(
        f"Minimum dimension >= {threshold}px: "
        f"{count} ({count / len(df) * 100:.2f}%)"
    )

# =========================================================
# HISTOGRAM
# =========================================================

plt.figure(figsize=(8, 5))

plt.hist(
    df["min_dimension"],
    bins=30
)

plt.title("Road Crop Minimum Dimension Distribution")
plt.xlabel("Minimum crop dimension (pixels)")
plt.ylabel("Number of crops")

plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "crop_size_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =========================================================
# SAVE AUDIT
# =========================================================

df.to_csv(
    OUTPUT_DIR / "crop_size_audit.csv",
    index=False
)

print("\nAudit saved:")
print(OUTPUT_DIR / "crop_size_audit.csv")

print("\nHistogram saved:")
print(OUTPUT_DIR / "crop_size_distribution.png")