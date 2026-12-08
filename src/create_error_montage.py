# src/create_error_montage.py

import os
import random
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CSV_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "wrong_predictions",
    "wrong_predictions.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "wrong_predictions"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Focus on the two most important failure patterns
pairs = [
    ("road_damage", "waterlogging"),
    ("damaged_infrastructure", "waterlogging"),
    ("waterlogging", "other")
]

SAMPLES_PER_PAIR = 12

selected = []

for actual, predicted in pairs:

    subset = df[
        (df["actual_class"] == actual) &
        (df["predicted_class"] == predicted)
    ]

    subset = subset.sample(
        n=min(len(subset), SAMPLES_PER_PAIR),
        random_state=42
    )

    selected.extend(subset.to_dict("records"))

# =========================================================
# CREATE MONTAGE
# =========================================================

cols = 4
rows = (len(selected) + cols - 1) // cols

fig, axes = plt.subplots(
    rows,
    cols,
    figsize=(16, rows * 4)
)

axes = axes.flatten()

for i, record in enumerate(selected):

    image_path = record["image_path"]

    actual = record["actual_class"]
    predicted = record["predicted_class"]
    confidence = record["confidence"]

    try:

        img = Image.open(image_path).convert("RGB")

        axes[i].imshow(img)

        axes[i].set_title(
            f"Actual: {actual}\n"
            f"Pred: {predicted} ({confidence:.2f})",
            fontsize=9
        )

        axes[i].axis("off")

    except Exception as e:

        axes[i].text(
            0.5,
            0.5,
            f"Failed to load\n{e}",
            ha="center"
        )

        axes[i].axis("off")

# Remove unused axes

for i in range(len(selected), len(axes)):
    axes[i].axis("off")

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "error_montage.png"
)

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Montage saved:")
print(output_path)

print("Images displayed:", len(selected))