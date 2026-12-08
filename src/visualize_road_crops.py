# src/visualize_road_crops.py

import os
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CSV_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "road_crops",
    "crop_report.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "road_crops",
    "road_crop_montage.png"
)

df = pd.read_csv(CSV_PATH)

# Random sample
SAMPLE_SIZE = min(40, len(df))

samples = df.sample(
    n=SAMPLE_SIZE,
    random_state=42
).reset_index(drop=True)

cols = 5
rows = (SAMPLE_SIZE + cols - 1) // cols

fig, axes = plt.subplots(
    rows,
    cols,
    figsize=(15, rows * 3)
)

axes = axes.flatten()

for i, row in samples.iterrows():

    image_path = row["crop_path"]

    try:

        img = Image.open(image_path).convert("RGB")

        axes[i].imshow(img)

        axes[i].set_title(
            f"{img.width}x{img.height}",
            fontsize=9
        )

        axes[i].axis("off")

    except Exception as e:

        axes[i].text(
            0.5,
            0.5,
            f"Error: {e}",
            ha="center"
        )

        axes[i].axis("off")

for i in range(SAMPLE_SIZE, len(axes)):
    axes[i].axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Contact sheet saved:")
print(OUTPUT_PATH)

print("Images displayed:", SAMPLE_SIZE)