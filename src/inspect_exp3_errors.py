from pathlib import Path
from PIL import Image, ImageDraw
import pandas as pd

BASE = Path("dataset/rebuilt/validation")
CSV = Path("outputs/mobilenetv2_exp3_evaluation/misclassified_images.csv")
OUT = Path("outputs/mobilenetv2_exp3_evaluation/error_inspection.jpg")

df = pd.read_csv(CSV)

images = []
for _, row in df.iterrows():
    matches = list(BASE.rglob(row["image"]))
    if not matches:
        print("NOT FOUND:", row["image"])
        continue

    img = Image.open(matches[0]).convert("RGB")
    img.thumbnail((450, 350))

    images.append((img, row))

if not images:
    print("No images found.")
    exit()

width = 500
height = 430
sheet = Image.new("RGB", (width, height * len(images)), "white")
draw = ImageDraw.Draw(sheet)

for i, (img, row) in enumerate(images):
    y = i * height

    sheet.paste(img, (20, y + 40))

    text = (
        f"Image: {row['image']}\n"
        f"Actual: {row['actual_class']}\n"
        f"Predicted: {row['predicted_class']}\n"
        f"Confidence: {row['confidence']:.2%}"
    )

    draw.multiline_text((20, y + 5), text, fill="black", spacing=4)

sheet.save(OUT)
print("Saved:", OUT)
