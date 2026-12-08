from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
import textwrap

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "outputs" / "mobilenetv2_exp4_evaluation" / "misclassified_images.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "mobilenetv2_exp4_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

print("\nCSV columns:", list(df.columns))
print("\nMisclassified records:\n")
print(df.to_string(index=False))

# Find likely image path column
path_candidates = ["image_path", "filepath", "path", "file_path", "filename", "image"]
path_col = next((c for c in path_candidates if c in df.columns), None)

if path_col is None:
    print("\nCould not automatically identify image path column.")
    print("CSV columns:", list(df.columns))
    raise SystemExit

images = []

for _, row in df.iterrows():
    img_path = Path(str(row[path_col]))

    if not img_path.is_absolute():
        img_path = BASE_DIR / img_path

    if not img_path.exists():
        # Try locating by filename within dataset
        matches = list((BASE_DIR / "dataset" / "rebuilt" / "validation").rglob(img_path.name))
        if matches:
            img_path = matches[0]

    if img_path.exists():
        images.append((row, img_path))
    else:
        print("Image not found:", img_path)

if not images:
    print("No images could be loaded.")
    raise SystemExit

W, H = 500, 420
sheet = Image.new("RGB", (W * len(images), H), "white")

for i, (row, img_path) in enumerate(images):
    img = Image.open(img_path).convert("RGB")
    img.thumbnail((450, 300))

    x = i * W + (W - img.width) // 2
    y = 10

    sheet.paste(img, (x, y))

    draw = ImageDraw.Draw(sheet)
    text = "\n".join(f"{col}: {row[col]}" for col in df.columns)

    wrapped = textwrap.fill(text, width=55)
    draw.text((i * W + 10, 320), wrapped, fill="black")

sheet.save(OUTPUT_DIR / "misclassified_review_sheet.jpg")

print("\nReview sheet saved:")
print(OUTPUT_DIR / "misclassified_review_sheet.jpg")
