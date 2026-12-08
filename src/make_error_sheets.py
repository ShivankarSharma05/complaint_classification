from pathlib import Path
from PIL import Image, ImageDraw
import math

BASE = Path(__file__).resolve().parent.parent
ERROR_DIR = BASE / "outputs" / "misclassified_images"
OUTPUT = BASE / "outputs"

thumb_w, thumb_h = 240, 200
label_h = 55
cols = 3

for folder in sorted(ERROR_DIR.iterdir()):

    if not folder.is_dir():
        continue

    files = sorted([
        f for f in folder.iterdir()
        if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    ])

    if not files:
        continue

    rows = math.ceil(len(files) / cols)

    sheet = Image.new(
        "RGB",
        (cols * thumb_w, rows * (thumb_h + label_h)),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, file in enumerate(files):

        img = Image.open(file).convert("RGB")
        img.thumbnail((thumb_w - 10, thumb_h - 10))

        x = (i % cols) * thumb_w
        y = (i // cols) * (thumb_h + label_h)

        paste_x = x + (thumb_w - img.width) // 2
        paste_y = y + (thumb_h - img.height) // 2

        sheet.paste(img, (paste_x, paste_y))

        draw.text(
            (x + 5, y + thumb_h + 3),
            file.name[:35],
            fill="black"
        )

    output_file = OUTPUT / f"error_sheet_{folder.name}.jpg"
    sheet.save(output_file, quality=90)

    print("Saved:", output_file)

print("\nAll contact sheets generated.")
