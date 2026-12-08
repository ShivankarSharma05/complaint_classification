from pathlib import Path
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "dataset" / "rebuilt" / "train" / "waterlogging"
OUTPUT_DIR = BASE_DIR / "outputs" / "waterlogging_train_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted([
    p for p in TRAIN_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
])

THUMB_W = 220
THUMB_H = 160
LABEL_H = 30
COLS = 4
PER_SHEET = 80

print("Total waterlogging training images:", len(files))

for sheet_num in range((len(files) + PER_SHEET - 1) // PER_SHEET):

    batch = files[sheet_num * PER_SHEET:(sheet_num + 1) * PER_SHEET]

    rows = (len(batch) + COLS - 1) // COLS

    sheet = Image.new(
        "RGB",
        (COLS * THUMB_W, rows * (THUMB_H + LABEL_H)),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, path in enumerate(batch):

        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((THUMB_W - 10, THUMB_H - 10))

            x = (i % COLS) * THUMB_W
            y = (i // COLS) * (THUMB_H + LABEL_H)

            paste_x = x + (THUMB_W - img.width) // 2
            paste_y = y + (THUMB_H - img.height) // 2

            sheet.paste(img, (paste_x, paste_y))

            draw.text(
                (x + 5, y + THUMB_H + 2),
                path.name,
                fill="black"
            )

        except Exception as e:
            print("Failed:", path.name, e)

    output_path = OUTPUT_DIR / f"waterlogging_train_sheet_{sheet_num + 1}.jpg"
    sheet.save(output_path, quality=90)

    print("Saved:", output_path)

print("\nCompleted.")
