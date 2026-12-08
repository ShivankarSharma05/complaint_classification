import csv
from pathlib import Path
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent.parent

VAL_DIR = BASE_DIR / "dataset" / "rebuilt" / "validation" / "waterlogging"
PREDICTIONS_CSV = BASE_DIR / "outputs" / "classwise_confidence" / "all_predictions.csv"

OUTPUT_DIR = BASE_DIR / "outputs" / "waterlogging_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THUMB_W = 250
THUMB_H = 180
LABEL_H = 75
COLS = 4

# =====================================================
# LOAD PREDICTIONS
# =====================================================

with open(PREDICTIONS_CSV, newline="") as f:
    rows = list(csv.DictReader(f))

waterlogging_rows = [
    row for row in rows
    if row["actual_class"] == "waterlogging"
]

waterlogging_rows.sort(
    key=lambda r: float(r["confidence"])
)

print("Waterlogging validation images:", len(waterlogging_rows))

# =====================================================
# IMAGE SHEET CREATION
# =====================================================

def create_sheet(records, output_name):

    if not records:
        print("No records for:", output_name)
        return

    cols = COLS
    rows_count = (len(records) + cols - 1) // cols

    sheet = Image.new(
        "RGB",
        (cols * THUMB_W, rows_count * (THUMB_H + LABEL_H)),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, record in enumerate(records):

        filename = record["filename"]

        img_path = VAL_DIR / filename

        if not img_path.exists():
            print("Missing image:", img_path)
            continue

        img = Image.open(img_path).convert("RGB")
        img.thumbnail((THUMB_W - 10, THUMB_H - 10))

        x = (i % cols) * THUMB_W
        y = (i // cols) * (THUMB_H + LABEL_H)

        paste_x = x + (THUMB_W - img.width) // 2
        paste_y = y + (THUMB_H - img.height) // 2

        sheet.paste(img, (paste_x, paste_y))

        correct = record["correct"].lower() == "true"

        status = "CORRECT" if correct else "WRONG"

        text = (
            f"{i+1}. {status}\n"
            f"Pred: {record['predicted_class']}\n"
            f"Conf: {float(record['confidence']):.3f}\n"
            f"{filename}"
        )

        draw.text(
            (x + 5, y + THUMB_H + 3),
            text,
            fill="black"
        )

    output_path = OUTPUT_DIR / output_name
    sheet.save(output_path, quality=90)

    print("Saved:", output_path)

# =====================================================
# SPLIT CORRECT / WRONG
# =====================================================

correct_records = [
    r for r in waterlogging_rows
    if r["correct"].lower() == "true"
]

wrong_records = [
    r for r in waterlogging_rows
    if r["correct"].lower() == "false"
]

# Sort both by confidence
correct_records.sort(key=lambda r: float(r["confidence"]))
wrong_records.sort(key=lambda r: float(r["confidence"]))

create_sheet(
    wrong_records,
    "waterlogging_misclassified.jpg"
)

create_sheet(
    correct_records,
    "waterlogging_correct.jpg"
)

create_sheet(
    waterlogging_rows,
    "waterlogging_all_sorted_by_confidence.jpg"
)

# =====================================================
# SUMMARY
# =====================================================

print("\n" + "=" * 50)
print("WATERLOGGING AUDIT SUMMARY")
print("=" * 50)

print("Total:", len(waterlogging_rows))
print("Correct:", len(correct_records))
print("Misclassified:", len(wrong_records))

if wrong_records:
    print("\nMisclassification breakdown:")

    breakdown = {}

    for r in wrong_records:
        predicted = r["predicted_class"]
        breakdown[predicted] = breakdown.get(predicted, 0) + 1

    for predicted, count in breakdown.items():
        print(f"{predicted}: {count}")

print("\nValidation data only.")
print("Test set not used.")
