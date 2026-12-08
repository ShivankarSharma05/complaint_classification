import csv
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image, ImageDraw
from collections import Counter

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VAL_DIR = BASE_DIR / "dataset" / "rebuilt" / "validation"

MODEL_PATH = BASE_DIR / "models" / "complaint_cnn_rebuilt.keras"

OUTPUT_DIR = BASE_DIR / "outputs" / "confidence_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
TOP_N = 50

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# =========================================================
# IMAGE FILE LIST
# =========================================================

image_paths = []

for class_name in CLASS_NAMES:

    class_dir = VAL_DIR / class_name

    files = sorted([
        f for f in class_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ])

    image_paths.extend(files)

print("=" * 60)
print("CONFIDENCE ANALYSIS - EXPERIMENT 1")
print("=" * 60)

print("Validation images:", len(image_paths))

# =========================================================
# LOAD VALIDATION DATA
# =========================================================

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

# =========================================================
# LOAD MODEL
# =========================================================

print("\nLoading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded.")

# =========================================================
# TRUE LABELS
# =========================================================

y_true = np.concatenate([
    labels.numpy()
    for images, labels in val_ds
])

# =========================================================
# PREDICTIONS
# =========================================================

print("\nPredicting...")

probabilities = model.predict(val_ds, verbose=1)

y_pred = np.argmax(probabilities, axis=1)

confidence = np.max(probabilities, axis=1)

# =========================================================
# ANALYSIS
# =========================================================

records = []

for i in range(len(image_paths)):

    actual = CLASS_NAMES[y_true[i]]
    predicted = CLASS_NAMES[y_pred[i]]

    records.append({
        "index": i,
        "filename": image_paths[i].name,
        "filepath": str(image_paths[i]),
        "actual_class": actual,
        "predicted_class": predicted,
        "confidence": float(confidence[i]),
        "correct": actual == predicted
    })

# Lowest confidence first
records_sorted = sorted(
    records,
    key=lambda x: x["confidence"]
)

top_records = records_sorted[:TOP_N]

# =========================================================
# CSV
# =========================================================

csv_path = OUTPUT_DIR / "lowest_confidence_50.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename",
            "actual_class",
            "predicted_class",
            "confidence",
            "correct",
            "filepath"
        ]
    )

    writer.writeheader()

    for record in top_records:
        writer.writerow({
            "filename": record["filename"],
            "actual_class": record["actual_class"],
            "predicted_class": record["predicted_class"],
            "confidence": record["confidence"],
            "correct": record["correct"],
            "filepath": record["filepath"]
        })

# =========================================================
# PRINT RESULTS
# =========================================================

print("\n" + "=" * 60)
print("50 LOWEST-CONFIDENCE PREDICTIONS")
print("=" * 60)

for i, record in enumerate(top_records, 1):

    print(
        f"{i:02d}. "
        f"Actual: {record['actual_class']} | "
        f"Predicted: {record['predicted_class']} | "
        f"Confidence: {record['confidence']:.4f} | "
        f"Correct: {record['correct']} | "
        f"{record['filename']}"
    )

# =========================================================
# SUMMARY
# =========================================================

low_conf_correct = sum(
    record["correct"]
    for record in top_records
)

low_conf_wrong = TOP_N - low_conf_correct

print("\nCorrect among 50:", low_conf_correct)
print("Incorrect among 50:", low_conf_wrong)

# =========================================================
# CONTACT SHEET
# =========================================================

THUMB_W = 220
THUMB_H = 180
LABEL_H = 75
COLS = 4

ROWS = int(np.ceil(len(top_records) / COLS))

sheet = Image.new(
    "RGB",
    (COLS * THUMB_W, ROWS * (THUMB_H + LABEL_H)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, record in enumerate(top_records):

    img = Image.open(record["filepath"]).convert("RGB")

    img.thumbnail((THUMB_W - 10, THUMB_H - 10))

    x = (i % COLS) * THUMB_W
    y = (i // COLS) * (THUMB_H + LABEL_H)

    paste_x = x + (THUMB_W - img.width) // 2
    paste_y = y + (THUMB_H - img.height) // 2

    sheet.paste(img, (paste_x, paste_y))

    status = "CORRECT" if record["correct"] else "WRONG"

    text = (
        f"{i+1}. {status}\n"
        f"Actual: {record['actual_class']}\n"
        f"Pred: {record['predicted_class']}\n"
        f"Conf: {record['confidence']:.3f}"
    )

    draw.text(
        (x + 5, y + THUMB_H + 3),
        text,
        fill="black"
    )

sheet_path = OUTPUT_DIR / "lowest_confidence_50.jpg"

sheet.save(sheet_path, quality=90)

# =========================================================
# FINAL
# =========================================================

print("\n" + "=" * 60)
print("CONFIDENCE ANALYSIS COMPLETED")
print("=" * 60)

print("CSV:", csv_path)
print("Contact sheet:", sheet_path)

print("\nVALIDATION DATA ONLY.")
print("TEST SET WAS NOT USED.")
