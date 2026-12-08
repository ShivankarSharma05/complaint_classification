# src/inspect_predictions.py

import os
import csv
import numpy as np
import tensorflow as tf

from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VAL_DIR = BASE_DIR / "dataset" / "validation"
MODEL_PATH = BASE_DIR / "models" / "complaint_cnn.keras"
OUTPUT_DIR = BASE_DIR / "outputs" / "wrong_predictions"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================

dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

model = tf.keras.models.load_model(MODEL_PATH)

# =========================================================
# PREDICT
# =========================================================

y_true = np.concatenate([
    labels.numpy()
    for images, labels in dataset
])

predictions = model.predict(dataset)

y_pred = np.argmax(predictions, axis=1)

# =========================================================
# FIND VALIDATION FILES
# =========================================================

file_paths = []

for class_name in CLASS_NAMES:

    folder = VAL_DIR / class_name

    files = sorted([
        str(p)
        for p in folder.iterdir()
        if p.is_file()
    ])

    file_paths.extend(files)

# =========================================================
# SAVE MISCLASSIFIED RESULTS
# =========================================================

csv_path = OUTPUT_DIR / "wrong_predictions.csv"

wrong_indices = np.where(y_true != y_pred)[0]

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "image_path",
        "actual_class",
        "predicted_class",
        "confidence"
    ])

    for idx in wrong_indices:

        confidence = float(predictions[idx][y_pred[idx]])

        writer.writerow([
            file_paths[idx],
            CLASS_NAMES[y_true[idx]],
            CLASS_NAMES[y_pred[idx]],
            confidence
        ])

# =========================================================
# SAVE WRONG IMAGES
# =========================================================

print("\nSaving misclassified images...")

for idx in wrong_indices:

    actual = CLASS_NAMES[y_true[idx]]
    predicted = CLASS_NAMES[y_pred[idx]]

    image_path = file_paths[idx]

    confidence = float(predictions[idx][y_pred[idx]])

    filename = os.path.basename(image_path)

    output_filename = (
        f"{actual}_pred_{predicted}_"
        f"{confidence:.2f}_{filename}"
    )

    output_path = OUTPUT_DIR / output_filename

    tf.io.gfile.copy(
        image_path,
        str(output_path),
        overwrite=True
    )

# =========================================================
# SUMMARY
# =========================================================

print("\nInspection completed.")

print("Total validation images:", len(y_true))
print("Incorrect predictions:", len(wrong_indices))

print("\nWrong prediction images saved at:")
print(OUTPUT_DIR)

print("\nCSV saved at:")
print(csv_path)