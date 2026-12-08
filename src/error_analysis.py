import os
import csv
import shutil
import numpy as np
import tensorflow as tf

from PIL import Image
from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VAL_DIR = BASE_DIR / "dataset" / "rebuilt" / "validation"
MODEL_PATH = BASE_DIR / "models" / "complaint_cnn_rebuilt.keras"
OUTPUT_DIR = BASE_DIR / "outputs" / "misclassified_images"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

# =========================================================
# LOAD MODEL
# =========================================================

print("=" * 60)
print("CNN VALIDATION ERROR ANALYSIS")
print("=" * 60)

model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.")

# =========================================================
# LOAD VALIDATION DATA
# =========================================================

val_ds = tf.keras.utils.image_dataset_from_directory(
    str(VAL_DIR),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

file_paths = val_ds.file_paths

# =========================================================
# PREDICTION
# =========================================================

print("\nPredicting validation images...")

predictions = model.predict(val_ds, verbose=1)
predicted_labels = np.argmax(predictions, axis=1)

# =========================================================
# CLEAN OLD ERROR ANALYSIS OUTPUT
# =========================================================

if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_path = OUTPUT_DIR / "errors.csv"

# =========================================================
# FIND MISCLASSIFIED IMAGES
# =========================================================

errors = []

for i, file_path in enumerate(file_paths):

    actual_idx = int(val_ds.file_paths.index(file_path))
    actual_class = CLASS_NAMES[int(
        np.concatenate([labels.numpy() for _, labels in val_ds])[i]
    )]

    predicted_idx = int(predicted_labels[i])
    predicted_class = CLASS_NAMES[predicted_idx]

    if actual_class != predicted_class:

        confidence = float(predictions[i][predicted_idx])
        actual_confidence = float(
            predictions[i][CLASS_NAMES.index(actual_class)]
        )

        source = Path(file_path)

        folder_name = f"{actual_class}__predicted_as__{predicted_class}"
        destination_dir = OUTPUT_DIR / folder_name
        destination_dir.mkdir(parents=True, exist_ok=True)

        destination = destination_dir / source.name

        shutil.copy2(source, destination)

        errors.append({
            "filename": source.name,
            "actual_class": actual_class,
            "predicted_class": predicted_class,
            "predicted_confidence": confidence,
            "actual_class_probability": actual_confidence,
            "source_path": str(source)
        })

# =========================================================
# SAVE CSV
# =========================================================

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename",
            "actual_class",
            "predicted_class",
            "predicted_confidence",
            "actual_class_probability",
            "source_path"
        ]
    )

    writer.writeheader()
    writer.writerows(errors)

# =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 60)
print("ERROR ANALYSIS SUMMARY")
print("=" * 60)

print(f"Total validation images: {len(file_paths)}")
print(f"Misclassified images: {len(errors)}")
print(f"Correctly classified images: {len(file_paths) - len(errors)}")

print("\nErrors by actual class:")

for class_name in CLASS_NAMES:

    class_errors = [
        e for e in errors
        if e["actual_class"] == class_name
    ]

    print(f"{class_name}: {len(class_errors)} errors")

print("\nError categories:")

category_counts = {}

for error in errors:

    category = (
        error["actual_class"]
        + " -> "
        + error["predicted_class"]
    )

    category_counts[category] = category_counts.get(category, 0) + 1

for category, count in sorted(
    category_counts.items(),
    key=lambda x: x[1],
    reverse=True
):

    print(f"{category}: {count}")

print("\nSaved misclassified images to:")
print(OUTPUT_DIR)

print("\nCSV report:")
print(csv_path)

print("\nTEST SET WAS NOT USED.")
