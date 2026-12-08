import csv
import numpy as np
import tensorflow as tf

from pathlib import Path
from collections import defaultdict

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VAL_DIR = BASE_DIR / "dataset" / "rebuilt" / "validation"
MODEL_PATH = BASE_DIR / "models" / "complaint_cnn_rebuilt.keras"

OUTPUT_DIR = BASE_DIR / "outputs" / "classwise_confidence"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
# LOAD DATA
# =========================================================

print("=" * 65)
print("CLASS-WISE CONFIDENCE ANALYSIS")
print("=" * 65)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

y_true = np.concatenate([
    labels.numpy() for images, labels in val_ds
])

# Recreate dataset because it was iterated above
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

print("\nLoading Experiment 1 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded.")

# =========================================================
# PREDICTIONS
# =========================================================

print("\nRunning predictions...")

probabilities = model.predict(val_ds, verbose=1)

y_pred = np.argmax(probabilities, axis=1)
confidence = np.max(probabilities, axis=1)

correct = y_true == y_pred

# =========================================================
# CLASS-WISE METRICS
# =========================================================

print("\n" + "=" * 65)
print("CLASS-WISE ANALYSIS")
print("=" * 65)

class_results = []

for class_idx, class_name in enumerate(CLASS_NAMES):

    indices = np.where(y_true == class_idx)[0]

    class_conf = confidence[indices]
    class_correct = correct[indices]

    correct_conf = class_conf[class_correct]
    incorrect_conf = class_conf[~class_correct]

    accuracy = np.mean(class_correct) if len(indices) else 0

    avg_conf = np.mean(class_conf) if len(indices) else 0

    avg_correct_conf = (
        np.mean(correct_conf) if len(correct_conf) else 0
    )

    avg_incorrect_conf = (
        np.mean(incorrect_conf) if len(incorrect_conf) else 0
    )

    result = {
        "class": class_name,
        "total": len(indices),
        "correct": int(np.sum(class_correct)),
        "incorrect": int(np.sum(~class_correct)),
        "accuracy": float(accuracy),
        "average_confidence": float(avg_conf),
        "correct_avg_confidence": float(avg_correct_conf),
        "incorrect_avg_confidence": float(avg_incorrect_conf)
    }

    class_results.append(result)

    print(f"\nClass: {class_name}")
    print(f"Total images: {result['total']}")
    print(f"Correct: {result['correct']}")
    print(f"Incorrect: {result['incorrect']}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Average confidence: {avg_conf * 100:.2f}%")
    print(f"Correct prediction confidence: {avg_correct_conf * 100:.2f}%")
    print(f"Incorrect prediction confidence: {avg_incorrect_conf * 100:.2f}%")

# =========================================================
# SAVE CLASS-WISE CSV
# =========================================================

class_csv = OUTPUT_DIR / "classwise_metrics.csv"

with open(class_csv, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(class_results[0].keys())
    )

    writer.writeheader()
    writer.writerows(class_results)

# =========================================================
# CONFIDENCE BINS
# =========================================================

bins = [
    (0.0, 0.40),
    (0.40, 0.60),
    (0.60, 0.80),
    (0.80, 1.01)
]

bin_results = []

print("\n" + "=" * 65)
print("CONFIDENCE BIN ANALYSIS")
print("=" * 65)

for low, high in bins:

    indices = np.where(
        (confidence >= low) &
        (confidence < high)
    )[0]

    total = len(indices)

    if total == 0:
        accuracy = 0
    else:
        accuracy = np.mean(correct[indices])

    result = {
        "confidence_range": f"{low:.0%}-{min(high,1.0):.0%}",
        "total_predictions": total,
        "correct_predictions": int(np.sum(correct[indices])),
        "incorrect_predictions": int(np.sum(~correct[indices])),
        "accuracy": float(accuracy)
    }

    bin_results.append(result)

    print(
        f"{result['confidence_range']} | "
        f"Count: {total} | "
        f"Correct: {result['correct_predictions']} | "
        f"Accuracy: {accuracy * 100:.2f}%"
    )

bin_csv = OUTPUT_DIR / "confidence_bins.csv"

with open(bin_csv, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(bin_results[0].keys())
    )

    writer.writeheader()
    writer.writerows(bin_results)

# =========================================================
# CONFUSION ANALYSIS
# =========================================================

confusion = np.zeros(
    (len(CLASS_NAMES), len(CLASS_NAMES)),
    dtype=int
)

for actual, predicted in zip(y_true, y_pred):
    confusion[actual][predicted] += 1

print("\n" + "=" * 65)
print("CONFUSION MATRIX")
print("=" * 65)

print("Rows = Actual | Columns = Predicted\n")

print(" " * 22 + " | ".join(CLASS_NAMES))

for i, class_name in enumerate(CLASS_NAMES):

    print(
        f"{class_name:22s} | " +
        " | ".join(str(x) for x in confusion[i])
    )

confusion_csv = OUTPUT_DIR / "confusion_matrix.csv"

with open(confusion_csv, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow(["Actual/Predicted"] + CLASS_NAMES)

    for i, class_name in enumerate(CLASS_NAMES):
        writer.writerow([class_name] + confusion[i].tolist())

# =========================================================
# INDIVIDUAL PREDICTION CSV
# =========================================================

image_paths = []

for class_name in CLASS_NAMES:

    class_dir = VAL_DIR / class_name

    files = sorted([
        p for p in class_dir.iterdir()
        if p.suffix.lower() in
        {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ])

    image_paths.extend(files)

prediction_csv = OUTPUT_DIR / "all_predictions.csv"

with open(prediction_csv, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename",
            "actual_class",
            "predicted_class",
            "confidence",
            "correct"
        ]
    )

    writer.writeheader()

    for i in range(len(image_paths)):

        writer.writerow({
            "filename": image_paths[i].name,
            "actual_class": CLASS_NAMES[y_true[i]],
            "predicted_class": CLASS_NAMES[y_pred[i]],
            "confidence": float(confidence[i]),
            "correct": bool(correct[i])
        })

# =========================================================
# OVERALL SUMMARY
# =========================================================

print("\n" + "=" * 65)
print("OVERALL SUMMARY")
print("=" * 65)

print("Total validation images:", len(y_true))
print("Correct:", int(np.sum(correct)))
print("Incorrect:", int(np.sum(~correct)))
print("Accuracy:", f"{np.mean(correct) * 100:.2f}%")
print("Mean confidence:", f"{np.mean(confidence) * 100:.2f}%")

print("\nFiles saved:")
print(class_csv)
print(bin_csv)
print(confusion_csv)
print(prediction_csv)

print("\nVALIDATION DATA ONLY.")
print("TEST SET WAS NOT USED.")
