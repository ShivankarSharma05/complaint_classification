import tensorflow as tf
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent

VAL_DIR = BASE_DIR / "dataset" / "rebuilt" / "validation"
MODEL_PATH = BASE_DIR / "models" / "complaint_mobilenetv2_exp3.keras"
OUTPUT_DIR = BASE_DIR / "outputs" / "mobilenetv2_exp3_evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("=" * 60)
print("EXPERIMENT 3 - MOBILE NET V2 EVALUATION")
print("=" * 60)

# ------------------------------------------------------------
# LOAD VALIDATION DATA
# ------------------------------------------------------------

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------

print("\nLoading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

# ------------------------------------------------------------
# PREDICTIONS
# ------------------------------------------------------------

print("\nRunning predictions...")
probabilities = model.predict(val_ds)

predicted_labels = np.argmax(probabilities, axis=1)
confidence = np.max(probabilities, axis=1)

true_labels = np.concatenate([
    labels.numpy() for images, labels in val_ds
])

# ------------------------------------------------------------
# METRICS
# ------------------------------------------------------------

accuracy = accuracy_score(true_labels, predicted_labels)

report = classification_report(
    true_labels,
    predicted_labels,
    target_names=CLASS_NAMES,
    digits=4
)

cm = confusion_matrix(true_labels, predicted_labels)

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(report)
print("Accuracy:", accuracy)

# ------------------------------------------------------------
# SAVE REPORT
# ------------------------------------------------------------

report_path = OUTPUT_DIR / "classification_report.txt"

with open(report_path, "w") as f:
    f.write("EXPERIMENT 3 - MOBILENETV2\n\n")
    f.write(f"Accuracy: {accuracy:.4f}\n\n")
    f.write(report)
    f.write("\n\nConfusion Matrix:\n")
    f.write(np.array2string(cm))

# ------------------------------------------------------------
# CONFUSION MATRIX
# ------------------------------------------------------------

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Experiment 3 - MobileNetV2 Confusion Matrix")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

cm_path = OUTPUT_DIR / "confusion_matrix.png"
plt.savefig(cm_path, dpi=300)
plt.close()

# ------------------------------------------------------------
# SAVE INDIVIDUAL PREDICTIONS
# ------------------------------------------------------------

file_paths = val_ds.file_paths

prediction_rows = []

for i in range(len(true_labels)):
    prediction_rows.append({
        "image": Path(file_paths[i]).name,
        "actual_class": CLASS_NAMES[int(true_labels[i])],
        "predicted_class": CLASS_NAMES[int(predicted_labels[i])],
        "confidence": float(confidence[i]),
        "correct": bool(true_labels[i] == predicted_labels[i])
    })

df = pd.DataFrame(prediction_rows)

df.to_csv(
    OUTPUT_DIR / "all_predictions.csv",
    index=False
)

# ------------------------------------------------------------
# CLASS-WISE METRICS
# ------------------------------------------------------------

class_metrics = []

for i, class_name in enumerate(CLASS_NAMES):

    mask = true_labels == i

    total = int(np.sum(mask))
    correct = int(np.sum(predicted_labels[mask] == i))
    incorrect = total - correct

    class_metrics.append({
        "class": class_name,
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": correct / total if total else 0
    })

class_df = pd.DataFrame(class_metrics)

class_df.to_csv(
    OUTPUT_DIR / "classwise_accuracy.csv",
    index=False
)

# ------------------------------------------------------------
# MISCLASSIFIED IMAGES
# ------------------------------------------------------------

errors = df[df["correct"] == False]

errors.to_csv(
    OUTPUT_DIR / "misclassified_images.csv",
    index=False
)

# ------------------------------------------------------------
# FINAL
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("CLASS-WISE ACCURACY")
print("=" * 60)

print(class_df.to_string(index=False))

print("\nMisclassified images:", len(errors))

print("\nFiles saved:")
print(OUTPUT_DIR)

print("\nVALIDATION DATA ONLY.")
print("TEST SET WAS NOT USED.")
