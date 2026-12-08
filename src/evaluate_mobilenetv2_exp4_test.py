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

TEST_DIR = BASE_DIR / "dataset" / "rebuilt" / "test"
MODEL_PATH = BASE_DIR / "models" / "complaint_mobilenetv2_exp4.keras"
OUTPUT_DIR = BASE_DIR / "outputs" / "mobilenetv2_exp4_test_evaluation"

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
print("FINAL TEST SET EVALUATION - EXPERIMENT 4")
print("=" * 60)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="int"
)

print("\nClass order:", test_ds.class_names)

if test_ds.class_names != CLASS_NAMES:
    raise ValueError(
        "Class ordering mismatch! Evaluation stopped."
    )

print("\nLoading frozen model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

print("\nRunning predictions...")
predictions = model.predict(test_ds, verbose=1)

y_pred = np.argmax(predictions, axis=1)
confidence = np.max(predictions, axis=1)

accuracy = accuracy_score(y_true, y_pred)

print("\n" + "=" * 60)
print("FINAL TEST CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print(report)

print(f"\nFINAL TEST ACCURACY: {accuracy:.6f}")
print(f"FINAL TEST ACCURACY: {accuracy * 100:.2f}%")

# Save classification report
with open(OUTPUT_DIR / "classification_report.txt", "w") as f:
    f.write("FINAL TEST SET EVALUATION - EXPERIMENT 4\n\n")
    f.write(report)
    f.write(f"\nAccuracy: {accuracy:.6f}\n")
    f.write(f"Accuracy percentage: {accuracy * 100:.2f}%\n")

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Experiment 4 - Final Test Confusion Matrix")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)
plt.close()

# Class-wise accuracy
classwise = []

for i, class_name in enumerate(CLASS_NAMES):
    total = int(np.sum(y_true == i))
    correct = int(np.sum((y_true == i) & (y_pred == i)))
    incorrect = total - correct

    class_acc = correct / total if total else 0

    classwise.append({
        "class": class_name,
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": class_acc
    })

classwise_df = pd.DataFrame(classwise)

print("\n" + "=" * 60)
print("CLASS-WISE TEST ACCURACY")
print("=" * 60)

print(classwise_df.to_string(index=False))

classwise_df.to_csv(
    OUTPUT_DIR / "classwise_accuracy.csv",
    index=False
)

# Individual predictions
file_paths = test_ds.file_paths

prediction_df = pd.DataFrame({
    "image": [Path(p).name for p in file_paths],
    "actual_class": [CLASS_NAMES[i] for i in y_true],
    "predicted_class": [CLASS_NAMES[i] for i in y_pred],
    "confidence": confidence,
    "correct": y_true == y_pred
})

prediction_df.to_csv(
    OUTPUT_DIR / "all_predictions.csv",
    index=False
)

# Misclassified samples
errors = prediction_df[
    prediction_df["correct"] == False
]

errors.to_csv(
    OUTPUT_DIR / "misclassified_images.csv",
    index=False
)

print("\nMisclassified images:", len(errors))

print("\nFiles saved:")
print(OUTPUT_DIR)

print("\n" + "=" * 60)
print("FINAL TEST EVALUATION COMPLETED")
print("TEST SET USED ONLY FOR FINAL EVALUATION.")
print("NO TRAINING OR MODEL SELECTION WAS PERFORMED.")
print("=" * 60)
