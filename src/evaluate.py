import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VAL_DIR = os.path.join(BASE_DIR, "dataset", "rebuilt", "validation")
MODEL_PATH = os.path.join(BASE_DIR, "models", "complaint_cnn_rebuilt.keras")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

print("=" * 60)
print("REBUILT CNN MODEL VALIDATION")
print("=" * 60)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

print("\nLoading rebuilt model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Rebuilt model loaded successfully.")

y_true = np.concatenate([labels.numpy() for images, labels in val_ds])

print("\nPredicting rebuilt validation images...")
predictions = model.predict(val_ds)
y_pred = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_true, y_pred)

print("\n" + "=" * 60)
print("VALIDATION ACCURACY")
print("=" * 60)
print(f"Rebuilt Model Validation Accuracy: {accuracy * 100:.2f}%")

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
print(report)

report_path = os.path.join(OUTPUT_DIR, "rebuilt_classification_report.txt")

with open(report_path, "w") as f:
    f.write(f"Rebuilt Model Validation Accuracy: {accuracy * 100:.2f}%\n\n")
    f.write(report)

cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)))

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)
print(cm)

plt.figure(figsize=(10, 8))
plt.imshow(cm)
plt.title("Rebuilt CNN - Validation Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
plt.colorbar()

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.tight_layout()

cm_path = os.path.join(OUTPUT_DIR, "rebuilt_confusion_matrix.png")
plt.savefig(cm_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nEvaluation completed.")
print("\nSaved files:")
print(report_path)
print(cm_path)

print("\nTEST SET WAS NOT USED.")
