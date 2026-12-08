import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent
VAL_DIR = BASE_DIR / "dataset" / "rebuilt" / "validation"

MODELS = {
    "Experiment 1": BASE_DIR / "models" / "complaint_cnn_rebuilt.keras",
    "Experiment 2": BASE_DIR / "models" / "complaint_cnn_waterlogging_exp2.keras"
}

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=(224, 224),
    batch_size=32,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

y_true = np.concatenate([y.numpy() for _, y in val_ds])

print("\n" + "=" * 70)
print("MODEL COMPARISON ON IDENTICAL VALIDATION DATA")
print("=" * 70)

for name, model_path in MODELS.items():

    print("\n" + "#" * 70)
    print(name)
    print("#" * 70)

    model = tf.keras.models.load_model(model_path)

    predictions = model.predict(val_ds, verbose=0)
    y_pred = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    ))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    # Check prediction repeatability
    predictions_repeat = model.predict(val_ds, verbose=0)
    y_pred_repeat = np.argmax(predictions_repeat, axis=1)

    identical = np.array_equal(y_pred, y_pred_repeat)

    print("\nRepeat prediction consistency:", identical)

print("\nVALIDATION ONLY. TEST SET WAS NOT USED.")
