# src/train.py

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "rebuilt"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

# EXPERIMENT 2: Separate model
MODEL_PATH = MODEL_DIR / "complaint_cnn_waterlogging_exp2.keras"

# Controlled adjustment
WATERLOGGING_MULTIPLIER = 1.4

# =========================================================
# ENVIRONMENT
# =========================================================

print("=" * 60)
print("COMPLAINT CNN TRAINING - EXPERIMENT 2")
print("CONTROLLED WATERLOGGING WEIGHT")
print("=" * 60)

print("TensorFlow:", tf.__version__)

# =========================================================
# LOAD DATA
# =========================================================

train_dir = DATASET_DIR / "train"
val_dir = DATASET_DIR / "validation"

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

print("\nClasses:", CLASS_NAMES)

# =========================================================
# CLASS WEIGHTS
# =========================================================

train_counts = np.array([
    len(list((train_dir / class_name).glob("*")))
    for class_name in CLASS_NAMES
])

print("\nTraining class counts:")

for name, count in zip(CLASS_NAMES, train_counts):
    print(f"{name}: {count}")

# Original square-root inverse frequency weighting
total = train_counts.sum()

weights = np.sqrt(
    total / (len(CLASS_NAMES) * train_counts)
)

weights = weights / weights.mean()

# Controlled waterlogging adjustment
waterlogging_index = CLASS_NAMES.index("waterlogging")

weights[waterlogging_index] *= WATERLOGGING_MULTIPLIER

class_weights = {
    i: float(weights[i])
    for i in range(len(CLASS_NAMES))
}

print("\nExperiment 2 class weights:")

for i, name in enumerate(CLASS_NAMES):
    print(name, ":", class_weights[i])

with open(
    OUTPUT_DIR / "waterlogging_exp2_class_weights.json",
    "w"
) as f:

    json.dump(
        {
            CLASS_NAMES[i]: class_weights[i]
            for i in range(len(CLASS_NAMES))
        },
        f,
        indent=4
    )

# =========================================================
# DATA PIPELINE
# =========================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# =========================================================
# DATA AUGMENTATION
# =========================================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
])

# =========================================================
# CNN ARCHITECTURE
# =========================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(224, 224, 3)
    ),

    tf.keras.layers.Rescaling(1./255),

    augmentation,

    # BLOCK 1
    tf.keras.layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D(),

    # BLOCK 2
    tf.keras.layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D(),

    # BLOCK 3
    tf.keras.layers.Conv2D(
        128,
        3,
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D(),

    # BLOCK 4
    tf.keras.layers.Conv2D(
        256,
        3,
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D(),

    # CLASSIFICATION HEAD
    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.40),

    tf.keras.layers.Dense(
        len(CLASS_NAMES),
        activation="softmax"
    )
])

# =========================================================
# COMPILE
# =========================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss=tf.keras.losses.SparseCategoricalCrossentropy(),

    metrics=[
        "accuracy"
    ]
)

model.summary()

# =========================================================
# CALLBACKS
# =========================================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

# =========================================================
# TRAIN
# =========================================================

print("\nStarting Experiment 2 training...\n")

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=callbacks

)

# =========================================================
# SAVE HISTORY
# =========================================================

history_dict = history.history

with open(
    OUTPUT_DIR / "waterlogging_exp2_training_history.json",
    "w"
) as f:

    json.dump(
        history_dict,
        f,
        indent=4
    )

# =========================================================
# ACCURACY GRAPH
# =========================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history_dict["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history_dict["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Experiment 2 - CNN Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "waterlogging_exp2_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =========================================================
# LOSS GRAPH
# =========================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history_dict["loss"],
    label="Training Loss"
)

plt.plot(
    history_dict["val_loss"],
    label="Validation Loss"
)

plt.title("Experiment 2 - CNN Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "waterlogging_exp2_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =========================================================
# FINAL
# =========================================================

print("\n" + "=" * 60)
print("EXPERIMENT 2 TRAINING COMPLETED")
print("=" * 60)

print("Experimental model saved at:")
print(MODEL_PATH)

print("\nAccuracy graph:")
print(OUTPUT_DIR / "waterlogging_exp2_accuracy.png")

print("\nLoss graph:")
print(OUTPUT_DIR / "waterlogging_exp2_loss.png")

print("\nOriginal rebuilt model was not overwritten.")
print("TEST SET WAS NOT USED.")
