"""
src/train_robust.py

Robust training pipeline designed to mitigate Domain Shift and Shortcut Learning.
Key Improvements:
1. Anti-Shortcut Augmentation:
   - Color jitter (brightness, contrast) to prevent memorizing camera sensor signatures.
   - Spatial variation (random translations, zoom, rotation) so defects are recognized
     at multiple scales (close-up crops AND wide-angle smartphone perspectives).
2. Aspect-Ratio-Preserving Preprocessing:
   - Letterbox padding rather than destructive anisotropic squashing.
3. Label Smoothing:
   - Softens target distributions (e.g. 0.90 / 0.025 instead of 1.0 / 0.0) to prevent
     overconfident memorization on synthetic benchmark backgrounds.
4. Two-Stage Fine-Tuning:
   - Stage 1: Warmup of classification head with frozen backbone.
   - Stage 2: Controlled fine-tuning of top backbone layers with low learning rate.
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "dataset" / "rebuilt" / "train"
VAL_DIR = BASE_DIR / "dataset" / "rebuilt" / "validation"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "robust_model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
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
STAGE1_EPOCHS = 15
STAGE2_EPOCHS = 15
NUM_CLASSES = len(CLASS_NAMES)

print("=" * 70)
print("ROBUST COMPLAINT CLASSIFIER TRAINING PIPELINE")
print("Target: Mitigating Domain Shift & Shortcut Memorization")
print("=" * 70)

# ============================================================
# GPU CONFIGURATION
# ============================================================

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Memory growth enabled for GPU: {gpu}")
        except RuntimeError as e:
            print("GPU configuration error:", e)
else:
    print("Running on CPU.")

# ============================================================
# DATA PIPELINE WITH LETTERBOX RESIZING
# ============================================================

def process_image(file_path, label):
    """Reads, decodes, and resizes image with aspect-ratio preserving padding."""
    img_bytes = tf.io.read_file(file_path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.cast(img, tf.float32)
    # tf.image.resize_with_pad preserves aspect ratio and pads with 0s (or custom value)
    img = tf.image.resize_with_pad(img, IMG_SIZE[0], IMG_SIZE[1], method="bilinear")
    return img, label

def create_dataset_from_dir(directory: Path, shuffle=True):
    """Creates a tf.data.Dataset using native resize_with_pad for true aspect ratio."""
    file_paths = []
    labels = []
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_folder = directory / class_name
        if not class_folder.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            for img_file in class_folder.glob(ext):
                file_paths.append(str(img_file))
                labels.append(class_idx)
                
    dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(file_paths), seed=42)
        
    dataset = dataset.map(process_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset, len(file_paths)

print("\nBuilding letterbox datasets...")
train_ds, n_train = create_dataset_from_dir(TRAIN_DIR, shuffle=True)
val_ds, n_val = create_dataset_from_dir(VAL_DIR, shuffle=False)

print(f"Loaded {n_train} training samples, {n_val} validation samples.")

# ============================================================
# ANTI-SHORTCUT DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential([
    # Geometric transformations: simulate both close-up and far-away perspectives
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.12, fill_mode="constant"),
    tf.keras.layers.RandomZoom((-0.15, 0.15), fill_mode="constant"),
    tf.keras.layers.RandomTranslation(0.10, 0.10, fill_mode="constant"),
    # Photometric transformations: break camera color profile shortcuts
    tf.keras.layers.RandomContrast(0.20),
    tf.keras.layers.RandomBrightness(0.15)
], name="anti_shortcut_augmentation")

# ============================================================
# MODEL ARCHITECTURE (MobileNetV2 with Label Smoothing)
# ============================================================

def build_model():
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="image_input")
    x = data_augmentation(inputs)
    # MobileNetV2 expects [-1, 1] normalized inputs
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    # Dense classification head with dropout regularization
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.45)(x)
    
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="prediction")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs), base_model

model, base_model = build_model()
model.summary()

# ============================================================
# STAGE 1: TRAIN CLASSIFICATION HEAD
# ============================================================

print("\n" + "=" * 70)
print("STAGE 1: WARMUP CLASSIFICATION HEAD (BACKBONE FROZEN)")
print("=" * 70)

# Label smoothing = 0.1 prevents overconfident memorization
loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)

# Convert labels to one-hot for label smoothing
def to_one_hot(images, labels):
    return images, tf.one_hot(labels, depth=NUM_CLASSES)

train_ds_onehot = train_ds.map(to_one_hot, num_parallel_calls=tf.data.AUTOTUNE)
val_ds_onehot = val_ds.map(to_one_hot, num_parallel_calls=tf.data.AUTOTUNE)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=loss_fn,
    metrics=["accuracy"]
)

stage1_ckpt = MODEL_DIR / "complaint_mobilenetv2_robust_stage1.keras"

callbacks_stage1 = [
    tf.keras.callbacks.ModelCheckpoint(
        stage1_ckpt,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

print(f"Beginning Stage 1 training for {STAGE1_EPOCHS} epochs...")
history1 = model.fit(
    train_ds_onehot,
    validation_data=val_ds_onehot,
    epochs=STAGE1_EPOCHS,
    callbacks=callbacks_stage1
)

# ============================================================
# STAGE 2: FINE-TUNING
# ============================================================

print("\n" + "=" * 70)
print("STAGE 2: FINE-TUNING TOP BACKBONE LAYERS")
print("=" * 70)

base_model.trainable = True

# Freeze initial feature extractors, only fine-tune top 35 layers
for layer in base_model.layers[:-35]:
    layer.trainable = False

# Keep BatchNormalization frozen to preserve pre-trained feature statistics
for layer in base_model.layers[-35:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

final_model_path = MODEL_DIR / "complaint_mobilenetv2_robust.keras"

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss=loss_fn,
    metrics=["accuracy"]
)

callbacks_stage2 = [
    tf.keras.callbacks.ModelCheckpoint(
        final_model_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]

history2 = model.fit(
    train_ds_onehot,
    validation_data=val_ds_onehot,
    epochs=STAGE2_EPOCHS,
    callbacks=callbacks_stage2
)

# Save history
combined_history = {
    "stage1": {k: [float(v) for v in vals] for k, vals in history1.history.items()},
    "stage2": {k: [float(v) for v in vals] for k, vals in history2.history.items()}
}

with open(OUTPUT_DIR / "robust_training_history.json", "w") as f:
    json.dump(combined_history, f, indent=2)

print("\n" + "=" * 70)
print(f"Robust Model saved to: {final_model_path}")
print(f"Training history saved to: {OUTPUT_DIR / 'robust_training_history.json'}")
print("=" * 70)
