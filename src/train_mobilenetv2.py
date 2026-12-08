import tensorflow as tf
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "dataset" / "rebuilt" / "train"
VAL_DIR = BASE_DIR / "dataset" / "rebuilt" / "validation"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "mobilenetv2_exp3"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

STAGE1_EPOCHS = 15
STAGE2_EPOCHS = 15

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

# ============================================================
# GPU
# ============================================================

print("=" * 60)
print("EXPERIMENT 3 - MOBILENETV2")
print("=" * 60)

print("GPUs:", tf.config.list_physical_devices("GPU"))

# ============================================================
# LOAD DATA
# ============================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

# ============================================================
# CLASS WEIGHTS
# ============================================================

# Mild class weighting to avoid aggressively changing the
# learning balance, based on the rebuilt training distribution.

class_weights = {
    0: 1.00,  # damaged_infrastructure
    1: 1.00,  # garbage
    2: 1.00,  # other
    3: 1.00,  # road_damage
    4: 1.00   # waterlogging
}

# ============================================================
# DATA AUGMENTATION
# ============================================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
], name="augmentation")

# ============================================================
# BUILD MOBILENETV2
# ============================================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)

# MobileNetV2 expects inputs in [-1, 1]
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(
    256,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.40)(x)

outputs = tf.keras.layers.Dense(
    len(CLASS_NAMES),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# ============================================================
# STAGE 1 - FROZEN FEATURE EXTRACTOR
# ============================================================

print("\n" + "=" * 60)
print("STAGE 1 - TRAIN CLASSIFICATION HEAD")
print("=" * 60)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

stage1_checkpoint = MODEL_DIR / "complaint_mobilenetv2_exp3_stage1.keras"

callbacks_stage1 = [
    tf.keras.callbacks.ModelCheckpoint(
        stage1_checkpoint,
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

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE1_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks_stage1
)

model.load_weights(stage1_checkpoint)

# ============================================================
# STAGE 2 - FINE TUNING
# ============================================================

print("\n" + "=" * 60)
print("STAGE 2 - FINE TUNING")
print("=" * 60)

base_model.trainable = True

# Freeze the early layers; fine-tune only the later layers.
# Keep BatchNormalization layers frozen for stability.

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

final_checkpoint = MODEL_DIR / "complaint_mobilenetv2_exp3.keras"

callbacks_stage2 = [
    tf.keras.callbacks.ModelCheckpoint(
        final_checkpoint,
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
        min_lr=1e-7,
        verbose=1
    )
]

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE2_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks_stage2
)

model.load_weights(final_checkpoint)

model.save(final_checkpoint)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("EXPERIMENT 3 TRAINING COMPLETED")
print("=" * 60)

print("Stage 1 checkpoint:", stage1_checkpoint)
print("Final model:", final_checkpoint)

print("Class order:", CLASS_NAMES)

print("\nValidation data used.")
print("Test set was NOT used.")
