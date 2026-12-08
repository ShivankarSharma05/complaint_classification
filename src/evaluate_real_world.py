"""
src/evaluate_real_world.py

Evaluates the trained complaint classification model on actual, real-world
unseen photographs (e.g. captured via smartphone on campus) to measure TRUE
out-of-distribution performance and avoid dataset-split illusions.

Dataset Layout Expected:
dataset/real_world_test/
    damaged_infrastructure/
    garbage/
    other/
    road_damage/
    waterlogging/
"""

import os
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_TEST_DIR = BASE_DIR / "dataset" / "real_world_test"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "complaint_mobilenetv2_exp4.keras"
OUTPUT_DIR = BASE_DIR / "outputs" / "real_world_evaluation"

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

IMG_SIZE = (224, 224)

def letterbox_image(image: Image.Image, target_size=(224, 224), pad_color=(128, 128, 128)) -> Image.Image:
    """Preprocesses image with aspect ratio preservation."""
    image = image.convert("RGB")
    orig_w, orig_h = image.size
    target_w, target_h = target_size

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = max(1, int(orig_w * scale))
    new_h = max(1, int(orig_h * scale))

    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", target_size, pad_color)
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas

def evaluate_real_world(test_dir: Path, model_path: Path):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return

    print("=" * 65)
    print("REAL-WORLD UNSEEN DATASET EVALUATION")
    print(f"Model: {model_path.name}")
    print(f"Test Directory: {test_dir}")
    print("=" * 65)

    if not test_dir.exists():
        print(f"\nDirectory not found: {test_dir}")
        print("Creating directory template for you...")
        for c in CLASS_NAMES:
            (test_dir / c).mkdir(parents=True, exist_ok=True)
        print(f"Created template at: {test_dir}")
        print("Please place 5-10 real smartphone test images into each class folder and re-run!")
        return

    # Scan test images
    images_list = []
    y_true = []
    
    for idx, class_name in enumerate(CLASS_NAMES):
        folder = test_dir / class_name
        if not folder.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            for file_path in folder.glob(ext):
                images_list.append(file_path)
                y_true.append(idx)

    if not images_list:
        print(f"No test images found in {test_dir} subfolders.")
        print(f"Place sample images inside {test_dir}/<class_name>/ to benchmark real performance.")
        return

    print(f"Found {len(images_list)} real-world evaluation images across {len(set(y_true))} classes.")

    print("\nLoading model...")
    model = tf.keras.models.load_model(model_path)

    # Process and predict
    y_pred = []
    confidences = []
    
    for img_path in images_list:
        pil_img = Image.open(img_path)
        processed = letterbox_image(pil_img, IMG_SIZE)
        arr = np.array(processed, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)

        preds = model.predict(arr, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        conf = float(preds[pred_idx])

        y_pred.append(pred_idx)
        confidences.append(conf)

    acc = accuracy_score(y_true, y_pred)
    print("\n" + "=" * 65)
    print(f"REAL-WORLD ACCURACY: {acc * 100:.2f}%")
    print("=" * 65)

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )
    print("\nClassification Report:")
    print(report)

    # Save report
    with open(OUTPUT_DIR / "real_world_report.txt", "w") as f:
        f.write(f"REAL-WORLD EVALUATION - {model_path.name}\n\n")
        f.write(f"Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Real-World Confusion Matrix ({acc * 100:.1f}%)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "real_world_confusion_matrix.png")
    plt.close()

    print(f"\nOutputs saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-world complaint model evaluation")
    parser.add_argument("--test-dir", type=str, default=str(DEFAULT_TEST_DIR), help="Directory of real test photos")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to .keras model")
    args = parser.parse_args()

    evaluate_real_world(Path(args.test_dir), Path(args.model))
