"""
src/detect_defects.py

Localized Defect Detector using YOLO (Object Detection).
Why Object Detection over Image Classification for Complaints?
- In real-world campus photos, a defect (pothole, trash pile, water puddle)
  occupies only 5-15% of the frame.
- Image classification forces the model to label the ENTIRE scene.
- YOLO locates the exact bounding box of each issue, allowing multiple complaints
  (e.g., garbage + road damage) to be detected in a single photo.
"""

import sys
import argparse
from pathlib import Path
from PIL import Image
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "defect_detections"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_detection(image_path: str, model_name: str = "yolov8n.pt", conf: float = 0.25):
    """
    Runs YOLO inference on a given complaint image.
    Uses ultralytics YOLO to detect objects and draw bounding boxes.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics not installed. Install via: pip install ultralytics")
        return None

    img_file = Path(image_path)
    if not img_file.exists():
        print(f"Error: Image not found at {img_file}")
        return None

    print(f"\nLoading YOLO model ({model_name})...")
    model = YOLO(model_name)

    print(f"Running detection on: {img_file.name} (confidence threshold: {conf})...")
    results = model.predict(source=str(img_file), conf=conf, save=True, project=str(OUTPUT_DIR), name="predict")

    for result in results:
        boxes = result.boxes
        print(f"\nDetected {len(boxes)} object(s):")
        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = result.names[cls_id]
            confidence = float(box.conf[0])
            coords = [round(float(c), 1) for c in box.xyxy[0]]
            print(f" - [{cls_name.upper()}] Confidence: {confidence*100:.1f}%, Box: {coords}")

    print(f"\nAnnotated visual result saved to: {OUTPUT_DIR / 'predict'}")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Localized Defect Detection with YOLO")
    parser.add_argument("--image", type=str, required=False, help="Path to test image")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default 0.25)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model checkpoint")
    args = parser.parse_args()

    if args.image:
        run_detection(args.image, model_name=args.model, conf=args.conf)
    else:
        print("\nUsage example:")
        print("  python src/detect_defects.py --image path/to/campus_photo.jpg --conf 0.25")
        print("\nNote: Standard YOLO models detect common civic objects (cars, benches, bottles, persons).")
        print("To detect specific potholes and road cracks, YOLO can be fine-tuned on the bounding-box annotations")
        print("already present in data/archive(road).zip!")
