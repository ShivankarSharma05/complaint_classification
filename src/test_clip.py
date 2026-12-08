from transformers import pipeline
from PIL import Image
from pathlib import Path

print("Loading CLIP zero-shot model (openai/clip-vit-base-patch32)...")
classifier = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")

candidate_labels = [
    "pothole or damaged road asphalt",
    "garbage trash pile or rubbish",
    "flooded street or waterlogging",
    "broken or damaged building infrastructure",
    "normal clean street or building"
]

test_imgs = [
    r"C:/Users/shiva/OneDrive/Desktop/testing ai/dumped-trash-on-the-street-by-vandals.jpg",
    r"C:/Users/shiva/OneDrive/Desktop/testing ai/garbage-heap-junk-rubbish-trash-pile-blocking-asphalt-road-driveway-obstruction-302519594.jpf.jpg",
    r"C:/Users/shiva/OneDrive/Desktop/testing ai/dangerous-pothole-american-road-surface-ruined-driveway-urgent-need-repair_127089-32565.jpg",
    r"C:/Users/shiva/OneDrive/Desktop/testing ai/dangerous-pothole-on-the-road.jpg"
]

for p in test_imgs:
    im = Image.open(p).convert("RGB")
    res = classifier(im, candidate_labels=candidate_labels)
    print("\nFile:", Path(p).name)
    for r in res[:2]:
        lbl = r["label"]
        score = r["score"] * 100
        print(f"  {lbl}: {score:.1f}%")
