from transformers import pipeline
from PIL import Image
from pathlib import Path

classifier = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")

test_dir = Path(r"C:/Users/shiva/OneDrive/Desktop/testing ai")
images = [
    "normal-house-front-elevation-designs-2_0_1200.jpg",
    "straight-road-in-countryside-surrounding-by-green-trees.jpg",
    "photo-1530127676576-acdb8fbb5690.jpg",
    "street-in-manhattan-downtown-with-crysler-building-new-york-city-usa.jpg",
    "dumped-trash-on-the-street-by-vandals.jpg",
    "garbage-heap-junk-rubbish-trash-pile-blocking-asphalt-road-driveway-obstruction-302519594.jpf.jpg",
    "dangerous-pothole-american-road-surface-ruined-driveway-urgent-need-repair_127089-32565.jpg",
    "dangerous-pothole-on-the-road.jpg",
    "659-waterlogging-on-the-road-after-a-heavy-rainfall-in-new-image-88005500_20190723_036.jpg",
    "overflowing-recycling-container-surrounded-by-black-trash-bags-full-garbage-bin-urban-setting_937679-86346.jpg"
]

print("=" * 60)
print("TEST 1: Balanced Direct Multi-Class Prompts")
print("=" * 60)

# Notice: every single prompt names the scene type, but contrasts DEFECT vs INTACT
# E.g. "a damaged road with potholes" vs "a clean undamaged road in good condition"
balanced_prompts = [
    "a damaged road with potholes, cracks, or asphalt defects",
    "dumped garbage, scattered trash, or overflowing waste",
    "waterlogging, flooded street, or deep stagnant water puddles",
    "damaged building with cracks, broken walls, or broken infrastructure",
    "a normal, clean, undamaged road, intact building, or everyday landscape with no issues"
]

for img_name in images:
    p = test_dir / img_name
    if not p.exists():
        continue
    im = Image.open(p).convert("RGB")
    res = classifier(im, candidate_labels=balanced_prompts)
    top_label = res[0]["label"]
    top_score = res[0]["score"] * 100
    print(f"{img_name[:38]:<38} -> {top_label[:30]:<30} ({top_score:.1f}%)")
