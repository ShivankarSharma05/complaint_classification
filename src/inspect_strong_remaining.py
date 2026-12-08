import os
import re
from PIL import Image, ImageDraw
from pathlib import Path

REPORT = "outputs/near_duplicate_audit.txt"
OUTPUT = "outputs/strong_remaining_candidates.jpg"
MAX_DISTANCE = 3

pairs = []

with open(REPORT, "r", encoding="utf-8") as f:
    text = f.read()

blocks = re.split(r"(?=Distance:)", text)

for block in blocks:
    match = re.search(r"Distance:\s*(\d+)", block)
    if not match:
        continue

    distance = int(match.group(1))
    if distance > MAX_DISTANCE:
        continue

    paths = re.findall(
        r"\[(train|validation|test)\]\s*(dataset/[^\n]+)",
        block
    )

    if len(paths) == 2:
        pairs.append((distance, paths[0][1].strip(), paths[1][1].strip()))

print(f"Pairs found with distance <= {MAX_DISTANCE}: {len(pairs)}")

if not pairs:
    print("No pairs found.")
    exit()

thumb_w, thumb_h = 360, 260
label_h = 55
pair_gap = 20
margin = 20

canvas_w = margin * 2 + thumb_w * 2 + pair_gap
canvas_h = margin + len(pairs) * (thumb_h + label_h + 35)

canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
draw = ImageDraw.Draw(canvas)

def load_image(path):
    try:
        return Image.open(path).convert("RGB")
    except Exception as e:
        print(f"Could not open {path}: {e}")
        return Image.new("RGB", (thumb_w, thumb_h), "gray")

y = margin

for idx, (distance, p1, p2) in enumerate(pairs, 1):
    draw.text((margin, y), f"PAIR {idx} | Distance {distance}", fill="black")
    y += 25

    for j, path in enumerate([p1, p2]):
        image = load_image(path)
        image.thumbnail((thumb_w, thumb_h))

        x = margin + j * (thumb_w + pair_gap)

        tile = Image.new("RGB", (thumb_w, thumb_h), "white")
        tile.paste(image, ((thumb_w-image.width)//2,
                           (thumb_h-image.height)//2))

        canvas.paste(tile, (x, y))

        label = path.replace("dataset/rebuilt/", "")
        draw.text((x, y + thumb_h + 5), label[:100], fill="black")

    y += thumb_h + label_h + 35

canvas.save(OUTPUT, quality=95)

print(f"Saved: {OUTPUT}")
