from pathlib import Path
from PIL import Image, ImageDraw
from itertools import combinations

BASE = Path("dataset/rebuilt")
SPLITS = ["train", "validation", "test"]
THRESHOLD = 2
OUT = Path("outputs/strong_near_duplicates.jpg")

def dhash(image, size=8):
    image = image.convert("L").resize((size + 1, size))
    pixels = list(image.getdata())
    value = 0

    for y in range(size):
        for x in range(size):
            left = pixels[y * (size + 1) + x]
            right = pixels[y * (size + 1) + x + 1]
            value = (value << 1) | int(left > right)

    return value

def distance(h1, h2):
    return (h1 ^ h2).bit_count()

images = {}

for split in SPLITS:
    images[split] = []

    for path in (BASE / split).rglob("*"):
        if path.is_file():
            try:
                with Image.open(path) as img:
                    images[split].append((path, dhash(img)))
            except Exception:
                pass

matches = []

for split1, split2 in combinations(SPLITS, 2):
    for path1, hash1 in images[split1]:
        for path2, hash2 in images[split2]:
            dist = distance(hash1, hash2)

            if dist <= THRESHOLD:
                matches.append((split1, path1, split2, path2, dist))

print("Strong candidate pairs:", len(matches))

if not matches:
    print("No pairs found.")
    exit()

OUT.parent.mkdir(exist_ok=True)

row_height = 360
width = 1200
sheet = Image.new("RGB", (width, row_height * len(matches)), "white")
draw = ImageDraw.Draw(sheet)

for i, (s1, p1, s2, p2, dist) in enumerate(matches):
    y = i * row_height

    draw.text((10, y + 5), f"Pair {i+1} | Distance: {dist}/64", fill="black")
    draw.text((10, y + 30), f"{s1}: {p1}", fill="black")
    draw.text((610, y + 30), f"{s2}: {p2}", fill="black")

    img1 = Image.open(p1).convert("RGB")
    img2 = Image.open(p2).convert("RGB")

    img1.thumbnail((550, 300))
    img2.thumbnail((550, 300))

    sheet.paste(img1, (10, y + 55))
    sheet.paste(img2, (610, y + 55))

    img1.close()
    img2.close()

sheet.save(OUT)
print("Saved:", OUT)

with open("outputs/strong_near_duplicates.txt", "w") as f:
    for s1, p1, s2, p2, dist in matches:
        f.write(f"Distance: {dist}\n")
        f.write(f"[{s1}] {p1}\n")
        f.write(f"[{s2}] {p2}\n\n")
