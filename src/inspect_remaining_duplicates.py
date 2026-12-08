from pathlib import Path
from PIL import Image, ImageDraw
from itertools import combinations

BASE = Path("dataset/rebuilt")
SPLITS = ["train", "validation", "test"]
MIN_DISTANCE = 3
MAX_DISTANCE = 6
PAIRS_PER_PAGE = 4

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

images = {split: [] for split in SPLITS}

print("Computing image hashes...")

for split in SPLITS:
    folder = BASE / split

    for path in folder.rglob("*"):
        if path.is_file():
            try:
                with Image.open(path) as img:
                    images[split].append((path, dhash(img)))
            except Exception:
                pass

matches = []

print("Comparing split combinations...")

for split1, split2 in combinations(SPLITS, 2):
    for path1, hash1 in images[split1]:
        for path2, hash2 in images[split2]:
            dist = distance(hash1, hash2)

            if MIN_DISTANCE <= dist <= MAX_DISTANCE:
                matches.append((split1, path1, split2, path2, dist))

matches.sort(key=lambda x: x[4])

print("=" * 60)
print("REMAINING NEAR-DUPLICATE CANDIDATES")
print("=" * 60)
print(f"Distance range: {MIN_DISTANCE}-{MAX_DISTANCE}/64")
print("Total candidates:", len(matches))

OUT_DIR = Path("outputs/remaining_duplicate_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(OUT_DIR / "candidate_pairs.txt", "w") as f:
    for i, (s1, p1, s2, p2, dist) in enumerate(matches, 1):
        f.write(f"Pair {i} | Distance: {dist}\n")
        f.write(f"[{s1}] {p1}\n")
        f.write(f"[{s2}] {p2}\n\n")

if not matches:
    print("No candidates found.")
    exit()

pair_height = 350
width = 1200

for page_start in range(0, len(matches), PAIRS_PER_PAGE):
    page_matches = matches[page_start:page_start + PAIRS_PER_PAGE]
    sheet = Image.new("RGB", (width, pair_height * len(page_matches)), "white")
    draw = ImageDraw.Draw(sheet)

    for local_i, (s1, p1, s2, p2, dist) in enumerate(page_matches):
        y = local_i * pair_height
        global_i = page_start + local_i + 1

        draw.text((10, y + 5), f"Pair {global_i} | dHash distance: {dist}/64", fill="black")
        draw.text((10, y + 30), f"{s1}: {p1}", fill="black")
        draw.text((610, y + 30), f"{s2}: {p2}", fill="black")

        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")

        img1.thumbnail((550, 280))
        img2.thumbnail((550, 280))

        sheet.paste(img1, (10, y + 60))
        sheet.paste(img2, (610, y + 60))

        img1.close()
        img2.close()

    page_number = page_start // PAIRS_PER_PAGE + 1
    output = OUT_DIR / f"page_{page_number}.jpg"
    sheet.save(output, quality=90)
    print("Saved:", output)

print("\nCandidate list:", OUT_DIR / "candidate_pairs.txt")
print("Total pages:", (len(matches) + PAIRS_PER_PAGE - 1) // PAIRS_PER_PAGE)
