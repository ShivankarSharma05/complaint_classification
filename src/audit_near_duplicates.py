from pathlib import Path
from PIL import Image
from itertools import combinations

BASE = Path("dataset/rebuilt")
SPLITS = ["train", "validation", "test"]
THRESHOLD = 6

def dhash(image, size=8):
    image = image.convert("L").resize((size + 1, size))
    pixels = list(image.getdata())

    bits = []
    for y in range(size):
        for x in range(size):
            left = pixels[y * (size + 1) + x]
            right = pixels[y * (size + 1) + x + 1]
            bits.append(left > right)

    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value

def distance(hash1, hash2):
    return (hash1 ^ hash2).bit_count()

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

print("Images loaded:")
for split in SPLITS:
    print(split, len(images[split]))

matches = []

print("\nComparing splits...")

for split1, split2 in combinations(SPLITS, 2):
    for path1, hash1 in images[split1]:
        for path2, hash2 in images[split2]:
            dist = distance(hash1, hash2)

            if dist <= THRESHOLD:
                matches.append((split1, path1, split2, path2, dist))

print("\n" + "=" * 60)
print("NEAR-DUPLICATE AUDIT")
print("=" * 60)
print("Threshold:", THRESHOLD, "/ 64 bits")
print("Potential matches:", len(matches))

for split1, path1, split2, path2, dist in matches:
    print(f"\nDistance: {dist}")
    print(f"[{split1}] {path1}")
    print(f"[{split2}] {path2}")

OUT = Path("outputs/near_duplicate_audit.txt")
OUT.parent.mkdir(exist_ok=True)

with OUT.open("w") as f:
    f.write(f"Threshold: {THRESHOLD}/64\n")
    f.write(f"Potential matches: {len(matches)}\n\n")

    for split1, path1, split2, path2, dist in matches:
        f.write(f"Distance: {dist}\n")
        f.write(f"[{split1}] {path1}\n")
        f.write(f"[{split2}] {path2}\n\n")

print("\nReport saved:", OUT)
