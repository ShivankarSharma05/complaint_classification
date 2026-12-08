from PIL import Image, ImageOps, ImageDraw
from pathlib import Path

ROOT = Path("dataset/rebuilt")
OUT = Path("outputs/remaining_duplicate_audit/final_review")
OUT.mkdir(parents=True, exist_ok=True)

pairs = [
    (
        "Candidate 3",
        "dataset/rebuilt/train/road_damage/India_006474_D40_01527.jpg",
        "dataset/rebuilt/test/road_damage/India_000923_D40_00213.jpg",
    ),
    (
        "Candidate 8",
        "dataset/rebuilt/train/road_damage/India_000209_D40_00042.jpg",
        "dataset/rebuilt/validation/road_damage/India_000914_D40_00205.jpg",
    ),
    (
        "Candidate 12",
        "dataset/rebuilt/validation/road_damage/India_007917_D40_01850.jpg",
        "dataset/rebuilt/test/road_damage/India_005548_D40_01319.jpg",
    ),
]

W, H = 900, 430
thumb_w, thumb_h = 420, 340

for name, p1, p2 in pairs:
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)

    draw.text((10, 10), name, fill="black")

    for x, path in [(10, p1), (460, p2)]:
        img_path = Path(path)
        draw.text((x, 40), str(img_path), fill="black")

        if not img_path.exists():
            draw.text((x, 80), "IMAGE NOT FOUND", fill="red")
            continue

        img = Image.open(img_path).convert("RGB")
        img.thumbnail((thumb_w, thumb_h))

        canvas.paste(img, (x, 70))

    output = OUT / f"{name.replace(' ', '_').lower()}.jpg"
    canvas.save(output, quality=95)
    print(f"Saved: {output}")

print("\nDone.")
