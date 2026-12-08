from pathlib import Path
from PIL import Image, ImageDraw
import re

REPORT = Path("outputs/remaining_duplicate_audit/high_priority_candidates.txt")
OUT_DIR = Path("outputs/remaining_duplicate_audit/visual_review")
OUT_DIR.mkdir(parents=True, exist_ok=True)

text = REPORT.read_text()
blocks = re.split(r"\n\s*\n", text.strip())

pairs = []

for block in blocks:
    lines = block.strip().splitlines()
    if len(lines) < 3:
        continue

    header = lines[0]
    match = re.search(r"Candidate\s+(\d+).*?Distance:\s*(\d+)", header)
    if not match:
        continue

    number = int(match.group(1))
    distance = int(match.group(2))

    def extract_path(line):
        match = re.search(r"\[.*?\]\s*(.*)", line)
        return match.group(1).strip() if match else None

    path1 = extract_path(lines[1])
    path2 = extract_path(lines[2])

    if path1 and path2:
        pairs.append((number, distance, path1, path2))

PAIRS_PER_PAGE = 4
WIDTH = 1200
ROW_HEIGHT = 340

print("Pairs loaded:", len(pairs))

for page_start in range(0, len(pairs), PAIRS_PER_PAGE):
    page_pairs = pairs[page_start:page_start + PAIRS_PER_PAGE]
    sheet = Image.new("RGB", (WIDTH, ROW_HEIGHT * len(page_pairs)), "white")
    draw = ImageDraw.Draw(sheet)

    for local_i, (number, distance, path1, path2) in enumerate(page_pairs):
        y = local_i * ROW_HEIGHT

        draw.text((10, y + 5), f"Candidate {number} | dHash distance: {distance}/64", fill="black")
        draw.text((10, y + 30), path1, fill="black")
        draw.text((610, y + 30), path2, fill="black")

        img1 = Image.open(path1).convert("RGB")
        img2 = Image.open(path2).convert("RGB")

        img1.thumbnail((550, 280))
        img2.thumbnail((550, 280))

        sheet.paste(img1, (10, y + 55))
        sheet.paste(img2, (610, y + 55))

        img1.close()
        img2.close()

    page_number = page_start // PAIRS_PER_PAGE + 1
    output = OUT_DIR / f"page_{page_number}.jpg"
    sheet.save(output, quality=90)
    print("Saved:", output)

print("\nVisual review directory:", OUT_DIR)
