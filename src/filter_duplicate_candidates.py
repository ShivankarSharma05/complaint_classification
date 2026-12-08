from pathlib import Path
import re

SOURCE = Path("outputs/remaining_duplicate_audit/candidate_pairs.txt")
OUT = Path("outputs/remaining_duplicate_audit")

text = SOURCE.read_text()

pairs = re.split(r"\n\s*\n", text.strip())
selected = []

for block in pairs:
    lines = block.strip().splitlines()
    if len(lines) < 3:
        continue

    match = re.search(r"Distance:\s*(\d+)", lines[0])
    if not match:
        continue

    distance = int(match.group(1))
    if distance > 4:
        continue

    selected.append((distance, lines[1], lines[2]))

selected.sort(key=lambda x: x[0])

report = OUT / "high_priority_candidates.txt"

with report.open("w") as f:
    f.write("HIGH-PRIORITY NEAR-DUPLICATE CANDIDATES\n")
    f.write("=" * 60 + "\n\n")

    for i, (distance, path1, path2) in enumerate(selected, 1):
        f.write(f"Candidate {i} | Distance: {distance}/64\n")
        f.write(path1 + "\n")
        f.write(path2 + "\n\n")

print("=" * 60)
print("FILTERED CANDIDATES")
print("=" * 60)
print("Original candidates: 83")
print("Candidates with distance <= 4:", len(selected))
print("Report:", report)
