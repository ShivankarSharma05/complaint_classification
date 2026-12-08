import os
import zipfile
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

ZIP_FILES = [
    "archive (damaged).zip",
    "archive (flood).zip",
    "archive (garbage).zip",
    "archive (other).zip",
    "archive(road).zip",
]

def inspect_zip(filename):
    path = os.path.join(DATA_DIR, filename)

    if not os.path.exists(path):
        print(f"\nMISSING: {filename}")
        return

    print("\n" + "=" * 80)
    print("DATASET:", filename)
    print("=" * 80)

    with zipfile.ZipFile(path, "r") as z:

        files = [
            f for f in z.namelist()
            if not f.endswith("/")
        ]

        extension_counts = Counter()

        for f in files:
            ext = os.path.splitext(f)[1].lower()
            extension_counts[ext or "NO_EXTENSION"] += 1

        print("\nFile extension counts:")

        for ext, count in extension_counts.most_common():
            print(f"{ext}: {count}")

        print("\nFirst 30 file paths:")

        for f in files[:30]:
            print(f)

        # Show files inside folders likely to contain annotations
        annotation_paths = [
            f for f in files
            if any(word in f.lower() for word in [
                "label", "annotation", "xml", "csv"
            ])
        ]

        print("\nAnnotation-related paths (first 30):")

        for f in annotation_paths[:30]:
            print(f)

        # Preview small text-like annotation files
        text_extensions = {".txt", ".csv", ".xml", ".json"}

        print("\nText annotation previews:")

        preview_count = 0

        for f in files:
            ext = os.path.splitext(f)[1].lower()

            if ext in text_extensions:
                try:
                    content = z.read(f).decode(
                        "utf-8", errors="ignore"
                    )

                    print(f"\nFILE: {f}")
                    print(content[:300])

                    preview_count += 1

                    if preview_count >= 5:
                        break

                except Exception:
                    pass

if __name__ == "__main__":
    for filename in ZIP_FILES:
        inspect_zip(filename)