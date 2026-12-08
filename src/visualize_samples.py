import os
import zipfile
import random
from io import BytesIO
from PIL import Image, ImageDraw

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "dataset_samples")

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(42)

def make_contact_sheet(zip_name, folder_keywords, output_name, count=25):
    zip_path = os.path.join(DATA_DIR, zip_name)

    with zipfile.ZipFile(zip_path, "r") as z:
        files = [
            f for f in z.namelist()
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
            and any(keyword.lower() in f.lower() for keyword in folder_keywords)
        ]

        if not files:
            print(f"No images found for {output_name}")
            return

        selected = random.sample(files, min(count, len(files)))

        thumb_size = (180, 140)
        label_height = 25
        columns = 5
        rows = (len(selected) + columns - 1) // columns

        sheet = Image.new(
            "RGB",
            (columns * thumb_size[0], rows * (thumb_size[1] + label_height)),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for i, file in enumerate(selected):
            try:
                image = Image.open(BytesIO(z.read(file))).convert("RGB")
                image.thumbnail(thumb_size)

                x = (i % columns) * thumb_size[0]
                y = (i // columns) * (thumb_size[1] + label_height)

                sheet.paste(image, (x, y))

                label = os.path.basename(file)[:25]
                draw.text(
                    (x + 2, y + thumb_size[1]),
                    label,
                    fill="black"
                )

            except Exception as e:
                print("Error:", file, e)

        output_path = os.path.join(OUTPUT_DIR, output_name)
        sheet.save(output_path)

        print(f"Saved: {output_path}")

if __name__ == "__main__":

    make_contact_sheet(
        "archive (damaged).zip",
        ["Damaged_building", "damaged_buildings", "Damaged_highway"],
        "damaged_samples.jpg"
    )

    make_contact_sheet(
        "archive (flood).zip",
        ["Dataset/images/"],
        "flood_samples.jpg"
    )

    make_contact_sheet(
        "archive (garbage).zip",
        ["img/"],
        "garbage_samples.jpg"
    )

    make_contact_sheet(
        "archive (other).zip",
        ["buildings/", "street/"],
        "other_samples.jpg"
    )

    make_contact_sheet(
        "archive(road).zip",
        ["train/images/"],
        "road_samples.jpg"
    )