
import zipfile
from pathlib import Path
from collections import Counter

annotations_zip = Path("../data/PP4AV/data/annotations.zip")

class_counts = Counter()
images_with_faces = 0
images_with_plates = 0
images_with_both = 0
images_without_objects = 0
total_images = 0

with zipfile.ZipFile(annotations_zip, "r") as archive:

    for name in archive.namelist():

        if not name.endswith(".txt"):
            continue

        content = archive.read(name).decode("utf-8")
        classes = set()

        for line in content.strip().splitlines():
            if line.strip():
                class_id = int(line.split()[0])
                classes.add(class_id)
                class_counts[class_id] += 1

        total_images += 1

        has_face = 0 in classes
        has_plate = 1 in classes

        if has_face:
            images_with_faces += 1

        if has_plate:
            images_with_plates += 1

        if has_face and has_plate:
            images_with_both += 1

        if not classes:
            images_without_objects += 1

print("PP4AV STATISTICS:")
print(f"Annotated images: {total_images}")
print(f"Images containing faces: {images_with_faces}")
print(f"Images containing plates: {images_with_plates}")
print(f"Images containing both: {images_with_both}")
print(f"Images without objects: {images_without_objects}")
print(f"Total face annotations: {class_counts[0]}")
print(f"Total plate annotations: {class_counts[1]}")
