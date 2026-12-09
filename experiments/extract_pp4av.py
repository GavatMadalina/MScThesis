
import zipfile
import csv
import random
from pathlib import Path

DATASET_DIR = Path("../data/PP4AV/data")
OUTPUT_DIR = Path("../data/PP4AV/selected")

# nr of images to extract
MAX_IMAGES = 300
RANDOM_SEED = 42

# if both true, the image won't be extracted twice
INCLUDE_FACES = True
INCLUDE_LICENSE_PLATES = True

# class IDs
FACE_CLASS = 0
PLATE_CLASS = 1

MANIFEST_PATH = OUTPUT_DIR / "selection_manifest.csv"


def get_classes(annotation):
    """Returns which object classes are present in annotation"""

    classes = set()

    for line in annotation.strip().splitlines():
        if line.strip():
            class_id = int(line.split()[0])
            classes.add(class_id)

    return classes


def contains_selected_objects(classes):
    """Check if an image contains at least one selected class."""

    selected_classes = set()

    if INCLUDE_FACES:
        selected_classes.add(FACE_CLASS)

    if INCLUDE_LICENSE_PLATES:
        selected_classes.add(PLATE_CLASS)

    return bool(classes & selected_classes)


def create_manifest(annotations_zip):
    """Create fixed random selection of matching images"""

    selected = []

    with zipfile.ZipFile(annotations_zip, "r") as annotations:

        for name in annotations.namelist():

            if not name.endswith(".txt"):
                continue

            content = annotations.read(name).decode("utf-8")
            classes = get_classes(content)

            if contains_selected_objects(classes):

                selected.append({
                    "image": name.replace(".txt", ".png"),
                    "annotation": name,
                    "classes": ",".join(map(str, sorted(classes)))
                })

    random.seed(RANDOM_SEED)
    random.shuffle(selected)

    with open(MANIFEST_PATH, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "annotation", "classes"]
        )
        writer.writeheader()
        writer.writerows(selected)

    print(f"Created manifest with {len(selected)} matching images.")


def load_manifest():
    """Load generated manifest"""

    with open(MANIFEST_PATH, newline="") as file:
        return list(csv.DictReader(file))


def main():
    if not INCLUDE_FACES and not INCLUDE_LICENSE_PLATES:
        raise ValueError("Enable at least one object class")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images_zip = DATASET_DIR / "images.zip"
    annotations_zip = DATASET_DIR / "annotations.zip"

    if not MANIFEST_PATH.exists():
        create_manifest(annotations_zip)

    selected = load_manifest()

    if MAX_IMAGES > len(selected):
        raise ValueError(
            f"Only {len(selected)} matching images are available"
        )

    selected = selected[:MAX_IMAGES]

    missing = []

    for item in selected:

        image_path = OUTPUT_DIR / item["image"]
        annotation_path = OUTPUT_DIR / item["annotation"]

        # skips images that have already been extracted
        if image_path.exists() and annotation_path.exists():
            continue

        missing.append(item)

    print(f"Requested images: {MAX_IMAGES}")
    print(f"Already extracted: {MAX_IMAGES - len(missing)}")
    print(f"New images to extract: {len(missing)}")

    with zipfile.ZipFile(images_zip, "r") as images, \
            zipfile.ZipFile(annotations_zip, "r") as annotations:

        for item in missing:

            images.extract(item["image"], OUTPUT_DIR)
            annotations.extract(item["annotation"], OUTPUT_DIR)

    print(f"Extraction complete: {len(missing)} new images")
    print(f"Dataset location: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
