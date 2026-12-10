
from pathlib import Path
import csv
import random
import shutil
import os

USER = os.environ["USER"]

ROOT = Path(f"/scratch/{USER}/MScThesis/data/PP4AV")

IMAGES_DIR = ROOT / "extracted/images"
ANNOTATIONS_DIR = ROOT / "extracted/annotations"

SELECTED_DIR = ROOT / "selected"
MANIFEST = SELECTED_DIR / "selection_manifest.csv"

OUTPUT_DIR = Path(f"/scratch/{USER}/MScThesis/data")

SEED = 42
VAL_RATIO = 0.20

TASKS = {
    "face_dataset": {
        "class_id": 0,
        "class_name": "face"
    },
    "plate_dataset": {
        "class_id": 1,
        "class_name": "license_plate"
    }
}

def read_labels(label_path):
    """Read annotations"""
    if not label_path.exists():
        raise FileNotFoundError(label_path)

    labels = []

    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"Invalid annotation: {label_path}: {line}")

        class_id = int(parts[0])
        labels.append((class_id, parts[1:]))

    return labels


def write_task_labels(source, destination, target_class):
    """
    Keep only the requested class
    """

    labels = read_labels(source)

    filtered = [
        f"0 {' '.join(box)}"
        for class_id, box in labels
        if class_id == target_class
    ]

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "\n".join(filtered) + ("\n" if filtered else "")
    )


def copy_image(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


print("Loading test images")

with open(MANIFEST, newline="") as file:
    reader = csv.DictReader(file)
    selected_rows = list(reader)

test_images = set()

for row in selected_rows:
    relative_image = Path(row["image"])

    image_path = SELECTED_DIR / relative_image
    annotation_path = SELECTED_DIR / Path(row["annotation"])

    # ignore manifest entries not present
    if not image_path.is_file():
        continue

    if not annotation_path.is_file():
        raise FileNotFoundError(annotation_path)

    test_images.add(relative_image.as_posix())

print(f"Selected test images: {len(test_images)}")

print("Scanning full dataset and excluding test images")

images = []

for image_path in IMAGES_DIR.rglob("*.png"):

    relative_path = image_path.relative_to(IMAGES_DIR)
    relative_string = relative_path.as_posix()

    # exclude test images
    if relative_string in test_images:
        continue

    annotation_path = (
        ANNOTATIONS_DIR /
        relative_path.with_suffix(".txt")
    )

    if not annotation_path.is_file():
        raise FileNotFoundError(annotation_path)

    images.append({
        "relative": relative_path,
        "image": image_path,
        "annotation": annotation_path,
        "location": relative_path.parts[0]
    })

print(f"Remaining images: {len(images)}")

random.seed(SEED)

by_location = {}

for item in images:
    by_location.setdefault(item["location"], []).append(item)

train_images = []
val_images = []

for location, location_images in sorted(by_location.items()):

    random.shuffle(location_images)

    val_count = round(len(location_images) * VAL_RATIO)

    val_images.extend(location_images[:val_count])
    train_images.extend(location_images[val_count:])

print(f"Training images: {len(train_images)}")
print(f"Validation images: {len(val_images)}")
print(f"Test images: {len(test_images)}")

# yolo dataset structure
for dataset_name, config in TASKS.items():

    print(f"\nCreating {dataset_name}")

    target_class = config["class_id"]
    class_name = config["class_name"]

    dataset_dir = OUTPUT_DIR / dataset_name

    if dataset_dir.exists():
        raise FileExistsError(
            f"{dataset_dir} already exists"
            "Move or rename it before running again"
        )

    splits = {
        "train": train_images,
        "val": val_images
    }

    # copy train and validation images
    for split_name, split_images in splits.items():

        for item in split_images:

            relative = item["relative"]

            destination_image = (
                dataset_dir / "images" /
                split_name / relative
            )

            destination_label = (
                dataset_dir / "labels" /
                split_name / relative.with_suffix(".txt")
            )

            copy_image(item["image"], destination_image)

            write_task_labels(
                item["annotation"],
                destination_label,
                target_class
            )

    # copy the selected test images
    for relative_string in sorted(test_images):

        relative = Path(relative_string)

        source_image = SELECTED_DIR / relative
        source_label = SELECTED_DIR / relative.with_suffix(".txt")

        destination_image = (
            dataset_dir / "images" / "test" / relative
        )

        destination_label = (
            dataset_dir / "labels" / "test" /
            relative.with_suffix(".txt")
        )

        copy_image(source_image, destination_image)

        write_task_labels(
            source_label,
            destination_label,
            target_class
        )

    # create the YOLO configuration
    yaml_content = (
        f"path: {dataset_dir}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"  0: {class_name}\n"
    )

    (dataset_dir / "data.yaml").write_text(yaml_content)

    print(f"Created: {dataset_dir}")

print("\nDataset preparation complete")
