
from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

data_dir = Path("../data/PP4AV/selected")
output_dir = Path("../results/annotation_preview")

output_dir.mkdir(parents=True, exist_ok=True)

FACE_CLASS = 0
PLATE_CLASS = 1

# get all annotation files
annotation_paths = sorted(data_dir.rglob("*.txt"))

for annotation_path in annotation_paths:

    # find image
    image_path = annotation_path.with_suffix(".png")
    if not image_path.exists():
        continue

    # load image
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    image_width, image_height = image.size

    # read annotations
    with open(annotation_path, "r") as file:
        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            # YOLO coordinates are normalized (between 0 and 1)
            x_center, y_center, box_width, box_height = map(float, values[1:])

            # Convert normalized coordinates to pixel coordinates
            x = (x_center - box_width / 2) * image_width
            y = (y_center - box_height / 2) * image_height

            width = box_width * image_width
            height = box_height * image_height

            # Choose color and label
            if class_id == FACE_CLASS:
                color = "lime"
                label = "Face"

            elif class_id == PLATE_CLASS:
                color = "red"
                label = "License plate"

            else:
                continue

            # draw bounding box
            draw.rectangle(
                [x, y, x + width, y + height],
                outline=color,
                width=3
            )

            # draw class label
            draw.text(
                (x, max(y - 15, 0)),
                label,
                fill=color
            )

    # Save visualization
    output_path = output_dir / \
        f"{image_path.parent.name}_{image_path.stem}.png"
    image.save(output_path)

    print(f"Processed: {image_path}")

print(f"\nFinished! Visualizations saved in: {output_dir}")

# Display the first visualization
visualized_images = sorted(output_dir.glob("*.png"))

if visualized_images:
    image = Image.open(visualized_images[0])

    plt.figure(figsize=(12, 8))
    plt.imshow(image)
    plt.axis("off")
    plt.title(visualized_images[0].name)
    plt.show()
else:
    print("No images were visualized")
