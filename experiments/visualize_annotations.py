from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

image_dir = Path("data/VisDrone2019-DET-train/images")
annotation_dir = Path("data/VisDrone2019-DET-train/annotations")

image_path = sorted(image_dir.glob("*.jpg"))[0]
annotation_path = annotation_dir / f"{image_path.stem}.txt"

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)

with open(annotation_path, "r") as file:
    for line in file:
        values = [int(value) for value in line.strip().split(",")]

        x, y, width, height = values[:4]
        category = values[5]

        draw.rectangle(
            [x, y, x + width, y + height],
            outline="red",
            width=2
        )

        draw.text((x, y - 12), str(category), fill="yellow")

plt.figure(figsize=(12, 8))
plt.imshow(image)
plt.axis("off")
plt.show()
