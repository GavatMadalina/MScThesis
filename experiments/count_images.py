from pathlib import Path

image_dir = Path("data/VisDrone2019-DET-train/images")

images = list(image_dir.glob("*.jpg"))

print(f"Number of images: {len(images)}")
