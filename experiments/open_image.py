from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

image_dir = Path("data/VisDrone2019-DET-train/images")

image_path = sorted(image_dir.glob("*.jpg"))[0]

image = Image.open(image_path)

print("Filename:", image_path.name)
print("Dimensions:", image.size)

plt.imshow(image)
plt.axis("off")
plt.show()