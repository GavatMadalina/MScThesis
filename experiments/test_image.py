from PIL import Image
import numpy as np

image = Image.new("RGB", (256, 256), color="blue")

image_array = np.array(image)

print("Image size:", image.size)
print("Image array shape:", image_array.shape)
print("Image data type:", image_array.dtype)