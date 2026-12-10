
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt

# load pretrained YOLOv8-Face Nano
model_path = "../models/weights/yolov8n-face-lindevs.pt"
model = YOLO(model_path)

# select one PP4AV image
image_dir = Path("../data/PP4AV/selected")
image_paths = sorted(image_dir.rglob("*.png"))

if not image_paths:
    raise FileNotFoundError("No PP4AV images found.")

image_path = Path("../data/PP4AV/selected/paris/frame_008050.png")

print(f"Testing image: {image_path}")

# run face detection
results = model.predict(
    source=str(image_path),
    conf=0.5,
    imgsz=1280,
    verbose=False
)

# get predictions
result = results[0]

print(f"Faces detected: {len(result.boxes)}")

for i, box in enumerate(result.boxes):
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    confidence = box.conf[0].item()

    print(
        f"Detection {i + 1}: "
        f"confidence={confidence:.3f}, "
        f"box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
    )

# display image with predicted bounding boxes
annotated_image = result.plot()

plt.figure(figsize=(12, 8))
plt.imshow(annotated_image[:, :, ::-1])
plt.axis("off")
plt.title("YOLOv8-Face Nano predictions")
plt.show()
