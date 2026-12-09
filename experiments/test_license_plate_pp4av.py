
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt

# load pretrained license plate detector
model_path = "../models/weights/yolov8n-license-plate.pt"
model = YOLO(model_path)

# select one PP4AV image
image_path = Path("../data/PP4AV/selected/paris/frame_008050.png")

if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")

# run detection
results = model.predict(
    source=str(image_path),
    conf=0.01,
    imgsz=640,
    verbose=False
)

result = results[0]

print(f"Image: {image_path.name}")
print(f"License plates detected: {len(result.boxes)}")

for i, box in enumerate(result.boxes):
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    confidence = box.conf[0].item()

    print(
        f"Plate {i + 1}: "
        f"confidence={confidence:.3f}, "
        f"box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
    )

# save annotated image
output_dir = Path("../results/license_plate_predictions")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / image_path.name

result.save(filename=str(output_path))

print(f"\nSaved prediction image to: {output_path}")

# display result
plt.figure(figsize=(14, 8))
plt.imshow(result.plot()[..., ::-1])
plt.axis("off")
plt.show()
