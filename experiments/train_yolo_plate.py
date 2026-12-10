
from pathlib import Path
from ultralytics import YOLO

SCRATCH = Path(f"/scratch/{__import__('os').environ['USER']}/MScThesis")

MODEL_PATH = SCRATCH / "models/weights/yolov8n-license-plate.pt"
DATA_YAML = SCRATCH / "data/plate_dataset/data.yaml"
OUTPUT_DIR = SCRATCH / "training/plate"

# configuration
EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 16
PATIENCE = 10

def main():
    print("Starting YOLO license plate detector fine-tuning")

    model = YOLO(str(MODEL_PATH))

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,

        project=str(OUTPUT_DIR),
        name="yolov8n_plate",
        exist_ok=False,

        device=0,
        workers=8,

        optimizer="auto",
        pretrained=True,
        amp=True,
        cache=False,

        save=True,
        save_period=10,

        plots=True,
        verbose=True,
        seed=42,
    )

    print("training complete")

if __name__ == "__main__":
    main()
