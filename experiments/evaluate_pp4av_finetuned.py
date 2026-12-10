
from pathlib import Path
from collections import defaultdict
import csv

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(f"/scratch/{__import__('os').environ['USER']}/MScThesis")

IMAGE_DIR = SCRATCH / "data/PP4AV/selected"

# Original models
ORIGINAL_FACE_PATH = SCRATCH / "models/weights/yolov8n-face-lindevs.pt"
ORIGINAL_PLATE_PATH = SCRATCH / "models/weights/yolov8n-license-plate.pt"

# Fine-tuned models
FINETUNED_FACE_PATH = SCRATCH / "training/face/yolov8n_face/weights/best.pt"
FINETUNED_PLATE_PATH = SCRATCH / "training/plate/yolov8n_plate/weights/best.pt"

OUTPUT_DIR = SCRATCH / "results/pp4av_finetuned_evaluation"

CONFIDENCE = 0.1

FACE_IMAGE_SIZE = 1280
PLATE_IMAGE_SIZE = 640

IOU_THRESHOLDS = [0.3, 0.5]

#load models
models = {
    "face_original": {
        "model": YOLO(str(ORIGINAL_FACE_PATH)),
        "class_id": 0,
        "image_size": FACE_IMAGE_SIZE,
        "class_name": "face"
    },

    "face_finetuned": {
        "model": YOLO(str(FINETUNED_FACE_PATH)),
        "class_id": 0,
        "image_size": FACE_IMAGE_SIZE,
        "class_name": "face"
    },

    "plate_original": {
        "model": YOLO(str(ORIGINAL_PLATE_PATH)),
        "class_id": 1,
        "image_size": PLATE_IMAGE_SIZE,
        "class_name": "plate"
    },

    "plate_finetuned": {
        "model": YOLO(str(FINETUNED_PLATE_PATH)),
        "class_id": 1,
        "image_size": PLATE_IMAGE_SIZE,
        "class_name": "plate"
    }
}

print("All models loaded")


def load_annotations(annotation_path, image_width, image_height, class_id):
    """Load annotations and convert to pixel coordinates"""

    boxes = []

    if not annotation_path.exists():
        return boxes

    with open(annotation_path, "r") as file:
        for line in file:
            values = line.strip().split()

            if len(values) != 5:
                continue

            label, xc, yc, width, height = map(float, values)

            if int(label) != class_id:
                continue

            x1 = (xc - width / 2) * image_width
            y1 = (yc - height / 2) * image_height
            x2 = (xc + width / 2) * image_width
            y2 = (yc + height / 2) * image_height

            boxes.append([x1, y1, x2, y2])

    return boxes

#IOU
def calculate_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = intersection_width * intersection_height

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])

    union = area_a + area_b - intersection

    if union == 0:
        return 0.0

    return intersection / union

# box matching  
def match_boxes(ground_truth, predictions, threshold):

    possible_matches = []

    for gt_index, gt_box in enumerate(ground_truth):
        for pred_index, pred_box in enumerate(predictions):

            iou = calculate_iou(gt_box, pred_box)

            if iou >= threshold:
                possible_matches.append((iou, gt_index, pred_index))

    possible_matches.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()
    matched_ious = []

    for iou, gt_index, pred_index in possible_matches:

        if gt_index in matched_gt:
            continue

        if pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)
        matched_ious.append(iou)

    true_positives = len(matched_ious)
    false_positives = len(predictions) - true_positives
    false_negatives = len(ground_truth) - true_positives

    return true_positives, false_positives, false_negatives, matched_ious


# metrics calculation
def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return precision, recall, f1


# predictions
def get_predictions(model, image_path, image_size):

    results = model.predict(
        source=str(image_path),
        conf=CONFIDENCE,
        imgsz=image_size,
        verbose=False
    )

    boxes = []

    for box in results[0].boxes:
        coordinates = box.xyxy[0].tolist()
        boxes.append(coordinates)

    return boxes

# draw bounding boxes
def draw_boxes(image, boxes, color, label):

    for box in boxes:

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            image,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1
        )

# output directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VISUAL_DIRS = {}

for model_name in models:
    VISUAL_DIRS[model_name] = OUTPUT_DIR / "visualizations" / model_name
    VISUAL_DIRS[model_name].mkdir(parents=True, exist_ok=True)


# test image paths
image_paths = sorted(IMAGE_DIR.rglob("*.png"))

if not image_paths:
    raise FileNotFoundError(f"No images found in {IMAGE_DIR}")

print(f"\nFound {len(image_paths)} images")
print("Starting evaluation\n")

# evaluation 
totals = defaultdict(lambda: defaultdict(int))
iou_totals = defaultdict(list)

per_image_results = []

# store predictions so visualizations can compare all models
visual_predictions = defaultdict(dict)

for image_number, image_path in enumerate(image_paths, start=1):

    annotation_path = image_path.with_suffix(".txt")

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path}")
        continue

    height, width = image.shape[:2]

    print(f"[{image_number}/{len(image_paths)}] {image_path.name}")

    for model_name, settings in models.items():

        model = settings["model"]
        class_id = settings["class_id"]
        image_size = settings["image_size"]
        class_name = settings["class_name"]

        ground_truth = load_annotations(
            annotation_path, width, height, class_id
        )

        predictions = get_predictions(
            model, image_path, image_size
        )

        visual_predictions[model_name][str(image_path)] = (
            ground_truth, predictions
        )

        for threshold in IOU_THRESHOLDS:

            tp, fp, fn, matched_ious = match_boxes(
                ground_truth, predictions, threshold
            )

            key = (model_name, threshold)

            totals[key]["tp"] += tp
            totals[key]["fp"] += fp
            totals[key]["fn"] += fn

            iou_totals[key].extend(matched_ious)

            per_image_results.append({
                "image": str(image_path.relative_to(IMAGE_DIR)),
                "model": model_name,
                "class": class_name,
                "iou_threshold": threshold,
                "ground_truth": len(ground_truth),
                "predictions": len(predictions),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "mean_matched_iou": (
                    sum(matched_ious) / len(matched_ious)
                    if matched_ious else 0
                )
            })


# results summary
print("\n\nEVALUATION RESULTS")

for model_name in models:

    print(f"\n{model_name.upper()}")
    print("-" * 50)

    for threshold in IOU_THRESHOLDS:

        key = (model_name, threshold)

        tp = totals[key]["tp"]
        fp = totals[key]["fp"]
        fn = totals[key]["fn"]

        precision, recall, f1 = calculate_metrics(tp, fp, fn)

        mean_iou = (
            sum(iou_totals[key]) / len(iou_totals[key])
            if iou_totals[key] else 0
        )

        print(f"\nIoU threshold: {threshold}")
        print(f"True positives:   {tp}")
        print(f"False positives:  {fp}")
        print(f"False negatives:  {fn}")
        print(f"Precision:        {precision:.3f}")
        print(f"Recall:           {recall:.3f}")
        print(f"F1 score:         {f1:.3f}")
        print(f"Mean matched IoU: {mean_iou:.3f}")

summary_path = OUTPUT_DIR / "summary_results.csv"

with open(summary_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "model",
        "iou_threshold",
        "true_positives",
        "false_positives",
        "false_negatives",
        "precision",
        "recall",
        "f1",
        "mean_matched_iou"
    ])

    for model_name in models:

        for threshold in IOU_THRESHOLDS:

            key = (model_name, threshold)

            tp = totals[key]["tp"]
            fp = totals[key]["fp"]
            fn = totals[key]["fn"]

            precision, recall, f1 = calculate_metrics(tp, fp, fn)

            mean_iou = (
                sum(iou_totals[key]) / len(iou_totals[key])
                if iou_totals[key] else 0
            )

            writer.writerow([
                model_name,
                threshold,
                tp,
                fp,
                fn,
                precision,
                recall,
                f1,
                mean_iou
            ])

csv_path = OUTPUT_DIR / "per_image_results.csv"

if per_image_results:

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=per_image_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(per_image_results)

 # save visualizations for the first 30 images
for image_path in image_paths[:30]:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    for model_name in models:

        ground_truth, predictions = visual_predictions[model_name][
            str(image_path)
        ]

        visual = image.copy()

        if models[model_name]["class_name"] == "face":
            gt_color = (0, 255, 0)
            pred_color = (0, 0, 255)
        else:
            gt_color = (255, 0, 0)
            pred_color = (0, 165, 255)

        draw_boxes(
            visual, ground_truth, gt_color, "Ground truth"
        )

        draw_boxes(
            visual, predictions, pred_color, "Prediction"
        )

        output_path = VISUAL_DIRS[model_name] / image_path.name

        cv2.imwrite(str(output_path), visual)

print("\nSummary CSV saved to:", summary_path)
print("Per-image CSV saved to:", csv_path)
print("Visualizations saved to:", OUTPUT_DIR / "visualizations")
print("\nEvaluation complete")
