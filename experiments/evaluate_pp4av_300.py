
from pathlib import Path
from collections import defaultdict
import csv

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/PP4AV/selected"
FACE_MODEL_PATH = ROOT / "models/weights/yolov8n-face-lindevs.pt"
PLATE_MODEL_PATH = ROOT / "models/weights/yolov8n-license-plate.pt"

OUTPUT_DIR = ROOT / "results/pp4av_evaluation"
VISUAL_DIR = OUTPUT_DIR / "visualizations"

CONFIDENCE = 0.1
FACE_IMAGE_SIZE = 1280
PLATE_IMAGE_SIZE = 640

# intersection over union
IOU_THRESHOLDS = [0.3, 0.5]


# loading models
face_model = YOLO(str(FACE_MODEL_PATH))
plate_model = YOLO(str(PLATE_MODEL_PATH))
print("models loaded")


def load_annotations(annotation_path, image_width, image_height, class_id):
    """input: YOLO-format annotations, output: pixel coordinates."""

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


def calculate_iou(box_a, box_b):
    """Calculate IOU between two boxes."""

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


def match_boxes(ground_truth, predictions, threshold):
    """Matching based on IoU"""

    possible_matches = []

    for gt_index, gt_box in enumerate(ground_truth):
        for pred_index, pred_box in enumerate(predictions):
            iou = calculate_iou(gt_box, pred_box)

            if iou >= threshold:
                possible_matches.append((iou, gt_index, pred_index))

    # IOU matches sorted highest to lowest to prioritize best matches first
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


def calculate_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return precision, recall, f1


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


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

image_paths = sorted(IMAGE_DIR.rglob("*.png"))

if not image_paths:
    raise FileNotFoundError(f"No images found in {IMAGE_DIR}")

print(f"\nFound {len(image_paths)} images")
print("Starting evaluation\n")

classes = {
    "face": {
        "model": face_model,
        "class_id": 0,
        "image_size": FACE_IMAGE_SIZE
    },
    "plate": {
        "model": plate_model,
        "class_id": 1,
        "image_size": PLATE_IMAGE_SIZE
    }
}

totals = defaultdict(lambda: defaultdict(int))
iou_totals = defaultdict(list)
per_image_results = []

for image_number, image_path in enumerate(image_paths, start=1):

    annotation_path = image_path.with_suffix(".txt")

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path}")
        continue

    height, width = image.shape[:2]

    print(f"[{image_number}/{len(image_paths)}] {image_path.name}")

    visual = image.copy()

    for class_name, settings in classes.items():

        model = settings["model"]
        class_id = settings["class_id"]
        image_size = settings["image_size"]

        ground_truth = load_annotations(
            annotation_path, width, height, class_id
        )

        predictions = get_predictions(
            model, image_path, image_size
        )

        # drawing ground truth and predictions
        if class_name == "face":
            gt_color = (0, 255, 0)
            pred_color = (0, 0, 255)
        else:
            gt_color = (255, 0, 0)
            pred_color = (0, 165, 255)

        draw_boxes(visual, ground_truth, gt_color, f"GT {class_name}")
        draw_boxes(visual, predictions, pred_color, f"Pred {class_name}")

        for threshold in IOU_THRESHOLDS:

            tp, fp, fn, matched_ious = match_boxes(
                ground_truth, predictions, threshold
            )

            key = (class_name, threshold)

            totals[key]["tp"] += tp
            totals[key]["fp"] += fp
            totals[key]["fn"] += fn

            iou_totals[key].extend(matched_ious)

            per_image_results.append({
                "image": str(image_path.relative_to(IMAGE_DIR)),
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

    # saving comparisons for the first 30 images
    if image_number <= 30:
        output_path = VISUAL_DIR / image_path.name
        cv2.imwrite(str(output_path), visual)


# results
print("\n\nEVALUATION RESULTS")

for class_name in classes:

    print(f"\n{class_name.upper()} DETECTION")
    print("-" * 45)

    for threshold in IOU_THRESHOLDS:

        key = (class_name, threshold)

        tp = totals[key]["tp"]
        fp = totals[key]["fp"]
        fn = totals[key]["fn"]

        precision, recall, f1 = calculate_metrics(tp, fp, fn)

        mean_iou = (
            sum(iou_totals[key]) / len(iou_totals[key])
            if iou_totals[key] else 0
        )

        print(f"\nIoU threshold: {threshold}")
        print(f"True positives:  {tp}")
        print(f"False positives: {fp}")
        print(f"False negatives: {fn}")
        print(f"Precision:       {precision:.3f}")
        print(f"Recall:          {recall:.3f}")
        print(f"F1 score:        {f1:.3f}")
        print(f"Mean matched IoU: {mean_iou:.3f}")

# csv files
csv_path = OUTPUT_DIR / "per_image_results.csv"

if per_image_results:
    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=per_image_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(per_image_results)

print(f"\nPer-image results saved to: {csv_path}")
print(f"Visualizations saved to: {VISUAL_DIR}")
print("\nEvaluation complete!")
