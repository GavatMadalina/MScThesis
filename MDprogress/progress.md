## Starting

- preparing and fine-tuning two object detectors using PP4AV: face and license plate
- first part was starting from existing pretrained YOLO weights and applying them on PP4AV
- second part was fine-tuning them on PP4AV 

- main idea is to get the two detectors working on the type of images in the dataset

At this stage, I have:

- Prepared separate face and license-plate datasets
- Kept 300 images aside as a baseline
- Fine-tuned both pretrained YOLOv8n models on Habrok
- Compared the original and fine-tuned models on the same 300 test images

The first results look promising for both detectors. I still need to check the split strategy and inspect the visual results. 

## Local work

I started organising the project locally and worked in GitHub

I extracted only a couple of images from the dataset so I can visualize them and also create some Python experiments with few data so that I can check that they work, while also getting a better idea of how the dataset looks like and how I can work with it. 

Files in `experiments/`:

- `split_dataset.py`: creates the separate face and plate datasets
- `train_yolo_face.py`: fine-tunes the face detector
- `train_yolo_plate.py`: fine-tunes the license plate detector
- `train_face.slurm`: submits the face training job to Slurm in Habrok
- `train_plate.slurm`: submits the plate training job to Slurm
- `evaluate_pp4av_300.py`: the earlier evaluation script for the original not fine-tuned models on 300 images that contain both faces and plates 
- `evaluate_pp4av_finetuned.py`: compares the original and fine-tuned versions of both models 

I also installed the CUDA-enabled PyTorch version separately on Hábrók, besides the `requirements.txt`, because I needed PyTorch to use the GPU for faster model training instead of relying only on CPU.

## Habrok

After I played with the first 300 images that I will only use now as a held-out test set, so I prevent data leakage, I wanted to be able to unzip the entire dataset so I had to move to Habrok. 

I wanted to put the entire project in `projects` on Habrok but I was not able to send jobs from there so I had to start from scratch and I split it in two main locations:

- **code and environment:** `/home2/s4649761/MScThesis`

- **dataset, model weights, training outputs and results:** `/scratch/s4649761/MScThesis`

## PP4AV dataset

Dataset I used: https://huggingface.co/datasets/khaclinh/pp4av 

- `images.zip` - used
- `annotations.zip` -used 
- `soiling_annotations.zip`

I checked if they aleady have a premade train, test, validate split, but they are originally categorised by locations. 

There are 3,447 total images PNG 

Paris: 1,450
Netherlands night: 824
Netherlands day: 388
Switzerland: 372
Fisheye: 244
Stuttgart: 69
Strasbourg: 50
Zurich: 50

! I found one more annotation file than image files and when I checked there was a lost Jupyter file inside `netherlands_day`, not a real annotation. I removed it, and then filenames matched.

## Annotations

The annotations are in YOLO format:

`class_id x_center y_center width height`

The coordinates are normalized, so they are relative to the image dimensions rather than raw pixel coordinates 

The original PP4AV classes and total bounding boxes are:

Face (0) = 3895 boxes
Plate (1) = 8028 boxes

## The 300 image test set

I created a `selected/` folder containing the first 300 images and annotation files I first locallt extracted. I kept these aside as the benchmark. 

I realised in the selected set there are no Netherlands night pictures. 

I applied the models on these images but I will talk about the results later.

## How I split the data

I used `experiments/split_dataset.py` to create two separate datasets from the same images.

The split is roughly 70% - 20% - 10%

- 300 selected images for testing
- 2,517 training 
- 630 validation
- random split for each location, using seed `42`
- Each task keeps only its target class 
- The target class is represented as class `0` in each generated dataset, so also to keep in mind that plate also becomes `0`
- Images without the target object are kept as negative examples
- Each dataset has its own `data.yaml`

Both models were fine-tuned using the same image configuration and the same images in each split.

#### Face dataset

- Class name: `face`
- Target class ID: `0`
- Train boxes: 2,523
- Validation boxes: 673
- Test boxes: 699
- Empty labels: 1,503 train, 377 validation, 0 test

#### License-plate dataset

- Class name: `license_plate`
- Target class ID: `0`
- Train boxes: 5,718
- Validation boxes: 1,443
- Test boxes: 867
- Empty labels: 237 train, 52 validation, 29 test

#### ??? Important question: Should I try a separate split for each model, based on the number of boxes and not the number of images? 

## The models and fine tuning

I used two YOLOv8n models and weights:
- `yolov8n-face-lindevs.pt` https://github.com/lindevs/yolov8-face 
- `yolov8n-license-plate.pt` https://huggingface.co/Koushim/yolov8-license-plate-detection 

Face detector settings:
- Maximum epochs: 50
- Image size: 1280 (!)
- Batch size: 8
- Early-stopping patience: 10
- Seed: 42

I used image size 1280 because many faces in the dataset are very small and I realised they are not detected using image size 640.


License-plate settings:
- Maximum epochs: 50
- Image size: 640
- Batch size: 16
- Early-stopping patience: 10
- Seed: 42

I used `best.pt` for the evaluation. The training folders also contain `last.pt`

### Training validation results

These are the final validation metrics for the best checkpoints. They are based on the 630 validation images, not the separate 300-image test set

| Metric | Face | License plate |
|---|---:|---:|
| Validation images | 630 | 630 |
| Ground-truth boxes | 673 | 1,443 |
| Precision | 0.785 | 0.942 |
| Recall | 0.687 | 0.764 |
| mAP at 50 | 0.779 | 0.820 |
| mAP at 50-95 | 0.355 | 0.529 |

- **mAP at 50**: mean Average Precision at an IoU threshold of 0.5
- **mAP at 50-95**: mean Average Precision at an IoU threshold of 0.5 from 0.5 to 0.95 with a stricter evaluation of both detection performance and bounding-box accuracy
- **IoU (Intersection over Union):** measures how much the predicted bounding box overlaps with the actual ground-truth bounding box, where 1 is perfect overlap and 0 no overlap

Face results
![alt text](image-6.png)
Plate results
![alt text](image-7.png)


## Evaluating the original and fine-tuned models

After fine-tuning, I wanted to see whether the models actually improved on images they had not trained on.

I used the same 300 held-out images and compared four models:

1. Original face model.
2. Fine-tuned face model.
3. Original license-plate model.
4. Fine-tuned license-plate model.

The earlier script, `evaluate_pp4av_300.py`, evaluated the original pretrained models. I created `evaluate_pp4av_finetuned.py` to compare all four models.

### settings

- Confidence threshold: `0.1`
- Face inference image size: `1280`
- Plate inference image size: `640`
- IoU thresholds: `0.3` and `0.5`
- Metrics: precision, recall, F1 and mean IoU of matched boxes

- True positives: predictions matched to a ground-truth box
- False positives: predictions that did not match a ground-truth box
- False negatives: ground-truth boxes that were missed

### 7.1 Face detector

| Metric | Original | Fine-tuned |
|---|---:|---:|
| Precision (IoU 0.3) | 0.406 | 0.680 |
| Recall (IoU 0.3) | 0.811 | 0.854 |
| F1 (IoU 0.3) | 0.541 | 0.757 |
| Mean matched (IoU 0.3) | 0.506 | 0.713 |
| Precision (IoU 0.5) | 0.197 | 0.624 |
| Recall (IoU 0.5) | 0.393 | 0.784 |
| F1 (IoU 0.5) | 0.262 | 0.695 |
| Mean matched (IoU 0.5 )| 0.606 | 0.738 |


Faces before finetuning
![alt text](image-1.png)
Faces after finetuning
![alt text](image.png)


### 7.2 License-plate detector

| Metric | Original | Fine-tuned |
|---|---:|---:|
| Precision (IoU 0.3) | 0.855 | 0.838 |
| Recall (IoU 0.3) | 0.246 | 0.822 |
| F1 (IoU 0.3 )| 0.382 | 0.830 |
| Mean matched (IoU 0.3) | 0.662 | 0.781 |
| Precision (IoU 0.5) | 0.707 | 0.773 |
| Recall (IoU 0.5) | 0.203 | 0.759 |
| F1 (IoU 0.5) | 0.315 | 0.766 |
| Mean matched (IoU 0.5) | 0.713 | 0.811 |

Plates before finetuning
![alt text](image-2.png)
Plates after finetuning
![alt text](image-4.png)
Plates before finetuning
![alt text](image-3.png)
Plates after finetuning
![alt text](image-5.png)


## To keep in mind

- The face test split has zero empty label files, so all 300 test images have at least one annotated face meaning the current test set does not tell me how the face detector behaves on scenes with no faces.

- The test set does not include Netherlands night

- I used confidence 0.1 and I want to see how the results change at other confidences

## What I want to do next

- study the results
- add a separate set of images without faces
- add a night-scene evaluation 
- test more confidence thresholds
- try changing the 1280 face resolution back to 640 and see what happens
- maybe try new models
- record settings and dataset versions recorded so I can reproduce the results
- blurring
- look into past recent work and see other more efficient approaches on face/plate detection

## Questions 

- Should I continue improving the models, or move on to building the  pipeline and try blurring the detections?
- Is my current dataset split reliable, or should I split regarding number of boxes for each category? 
- Can I use these finetuned models and fine-tune on top of them using even another dataset? 


TODO: 
- look through the code again
- code cleanup and repo cleanup 
- understand the results and where they are coming from 
- keep only important results
