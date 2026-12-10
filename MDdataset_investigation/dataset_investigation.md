
# Dataset Investigation

## 1. PP4AV
- Purpose: faces and license plates 
- Number of images: 3447
- Image format and resolution: varies by subset
- Face annotations: yes
- License plate annotations: yes
- Annotation format: yolo
- License: CC BY-NC-ND 4.0 (ok)
- Download/access: Google Drive and Hugging Face https://huggingface.co/datasets/khaclinh/pp4av 
- Limitations: images mostly captured by car pov and fish eye, not drone
- repo link: https://github.com/khaclinh/pp4av
- documentation link: https://github.com/khaclinh/pp4av/blob/main/DATASET.md

![alt text](image.png)
![alt text](image-1.png)


## 2. DroneSURF
- Purpose: face videos from drone pov
- Number of videos: 200
- Video format and resolution: 720p, 30 FPS
- Face annotations: yes 
- Licence annotations: no 
- Annotation format: bounding-box coordinates (top-left and bottom-right corners) 
- License: institutional agreement required 
- Download/access: 12.6 GB db, password required 
- Limitations: focuses on face recognition, not license plates, faces are small  
![alt text](image-3.png)
![alt text](image-2.png)
![alt text](image-4.png)
- dataset link: https://drive.google.com/file/d/1mx5yy7Go6vCGG_26e3yOVDOEUWuyu7Ue/view 
- documentation link: https://iab-rubric.org/index.php/dronesurf 
- paper link: https://iab-rubric.org/images/pdf/papers/2019_FG_Drone.pdf 


## 3. DroneFace
- Purpose: faces from different angles and distances 
- Number of images: 620 raw images, 1,364 frontal face crops, 73 portraits, 11 subjects 
- Image format and resolution: JPG, different resolutions 
- Face annotations: no, in the name of the image
- Annotation format: subjectID_cameraType_heightID_imageType_distanceID.jpg
- License: https://github.com/hjhsu/DroneFace/blob/master/LICENCE.md (ok) 
- Repo link: https://github.com/hjhsu/DroneFace 
- Presentation link: https://2017.acmmmsys.org/wp-content/uploads/2017/05/Hwai-Jung-Hsu.pdf 
- Paper link: https://dl.acm.org/doi/epdf/10.1145/3083187.3083214 
- Limitations: no yolo annotations

![alt text](image-5.png)

## 4. CCPD
- Purpose: license plate, images from parking scenes in China
- Number of images: 300k
- Image format and resolution: JPG, i don't know the resolution 
- License plate annotations: yes 
- Annotation format: annotations encoded in image filename, bounding box, four corner coordinates, and plate number
- License: MIT-licensed
- Download/access: https://drive.google.com/file/d/1rdEsCUcIUaYOVRkx5IMTRNA7PcGMmSgc/view 
- Limitations: plates are in chinese, each image has exactly one plate
![alt text](image-6.png)

## 5. TODO
- Use PP4AV and see if it works for face detection in drone footage 
- extract frames from the DroneSurf dataset to train for face recognition from a drone perspective, but I need to first get institutional approvemenet for using the dataset 
- model I would try first for PP4AV: YOLOv8-Face Nano (lightweight, face detection), using Uniface python library, so I can switch to some other models and compare 
Uniface: https://github.com/yakhyo/uniface 
- YOLO face: https://github.com/Yusepp/YOLOv8-Face
             https://github.com/lindevs/yolov8-face 
- YOLO face nano?: https://huggingface.co/AdamCodd/YOLOv11n-face-detection 
- YOLO license plates: https://huggingface.co/Koushim/yolov8-license-plate-detection 
- for blurring CV2 OpenCV Python library with Gaussian Blur


## 6. Questions
- How do licences work? 
- What would be a good strategy? 
- Are these datasets good enough? 
- Should I focus more on PP4AV, have a working pipeline, since it also has the yolo annotations, and then supplement with the other datasets? 
- If I start doing the rough pipeline to PP4AV, how can I also add the other datasets? 
- If I don't want to have the datasets stored locally on my PC, can I use Habrok, RDMS, Git LFS?


original image -> YOLOv8-Face Nano -> bounding boxes -> gaussian blur -> censored image

| Dataset | Drone pov | Faces | Plates | Best use |
|---|---|---|---|---|
| PP4AV | No | Yes | Yes | Face and plate detection |
| DroneSURF | Yes | Yes | No | Face detection |
| DroneFace | Yes | Yes | No | Face detection |
| CCPD | No | No | Yes | Plate detection |
| VisDrone | Yes | No | No | General object detection |

