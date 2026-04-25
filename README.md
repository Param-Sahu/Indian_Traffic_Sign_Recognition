## Project Overview
Traffic Sign Recognition (TSR) vison model for Advanced Driver Assitance System (ADAS) using YOLO-based object detection, trained on a custom Indian traffic sign dataset aligned with Indian Road Congress (IRC:67-2022) standards. The model performs real-time detection and classification with improved robustness under Indian road conditions using temporal filtering and practical data augmentation.

---

## Problem Statement
Existing TSR research primarily uses German Traffic Sign Recognition Benchmark (GTSRB), which does not represent Indian road conditions, sign designs, and environmental noise. This creates a gap in real-world deployment. The objective is to develop a TSR model aligned with IRC:67-2022 traffic sign standards using a custom dataset and evaluate multiple YOLO models for accuracy and speed.

---

## Key Contributions
- **Custom Indian Traffic Sign Dataset:** Developed a dataset aligned with IRC:67-2022, containing real-world Indian traffic scenarios with challenging negative samples to reduce false positives.
- **YOLO-based Model Adaptation:** Fine-tuned multiple YOLO models (YOLOv8, YOLOv11, YOLO26) on the custom dataset to enable accurate traffic sign detection under Indian road conditions.
- **Temporal Filtering for Stability:** Implemented frame-level temporal filtering to suppress inconsistent detections and improve prediction stability in real-time video streams.

---

## Approach

* **Dataset Creation:** Built a custom Indian Traffic Sign dataset aligned with IRC:67-2022 using manually captured images and curated samples. Included ~1700 images with realistic negative samples (vehicles, billboards, circular objects) to simulate real-world confusion.

* **Data Preprocessing & Augmentation:** Applied practical augmentations such as brightness variation, blur, and noise to improve robustness while maintaining class balance and avoiding unrealistic transformations such as large rotations (90°), grayscale, hue shifts .

* **Model Training & Experimentation:** Fine-tuned multiple YOLO-based object detection models (YOLOv8, YOLOv11, YOLO26) using transfer learning. Conducted comparative experiments to evaluate detection accuracy and inference speed across models.

* **Post-processing Optimization:** Implemented temporal filtering across video frames to reduce false positives and stabilize predictions in real-time scenarios.

* **Evaluation:** Assessed model performance using standard metrics including mAP, Precision, and Recall, focusing on both detection accuracy and real-time applicability.

---

##  Dataset Preparation 
To ensure strict alignment with IRC:67-2022 Code of Practice for Road Signs issued by the Indian Roads Congress, a custom traffic sign dataset was constructed focusing on five representative and distinct sign categories: `STOP`, `No Parking`, `Parking`, `No Entry`, and `Slippery Road`.

The dataset was created using **Roboflow**, a web-based computer vision platform that supports dataset creation, annotation, preprocessing, augmentation, and export in multiple deep learning formats.

### Image Sources 
- Roboflow public datasets (filtered to include only IRC-compliant traffic signs), 
- Google Images (manually verified for standard compliance), 
- Manually captured photographs using a mobile camera at Rajwada, Bhawarkua, and Collector Office areas in Indore, Madhya Pradesh.

### Class Distribution

| Class Name      | Annotations |
| --------------  | ----------- |
| `no_entry`      | 137         |
| `no_parking`    | 156         |
| `parking`       | 142         |
| `slippery_road` | 144         |
| `stop`          | 142         |
| **Total**     | **721**     |

### Dataset Composition (Before Augmentation)
- Total Images: **999**
  - Annotated Images (Traffic Signs): **693** (~70%)
  - Null Images (Background / No Signs): **306** (~30%)
- Inclusion of null images helps reduce false positives in real-world scenarios

### Preprocessing 
- Auto-Orient: Removes dependency on EXIF metadata
- Resize: 640×640 (letterbox with black padding to maintain aspect ratio and ensures consistent resolution during training and inference)

### Data Augmentation
- **Augmentation Factor:** 2x per training image
- Image Transformations Applied:
  - **Rotation**: _−10° to +10°_
  - **Brightness**: _−20% to +20%_
  - **Blur**: _up to 0.2 px_
  - **Noise**: _up to 0.22% of pixels_

### Final Dataset (After Augmentation & Split)
| Split             | Images   |
| ----------------- | -------- |
| Train             | 1406     |
| Validation        | 198      |
| Test              | 98       |
| **Total Images**  | **1702** |

### Dataset Folder Structure
```
dataset/
  ├── train/
  │   ├── images/
  │   └── labels/
  ├── valid/
  │   ├── images/
  │   └── labels/
  ├── test/
  │   ├── images/
  │   └── labels/
  └── data.yaml
```
### data.yaml
```
names:
  0: no_entry
  1: no_parking
  2: parking
  3: slippery_road
  4: stop              
nc: 5
roboflow:
  license: CC BY 4.0
  project: indian-traffic-sign-recognition
  url: https://universe.roboflow.com/traffic-sign-recognition-o9l0s/indian-traffic-sign-recognition/dataset/2
  version: 2
  workspace: traffic-sign-recognition-o9l0s
test: /test/images
train: /train/images
val: /valid/images

```

### YOLO Bounding Box Image Annotation Format

```
YOLO format: (class_id, x_center, y_center, width, height) normalized (0,1)
```
### Dataset Access
#### Roboflow Dataset (Created by Param Sahu):
[https://universe.roboflow.com/traffic-sign-recognition-o9l0s/indian-traffic-sign-recognition/dataset/2](Dataset)

#### Download Dataset (Roboflow API)
```python
from roboflow import Roboflow
rf = Roboflow(api_key="WRQAJqqqnrJsGHiYBley")
project = rf.workspace("traffic-sign-recognition-o9l0s").project("indian-traffic-sign-recognition")
version = project.version(2)
dataset = version.download("yolo26")
```
---

## Methodology 
### Workflow
The workflow includes dataset preparation, YOLO-based model fine-tuning, inference on images/video frames and temporal filtering to stabilize predictions across video frames. 

