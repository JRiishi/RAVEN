# RAVEN (Real-time Activity Vision & Entry Notifier)

<p align="center">
  <b>A lightweight real-time human presence classifier designed for intelligent surveillance systems.</b>
</p>

<p align="center">
Built using <b>EfficientNet-Lite0</b>, RAVEN answers a single question:
<br><br>
<b>"Is there a real person present in this image?"</b>
</p>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Why Classification Instead of Object Detection?](#2-why-classification-instead-of-object-detection)
3. [Project Structure](#3-project-structure)
4. [Dataset](#4-dataset)
5. [Model Architecture](#5-model-architecture)
6. [Training Pipeline](#6-training-pipeline)
7. [Results](#7-results)
8. [Grad-CAM Explainability](#8-grad-cam-explainability)
9. [Usage](#9-usage)
10. [Known Limitations](#10-known-limitations)
11. [Requirements](#11-requirements)

---

# 1. Project Overview

**RAVEN (Real-time Activity Vision & Entry Notifier)** is a lightweight deep learning model developed specifically for **real-time surveillance and intrusion detection**.

Unlike traditional object detectors that simultaneously learn:

- **What** the object is
- **Where** the object is

RAVEN focuses entirely on the first problem:

> **Is a real person present in the image?**

Since the deployment pipeline only needs to determine whether a human has entered a monitored scene, predicting bounding boxes becomes unnecessary computational overhead.

Instead of allocating model capacity toward localization, RAVEN dedicates all learnable parameters to binary classification, resulting in:

- Faster inference
- Smaller model size
- Lower computational cost
- Better feature learning for human presence detection

The final output is a single probability indicating whether at least one real human is present.

| Prediction | Meaning |
|------------|---------|
| **1** | Person Present |
| **0** | No Person Present |

---

# 2. Why Classification Instead of Object Detection?

Most surveillance systems perform object detection even when localization is never used.

A conventional detector predicts:

- Bounding Box Regression
- Objectness Score
- Class Prediction

For intrusion detection, however, only one answer matters:

> **Has someone entered the scene?**

Bounding box prediction introduces additional parameters, extra loss terms, increased computation, and longer inference times without improving the final decision.

RAVEN removes the entire localization branch and instead performs pure binary classification.

This provides several advantages:

- Lower latency
- Simpler architecture
- Reduced parameter count
- Faster convergence during training
- Better utilization of model capacity for appearance learning

Although RAVEN does not explicitly predict bounding boxes, it still provides spatial interpretability through **Grad-CAM**, allowing visualization of image regions responsible for the prediction.

This makes RAVEN explainable while remaining significantly lighter than conventional object detectors.

---

# 3. Project Structure

```
RAVEN/
│
├── train_script.py
├── evaluate_test.py
├── Grad_Cam.py
├── data.yaml
├── requirements.txt
│
├── Raven.pt
├── best_person_classifier_epoch8.pt
├── last_person_classifier.pt
│
├── confusion_matrix_best_person_classifier.png
├── confusion_matrix_best_person_classifier_epoch8.png
│
└── README.md
```

---

# 4. Dataset

The model was trained on a custom dataset containing

> **160,273 annotated images**

Although the annotations are stored in **YOLO format**, RAVEN ignores all bounding box coordinates.

Each image is converted into a single binary label:

- **Person Present**
- **Person Absent**

The classifier only checks whether at least one annotation belongs to the **person class**.

Bounding box coordinates are never used during training.

### Dataset Statistics

| Split | Images | Person Present | Person Absent |
|-------|--------:|---------------:|--------------:|
| Train | 112,191 | 82,461 | 29,730 |
| Validation | 32,054 | 23,577 | 8,477 |
| Test | 16,028 | 11,835 | 4,193 |
| **Total** | **160,273** | **117,873** | **42,400** |

Class ratio:

```
Person : No Person
2.78 : 1
```

---

# 5. Model Architecture

## Overall Architecture

```
Input Image
      │
      ▼
224 × 224 RGB
      │
      ▼
EfficientNet-Lite0 Backbone
(Last Feature Stage)
      │
320 × H × W Feature Map
      │
      ▼
Adaptive Average Pooling
      │
320-D Feature Vector
      │
      ▼
Classification Head
      │
      ▼
Single Logit
      │
      ▼
Sigmoid (during inference)
      │
      ▼
Person Present / No Person
```

---

## Backbone

RAVEN uses **EfficientNet-Lite0** as its feature extractor.

EfficientNet-Lite0 was selected because it provides an excellent balance between:

- Accuracy
- Model size
- Mobile deployment capability
- Inference speed

The backbone is imported using the **timm** library.

Configuration:

- **Backbone:** EfficientNet-Lite0
- **Framework:** timm
- **Output Stage:** Last feature stage only (`out_indices=(4,)`)
- **Feature Channels:** 320

During the first phase of training, the entire backbone remains frozen so the classifier head can learn stable decision boundaries.

After convergence, selected backbone layers are unfrozen for fine-tuning.

---

## Feature Extraction

Only the final EfficientNet feature map is used.

```
Feature Tensor

320 × H × W
```

Instead of flattening the spatial feature map directly, global information is aggregated using:

```
AdaptiveAvgPool2d(1)
```

This produces:

```
320 × 1 × 1
```

which becomes

```
320-dimensional feature vector
```

This significantly reduces parameters while preserving global semantic information.

---

## Classification Head

The pooled feature vector is passed through a lightweight Multi-Layer Perceptron (MLP).

```
AdaptiveAvgPool2d(1)
        │
        ▼
Flatten
        │
        ▼
Linear (320 → 256)
        │
BatchNorm1d
        │
ReLU
        │
Dropout(0.30)
        │
        ▼
Linear (256 → 64)
        │
BatchNorm1d
        │
ReLU
        │
Dropout(0.20)
        │
        ▼
Linear (64 → 1)
        │
 Raw Logit
```

No sigmoid activation is applied inside the network.

Instead, the model outputs a raw logit.

During training,

```
BCEWithLogitsLoss
```

internally applies a numerically stable sigmoid operation.

During inference,

```
torch.sigmoid()
```

converts the logit into a probability.

---

## Why No Bounding Box Head?

Unlike object detectors such as YOLO, Faster R-CNN, SSD, or RetinaNet, RAVEN does **not** include:

- Bounding Box Regression
- Anchor Prediction
- Objectness Prediction
- IoU Loss
- Localization Loss

The entire localization branch has been intentionally removed because localization is unnecessary for the deployment objective.

Instead, every trainable parameter contributes solely toward learning discriminative human features.

---

## Explainability Using Grad-CAM

Although RAVEN does not explicitly predict bounding boxes, it can still highlight the image regions responsible for its decision.

Grad-CAM generates activation heatmaps from the final convolutional layer, allowing visualization of the areas that most influenced the prediction.

This provides coarse localization without requiring an object detection head, making the model both lightweight and interpretable.

---

## Parameter Count

| Component | Parameters |
|------------|-----------:|
| EfficientNet-Lite0 Backbone | 2,958,848 |
| Classification Head | 99,329 |
| **Total Parameters** | **3,058,177** |

Approximately **97%** of the parameters belong to the pretrained backbone, while only **3%** are introduced by the custom classification head.

---

# 6. Training Pipeline

## Two-Stage Training Strategy

| Phase | Epochs | Backbone | Learning Rate |
|--------|--------|----------|--------------|
| Head Training | 1–8 | Frozen | 1e-4 |
| Fine-Tuning | 9–End | Last 20 layers unfrozen | 1e-5 |

---

## Training Configuration

| Component | Configuration |
|------------|--------------|
| Optimizer | AdamW |
| Loss Function | BCEWithLogitsLoss |
| Scheduler | CosineAnnealingLR |
| Mixed Precision | Automatic Mixed Precision (AMP) |
| Early Stopping | Validation F1 Score |
| Weight Decay | 1e-4 |
| Decision Threshold | 0.5 |

---

## Data Augmentation

Training images undergo:

- Resize (224×224)
- Random Horizontal Flip
- Color Jitter
- Normalization
- Tensor Conversion

---

# 7. Results

Evaluation was performed on the complete dataset containing **160,273 images**.

## Performance

| Metric        |      RAVEN |
| ------------- | ---------: |
| **Accuracy**  | **95.73%** |
| **Precision** | **0.9880** |
| **Recall**    | **0.9535** |
| **F1 Score**  | **0.9705** |

---

## Confusion Matrix

|                      | Predicted No Person | Predicted Person |
| -------------------- | ------------------: | ---------------: |
| **Actual No Person** |          **41,035** |        **1,365** |
| **Actual Person**    |           **5,481** |      **112,392** |

---

# 8. Grad-CAM Explainability

Grad-CAM provides visual explanations of model predictions by projecting activation importance back onto the input image.

Although RAVEN does not predict bounding boxes, Grad-CAM allows users to verify that the network is attending to the human subject rather than irrelevant background regions.

This greatly improves transparency and debugging during deployment.

---

# 9. Usage

## Installation

```bash
pip install -r requirements.txt
```

---

## Training

```bash
python train_script.py \
    --data data.yaml \
    --epochs 40 \
    --batch-size 32
```

---

## Evaluation

```bash
python evaluate_test.py
```

---

## Grad-CAM

```bash
python Grad_Cam.py \
    --weights Raven.pt \
    --image image.jpg \
    --out output.jpg
```

---

# 10. Known Limitations

* RAVEN performs **image-level binary classification** rather than instance-level detection.
* It cannot distinguish between multiple people in the same frame or count the number of individuals present.
* Grad-CAM provides **coarse visual explanations** of the model's decision and should not be interpreted as precise object localization.
* Performance is dependent on the diversity of the training dataset. Challenging scenarios such as unusual viewpoints, severe occlusions, or previously unseen environments may require additional training data to maintain optimal performance.

---

# 11. Requirements

```
torch==2.11.0+cu128
torchvision==0.26.0+cu128
timm==1.0.28
opencv-python
numpy
matplotlib
Pillow
PyYAML
tqdm
```

---

## Future Improvements

- Knowledge Distillation for edge deployment
- Quantization for embedded hardware
- ONNX / TensorRT optimization
- Temporal inference using video sequences
- Active learning for continuous dataset expansion
- False-positive reduction using hard negative mining

---

## License

This repository is intended for research and educational purposes.

---

<p align="center">
<b>RAVEN</b><br>
<i>Real-time Activity Vision & Entry Notifier</i><br><br>

A lightweight, explainable, and deployment-oriented human presence classifier designed for intelligent surveillance systems.
</p>
