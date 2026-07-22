# Person Classifier — Raven

A binary image classifier that detects whether a **person is physically present** in an image, trained on a custom dataset of **160,273 labeled images** using a fine-tuned **EfficientNet-Lite0** backbone.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [File Structure](#2-file-structure)
3. [Dataset](#3-dataset)
4. [Model Architecture](#4-model-architecture)
5. [Training Pipeline](#5-training-pipeline)
6. [Results & Metrics](#6-results--metrics)
7. [Usage](#7-usage)
8. [Known Limitations](#8-known-limitations)
9. [Requirements](#9-requirements)

---

## 1. Project Overview

This is a **binary image classification** model — not an object detector. The model answers a single yes/no question for each image:

> **Is a person physically present in this image?**

| Output | Meaning |
| :--- | :--- |
| `1` (Person Present) | At least one real person is visible in the image |
| `0` (Person Absent) | No real person is present in the image |

---

## 2. File Structure

```
Model_attempt_2/
├── train_script.py           # Full training pipeline (model, dataset, training loop)
├── evaluate_test.py          # Evaluation script — generates confusion matrix PNGs
├── Grad_Cam.py               # Grad-CAM heatmap visualizer (shows why the model predicts)
├── data.yaml                 # Dataset configuration (paths, class names)
├── requirements.txt          # Python dependencies
│
├── Raven.pt                  # Best model checkpoint (use for inference)
├── best_person_classifier_epoch8.pt  # Epoch-8 checkpoint (before fine-tuning)
├── last_person_classifier.pt # Last-epoch checkpoint
│
├── confusion_matrix_best_person_classifier.png       # Final model evaluation plot
├── confusion_matrix_best_person_classifier_epoch8.png # Epoch-8 model evaluation plot
│
└── venv/                     # Python virtual environment
```

---

## 3. Dataset

The dataset is located at:
```
C:\Users\Riishabh Jain\Desktop\New_Yolo_model\Custom_dataset_01\output_dataset
```

Labels are in **YOLO format** (`.txt` files with `class_id cx cy w h` per annotation). The classifier only reads the **class ID** (not the bounding box coordinates) to determine if a person (`class 0`) is present.

### Split Statistics

| Split | Total Images | Person Present | Person Absent | Ratio (Yes/No) |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 112,191 | 82,461 (73.5%) | 29,730 (26.5%) | 2.77 |
| **Val** | 32,054 | 23,577 (73.6%) | 8,477 (26.4%) | 2.78 |
| **Test** | 16,028 | 11,835 (73.8%) | 4,193 (26.2%) | 2.82 |
| **Total** | **160,273** | **117,873** | **42,400** | **2.78** |

---

## 4. Model Architecture

### Backbone
- **Model**: `EfficientNet-Lite0` (via `timm`)
- **Stage used**: Last stage only (`out_indices=(4,)`) — outputs a `320`-channel feature map
- **Frozen initially**: Yes — backbone starts frozen; the head is trained first

### Classification Head
A multi-layer MLP attached after an `AdaptiveAvgPool2d(1)`:

```
AdaptiveAvgPool2d(1)
│
Flatten
│
Linear(320 → 256) → BatchNorm1d → ReLU → Dropout(0.3)
│
Linear(256 → 64)  → BatchNorm1d → ReLU → Dropout(0.2)
│
Linear(64 → 1)    [raw logit]
```

> **No sigmoid** in the forward pass. Raw logits are returned and `BCEWithLogitsLoss` applies the sigmoid internally (numerically stable under AMP/fp16).

### Parameter Counts

| Component | Parameters |
| :--- | :---: |
| EfficientNet-Lite0 Backbone | 2,958,848 |
| Classification Head | 99,329 |
| **Total** | **3,058,177** |

---

## 5. Training Pipeline

### Two-Phase Staged Training

| Phase | Epochs | Backbone | Learning Rate | Trainable Params |
| :--- | :---: | :---: | :---: | :---: |
| Phase 1 (Head-only) | 1 – 8 | ❄️ Frozen | `1e-4` | **99,329** |
| Phase 2 (Fine-tuning) | 9 – end | 🔥 Last 20 layers unfrozen | `1e-5` | **1,181,313** |

### Key Training Decisions

| Feature | Detail |
| :--- | :--- |
| **Loss Function** | `BCEWithLogitsLoss` with `pos_weight` for class imbalance compensation |
| **pos_weight** | `num_negative / num_positive` (capped at `10.0`), equals `0.36` for this dataset |
| **Optimizer** | `AdamW` with `weight_decay=1e-4` |
| **Scheduler** | `CosineAnnealingLR` (separate scheduler per phase) |
| **Mixed Precision** | `torch.cuda.amp.autocast` + `GradScaler` (fp16 on CUDA) |
| **Early Stopping** | Patience of `4` epochs based on validation F1-score |
| **Threshold** | `0.5` on sigmoid output to decide Person / No Person |

### Data Augmentation (Train Transform)

```python
Resize((224, 224))
RandomHorizontalFlip(p=0.5)
ColorJitter(...)
ToTensor()
Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

---

## 6. Results & Metrics

Evaluation was performed on the **entire combined dataset** (Train + Val + Test = 160,273 images).

### Performance Comparison

| Metric | `Raven.pt` (Final Best) | `best_person_classifier_epoch8.pt` (Phase 1 End) |
| :--- | :---: | :---: |
| **Accuracy** | **95.73%** | 94.10% |
| **Precision** | 0.9880 | **0.9930** |
| **Recall** | **0.9535** | 0.9261 |
| **F1-Score** | **0.9705** | 0.9584 |

### Confusion Matrix — Final Best Model (`Raven.pt`)

|  | Predicted: No Person | Predicted: Person |
| :--- | :---: | :---: |
| **Actual: No Person** | TN: 41,035 ✅ | FP: 1,365 ❌ |
| **Actual: Person** | FN: 5,481 ❌ | TP: 112,392 ✅ |

### Confusion Matrix — Epoch 8 Model

|  | Predicted: No Person | Predicted: Person |
| :--- | :---: | :---: |
| **Actual: No Person** | TN: 41,631 ✅ | FP: 769 ❌ |
| **Actual: Person** | FN: 8,711 ❌ | TP: 109,162 ✅ |

---

## 7. Usage

### Setup

```powershell
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies (CUDA-enabled PyTorch)
pip install -r requirements.txt
```

### Training

```powershell
python train_script.py --data data.yaml --epochs 40 --batch-size 32 --patience 6
```

**All command-line arguments:**

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--data` | `data.yaml` | Path to dataset YAML config |
| `--epochs` | `20` | Total training epochs |
| `--freeze-epochs` | `8` | Number of head-only epochs (Phase 1) |
| `--unfreeze-n` | `20` | Number of backbone param tensors to unfreeze in Phase 2 |
| `--batch-size` | `32` | Batch size |
| `--lr` | `1e-4` | Learning rate for Phase 1 (Phase 2 uses `lr * 0.1`) |
| `--pos-weight-cap` | `10.0` | Max cap for imbalance ratio in loss function |
| `--patience` | `4` | Early stopping patience (based on val F1-score) |

### Evaluation (Confusion Matrix)

```powershell
python evaluate_test.py
```

Automatically evaluates `best_person_classifier.pt` and `best_person_classifier_epoch8.pt` on the full dataset and saves `confusion_matrix_*.png` files to the workspace.

### Grad-CAM Heatmap Visualization

```powershell
python Grad_Cam.py --weights Raven.pt --image your_image.jpg --out output_heatmap.jpg
```

Produces a colored overlay on the input image showing which regions of the image most strongly activated the "person present" prediction. The hook is placed on the last backbone conv block (`model.backbone.blocks[-1]`) to preserve spatial resolution.

---

## 8. Known Limitations

- **Posters & Photographs**: The model classifies at the whole-image level and can be fooled by posters, framed photos, or paintings of people. The solution is to include "negative distractor" images with such content in the training set, labeled as `0`.
- **No Localization**: This is a **binary classifier**, not an object detector. It cannot tell you *where* a person is, only *whether* one is present. Use the Grad-CAM tool to get a rough indication of which region was salient.
- **Class Imbalance**: The dataset has ~2.78x more person-present images than person-absent images. The `pos_weight` parameter in `BCEWithLogitsLoss` compensates for this during training.

---

## 9. Requirements

```
torch==2.11.0+cu128   (CUDA 12.8 required)
torchvision==0.26.0+cu128
timm==1.0.28
tqdm==4.68.3
Pillow==12.3.0
PyYAML==6.0.3
opencv-python==5.0.0.93
matplotlib==3.11.1
```

**GPU**: NVIDIA GeForce RTX 5060 Ti (or any CUDA 12.8 compatible GPU recommended)
