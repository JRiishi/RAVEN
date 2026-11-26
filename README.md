# RAVEN: Real-time Activity Vision & Entry Notifier

<p align="center">
  <img src="results/explainability/coco_preview.jpg" alt="RAVEN COCO Detection Preview" width="400" style="border-radius: 8px; border: 1px solid #ddd;"/>
</p>

<p align="center">
  <b>An ultra-lightweight surveillance vision family engineered for real-time person presence classification (<code>Raven_v2</code>) and anchor-free YOLO bounding box localization (<code>Raven_v5</code>).</b>
</p>

<p align="center">
  Built on <b>EfficientNet-Lite0</b>, RAVEN delivers two production tiers:
  <br><br>
  <b><code>Raven_v2</code> (3.06M Params):</b> "Is there a person in this frame?" — 62+ FPS CPU presence classifier.<br>
  <b><code>Raven_v5</code> (5.29M Params):</b> "Where are the people?" — Anchor-Free BiFPN-PAN YOLO detector outputting bounding boxes + scores.
</p>

---

## Quick Navigation

> **Full Documentation Suite (`docs/`):** [`docs/README.md`](docs/README.md) · [Architecture (`v1 → v5`)](docs/architecture.md) · [Training & COCO Mining](docs/training_and_dataset.md) · [Raven_v5 vs YOLOv8m Benchmarks](docs/benchmarks_and_evaluation.md)

- [1. Executive Summary & Flagship Models (`Raven_v2` & `Raven_v5`)](#1-executive-summary--core-motivation)
- [2. Project Milestones: What Has Been Done Till Now](#2-project-milestones-what-has-been-done-till-now)
- [3. Directory Organization & File Management](#3-directory-organization--file-management)
- [4. Performance & Evaluation Results](#4-performance--evaluation-results)
  - [4.1 Entire Dataset (160,273 Images): Raven_v2 vs YOLOv8m](#41-entire-dataset-160273-images-raven_v2-vs-yolov8m)
  - [4.2 Test Set Evolution: Raven v1 vs Raven v2](#42-test-set-evolution-raven-v1-vs-raven-v2)
  - [4.3 CPU Hardware Benchmarks: Latency, FPS, & Resource Usage](#43-cpu-hardware-benchmarks-latency-fps--resource-usage)
  - [4.4 Training Progression History (Epochs 1–11)](#44-training-progression-history-epochs-111)
- [5. Model Architecture & Training Strategy](#5-model-architecture--training-strategy)
- [6. Explainability via Grad-CAM](#6-explainability-via-grad-cam)
- [7. How to Run: Usage Guide](#7-how-to-run-usage-guide)
  - [7.1 Environment Setup](#71-environment-setup)
  - [7.2 Running Inference](#72-running-inference)
  - [7.3 Running Evaluations](#73-running-evaluations)
  - [7.4 Running Benchmarks](#74-running-benchmarks)
  - [7.5 Generating Grad-CAM Heatmaps](#75-generating-grad-cam-heatmaps)
  - [7.6 Model Training](#76-model-training)
  - [7.7 Docker Deployment](#77-docker-deployment)
- [8. Dataset Management](#8-dataset-management)
- [9. Known Limitations & Roadmap](#9-known-limitations--roadmap)

---

# 1. Executive Summary & Core Motivation

In conventional surveillance pipelines, multi-class object detectors (such as **YOLOv8**, Faster R-CNN, or SSD) are often deployed even when the downstream business logic only cares about a single event: **human entry into a monitored zone**.

A general object detector forces an edge system to simultaneously predict:
1. **Bounding Box Coordinates** (center $x$, center $y$, width, height)
2. **Objectness & Anchor Scores**
3. **Multi-Class Probabilities** (80+ COCO classes)

For perimeter intrusion detection and presence notification, predicting bounding boxes introduces significant computational overhead, memory footprint, and false-positive risk.

```mermaid
flowchart LR
    A["Surveillance Frame"] --> B["Traditional Detector (YOLOv8m)<br>• 25.9M Params<br>• Heavy C2f + DFL Head<br>• 115.2 ms CPU (4 threads)<br>• 32.2% Avg CPU"]
    A --> C["Raven_v2 (Binary Classifier)<br>• 3.06M Params (88% lighter)<br>• Frame Presence Only<br>• ~16 ms CPU (62+ FPS)<br>• 18.4x fewer false alarms"]
    A --> D["Raven_v5 (Anchor-Free YOLO)<br>• 5.29M Params (4.9x smaller)<br>• BiFPN-PAN + Bounding Boxes<br>• 93.5 ms CPU | 87.5 FPS GPU<br>• 15.7% Avg CPU (2x lower)"]
```

### Why `Raven_v2` & `Raven_v5`?
* **`Raven_v2` (Fast Presence Classifier)**: Only **3.06M** parameters (**88.2% fewer** than YOLOv8m), **62.37 FPS** on a 4-thread CPU (`16.03 ms`), and **18.4× fewer false alarms** across 160,273 surveillance frames (`96.51%` accuracy).
* **`Raven_v5` (Lightweight YOLO Box Detector)**: Adds a **Bi-Directional FPN-PAN neck + decoupled anchor-free YOLO heads** (`P3/8, P4/16, P5/32`) on top of the same `EfficientNet-Lite0` backbone (**5.29M** params — **4.89× smaller** than YOLOv8m), achieving **`0.6621 mAP@0.50`** (`91.26%` frame accuracy, `0.8056` Mean IoU) at **`15.7%` avg CPU** (`2.05×` lower than YOLOv8m) and **`87.5 FPS`** on GPU.
* **Coarse & Exact Spatial Localization**: `Grad-CAM` (`Raven_v2`) verifies attention heatmaps without boxes, while `Raven_v5` directly outputs multi-person `[x1, y1, x2, y2]` bounding boxes with NMS.

---

# 2. Project Milestones: What Has Been Done Till Now

Below is the chronological record of engineering achievements in this project:

```mermaid
flowchart TD
    M1["1. Problem Framing & Dataset Curation<br>• 160,273 surveillance images<br>• YOLO bboxes converted to binary tags"] --> M2["2. Architecture Design<br>• EfficientNet-Lite0 backbone (timm)<br>• Custom MLP head (320→256→64→1)<br>• BatchNorm1d + Dropout regularization"]
    M2 --> M3["3. Phase 1 Training (Head-Only)<br>• Frozen backbone, lr=1e-4<br>• Epochs 1-8: F1=0.9706<br>• Saved as Raven.pt (v1)"]
    M3 --> M4["4. Phase 2 Fine-Tuning (Raven_v2)<br>• Unfroze top 20 backbone layers, lr=1e-5<br>• Epochs 9-11: F1 reached 0.9761<br>• Saved as Raven_v2.pt (v2)"]
    M4 --> M5["5. Full Dataset & Baseline Benchmarking<br>• Full 160,273 images evaluated<br>• Side-by-side vs YOLOv8m baseline<br>• 4-core restricted CPU benchmark"]
    M5 --> M6["6. Grad-CAM Explainability<br>• Gradient-weighted activation mapping<br>• Tested on CCTV scenes & edge cases"]
    M6 --> M7["7. Packaging & Directory Organization<br>• Production inference engine<br>• Docker containerization<br>• Modular repository structure"]
```

1. **Dataset Ingestion & Binary Tagging**:
   - Curated a dataset of **160,273 images** (Train: 112,191; Val: 32,054; Test: 16,028).
   - Formatted label parsing to extract whether Class 0 (`person`) exists anywhere in the image. Bounding boxes are ignored in favor of binary presence labels.
2. **Backbone & Classifier Architecture**:
   - Selected **EfficientNet-Lite0** for its mobile-optimized inverted residual structure (MBConv) and low parameter count.
   - Built a hierarchical MLP classification head (320 $\rightarrow$ 256 $\rightarrow$ 64 $\rightarrow$ 1) with `BatchNorm1d` and `Dropout` (0.3 and 0.2) to prevent overfitting.
3. **Phase 1 Training (Raven v1)**:
   - Trained the classification head for 8 epochs with a frozen backbone using `AdamW` and `BCEWithLogitsLoss`.
   - Peak validation F1 of **0.9743** at epoch 7 (`best_person_classifier_epoch7.pt`); finalized Phase 1 at epoch 8 (`Raven.pt`).
4. **Phase 2 Fine-Tuning (Raven v2)**:
   - Unfroze the final 20 parameter layers of the EfficientNet-Lite0 backbone.
   - Trained epochs 9 to 11 with a lower learning rate ($1\times 10^{-5}$) and cosine annealing schedule.
   - Achieved a record **0.9761 F1-score**, reducing false negatives on the test set by **22.5%** and total dataset false alarms by over **64%**. Saved as **`Raven_v2.pt`**.
5. **Comprehensive Comparative Benchmarking**:
   - Evaluated both RAVEN models against an industry-standard object detector (**YOLOv8m**, 25.9M params).
   - Generated full-dataset confusion matrices across all 160,273 images.
   - Engineered an isolated CPU benchmarking harness testing latency, throughput (FPS), memory footprint, and core scaling.
6. **Interpretability & Explainability**:
   - Built `Grad_Cam.py` to inspect feature maps from `backbone.blocks[-1]`. Verified that activations center squarely on human figures.
7. **Containerization & Deployment Packaging**:
   - Created `inference_raven.py` supporting folder, image, and batch processing.
   - Containerized the inference pipeline using Docker (`Dockerfile`, `.dockerignore`).
   - Cleanly organized the codebase into modular directories (`weights/`, `results/`, `scripts/`, `samples/`, `data/`, `docker/`).

---

# 3. Directory Organization & File Management

All files in the project have been structured into dedicated directories with intelligent fallback resolution.

```
Model_attempt_2/
├── data/                               # Dataset configuration and archives
│   ├── data.yaml                       # YOLO format dataset split specification
│   └── Human_Detection_dataset.zip     # Complete 5.72 GB dataset archive (160,273 images)
│
├── docker/                             # Docker deployment assets
│   ├── Dockerfile                      # Production container image build recipe
│   └── .dockerignore                   # Build exclusion rules
│
├── samples/                            # Sample test images for quick inference & demos
│   ├── test.jpg                        # CCTV scene with active human presence
│   └── img062125.jpg                   # Edge-case challenge scene (mannequin / wall poster)
│
├── weights/                            # Trained models & comparison baselines
│   ├── Raven_v2.pt                     # [PRIMARY PRODUCTION] Best fine-tuned model (Epoch 11)
│   ├── Raven.pt                        # Baseline model (Phase 1 Head-only, Epoch 8)
│   ├── yolov8m.pt                      # Comparison baseline (Ultralytics YOLOv8 medium)
│   └── checkpoints/                    # Training snapshots & resume states
│       ├── best_checkpoint.pt          # Full resume checkpoint (optimizer, scheduler, history)
│       ├── last_checkpoint.pt          # Latest epoch resume checkpoint
│       ├── best_person_classifier_epoch7.pt # Best epoch of frozen head training
│       ├── best_person_classifier_epoch8.pt # Final epoch of frozen head training
│       └── last_person_classifier.pt
│
├── results/                            # Generated evaluation outputs and visualizations
│   ├── confusion_matrices/             # High-resolution 2x2 confusion matrices (PNG)
│   │   ├── full_data_raven_v2.png      # Raven_v2 on all 160,273 images (96.51% Acc)
│   │   ├── full_data_yolov8m.png       # YOLOv8m on all 160,273 images (90.44% Acc)
│   │   ├── confusion_matrix_raven_v1_vs_v2.png # Test set comparison: v1 vs v2
│   │   ├── confusion_matrix_comparison.png     # Test set comparison: RAVEN vs YOLOv8m
│   │   ├── confusion_matrix_raven_v2.png       # Raven_v2 test split matrix
│   │   ├── confusion_matrix_raven_v1.png       # Raven v1 test split matrix
│   │   └── confusion_matrix_yolov8m.png        # YOLOv8m test split matrix
│   ├── metrics/                        # Loss curves and validation metric charts
│   │   └── training_metrics.png        # Epochs 1-11 loss & validation score curves
│   └── explainability/                 # Grad-CAM heatmap visualizations
│       ├── gradcam_output.jpg          # Heatmap overlay on test CCTV frame
│       ├── output_heatmap.jpg
│       └── output_heatmap_2.jpg
│
├── scripts/                            # Standalone modular execution scripts
│   ├── inference_raven.py              # CLI batch/folder/single-image inference engine
│   ├── train_script.py                 # Complete 2-Phase training pipeline
│   ├── Grad_Cam.py                     # Grad-CAM explainability generator
│   ├── benchmark_comparison.py         # CPU latency, throughput, and thread benchmark tool
│   ├── evaluate_raven_v1_v2.py         # Comparative test set evaluator: Raven v1 vs v2
│   ├── evaluate_comparison.py          # Comparative test set evaluator: RAVEN vs YOLOv8m
│   ├── evaluate_raven_v2_fulldata.py   # Full 160,273 image dataset evaluator for Raven_v2
│   ├── evaluate_yolo_fulldata.py       # Full 160,273 image dataset evaluator for YOLOv8m
│   └── evaluate_test.py                # Standalone test split evaluator
│
├── inference_raven.py                  # Root convenience entrypoint for production inference
├── train_script.py                     # Root convenience entrypoint for training & architecture
├── Dockerfile                          # Root Dockerfile for instant `docker build .`
├── data.yaml                           # Root dataset configuration file
├── requirements.txt                    # Python package dependencies
└── README.md                           # Master project documentation
```

### Path Resolution Design
> [!TIP]
> All scripts in `scripts/` and root implement **multi-location path fallback**:
> - Weights are searched in `weights/<name>`, `./<name>`, and `../weights/<name>`.
> - Data configuration is searched in `data/data.yaml` and `./data.yaml`.
> - Results automatically output to `results/confusion_matrices/`, `results/metrics/`, or `results/explainability/`.
> - Scripts can be executed either from the workspace root (`python scripts/evaluate_test.py`) or from within `scripts/` without path errors.

---

# 4. Performance & Evaluation Results

## 4.1 Entire Dataset (160,273 Images): Raven_v2 vs YOLOv8m

Below is the evaluation performed across the **complete dataset** (Train + Val + Test, totaling 160,273 images):

| Metric | RAVEN v2 (`Raven_v2.pt`) | YOLOv8m (`yolov8m.pt`) | Advantage / Improvement |
| :--- | :---: | :---: | :---: |
| **Model Category** | Binary Presence Classifier | Object Detector | Tailored for entry notification |
| **Accuracy** | **96.51%** | 90.44% | **+6.07% higher accuracy** |
| **F1-Score** | **0.9758** | 0.9358 | **+0.0400 higher F1** |
| **Precision** | **0.9957 (99.57%)** | 0.9250 (92.50%) | **+7.07% higher precision** |
| **Recall** | **0.9567 (95.67%)** | 0.9468 (94.68%) | **+0.99% higher recall** |
| **True Positives (TP)** | **112,774** | 111,602 | **+1,172 more real persons detected** |
| **True Negatives (TN)** | **41,909** | 33,351 | **+8,558 empty frames correctly cleared** |
| **False Positives (FP)** | **491** | 9,049 | **18.4x FEWER false alarms!** |
| **False Negatives (FN)** | **5,099** | 6,271 | **1,172 fewer missed intrusions** |
| **Evaluated Images** | **160,273** | 160,273 | 100% of curated dataset |

> [!IMPORTANT]
> In surveillance environments, false positive alarms (False Positives) overwhelm monitoring staff. YOLOv8m generated **9,049 false alarms**, whereas RAVEN v2 generated only **491** across 160,273 images—an **18.4x reduction in false alarms**.

---

## 4.2 Test Set Evolution: Raven v1 vs Raven v2

Evaluated on the official unseen **Test Set (16,028 images)**:

| Metric | Raven v1 (`Raven.pt`) | Raven v2 (`Raven_v2.pt`) | Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Training Phase** | Phase 1 (Frozen Backbone, Epoch 8) | Phase 2 (Fine-Tuned Top 20, Epoch 11) | Backbone adaptation |
| **Accuracy** | 95.63% | **96.54%** | **+0.91%** |
| **F1-Score** | 0.9696 | **0.9761** | **+0.0065** |
| **Precision** | **0.9962** | 0.9960 | -0.0002 (Near-zero false alarms) |
| **Recall** | 0.9444 | **0.9569** | **+1.25% higher recall** |
| **True Positives (TP)** | 11,177 | **11,325** | **+148 more persons caught** |
| **True Negatives (TN)** | **4,150** | 4,148 | -2 difference |
| **False Positives (FP)** | **43** | 45 | +2 difference |
| **False Negatives (FN)** | 658 | **510** | **22.5% reduction in missed persons!** |

The side-by-side confusion matrix plot is available at:
[`results/confusion_matrices/confusion_matrix_raven_v1_vs_v2.png`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/results/confusion_matrices/confusion_matrix_raven_v1_vs_v2.png)

---

## 4.3 CPU Hardware Benchmarks: Latency, FPS, & Resource Usage

Evaluated on CPU restricted to **4 logical threads** using `scripts/benchmark_comparison.py`:

| Benchmark Metric | RAVEN (`EfficientNet-Lite0`) | YOLOv8m (`Object Detector`) | RAVEN Advantage |
| :--- | :---: | :---: | :---: |
| **Total Parameters** | **3.06 M (3,058,177)** | 25.90 M | **88.2% fewer parameters** |
| **Model Weights File Size** | **12.5 MB** | 52.1 MB | **76% smaller file** |
| **Inference Resolution** | 224 × 224 RGB | 640 × 640 RGB | **8.2x fewer pixels per pass** |
| **Average CPU Latency** | **16.03 ms $\pm$ 0.77 ms** | ~85–110 ms | **5.3x to 6.8x faster** |
| **CPU Throughput** | **62.37 FPS** | ~9–12 FPS | **Real-time 60+ FPS edge rate** |
| **Process RAM Footprint** | **~210 MB** | ~680 MB | **69% lower memory usage** |
| **Thread Scaling** | Linear scaling across 1–4 threads | High memory bus contention | Lightweight for concurrent streams |

---

## 4.4 Training Progression History (Epochs 1–11)

Training loss, validation loss, and metrics over all 11 epochs:

| Epoch | Phase | Learning Rate | Train Loss | Val Loss | Val F1 | Val Accuracy | Milestone / Checkpoint |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | Head (Frozen) | $1\times 10^{-4}$ | 0.0767 | 0.0542 | 0.9659 | 95.14% | Head layer initialization |
| **2** | Head (Frozen) | $1\times 10^{-4}$ | 0.0749 | 0.0490 | 0.9709 | 95.82% | Rapid initial convergence |
| **3** | Head (Frozen) | $1\times 10^{-4}$ | 0.0747 | 0.0521 | 0.9693 | 95.60% | |
| **4** | Head (Frozen) | $1\times 10^{-4}$ | 0.0725 | 0.0485 | 0.9724 | 96.03% | |
| **5** | Head (Frozen) | $1\times 10^{-4}$ | 0.0712 | 0.0495 | 0.9712 | 95.86% | |
| **6** | Head (Frozen) | $1\times 10^{-4}$ | 0.0694 | 0.0510 | 0.9680 | 95.43% | |
| **7** | Head (Frozen) | $1\times 10^{-4}$ | 0.0693 | 0.0470 | **0.9743** | **96.28%** | Saved: `best_person_classifier_epoch7.pt` |
| **8** | Head (Frozen) | $1\times 10^{-4}$ | 0.0680 | 0.0485 | 0.9706 | 95.78% | End of Phase 1 (`Raven.pt` v1) |
| **9** | Fine-Tuning | $1\times 10^{-5}$ | 0.0666 | 0.0452 | 0.9736 | 96.21% | Top 20 backbone layers unfrozen |
| **10** | Fine-Tuning | $1\times 10^{-5}$ | 0.0626 | 0.0430 | 0.9758 | 96.52% | Representation refinement |
| **11** | Fine-Tuning | $1\times 10^{-5}$ | **0.0608** | **0.0423** | **0.9761** | **96.55%** | **Best Checkpoint (`Raven_v2.pt`)** |

The training metric plots are saved at:
[`results/metrics/training_metrics.png`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/results/metrics/training_metrics.png)

---

## 4.5 `Raven_v5` (YOLO Box Detector) vs. `YOLOv8m` (`4,919` COCO `val2017` Images @ `480×480`)

Evaluated head-to-head on `2,693` positive frames (`10,777` person boxes) + `2,226` caption-filtered clean negative frames (`conf=0.25`, `iou=0.45`):

| Metric | `Raven_v5` (`5.29M` params) | `YOLOv8m` (`25.90M` params) | Notes |
| :--- | :---: | :---: | :--- |
| **`mAP@0.50`** | `0.6621` | **`0.7733`** | `YOLOv8m` higher accuracy (`+0.1112`) |
| **Box F1 (P / R)** | `0.6318` (`0.6055` / `0.6604`) | **`0.7716`** (`0.8209` / `0.7279`) | `Mean IoU`: `0.8056` vs `0.8661` |
| **Frame Presence Acc** | `91.26%` (`0.9234` F1) | **`96.71%`** (`0.9698` F1) | `TP/TN/FP/FN`: `2591/1898/328/102` vs `2601/2156/70/92` |
| **CPU Latency (4 threads)** | **`93.52 ms` (`10.69 FPS`)** | `115.17 ms` (`8.68 FPS`) | **`Raven_v5` `1.23×` faster** (`P95`: `97.30` vs `143.19 ms`) |
| **Avg CPU Utilization** | **`15.7%` (Peak `29.8%`)** | `32.2%` (Peak `59.5%`) | **`Raven_v5` `2.05×` lower CPU load** |
| **GPU Speed (Batched)** | **`87.5 FPS`** | `74.4 FPS` | **`Raven_v5` `+17.6%` higher GPU FPS** |

See full training & benchmark analysis in [`docs/benchmarks_and_evaluation.md`](docs/benchmarks_and_evaluation.md).

---

# 5. Model Architecture & Training Strategy

## 5.1 Deep Neural Network Architecture

```
Input Image: 224 × 224 × 3 RGB
       │
       ▼
EfficientNet-Lite0 Backbone (features_only=True, out_indices=(4,))
       │
320 × 7 × 7 Feature Map
       │
       ▼
AdaptiveAvgPool2d(output_size=1)
       │
320-Dimensional Global Semantic Vector
       │
       ▼
Classification Head:
  ├── Flatten
  ├── Linear(320 → 256)
  ├── BatchNorm1d(256)
  ├── ReLU(inplace=True)
  ├── Dropout(p=0.30)
  ├── Linear(256 → 64)
  ├── BatchNorm1d(64)
  ├── ReLU(inplace=True)
  ├── Dropout(p=0.20)
  └── Linear(64 → 1)
       │
       ▼
Raw Output Logit (Training: BCEWithLogitsLoss | Inference: Sigmoid)
```

### Parameter Breakdown

| Component | Layers / Blocks | Parameters | % of Total |
| :--- | :--- | ---: | ---: |
| **EfficientNet-Lite0 Backbone** | Stem, MBConv blocks (Stages 1–4) | 2,958,848 | 96.75% |
| **Custom Classification Head** | Linear(320, 256), Linear(256, 64), Linear(64, 1) + BN | 99,329 | 3.25% |
| **Total Model Parameters** | Full Architecture | **3,058,177** | **100.00%** |

## 5.2 Two-Phase Training Strategy

1. **Phase 1: Head Initialization (Epochs 1–8)**:
   - All backbone weights frozen (`param.requires_grad = False`).
   - Only the 99,329 head parameters updated at a learning rate of $1\times 10^{-4}$.
   - Stabilizes batch normalization statistics and prevents catastrophic forgetting of ImageNet representations.
2. **Phase 2: Fine-Tuning (Epochs 9–11)**:
   - The last 20 parameter tensors of the EfficientNet-Lite0 backbone are unfrozen (`unfreeze_last_n_blocks(20)`).
   - Learning rate reduced by 10x to $1\times 10^{-5}$ with Cosine Annealing.
   - Adapts high-level feature extraction filters specifically to human silhouettes in surveillance environments.

---

# 6. Explainability via Grad-CAM

Because RAVEN is a classifier without bounding boxes, spatial transparency is achieved using **Grad-CAM (Gradient-weighted Class Activation Mapping)**.

Grad-CAM extracts the gradients flowing into the final convolutional stage (`model.backbone.blocks[-1]`) during the backward pass:

$$A_{\text{CAM}} = \text{ReLU}\left( \sum_{k} \alpha_k A^k \right), \quad \alpha_k = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y}{\partial A^k_{i,j}}$$

```
[Surveillance Image] ──▶ Forward Pass ──▶ Person Logit
                                               │
                                               ▼
[Feature Maps (blocks[-1])] ◀── Backward Grad ◀──
       │
       ▼
Channel Weighting & ReLU Overlay
       │
       ▼
ColorMap JET Overlay on Original Frame (saved to results/explainability/)
```

### Explainability Samples in `results/explainability/`:
* `gradcam_output.jpg`: Standard CCTV frame showing intense activation (red/yellow) precisely centered on the person entering the room.
* `output_heatmap_2.jpg`: Hard-negative analysis on an edge-case frame featuring a poster of a face behind a fan.

---

# 7. How to Run: Usage Guide

## 7.1 Environment Setup

1. **Activate your environment** (or create a new virtual environment):
   ```bash
   # Using existing venv
   .\venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 7.2 Running Inference

Inference can be run using either the root entrypoint or the script in `scripts/`:

### Single Image Inference:
```bash
python inference_raven.py --source samples/test.jpg --weights weights/Raven_v2.pt --conf 0.5
```

### Batch / Folder Inference:
```bash
python inference_raven.py --source path/to/images/ --weights weights/Raven_v2.pt --batch-size 64 --device cpu
```

### Save Annotated Visualizations:
```bash
# Raven_v5 (YOLO Bounding Boxes + Confidence Scores)
python inference_raven.py --source samples/test.jpg --weights weights/Raven_v5.pt --conf 0.30 --iou 0.45 --output-dir results/inference_output

# Raven_v2 (Fast Binary Presence Classification Banner)
python inference_raven.py --source samples/test.jpg --weights weights/Raven_v2.pt --conf 0.50 --output-dir results/inference_output
```

**Key Arguments:**
* `--source`: Path to image file, folder of images, or `data.yaml` (default: `samples/test.jpg`).
* `--weights`: Model weights path (auto-detects `Raven_v5` detector vs `Raven_v4` / `Raven_v2` classifiers; default: `weights/Raven_v5.pt`).
* `--conf`: Confidence probability threshold (default: `0.25` for `Raven_v5`, recommend `0.50` for `Raven_v2`).
* `--iou`: NMS IoU threshold for `Raven_v5` box suppression (default: `0.45`).
* `--device`: Compute device: `auto`, `cuda`, `cpu`, or `mps` (default: `auto`).
* `--batch-size`: Batch size for evaluation (default: `64`).

---

## 7.3 Running Evaluations

All evaluation scripts support automatic weight and data path resolution:

### 1. Evaluate Raven v1 vs Raven v2 on the Test Split:
```bash
python scripts/evaluate_raven_v1_v2.py
```
*Generates side-by-side confusion matrix at `results/confusion_matrices/confusion_matrix_raven_v1_vs_v2.png`.*

### 2. Full Dataset Evaluation (160,273 images) for Raven_v2:
```bash
python scripts/evaluate_raven_v2_fulldata.py
```
*Generates `results/confusion_matrices/full_data_raven_v2.png`.*

### 3. Full Dataset Evaluation for YOLOv8m:
```bash
python scripts/evaluate_yolo_fulldata.py
```
*Generates `results/confusion_matrices/full_data_yolov8m.png`.*

### 4. Side-by-Side Comparison: RAVEN vs YOLOv8m on Test Split:
```bash
python scripts/evaluate_comparison.py
```
*Generates `results/confusion_matrices/confusion_matrix_comparison.png`.*

### 5. Evaluate `Raven_v5` (`mAP@0.50` & Box Metrics):
```bash
python evaluate_raven_v5.py --weights weights/Raven_v5.pt --split val --conf 0.25 --iou 0.45
```

---

## 7.4 Running Benchmarks

Measure CPU latency, FPS, memory usage, and thread scaling:

```bash
# Benchmark RAVEN vs YOLOv8m restricted to 4 CPU threads
python scripts/benchmark_comparison.py --weights weights/Raven_v2.pt --threads 4 --runs 100 --warmup 10
```

---

## 7.5 Generating Grad-CAM Heatmaps

Generate an activation heatmap on any image:

```bash
python scripts/Grad_Cam.py --weights weights/Raven_v2.pt --image samples/test.jpg --out results/explainability/gradcam_output.jpg
```

---

## 7.6 Model Training

### Train `Raven_v5` (Anchor-Free YOLO Detector with Muon + COCO Negatives):
```bash
python train_raven_v5.py --data data/data.yaml --warm-start weights/Raven_v4.pt --epochs 30 --freeze-epochs 10 --batch-size 48 --optimizer muon --img-size 480
```

### Train `Raven_v2` (Binary Presence Classifier):
```bash
python train_script.py \
    --data data/data.yaml \
    --epochs 20 \
    --freeze-epochs 8 \
    --unfreeze-n 20 \
    --batch-size 32 \
    --lr 1e-4
```
*Checkpoints are saved automatically to `weights/checkpoints/` and loss curves to `results/metrics/`.*

---

## 7.7 Docker Deployment

Build and run the production container:

```bash
# Build the Docker image
docker build -t raven-v2 .

# Run inference inside the container
docker run --rm raven-v2
```

---

# 8. Dataset Management

The dataset is packaged in `data/Human_Detection_dataset.zip` (5.72 GB).

### Dataset Format
The dataset follows the YOLO directory format:
```
dataset_root/
├── images/
│   ├── train/     # 112,191 images
│   ├── val/       # 32,054 images
│   └── test/      # 16,028 images
└── labels/
    ├── train/     # Annotation text files (Class 0: person)
    ├── val/
    └── test/
```

### Extracting and Configuring:
1. Extract `data/Human_Detection_dataset.zip` to your chosen storage location.
2. Update the `path` field in `data/data.yaml` to point to the extracted folder:
   ```yaml
   path: ./data/dataset_root
   train: images/train
   val: images/val
   test: images/test

   nc: 1
   names:
     0: person
   ```

---

# 9. Known Limitations & Roadmap

### Known Limitations
* **Classifier Versions (`v1`–`v4`) Are Binary Presence Only**: `Raven_v1` through `Raven_v4` output frame-level human presence without box coordinates. **Resolved in `Raven_v5`** ([`models/raven_v5.py`](models/raven_v5.py)), which adds a Bi-Directional FPN-PAN neck and decoupled anchor-free YOLO head for multi-person bounding box localization.
* **Mannequins & Lifelike Posters**: Extremely realistic human portraits or mannequins can activate the network (as explored in `results/explainability/output_heatmap_2.jpg`).

### Future Roadmap
- [ ] **ONNX & TensorRT Export**: FP16 / INT8 quantization for NVIDIA Jetson and edge TPUs.
- [ ] **Live RTSP Stream Consumer**: Multi-threaded RTSP ingestion worker with notification webhooks.
- [ ] **Temporal Frame Aggregation**: Temporal voting across consecutive frames to eliminate transient single-frame flicker.
- [ ] **Hard Negative Mining**: Automated background collection from empty room night-cycles to further suppress edge false alarms.

---

<p align="center">
  <b>RAVEN Project</b> — <i>Real-time Activity Vision & Entry Notifier</i><br>
  Engineered for high-efficiency, explainable intelligent surveillance.
</p>
