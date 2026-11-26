# RAVEN Dataset & Training Pipeline

This document covers the curated COCO 2017 person/non-person dataset, negative data mining, optimizer design (**Muon + AdamW**), loss functions, and training commands for **`Raven_v5`** and **`Raven_v4`**.

---

## 1. Dataset Composition & COCO 2017 Negative Mining

The original `Person_detection.zip` contained only the positive (`person`) subset of COCO 2017 (`64,115` train / `2,693` val), which caused early classifiers to predict `1.0` unconditionally (100% accuracy with `TN = 0`).

To fix this, [`scripts/mine_coco_negatives.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/scripts/mine_coco_negatives.py) mined clean negative scenes from `D:\coco2017`:
1. Selected all COCO 2017 images with **zero `person` (`category_id == 1`) annotations**: `54,172` train and `2,307` val candidates.
2. **Caption Noise Filtering**: Inspected `captions_train2017.json` / `captions_val2017.json` and excluded `2,004` train and `81` val images whose captions still mentioned people (preventing unannotated humans from poisoning negative targets).
3. Generated matching `0-byte` `.txt` label files in `data/labels/train` and `data/labels/val`.

### Final Balanced Dataset (`data/data.yaml`)

| Split | Positive Images (Person) | Clean Negative Images (No Person) | Total Images | Total Person Bounding Boxes | `pos_weight` (Cls) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | `64,115` | `52,168` | **`116,283`** | **`257,252`** | `0.8137` |
| **Val** | `2,693` | `2,226` | **`4,919`** | **`10,777`** | — |

Both splits use fast `.pt` label caches (`data/labels/*_det_labels_cache.pt` for detection boxes and `*_labels_cache.pt` for binary classification) with automatic disk-count staleness detection.

---

## 2. Training Hyperparameters & Optimizer

Both [`train_raven_v5.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/train_raven_v5.py) and [`train_raven_v4.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/train_raven_v4.py) use a **two-phase schedule** with **AMP (`torch.amp.autocast('cuda')`)**, **Cosine Annealing LR**, and **Muon** as default optimizer:

### Hybrid `MuonOptimizer`
* **Matrix weights (`ndim >= 2`: 2D Linear & 4D Conv filters)**: Optimized using **Muon** (*MomentUm Orthogonalized by Newton-Schulz*, 5th-order quintic Newton-Schulz iteration, Nesterov momentum `0.95`, weight decay `1e-4`).
* **Scalar/1D weights (`ndim < 2`: biases & BatchNorm parameters)**: Optimized using **AdamW** (`betas=(0.9, 0.999)`, weight decay `1e-4`).

### `Raven_v5` Detector Training Configuration
* **Epochs**: `30` (`--freeze-epochs 10` Phase 1 frozen backbone + `20` epochs Phase 2 unfreezing top `40` backbone tensors)
* **Batch Size**: `48` | **Data Multiplier**: `1x` (or `2x` via `--data-multiplier 2`)
* **Learning Rates**: Phase 1 `muon_lr = 0.01`, `adamw_lr = 1e-4`; Phase 2 scales both by `0.1×` (`1e-3`, `1e-5`) with gradient norm clipping (`max_norm = 10.0`).
* **Augmentations**: Box-aware random horizontal flip (`p = 0.5`, flips `x1/x2`), `ColorJitter(0.2, 0.2, 0.2)`, resize to square detection resolution (`320×320` default, or `480×480` used by the `best_checkpoint_v5.pt` run).

---

## 3. Detection Loss & Label Assignment (`RavenYOLOLoss`)

Implemented in [`train_raven_v5.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/train_raven_v5.py#L316-L410):
1. **Task-Aligned Assigner (TAL, `topk=10`)**:
   * Candidate anchors must have centers inside the GT box (with a closest-center fallback so tiny background people are never dropped).
   * Ranks anchors by $\text{align} = p^{0.5} \cdot \text{IoU}^{6.0}$, picks top-`10` per GT box, resolves multi-GT overlaps by highest IoU, and assigns IoU-normalized soft targets.
2. **Losses (computed in FP32 for AMP stability)**:
   * **Classification**: Quality-Focal BCE (`|target - prob|^2 * BCE`, normalized by positive target mass, `cls_weight = 1.0`).
   * **Box Regression**: Weighted **Complete IoU (`CIoU`) Loss** (`box_weight = 7.5`) + auxiliary **Smooth L1 LTRB Loss** (`ltrb_weight = 0.25`).

---

## 4. Training & Evaluation Commands

**Train `Raven_v5` (YOLO Detector)**:
```powershell
python train_raven_v5.py --data data/data.yaml --warm-start weights/Raven_v4.pt --epochs 30 --freeze-epochs 10 --batch-size 48 --optimizer muon --img-size 480
```

**Evaluate `Raven_v5`**:
```powershell
python evaluate_raven_v5.py --weights weights/checkpoints/best_checkpoint_v5.pt --split val --conf 0.25 --iou 0.45
```

**Run Box Inference (`Raven_v5`)**:
```powershell
python inference_raven.py --source samples/test.jpg --weights weights/checkpoints/best_checkpoint_v5.pt --conf 0.30 --iou 0.45 --output-dir results/preds
```

**Train / Evaluate `Raven_v4` (Binary Classifier)**:
```powershell
python train_raven_v4.py --data data/data.yaml --epochs 30 --freeze-epochs 10 --batch-size 48 --optimizer muon
python evaluate_raven_v4.py --weights weights/Raven_v4.pt --split val
```
