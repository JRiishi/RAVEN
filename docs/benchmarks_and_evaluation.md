# RAVEN Benchmarks & Evaluation Results

## Model Family Summary: `Raven_v2` vs. `Raven_v5` vs. `YOLOv8m`

| Model | Role | Params | Input Size | Key Accuracy Metric | CPU Speed (4 Threads) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`Raven_v2`** | Binary Presence Classifier | **`3.06M`** | `224×224` | `96.51%` Acc / `0.9758` F1 *(160k dataset)* | **`62.37 FPS` (`16.03 ms`)** |
| **`Raven_v5`** | **Anchor-Free YOLO Box Detector** | **`5.29M`** | `480×480` | `0.6621` `mAP@0.50` / `91.26%` Frame Acc *(COCO val)* | **`10.69 FPS` (`93.52 ms`, `15.7%` CPU)** |
| **`YOLOv8m`** | Multi-Class Object Detector | `25.90M` | `480×480` | **`0.7733` `mAP@0.50` / `96.71%` Frame Acc** *(COCO val)* | `8.68 FPS` (`115.17 ms`, `32.2%` CPU) |

---

All `Raven_v5` vs. `YOLOv8m` results below were measured directly on the **exact same dataset** (`4,919` COCO 2017 `val2017` images: `2,693` positive person frames with `10,777` bounding boxes + `2,226` clean negative frames) using [`scripts/benchmark_v5_vs_yolov8m.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/scripts/benchmark_v5_vs_yolov8m.py) and saved to [`results/metrics/benchmark_v5_vs_yolov8m.json`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/results/metrics/benchmark_v5_vs_yolov8m.json).

---

## 1. Head-to-Head Accuracy: `Raven_v5` vs. `YOLOv8m` (`480×480`, `conf=0.25`, `iou=0.45`)

| Metric | `Raven_v5` (`best_checkpoint_v5.pt`, Ep 19) | `YOLOv8m` (`weights/yolov8m.pt`) | Winner / Delta |
| :--- | :---: | :---: | :--- |
| **Parameters** | **`5,294,223`** | `25,902,640` | **`Raven_v5` (4.89× smaller)** |
| **`mAP@0.50`** | `0.6621` | **`0.7733`** | **`YOLOv8m` (`+0.1112`)** |
| **Box F1-Score** | `0.6318` | **`0.7716`** | **`YOLOv8m` (`+0.1398`)** |
| **Box Precision** | `0.6055` | **`0.8209`** | **`YOLOv8m` (`+0.2154`)** |
| **Box Recall** | `0.6604` | **`0.7279`** | **`YOLOv8m` (`+0.0675`)** |
| **Mean IoU (Matched TPs)** | `0.8056` | **`0.8661`** | **`YOLOv8m` (`+0.0605`)** |
| **Frame Presence Accuracy** | `91.26%` | **`96.71%`** | **`YOLOv8m` (`+5.45%`)** |
| **Frame Presence F1** | `0.9234` | **`0.9698`** | **`YOLOv8m` (`+0.0464`)** |
| **Frame Confusion (`TP / TN / FP / FN`)** | `2,591 / 1,898 / 328 / 102` | **`2,601 / 2,156 / 70 / 92`** | **`YOLOv8m` (4.7× fewer FPs)** |
| **Batched GPU Speed (`4,919` imgs)** | **`87.5 FPS`** | `74.4 FPS` | **`Raven_v5` (`+17.6%` faster)** |

---

## 2. Individual CPU Response Time & Utilization

Measured individually across `60` real COCO validation images (`480×480`, after `10` warmup runs) restricted to **`4` PyTorch CPU threads** on a `28`-logical-CPU system:

| Metric | `Raven_v5` | `YOLOv8m` | Advantage |
| :--- | :---: | :---: | :--- |
| **Mean Response Time (ms)** | **`93.52 ms`** | `115.17 ms` | **`Raven_v5` (`1.23×` faster)** |
| **P95 Response Time (ms)** | **`97.30 ms`** | `143.19 ms` | **`Raven_v5` (`1.47×` tighter tail)** |
| **CPU Throughput (FPS)** | **`10.69 FPS`** | `8.68 FPS` | **`Raven_v5` (`+23.2%` FPS)** |
| **Avg Process CPU Usage** | **`15.7%`** | `32.2%` | **`Raven_v5` (`2.05×` lower CPU)** |
| **Peak Process CPU Usage** | **`29.8%`** | `59.5%` | **`Raven_v5` (`2.00×` lower peak)** |

---

## 3. `Raven_v5` Training Progression (`img_size=480`, `MuonOptimizer`)

Recorded in `weights/checkpoints/last_checkpoint_v5.pt` across Epochs `1–26`:
* **Phase 1 (Epochs `1–10`, Frozen Backbone)**: `mAP@0.50` climbed steadily from `0.5651` (Ep 1) → `0.6509` (Ep 10).
* **Phase 2 (Epochs `11–26`, Top `40` Backbone Tensors Unfrozen)**: Peaked at **Epoch 19** (`train_loss=1.3766`, `val_loss=1.5783`, **`mAP@0.50=0.6622`**, `Box F1=0.6311`, `Frame Acc=91.24%`).

---

## 4. Key Takeaways & Next Accuracy Improvements

* **Accuracy**: **`YOLOv8m`** clearly achieves higher detection accuracy (`0.7733` vs `0.6621` `mAP@0.50`) and fewer false alarms (`70` vs `328` FP), largely due to its `4.89×` larger parameter capacity and end-to-end COCO pretraining.
* **Efficiency**: **`Raven_v5`** uses **half the CPU** (`15.7%` vs `32.2%`), **~5× fewer parameters**, and achieves faster single-image CPU latency (`93.5 ms` vs `115.2 ms`) and higher GPU throughput (`87.5` vs `74.4` FPS).
* **Closing the Accuracy Gap in Future Versions**:
  1. Unfreeze the full `EfficientNet-Lite0` backbone in Phase 2 (`--unfreeze-n 288` instead of `40`).
  2. Add Mosaic / Random Scale-Crop augmentations so small-person recall and box precision improve.
  3. Train at `640×640` or switch classification head loss to Distribution Focal Loss (DFL) + higher negative penalty to cut the `328` false positives.
