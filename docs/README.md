# RAVEN Documentation

Welcome to the documentation hub for **RAVEN** (*Real-time Activity Vision & Entry Notifier*).

## Contents

1. **[Architecture Guide](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/docs/architecture.md)**
   * Evolution from `Raven v1/v2` (`EfficientNet-Lite0` MLP) → `Raven_v4` (`3.16×` head) → `Raven_v5` (Anchor-Free Bi-Directional FPN-PAN YOLO Detector)
   * Multi-scale feature pyramid (`P3/8`, `P4/16`, `P5/32`) and decoupled head design
2. **[Dataset & Training Pipeline](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/docs/training_and_dataset.md)**
   * COCO 2017 positive + caption-filtered negative mining (`116,283` train / `4,919` val)
   * Hybrid `MuonOptimizer` (Newton-Schulz + AdamW), `RavenYOLOLoss` (TAL + CIoU + Quality-Focal BCE), and CLI commands
3. **[Benchmarks & Evaluation](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/docs/benchmarks_and_evaluation.md)**
   * Head-to-head comparison of `Raven_v5` vs. `YOLOv8m` on accuracy (`mAP@0.50`, `Box F1`, `Frame Presence`), CPU latency, and resource utilization

---

## Project Layout

* **Models**: [`models/raven_v5.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/models/raven_v5.py), [`models/raven_v4.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/models/raven_v4.py)
* **Training**: [`train_raven_v5.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/train_raven_v5.py), [`train_raven_v4.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/train_raven_v4.py), [`train_script.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/train_script.py)
* **Inference & Eval**: [`inference_raven.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/inference_raven.py), [`evaluate_raven_v5.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/evaluate_raven_v5.py), [`evaluate_raven_v4.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/evaluate_raven_v4.py)
* **Mining & Benchmarks**: [`scripts/mine_coco_negatives.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/scripts/mine_coco_negatives.py), [`scripts/benchmark_v5_vs_yolov8m.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/scripts/benchmark_v5_vs_yolov8m.py)
* **Saved Weights**: `weights/Raven.pt`, `weights/Raven_v2.pt`, `weights/Raven_v4.pt`, `weights/Raven_v5.pt`, `weights/yolov8m.pt`
