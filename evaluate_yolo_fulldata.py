import os
import sys
import yaml
import torch
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

# Try importing ultralytics
try:
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except ImportError:
    HAS_ULTRALYTICS = False
    print("Error: 'ultralytics' package not installed. Install via `pip install ultralytics`.")
    sys.exit(1)


def plot_confusion_matrix(tp, fp, fn, tn, filename=None, title="YOLOv8m - Entire Dataset (160,273 Images)"):
    """Generates and saves a clean 2x2 confusion matrix plot for full dataset evaluation."""
    if filename is None:
        out_dir = Path("results/confusion_matrices") if Path("results/confusion_matrices").exists() else Path(".")
        filename = str(out_dir / "full_data_yolov8m.png")
    eps = 1e-7
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

    cm = np.array([[tn, fp],
                   [fn, tp]])
    
    fig, ax = plt.subplots(figsize=(6.5, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=['Predicted No', 'Predicted Yes'],
        yticklabels=['Actual No', 'Actual Yes'],
        ylabel='True Label',
        xlabel='Predicted Label'
    )
    
    ax.set_title(f"{title}\nPrecision: {precision:.4f} | Recall: {recall:.4f}", fontsize=12, pad=15)
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    
    thresh = cm.max() / 2.
    cell_labels = [['TN\n(True Neg)', 'FP\n(False Pos)'], ['FN\n(False Neg)', 'TP\n(True Pos)']]
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cell_text = f"{cell_labels[i][j]}\n{cm[i, j]:,}"
            ax.text(j, i, cell_text,
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12, fontweight='bold')
            
    fig.tight_layout()
    summary_text = f"Accuracy: {accuracy*100:.2f}%  |  F1-Score: {f1:.4f}  |  Total Evaluated: {int(tp+fp+fn+tn):,}"
    fig.text(0.5, -0.04, summary_text, ha="center", fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.5))
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n [SAVED] Full dataset confusion matrix saved to: {filename}")


def evaluate_yolo_full_dataset(yolo_weights=None, conf_thresh=0.25):
    """Evaluate YOLOv8m on entire dataset (Train + Val + Test)."""
    if yolo_weights is None:
        yolo_weights = "weights/yolov8m.pt" if os.path.exists("weights/yolov8m.pt") else "yolov8m.pt"

    data_yaml_path = "data/data.yaml" if os.path.exists("data/data.yaml") else "data.yaml"
    if not os.path.exists(data_yaml_path):
        print(" Error: data.yaml not found.")
        sys.exit(1)

    with open(data_yaml_path, "r") as f:
        data_cfg = yaml.safe_load(f)

    base_path = Path(data_cfg.get("path", "."))
    splits = ["train", "val", "test"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n" + "="*70)
    print(f" Evaluating YOLOv8m on ENTIRE DATASET across splits: {splits}")
    print(f" Dataset Path: {base_path}")
    print(f" Device: {device.upper()}")
    print("="*70)

    model = YOLO(yolo_weights)

    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0

    valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}

    for split in splits:
        img_dir = base_path / "images" / split
        lbl_dir = base_path / "labels" / split

        if not img_dir.exists():
            print(f" [Warning] Split directory {img_dir} does not exist. Skipping.")
            continue

        img_files = sorted([f for f in img_dir.iterdir() if f.suffix.lower() in valid_extensions])
        print(f"\n Processing split: {split.upper()} ({len(img_files):,} images)...")

        tp, fp, fn, tn = 0, 0, 0, 0

        for img_path in tqdm(img_files, desc=f"YOLOv8m {split.upper()}"):
            # Check ground truth label (class 0 = person)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            has_person_gt = 0.0
            if lbl_path.exists() and os.path.getsize(lbl_path) > 0:
                with open(lbl_path, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5 and int(parts[0]) == 0:
                            has_person_gt = 1.0
                            break

            # Predict using YOLOv8m
            results = model.predict(str(img_path), conf=conf_thresh, device=device, verbose=False)
            pred_person = 0.0

            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                cls_ids = boxes.cls.cpu().numpy() if hasattr(boxes, 'cls') else []
                if 0 in cls_ids:  # Class 0 = Person
                    pred_person = 1.0

            if pred_person == 1.0 and has_person_gt == 1.0:
                tp += 1
            elif pred_person == 1.0 and has_person_gt == 0.0:
                fp += 1
            elif pred_person == 0.0 and has_person_gt == 1.0:
                fn += 1
            elif pred_person == 0.0 and has_person_gt == 0.0:
                tn += 1

        print(f" {split.upper()} Results -> TP: {tp:,} | FP: {fp:,} | FN: {fn:,} | TN: {tn:,}")
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

    eps = 1e-7
    total_imgs = total_tp + total_fp + total_fn + total_tn
    acc = (total_tp + total_tn) / (total_imgs + eps)
    prec = total_tp / (total_tp + total_fp + eps)
    rec = total_tp / (total_tp + total_fn + eps)
    f1 = 2.0 * prec * rec / (prec + rec + eps)

    print("\n" + "="*70)
    print(" ENTIRE DATASET EVALUATION RESULTS (YOLOv8m)")
    print("="*70)
    print(f" Total Evaluated Images: {total_imgs:,}")
    print(f" Accuracy:               {acc*100:.2f}%")
    print(f" Precision:              {prec:.4f}")
    print(f" Recall:                 {rec:.4f}")
    print(f" F1-Score:               {f1:.4f}")
    print(f" True Positives (TP):    {total_tp:,}")
    print(f" False Positives (FP):   {total_fp:,}")
    print(f" False Negatives (FN):   {total_fn:,}")
    print(f" True Negatives (TN):    {total_tn:,}")
    print("="*70)

    # Plot confusion matrix and save as full_data_yolov8m.png
    plot_confusion_matrix(total_tp, total_fp, total_fn, total_tn, filename="full_data_yolov8m.png")


if __name__ == "__main__":
    yolo_weights = "yolov8m.pt"
    evaluate_yolo_full_dataset(yolo_weights=yolo_weights, conf_thresh=0.25)
