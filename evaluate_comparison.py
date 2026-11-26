import os
import sys
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

# Import ultralytics for YOLOv8m
try:
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except ImportError:
    HAS_ULTRALYTICS = False

# Import RAVEN PersonClassifier
from train_script import PersonClassifier, PersonClassificationDataset


def plot_confusion_matrix(tp, fp, fn, tn, filename, title):
    """Generates and saves a clean 2x2 confusion matrix plot."""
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
    
    fmt = ','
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
    summary_text = f"Accuracy: {accuracy*100:.2f}%  |  F1-Score: {f1:.4f}  |  Total Images: {int(tp+fp+fn+tn):,}"
    fig.text(0.5, -0.04, summary_text, ha="center", fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.5))
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" [SAVED] Confusion matrix saved to: {filename}")


def plot_side_by_side_matrices(raven_counts, yolo_counts, filename="confusion_matrix_comparison.png"):
    """Plot side-by-side confusion matrices comparing RAVEN vs YOLOv8m."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    models_data = [
        ("RAVEN (EfficientNet-Lite0)", raven_counts, axes[0]),
        ("YOLOv8m (Object Detector)", yolo_counts, axes[1])
    ]

    eps = 1e-7

    for title, (tp, fp, fn, tn), ax in models_data:
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)
        accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

        cm = np.array([[tn, fp], [fn, tp]])
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        
        ax.set(
            xticks=np.arange(2),
            yticks=np.arange(2),
            xticklabels=['Predicted No', 'Predicted Yes'],
            yticklabels=['Actual No', 'Actual Yes'],
            ylabel='True Label',
            xlabel='Predicted Label'
        )
        ax.set_title(f"{title}\nAcc: {accuracy*100:.2f}% | F1: {f1:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f}", fontsize=11, pad=12)

        thresh = cm.max() / 2.
        cell_labels = [['TN', 'FP'], ['FN', 'TP']]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cell_labels[i][j]}\n{cm[i, j]:,}",
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=12, fontweight='bold')

    fig.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" [SAVED] Comparative side-by-side confusion matrix saved to: {filename}")


def evaluate_raven(model_path, img_dir, lbl_dir, device, batch_size=64):
    """Evaluate RAVEN model on train dataset."""
    print("\n" + "="*60)
    print(f" Evaluating RAVEN on train Dataset: {img_dir}")
    print("="*60)

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = PersonClassificationDataset(img_dir, lbl_dir, transform=val_transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    model = PersonClassifier(pretrained=False, freeze_backbone=False)
    state_dict = torch.load(model_path, map_location=device)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    tp, fp, fn, tn = 0, 0, 0, 0
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="RAVEN train Evaluation"):
            imgs = imgs.to(device)
            labels = labels.to(device)

            logits = model(imgs)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            tp += ((preds == 1.0) & (labels == 1.0)).sum().item()
            fp += ((preds == 1.0) & (labels == 0.0)).sum().item()
            fn += ((preds == 0.0) & (labels == 1.0)).sum().item()
            tn += ((preds == 0.0) & (labels == 0.0)).sum().item()

    return tp, fp, fn, tn


def evaluate_yolo(yolo_weights, img_dir, lbl_dir, conf_thresh=0.45):
    """Evaluate YOLOv8m on train dataset for person presence."""
    print("\n" + "="*60)
    print(f" Evaluating YOLOv8m on train Dataset: {img_dir}")
    print("="*60)

    if not HAS_ULTRALYTICS:
        print(" [Error] 'ultralytics' package not found. Install with `pip install ultralytics`.")
        return 0, 0, 0, 0

    model = YOLO(yolo_weights)
    img_files = sorted([f for f in Path(img_dir).iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])

    tp, fp, fn, tn = 0, 0, 0, 0

    for img_path in tqdm(img_files, desc="YOLOv8m train Evaluation"):
        # Check ground truth
        lbl_path = Path(lbl_dir) / f"{img_path.stem}.txt"
        has_person_gt = 0.0
        if lbl_path.exists() and os.path.getsize(lbl_path) > 0:
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5 and int(parts[0]) == 0:
                        has_person_gt = 1.0
                        break

        # Predict with YOLOv8m
        results = model.predict(str(img_path), conf=conf_thresh, verbose=False)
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

    return tp, fp, fn, tn


def main():
    data_yaml_path = "data/data.yaml" if os.path.exists("data/data.yaml") else "data.yaml"
    if os.path.exists(data_yaml_path):
        with open(data_yaml_path, "r") as f:
            data_cfg = yaml.safe_load(f)
        base_path = Path(data_cfg.get("path", "."))
        test_sub = data_cfg.get("test", "images/test")
        img_dir = base_path / test_sub
        lbl_dir = base_path / "labels" / "test"
    else:
        print(" Error: data.yaml not found.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" Using Device: {device}")

    # Determine RAVEN weights path
    raven_weights = "weights/Raven_v2.pt"
    if not os.path.exists(raven_weights):
        for candidate in ["Raven_v2.pt", "weights/Raven.pt", "Raven.pt", "best_person_classifier.pt"]:
            if os.path.exists(candidate):
                raven_weights = candidate
                break

    if not os.path.exists(raven_weights):
        print(f" Error: Could not find RAVEN weights.")
        sys.exit(1)

    out_dir = Path("results/confusion_matrices") if Path("results/confusion_matrices").exists() else Path(".")

    # 1. Evaluate RAVEN
    r_tp, r_fp, r_fn, r_tn = evaluate_raven(raven_weights, img_dir, lbl_dir, device)
    plot_confusion_matrix(r_tp, r_fp, r_fn, r_tn, str(out_dir / "confusion_matrix_raven.png"), f"RAVEN ({os.path.basename(raven_weights)}) - Test Set")

    # 2. Evaluate YOLOv8m
    yolo_weights = "weights/yolov8m.pt" if os.path.exists("weights/yolov8m.pt") else "yolov8m.pt"
    y_tp, y_fp, y_fn, y_tn = evaluate_yolo(yolo_weights, img_dir, lbl_dir)
    plot_confusion_matrix(y_tp, y_fp, y_fn, y_tn, str(out_dir / "confusion_matrix_yolov8m.png"), "YOLOv8m (Object Detector) - Test Set")

    # 3. Plot side-by-side comparison
    plot_side_by_side_matrices((r_tp, r_fp, r_fn, r_tn), (y_tp, y_fp, y_fn, y_tn), str(out_dir / "confusion_matrix_comparison.png"))

    print("\n Evaluation complete! Confusion matrix PNGs generated successfully.")


if __name__ == "__main__":
    main()
