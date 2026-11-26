import os
import sys
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from train_script import PersonClassifier, PersonClassificationDataset


def plot_confusion_matrix(tp, fp, fn, tn, filename=None, title="Raven_v2 - Entire Dataset (160,273 Images)"):
    """Generates and saves a clean 2x2 confusion matrix plot for full dataset evaluation."""
    if filename is None:
        out_dir = Path("results/confusion_matrices") if Path("results/confusion_matrices").exists() else Path(".")
        filename = str(out_dir / "full_data_raven_v2.png")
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


def evaluate_raven_v2_full_dataset(model_path=None, batch_size=128):
    """Evaluate Raven_v2 model on the entire dataset (Train + Val + Test)."""
    if model_path is None:
        model_path = "weights/Raven_v2.pt" if os.path.exists("weights/Raven_v2.pt") else "Raven_v2.pt"

    data_yaml_path = "data/data.yaml" if os.path.exists("data/data.yaml") else "data.yaml"
    if not os.path.exists(data_yaml_path):
        print(" Error: data.yaml not found.")
        sys.exit(1)

    if not os.path.exists(model_path):
        print(f" Error: Weights file '{model_path}' not found.")
        sys.exit(1)

    with open(data_yaml_path, "r") as f:
        data_cfg = yaml.safe_load(f)

    base_path = Path(data_cfg.get("path", "."))
    splits = ["train", "val", "test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "="*70)
    print(f" Evaluating Raven_v2 ({model_path}) on ENTIRE DATASET across splits: {splits}")
    print(f" Dataset Path: {base_path}")
    print(f" Device: {device}")
    print("="*70)

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model = PersonClassifier(pretrained=False, freeze_backbone=False)
    state_dict = torch.load(model_path, map_location=device)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0

    for split in splits:
        img_dir = base_path / "images" / split
        lbl_dir = base_path / "labels" / split

        if not img_dir.exists():
            print(f" [Warning] Split directory {img_dir} does not exist. Skipping.")
            continue

        dataset = PersonClassificationDataset(img_dir, lbl_dir, transform=val_transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

        print(f"\n Processing split: {split.upper()} ({len(dataset):,} images)...")

        tp, fp, fn, tn = 0, 0, 0, 0
        with torch.no_grad():
            for imgs, labels in tqdm(loader, desc=f"Raven_v2 {split.upper()}"):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                logits = model(imgs)
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()

                tp += ((preds == 1.0) & (labels == 1.0)).sum().item()
                fp += ((preds == 1.0) & (labels == 0.0)).sum().item()
                fn += ((preds == 0.0) & (labels == 1.0)).sum().item()
                tn += ((preds == 0.0) & (labels == 0.0)).sum().item()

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
    print(" ENTIRE DATASET EVALUATION RESULTS (Raven_v2)")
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

    plot_confusion_matrix(total_tp, total_fp, total_fn, total_tn, filename="full_data_raven_v2.png")


if __name__ == "__main__":
    evaluate_raven_v2_full_dataset(model_path="Raven_v2.pt", batch_size=128)
