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


def plot_side_by_side_matrices(v1_counts, v2_counts, filename="confusion_matrix_raven_v1_vs_v2.png"):
    """Plot side-by-side confusion matrices comparing Raven v1 vs Raven v2."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    models_data = [
        ("Raven.pt (v1)", v1_counts, axes[0]),
        ("Raven_v2.pt (v2)", v2_counts, axes[1])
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


def evaluate_model(model_path, img_dir, lbl_dir, device, batch_size=64):
    """Evaluate a Raven checkpoint model on test dataset."""
    print("\n" + "="*60)
    print(f" Evaluating {os.path.basename(model_path)} on Test Dataset...")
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
        for imgs, labels in tqdm(loader, desc=f"Evaluating {os.path.basename(model_path)}"):
            imgs = imgs.to(device)
            labels = labels.to(device)

            logits = model(imgs)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            tp += ((preds == 1.0) & (labels == 1.0)).sum().item()
            fp += ((preds == 1.0) & (labels == 0.0)).sum().item()
            fn += ((preds == 0.0) & (labels == 1.0)).sum().item()
            tn += ((preds == 0.0) & (labels == 0.0)).sum().item()

    eps = 1e-7
    total = tp + fp + fn + tn
    acc = (tp + tn) / (total + eps)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2.0 * prec * rec / (prec + rec + eps)

    print(f" Accuracy:  {acc*100:.2f}%")
    print(f" Precision: {prec:.4f}")
    print(f" Recall:    {rec:.4f}")
    print(f" F1-Score:  {f1:.4f}")
    print(f" TN: {tn:,} | FP: {fp:,} | FN: {fn:,} | TP: {tp:,}")

    return (tp, fp, fn, tn), (acc, prec, rec, f1)


def main():
    data_yaml_path = "data/data.yaml" if os.path.exists("data/data.yaml") else "data.yaml"
    if not os.path.exists(data_yaml_path):
        print(" Error: data.yaml not found.")
        sys.exit(1)

    with open(data_yaml_path, "r") as f:
        data_cfg = yaml.safe_load(f)

    base_path = Path(data_cfg.get("path", "."))
    test_sub = data_cfg.get("test", "images/test")
    img_dir = base_path / test_sub
    lbl_dir = base_path / "labels" / "test"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" Device: {device}")
    print(f" Test Set Directory: {img_dir}")

    v1_path = "weights/Raven.pt" if os.path.exists("weights/Raven.pt") else "Raven.pt"
    v2_path = "weights/Raven_v2.pt" if os.path.exists("weights/Raven_v2.pt") else "Raven_v2.pt"

    if not os.path.exists(v1_path):
        print(f" Error: {v1_path} not found.")
        sys.exit(1)

    if not os.path.exists(v2_path):
        print(f" Error: {v2_path} not found.")
        sys.exit(1)

    out_dir = Path("results/confusion_matrices") if Path("results/confusion_matrices").exists() else Path(".")

    # Evaluate Raven v1
    v1_counts, v1_metrics = evaluate_model(v1_path, img_dir, lbl_dir, device)
    plot_confusion_matrix(*v1_counts, str(out_dir / "confusion_matrix_raven_v1.png"), "Raven.pt (v1) - Test Set (16,028 Images)")

    # Evaluate Raven v2
    v2_counts, v2_metrics = evaluate_model(v2_path, img_dir, lbl_dir, device)
    plot_confusion_matrix(*v2_counts, str(out_dir / "confusion_matrix_raven_v2.png"), "Raven_v2.pt (v2) - Test Set (16,028 Images)")

    # Side-by-side comparison plot
    plot_side_by_side_matrices(v1_counts, v2_counts, str(out_dir / "confusion_matrix_raven_v1_vs_v2.png"))

    print("\n" + "="*70)
    print(" SUMMARY COMPARISON: Raven.pt (v1) vs Raven_v2.pt (v2) on TEST DATA")
    print("="*70)
    print(f" Metric        | Raven.pt (v1) | Raven_v2.pt (v2) | Difference")
    print(f" --------------+---------------+------------------+-----------")
    print(f" Accuracy      | {v1_metrics[0]*100:.2f}%       | {v2_metrics[0]*100:.2f}%         | {(v2_metrics[0]-v1_metrics[0])*100:+.2f}%")
    print(f" Precision     | {v1_metrics[1]:.4f}        | {v2_metrics[1]:.4f}           | {v2_metrics[1]-v1_metrics[1]:+.4f}")
    print(f" Recall        | {v1_metrics[2]:.4f}        | {v2_metrics[2]:.4f}           | {v2_metrics[2]-v1_metrics[2]:+.4f}")
    print(f" F1-Score      | {v1_metrics[3]:.4f}        | {v2_metrics[3]:.4f}           | {v2_metrics[3]-v1_metrics[3]:+.4f}")
    print(f" False Pos (FP)| {v1_counts[1]:,}          | {v2_counts[1]:,}            | {v2_counts[1]-v1_counts[1]:+d}")
    print(f" False Neg (FN)| {v1_counts[2]:,}         | {v2_counts[2]:,}           | {v2_counts[2]-v1_counts[2]:+d}")
    print("="*70)


if __name__ == "__main__":
    main()
