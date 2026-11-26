"""
Evaluation Script: Raven_v4 Classifier
--------------------------------------
Evaluates Raven_v4 on validation/test splits, computes Precision, Recall,
F1-Score, Accuracy, and generates confusion matrices.

Usage:
    python evaluate_raven_v4.py
    python scripts/evaluate_raven_v4.py --weights weights/Raven_v4.pt --split val
"""

import sys
import argparse
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

repo_root = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from models.raven_v4 import RavenV4Classifier
from train_script import PersonClassificationDataset


def plot_confusion_matrix(tp, fp, fn, tn, filename, title):
    eps = 1e-7
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(6.5, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    ax.set_title(f"{title}\nPrecision: {precision:.4f} | Recall: {recall:.4f}", fontsize=12, pad=15)
    thresh = cm.max() / 2.0
    cell_labels = [["TN\n(True Neg)", "FP\n(False Pos)"], ["FN\n(False Neg)", "TP\n(True Pos)"]]

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cell_labels[i][j]}\n{cm[i, j]:,}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12, fontweight="bold",
            )

    fig.tight_layout()
    summary_text = f"Accuracy: {accuracy*100:.2f}%  |  F1-Score: {f1:.4f}  |  Total: {int(tp+fp+fn+tn):,}"
    fig.text(
        0.5, -0.04, summary_text, ha="center", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.5),
    )

    out_file = Path(filename)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_file), dpi=300, bbox_inches="tight")
    plt.close()
    print(f" [SAVED] Confusion matrix saved to: {out_file}")


def evaluate_model(model, dataloader, device):
    model.eval()
    tp, fp, fn, tn = 0, 0, 0, 0

    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc="Evaluating", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(imgs)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            tp += ((preds == 1.0) & (labels == 1.0)).sum().item()
            fp += ((preds == 1.0) & (labels == 0.0)).sum().item()
            fn += ((preds == 0.0) & (labels == 1.0)).sum().item()
            tn += ((preds == 0.0) & (labels == 0.0)).sum().item()

    eps = 1e-7
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)

    return (tp, fp, fn, tn), (accuracy, precision, recall, f1)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Raven_v4 Classifier")
    parser.add_argument("--weights", type=str, default="weights/Raven_v4.pt", help="Path to Raven_v4 weights")
    parser.add_argument("--data", type=str, default="data/data.yaml", help="Path to data.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="Dataset split to evaluate")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Device: {device}")

    yaml_path = Path(args.data)
    if not yaml_path.exists():
        yaml_path = Path("data/data.yaml")

    with open(yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    base_path = Path(data_cfg.get("path", "."))
    split_sub = data_cfg.get(args.split, f"images/{args.split}")
    img_dir = Path(split_sub) if Path(split_sub).is_absolute() else base_path / split_sub
    lbl_dir = base_path / "labels" / ("val" if args.split == "test" and "val" in str(split_sub) else args.split)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = PersonClassificationDataset(img_dir, lbl_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    print(f"Evaluating Raven_v4 Classifier on {args.split.upper()} split ({len(dataset):,} images)...")

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Error: Weights '{weights_path}' not found. Please train Raven_v4 first.")
        sys.exit(1)

    model_v4 = RavenV4Classifier(pretrained=False, freeze_backbone=False)
    state = torch.load(str(weights_path), map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model_v4.load_state_dict(state)
    model_v4.to(device)

    counts_v4, metrics_v4 = evaluate_model(model_v4, loader, device)
    acc, prec, rec, f1 = metrics_v4

    print("\n" + "=" * 60)
    print("  RAVEN_v4 EVALUATION SUMMARY")
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  Counts   : TP: {counts_v4[0]:,} | TN: {counts_v4[3]:,} | FP: {counts_v4[1]:,} | FN: {counts_v4[2]:,}")
    print("=" * 60 + "\n")

    plot_confusion_matrix(*counts_v4, "results/confusion_matrices/confusion_matrix_raven_v4.png", f"Raven_v4 - {args.split.upper()} Split")


if __name__ == "__main__":
    main()
