import os
import sys
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from train_script import PersonClassifier, PersonClassificationDataset

def evaluate_split(split_name, img_dir, lbl_dir, model, device, transform, num_workers):
    print(f"  Evaluating {split_name.upper()} split...")
    if not img_dir.exists():
        print(f"  Warning: {split_name} directory does not exist. Skipping.")
        return 0, 0, 0, 0

    dataset = PersonClassificationDataset(img_dir, lbl_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda")
    )
    
    tp, fp, fn, tn = 0, 0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            logits = model(imgs)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            
            tp += ((preds == 1.0) & (labels == 1.0)).sum().item()
            fp += ((preds == 1.0) & (labels == 0.0)).sum().item()
            fn += ((preds == 0.0) & (labels == 1.0)).sum().item()
            tn += ((preds == 0.0) & (labels == 0.0)).sum().item()
            
    return tp, fp, fn, tn

def plot_confusion_matrix(tp, fp, fn, tn, filename, title):
    eps = 1e-7
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

    # Confusion matrix 2x2 grid
    cm = np.array([[tn, fp],
                   [fn, tp]])
    
    fig, ax = plt.subplots(figsize=(6, 6))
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
    
    # Add title with main metrics
    ax.set_title(f"{title}\nPrecision: {precision:.4f} | Recall: {recall:.4f}", fontsize=12, pad=15)
    
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    
    # Annotate counts inside matrix cells
    fmt = ','
    thresh = cm.max() / 2.
    labels = [['TN\n(True Neg)', 'FP\n(False Pos)'], ['FN\n(False Neg)', 'TP\n(True Pos)']]
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cell_text = f"{labels[i][j]}\n{cm[i, j]:,}"
            ax.text(j, i, cell_text,
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12, fontweight='bold')
            
    fig.tight_layout()
    
    # Add box summarizing general metrics at the bottom
    summary_text = f"Accuracy: {accuracy*100:.2f}%  |  F1-Score: {f1:.4f}  |  Total: {int(tp+fp+fn+tn):,}"
    fig.text(0.5, -0.02, summary_text, ha="center", fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.5))
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully generated and saved plot to: {filename}")

def evaluate_model_on_dataset(weights_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=======================================================")
    print(f"Evaluating Model Weights: {weights_path}")
    print(f"=======================================================")

    # Load model
    model = PersonClassifier(pretrained=False, freeze_backbone=False)
    if not os.path.exists(weights_path):
        print(f"Error: Weights file '{weights_path}' does not exist.")
        return None

    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    # Load paths from data.yaml
    yaml_path = "data/data.yaml" if os.path.exists("data/data.yaml") else "data.yaml"
    if not os.path.exists(yaml_path):
        print(f"Error: '{yaml_path}' not found.")
        sys.exit(1)
        
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    
    dataset_root = Path(data.get("path", "")).resolve()
    
    # Helper to resolve label directory
    def get_label_dir(img_dir):
        parts = list(img_dir.parts)
        for i, part in enumerate(parts):
            if part == "images":
                parts[i] = "labels"
                break
        return Path(*parts)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    num_workers = 4 if device.type == "cuda" else 0
    splits = ["train", "val", "test"]
    
    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0
    
    for split in splits:
        rel_path = data.get(split, "")
        if not rel_path:
            continue
        img_dir = Path(rel_path) if Path(rel_path).is_absolute() else dataset_root / rel_path
        lbl_dir = get_label_dir(img_dir)
        
        tp, fp, fn, tn = evaluate_split(split, img_dir, lbl_dir, model, device, transform, num_workers)
        
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

    eps = 1e-7
    precision = total_tp / (total_tp + total_fp + eps)
    recall = total_tp / (total_tp + total_fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    accuracy = (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn + eps)

    print("\nOverall Stats (Combined Dataset):")
    print(f"  Accuracy:  {accuracy*100:.2f}%")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")

    # Generate Confusion Matrix filename
    model_name = os.path.splitext(os.path.basename(weights_path))[0]
    out_dir = Path("results/confusion_matrices") if Path("results/confusion_matrices").exists() else Path(".")
    plot_filename = str(out_dir / f"confusion_matrix_{model_name}.png")
    plot_title = f"Raven ({os.path.basename(weights_path)}) - Full Dataset"
    
    plot_confusion_matrix(total_tp, total_fp, total_fn, total_tn, plot_filename, plot_title)

def main():
    candidate_models = [
        "weights/Raven_v2.pt",
        "Raven_v2.pt",
        "weights/Raven.pt",
        "Raven.pt",
        "weights/checkpoints/best_person_classifier_epoch8.pt"
    ]
    
    evaluated = set()
    for model_path in candidate_models:
        if os.path.exists(model_path) and os.path.basename(model_path) not in evaluated:
            evaluate_model_on_dataset(model_path)
            evaluated.add(os.path.basename(model_path))

if __name__ == "__main__":
    main()
