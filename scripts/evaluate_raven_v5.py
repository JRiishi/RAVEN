"""
Evaluation Script: Raven_v5 Anchor-Free YOLO Detector
-----------------------------------------------------
Evaluates Raven_v5 on validation/train/test splits, computing mAP@0.50,
Box Precision/Recall/F1, Mean IoU, and Frame Presence Confusion Matrix.

Usage:
    python evaluate_raven_v5.py
    python scripts/evaluate_raven_v5.py --weights weights/Raven_v5.pt --split val
"""

import sys
import argparse
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

repo_root = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from models.raven_v5 import RavenV5Detector
from train_raven_v5 import PersonDetectionDataset, detection_collate_fn, compute_ap50


def plot_confusion_matrix(tp, fp, fn, tn, filename, title, extra_summary=""):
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
    ax.set_title(f"{title}\nPresence Precision: {precision:.4f} | Recall: {recall:.4f}", fontsize=12, pad=15)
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
    summary_text = f"Accuracy: {accuracy*100:.2f}%  |  F1: {f1:.4f}  |  Total: {int(tp+fp+fn+tn):,}"
    if extra_summary:
        summary_text = f"{extra_summary}\n{summary_text}"
    fig.text(
        0.5, -0.05, summary_text, ha="center", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.5),
    )

    out_file = Path(filename)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_file), dpi=300, bbox_inches="tight")
    plt.close()
    print(f" [SAVED] Confusion matrix saved to: {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Raven_v5 YOLO Detector")
    parser.add_argument("--weights", type=str, default="weights/Raven_v5.pt", help="Path to Raven_v5 weights")
    parser.add_argument("--data", type=str, default="data/data.yaml", help="Path to data.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--img-size", type=int, default=320, help="Detector resolution")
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

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Error: Weights '{weights_path}' not found. Please train Raven_v5 first.")
        sys.exit(1)

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    img_size = ckpt.get("img_size", args.img_size) if isinstance(ckpt, dict) else args.img_size

    dataset = PersonDetectionDataset(img_dir, lbl_dir, img_size=img_size, is_train=False, multiplier=1)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=detection_collate_fn)
    print(f"Evaluating Raven_v5 YOLO Detector on {args.split.upper()} split ({len(dataset):,} images, {img_size}x{img_size})...")

    model = RavenV5Detector(pretrained=False, freeze_backbone=False).to(device)
    model.load_state_dict(state)
    model.eval()

    all_preds, all_gts = [], []
    with torch.no_grad():
        for imgs, gt_boxes, gt_mask in tqdm(loader, desc="Evaluating Detector", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            preds = model.predict(imgs, conf_thresh=0.05, iou_thresh=args.iou, max_det=100)
            all_preds.extend(preds)
            for i in range(imgs.size(0)):
                all_gts.append(gt_boxes[i][gt_mask[i]].cpu())

    m = compute_ap50(all_preds, all_gts, eval_conf=args.conf, iou_thresh=0.50)
    tp, fp, fn, tn = m["frame_counts"]
    print("\n" + "=" * 64)
    print("  RAVEN_v5 YOLO DETECTOR EVALUATION SUMMARY")
    print(f"  mAP@0.50        : {m['map50']:.4f}")
    print(f"  Box Precision   : {m['box_prec']:.4f} | Box Recall: {m['box_rec']:.4f} | Box F1: {m['box_f1']:.4f}")
    print(f"  Mean IoU (TPs)  : {m['mean_iou']:.4f}")
    print(f"  Frame Accuracy  : {m['frame_acc']*100:.2f}% | Presence F1: {m['frame_f1']:.4f}")
    print(f"  Frame Confusion : TP: {tp:,} | TN: {tn:,} | FP: {fp:,} | FN: {fn:,}")
    print("=" * 64 + "\n")

    plot_confusion_matrix(
        tp, fp, fn, tn,
        "results/confusion_matrices/confusion_matrix_raven_v5.png",
        f"Raven_v5 Detector - {args.split.upper()} Split",
        extra_summary=f"mAP@0.50: {m['map50']:.4f}  |  Box F1: {m['box_f1']:.4f}  |  Mean IoU: {m['mean_iou']:.4f}",
    )


if __name__ == "__main__":
    main()
