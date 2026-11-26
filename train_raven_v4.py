"""
Training Pipeline for Raven_v4 (Binary Classifier)
--------------------------------------------------
Architecture:
  - Backbone: EfficientNet-Lite0 (2,958,848 parameters)
  - Head: 3.16x Scaled 4-Stage Deep & Wide Head (313,857 parameters)
    320 -> 512 (BN+SiLU+Drop 0.35) -> 256 (BN+SiLU+Drop 0.25) -> 64 (BN+SiLU+Drop 0.15) -> 1
  - Total Parameters: 3,272,705 (~3.27M)

Usage:
  python train_raven_v4.py --data data/data.yaml --epochs 30 --freeze-epochs 10 --batch-size 48 --optimizer muon
"""

import os
import sys
import argparse
from pathlib import Path
import yaml
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

repo_root = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from models.raven_v4 import RavenV4Classifier


@torch.no_grad()
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.device.type == "cuda" else G.float()
    if X.size(-2) > X.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.to(dtype=G.dtype)


class MuonOptimizer(torch.optim.Optimizer):
    def __init__(self, model_params, muon_lr=0.02, adamw_lr=1e-4, momentum=0.95,
                 nesterov=True, ns_steps=5, weight_decay=1e-4):
        trainable = [p for p in model_params if p.requires_grad]
        matrix_params = [p for p in trainable if p.ndim >= 2]
        scalar_params = [p for p in trainable if p.ndim < 2]

        param_groups = []
        if matrix_params:
            param_groups.append({
                "params": matrix_params,
                "lr": muon_lr,
                "weight_decay": weight_decay,
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
                "is_muon": True
            })
        if scalar_params:
            param_groups.append({
                "params": scalar_params,
                "lr": adamw_lr,
                "weight_decay": weight_decay,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "is_muon": False
            })

        super().__init__(param_groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group.get("weight_decay", 0.0)

            if group.get("is_muon", False):
                beta = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1 - beta)
                    update = g.lerp(buf, beta) if nesterov else buf.clone()

                    orig_shape = update.shape
                    update_2d = update.view(len(update), -1) if update.ndim == 4 else update
                    ortho_2d = zeropower_via_newtonschulz5(update_2d, steps=ns_steps)
                    ortho_2d = ortho_2d * max(1, ortho_2d.size(-2) / ortho_2d.size(-1)) ** 0.5
                    update = ortho_2d.view(orig_shape)

                    if wd != 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    step = state["step"]

                    if wd != 0:
                        p.mul_(1.0 - lr * wd)

                    exp_avg.lerp_(g, 1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)

                    bias_correction1 = 1 - beta1 ** step
                    bias_correction2 = 1 - beta2 ** step
                    step_size = lr / bias_correction1
                    denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(eps)

                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


class PersonClassificationDataset(Dataset):
    """
    Loads images and maps YOLO annotation files to binary labels.
    If label file contains Class 0 (person), label is 1.0 (Positive).
    Otherwise, label is 0.0 (Negative).
    """
    def __init__(self, img_dir, lbl_dir, transform=None, multiplier=1):
        self.img_dir = Path(img_dir)
        self.lbl_dir = Path(lbl_dir)
        self.transform = transform
        self.multiplier = max(1, int(multiplier))

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.img_dir}")

        valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        cache_file = self.lbl_dir / f"{self.img_dir.name}_labels_cache.pt"
        disk_img_count = sum(
            1 for entry in os.scandir(self.img_dir)
            if entry.is_file() and os.path.splitext(entry.name)[1].lower() in valid_extensions
        )
        if cache_file.exists():
            try:
                cached = torch.load(cache_file, weights_only=False)
                if len(cached["img_files"]) == disk_img_count:
                    self.img_files = cached["img_files"]
                    self.labels = cached["labels"]
                    print(f"  [Cache Loaded] Loaded {len(self.labels):,} labels from {cache_file.name}")
                    return
                else:
                    print(f"  [Cache Stale] Disk has {disk_img_count:,} images vs {len(cached['img_files']):,} cached. Re-indexing...")
            except Exception:
                pass

        self.img_files = sorted([
            f for f in self.img_dir.iterdir() if f.suffix.lower() in valid_extensions
        ])

        existing_lbls = set(os.listdir(self.lbl_dir))
        self.labels = []
        for img_path in tqdm(self.img_files, desc=f"Indexing {self.img_dir.name} labels", leave=False):
            txt_name = f"{img_path.stem}.txt"
            has_person = 0.0
            if txt_name in existing_lbls:
                lbl_path = self.lbl_dir / txt_name
                if os.path.getsize(lbl_path) > 0:
                    with open(lbl_path, "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5 and int(parts[0]) == 0:
                                has_person = 1.0
                                break
            self.labels.append(has_person)

        try:
            torch.save({"img_files": self.img_files, "labels": self.labels}, cache_file)
            print(f"  [Cache Saved] Saved precomputed labels to {cache_file.name}")
        except Exception:
            pass

    def __len__(self):
        return len(self.img_files) * self.multiplier

    def class_counts(self):
        num_pos = sum(1 for l in self.labels if l == 1.0) * self.multiplier
        num_neg = len(self) - num_pos
        return num_pos, num_neg

    def __getitem__(self, idx):
        actual_idx = idx % len(self.img_files)
        img_path = self.img_files[actual_idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.labels[actual_idx]
        return img, torch.tensor([label], dtype=torch.float32)


def parse_data_yaml(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    dataset_root = Path(data.get("path", "")).resolve()
    train_rel = data.get("train", "")
    val_rel = data.get("val", "")

    train_img_dir = Path(train_rel) if Path(train_rel).is_absolute() else dataset_root / train_rel
    val_img_dir = Path(val_rel) if Path(val_rel).is_absolute() else dataset_root / val_rel

    def get_label_dir(img_dir):
        parts = list(img_dir.parts)
        for i, part in enumerate(parts):
            if part == "images":
                parts[i] = "labels"
                break
        return Path(*parts)

    train_lbl_dir = get_label_dir(train_img_dir)
    val_lbl_dir = get_label_dir(val_img_dir)

    return train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0

    pbar = tqdm(dataloader, desc="Training Batch", leave=False)
    for imgs, labels in pbar:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        device_type = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=(device.type == "cuda")):
            logits = model(imgs)
            loss = criterion(logits, labels)

        if device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    tp, fp, fn, tn = 0, 0, 0, 0

    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc="Validating Batch", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            device_type = "cuda" if device.type == "cuda" else "cpu"
            with torch.amp.autocast(device_type=device_type, enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels)

            running_loss += loss.item() * imgs.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            tp += ((preds == 1.0) & (labels == 1.0)).sum().item()
            fp += ((preds == 1.0) & (labels == 0.0)).sum().item()
            fn += ((preds == 0.0) & (labels == 1.0)).sum().item()
            tn += ((preds == 0.0) & (labels == 0.0)).sum().item()

    val_loss = running_loss / len(dataloader.dataset)
    eps = 1e-7
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)

    return val_loss, accuracy, precision, recall, f1, (tp, fp, fn, tn)


def save_training_plots(history, save_path="results/metrics/training_metrics_v4.png"):
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    epochs = history["epochs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    ax1.plot(epochs, history["val_loss"], label="Val Loss", marker="s")
    ax1.set_title("Raven_v4: Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    ax2.plot(epochs, history["f1"], label="F1-Score", marker="o", color="green")
    ax2.plot(epochs, history["precision"], label="Precision", linestyle="--", color="purple")
    ax2.plot(epochs, history["recall"], label="Recall", linestyle="--", color="red")
    ax2.plot(epochs, history["accuracy"], label="Accuracy", linestyle=":", color="gray")
    ax2.set_title("Raven_v4: Validation Metrics (3x Head)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim([0.0, 1.05])
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(str(out_file), dpi=300)
    plt.close()
    print(f" [SAVED] Training metrics plot saved to: {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Train Raven_v4 (High-Capacity 3x Head Classifier)")
    parser.add_argument("--data", type=str, default="data/data.yaml", help="Path to data.yaml dataset config")
    parser.add_argument("--warm-start", type=str, default="weights/Raven_v2.pt", help="Path to Raven_v2 weights to warm-start backbone")
    parser.add_argument("--no-warm-start", action="store_true", help="Start backbone from standard ImageNet weights instead of Raven_v2")
    parser.add_argument("--dual-pooling", action="store_true", help="Use dual-pooling (Avg+Max = 640D) head instead of standard 4-stage head")
    parser.add_argument("--epochs", type=int, default=30, help="Total epochs to train (default: 30)")
    parser.add_argument("--freeze-epochs", type=int, default=10, help="Epochs to train with backbone frozen (Phase 1, default: 10)")
    parser.add_argument("--unfreeze-n", type=int, default=20, help="Number of backbone parameter tensors to unfreeze in Phase 2")
    parser.add_argument("--batch-size", type=int, default=48, help="Batch size for training (default: 48)")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of CPU DataLoader workers for parallel image loading")
    parser.add_argument("--optimizer", type=str, default="muon", choices=["muon", "adamw"], help="Optimizer choice: muon or adamw (default: muon)")
    parser.add_argument("--muon-lr", type=float, default=0.02, help="Learning rate for Muon matrix parameter updates (default: 0.02)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for AdamW scalar/1D updates in Phase 1 (default: 1e-4)")
    parser.add_argument("--data-multiplier", type=int, default=1, help="Multiplier to repeat dataset samples per epoch (default: 1)")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience epochs")
    args = parser.parse_args()

    yaml_path = Path(args.data)
    if not yaml_path.exists():
        for fb in [Path("data/data.yaml"), Path("data.yaml"), Path("../data/data.yaml")]:
            if fb.exists():
                yaml_path = fb
                break

    if not yaml_path.exists():
        print(f"Error: Dataset configuration '{args.data}' not found.")
        sys.exit(1)

    print("=" * 70)
    print("  RAVEN_v4 TRAINING PIPELINE")
    print("  Architecture     : EfficientNet-Lite0 + 3.16x Scaled 4-Stage MLP Head")
    print(f"  Dataset Config   : {yaml_path}")
    print(f"  Optimizer        : {args.optimizer.upper()} (Muon LR: {args.muon_lr}, AdamW LR: {args.lr})")
    print(f"  Total Epochs     : {args.epochs} (Phase 1: {args.freeze_epochs} epochs, Phase 2: {args.epochs - args.freeze_epochs} epochs)")
    print(f"  Batch Size       : {args.batch_size}")
    print(f"  Data Multiplier  : {args.data_multiplier}x")
    print("=" * 70 + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Compute Device: {device}")

    train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir = parse_data_yaml(yaml_path)

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("Loading Train Dataset...")
    train_dataset = PersonClassificationDataset(
        train_img_dir,
        train_lbl_dir,
        transform=train_transform,
        multiplier=args.data_multiplier
    )
    num_pos, num_neg = train_dataset.class_counts()
    print(f"  Train: {len(train_dataset):,} effective samples (Person: {num_pos:,} | No Person: {num_neg:,}) [multiplier={args.data_multiplier}x]")

    print("Loading Validation Dataset...")
    val_dataset = PersonClassificationDataset(val_img_dir, val_lbl_dir, transform=val_transform, multiplier=1)
    val_pos, val_neg = val_dataset.class_counts()
    print(f"  Val:   {len(val_dataset):,} images (Person: {val_pos:,} | No Person: {val_neg:,})")

    if num_neg > 0:
        pos_weight_val = num_neg / max(num_pos, 1)
        pos_weight_val = min(max(pos_weight_val, 0.1), 10.0)
    else:
        pos_weight_val = 1.0
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    print(f"  Class Imbalance Weight (pos_weight): {pos_weight_val:.4f}\n")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=(device.type == "cuda")
    )

    model = RavenV4Classifier(
        pretrained=True,
        freeze_backbone=True,
        dropout_rate=0.35,
        use_dual_pooling=args.dual_pooling
    )

    warm_start_path = Path(args.warm_start)
    if not warm_start_path.exists():
        for fb in [Path("weights/Raven_v2.pt")]:
            if fb.exists():
                warm_start_path = fb
                break

    if not args.no_warm_start and warm_start_path.exists():
        model.load_backbone_from_v2(str(warm_start_path))
    elif not args.no_warm_start:
        print(f" [Notice] Warm start checkpoint '{args.warm_start}' not found. Starting from ImageNet pretrained backbone.")

    model.to(device)

    head_params = sum(p.numel() for p in model.head.parameters())
    bb_params = sum(p.numel() for p in model.backbone.parameters())
    print(f"Backbone Parameters: {bb_params:,}")
    print(f"Raven_v4 Head Params: {head_params:,} (3.16x larger than Raven_v2)")
    print(f"Total Parameters:    {bb_params + head_params:,}\n")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    def build_optimizer(m, muon_lr, adamw_lr):
        if args.optimizer.lower() == "muon":
            return MuonOptimizer(m.parameters(), muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=1e-4)
        return torch.optim.AdamW(filter(lambda p: p.requires_grad, m.parameters()), lr=adamw_lr, weight_decay=1e-4)

    optimizer = build_optimizer(model, muon_lr=args.muon_lr, adamw_lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.freeze_epochs)

    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": []
    }

    best_f1 = 0.0
    patience_counter = 0
    current_phase = 1

    ckpt_dir = Path("weights/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    print("-" * 70)
    print("PHASE 1: Training 3x Head with Backbone Frozen (Epochs 1 to {})".format(args.freeze_epochs))
    print("-" * 70)

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            current_phase = 2
            print("\n" + "=" * 70)
            print(f"PHASE 2: Fine-Tuning Top {args.unfreeze_n} Layers of Backbone + 3x Head (Epochs {epoch} to {args.epochs})")
            print("=" * 70)

            model.unfreeze_last_n_blocks(n=args.unfreeze_n)
            optimizer = build_optimizer(model, muon_lr=args.muon_lr * 0.1, adamw_lr=args.lr * 0.1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=(args.epochs - args.freeze_epochs)
            )

        lr_info = ", ".join([f"{g.get('lr', 0.0):.2e}" for g in optimizer.param_groups])
        print(f"\nEpoch [{epoch}/{args.epochs}] (Phase {current_phase}) | Learning Rate(s): {lr_info}")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, accuracy, precision, recall, f1, counts = validate(model, val_loader, criterion, device)
        scheduler.step()

        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["accuracy"].append(accuracy)
        history["precision"].append(precision)
        history["recall"].append(recall)
        history["f1"].append(f1)

        tp, fp, fn, tn = counts
        print(f"  Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}")
        print(f"  Accuracy:   {accuracy*100:.2f}%   |  F1-Score: {f1:.4f}")
        print(f"  Precision:  {precision:.4f}   |  Recall:   {recall:.4f}")
        print(f"  Confusion:  TP: {tp:,} | TN: {tn:,} | FP: {fp:,} | FN: {fn:,}")

        if f1 > best_f1:
            best_f1 = f1
            patience_counter = 0
            print(f"  >>> [NEW BEST] Validation F1 improved to {best_f1:.4f}! Saving Raven_v4 weights...")

            torch.save(model.state_dict(), str(weights_dir / "Raven_v4.pt"))

            full_ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_f1": best_f1,
                "phase": current_phase,
                "history": history
            }
            torch.save(full_ckpt, str(ckpt_dir / "best_checkpoint_v4.pt"))
        else:
            patience_counter += 1
            print(f"  Early stopping counter: {patience_counter}/{args.patience}")

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "best_f1": best_f1,
            "history": history
        }, str(ckpt_dir / "last_checkpoint_v4.pt"))

        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered after {epoch} epochs.")
            break

    print("\n" + "=" * 70)
    print("  TRAINING COMPLETE!")
    print(f"  Best Validation F1: {best_f1:.4f}")
    print("  Production Model  : weights/Raven_v4.pt")
    print("=" * 70)

    save_training_plots(history, save_path="results/metrics/training_metrics_v4.png")


if __name__ == "__main__":
    main()
