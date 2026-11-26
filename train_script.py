import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import timm
import matplotlib.pyplot as plt

# ==============================================================================
# Model Definition
# ==============================================================================
class PersonClassifier(nn.Module):
    def __init__(self, pretrained=True, freeze_backbone=True):
        super().__init__()

        self.backbone = timm.create_model(
            "efficientnet_lite0",
            pretrained=pretrained,
            features_only=True,
            out_indices=(4,),
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        backbone_out_channels = self.backbone.feature_info.channels()[-1]  # 320

        # Larger head: 320 -> 256 -> 64 -> 1
        # BatchNorm stabilizes training, Dropout fights overfitting
        # since this head now has meaningfully more capacity/params.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(backbone_out_channels, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),

            nn.Linear(64, 1),
        )
        # no sigmoid - still returning raw logits for BCEWithLogitsLoss

    def forward(self, x):
        features = self.backbone(x)[0]
        pooled = self.pool(features)
        logits = self.head(pooled)
        return logits

    def unfreeze_last_n_blocks(self, n=20):
        params = list(self.backbone.parameters())
        for param in params[-n:]:
            param.requires_grad = True

# ==============================================================================
# Dataset Definition
# ==============================================================================
class PersonClassificationDataset(Dataset):
    """
    Loads images and checks corresponding YOLO labels.
    If the label file contains class 0 (person), label is 1.0 (positive).
    Otherwise, label is 0.0 (negative).
    """
    def __init__(self, img_dir, lbl_dir, transform=None):
        self.img_dir = Path(img_dir)
        self.lbl_dir = Path(lbl_dir)
        self.transform = transform

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.img_dir}")

        cache_file = self.lbl_dir / f"{self.img_dir.name}_labels_cache.pt"
        if cache_file.exists():
            try:
                cached = torch.load(cache_file)
                self.img_files = cached["img_files"]
                self.labels = cached["labels"]
                print(f"  [Cache Loaded] Loaded {len(self.labels):,} labels from {cache_file.name}")
                return
            except Exception:
                pass

        valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}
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
        return len(self.img_files)

    def class_counts(self):
        num_pos = sum(1 for l in self.labels if l == 1.0)
        num_neg = len(self.labels) - num_pos
        return num_pos, num_neg

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        label = self.labels[idx]
        return img, torch.tensor([label], dtype=torch.float32)

# ==============================================================================
# Helper functions for Parsing data.yaml
# ==============================================================================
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

# ==============================================================================
# pos_weight computation
# ==============================================================================
def compute_pos_weight(dataset, max_cap=10.0):
    """
    pos_weight = num_negative / num_positive, capped to avoid instability
    from extreme imbalance ratios.
    """
    num_pos, num_neg = dataset.class_counts()
    print(f"  Positive (person) samples: {num_pos}")
    print(f"  Negative (no person) samples: {num_neg}")

    if num_pos == 0:
        raise ValueError("No positive samples found in training set - check your labels.")

    raw_ratio = num_neg / num_pos
    capped_ratio = min(raw_ratio, max_cap)

    print(f"  Raw imbalance ratio: {raw_ratio:.2f}")
    if raw_ratio > max_cap:
        print(f"  Capping pos_weight at {max_cap} (raw ratio was too extreme)")
    print(f"  Using pos_weight = {capped_ratio:.2f}\n")

    return capped_ratio

# ==============================================================================
# Plotting Metrics Helper
# ==============================================================================
def save_training_plots(history, save_path="training_metrics.png"):
    if not history or not history.get("epochs"):
        return
    epochs = history["epochs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Loss curves
    ax1.plot(epochs, history["train_loss"], label="Train Loss", marker='o', color='tab:blue')
    ax1.plot(epochs, history["val_loss"], label="Val Loss", marker='s', color='tab:orange')
    ax1.set_title("Training & Validation Loss", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    # Plot 2: Validation Metrics (F1, Precision, Recall, Accuracy)
    ax2.plot(epochs, history["f1"], label="F1-Score", marker='o', color='tab:green', linewidth=2)
    ax2.plot(epochs, history["precision"], label="Precision", linestyle='--', color='tab:purple')
    ax2.plot(epochs, history["recall"], label="Recall", linestyle='--', color='tab:red')
    ax2.plot(epochs, history["accuracy"], label="Accuracy", linestyle=':', color='tab:gray')
    ax2.set_title("Validation Metrics", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  [SAVED] Training metrics plot saved to '{save_path}'")

# ==============================================================================
# Training Pipeline
# ==============================================================================
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device initialized: {device}")
    if device.type == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    train_img, train_lbl, val_img, val_lbl = parse_data_yaml(args.data)
    print("\nDataset Paths:")
    print(f"  Train Image Dir: {train_img}")
    print(f"  Train Label Dir: {train_lbl}")
    print(f"  Val Image Dir:   {val_img}")
    print(f"  Val Label Dir:   {val_lbl}\n")

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = PersonClassificationDataset(train_img, train_lbl, transform=train_transform)
    val_dataset = PersonClassificationDataset(val_img, val_lbl, transform=val_transform)

    print("Training set class balance:")
    pos_weight_value = compute_pos_weight(train_dataset, max_cap=args.pos_weight_cap)

    num_workers = 4 if device.type == "cuda" else 0
    pin_memory = True if device.type == "cuda" else False

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0)
    )

    # Model definition - backbone starts FROZEN
    model = PersonClassifier(pretrained=True, freeze_backbone=True)
    model.to(device)

    # BCEWithLogitsLoss expects raw logits (model no longer applies sigmoid
    # internally), and is numerically stable under autocast.
    # pos_weight compensates for class imbalance.
    pos_weight_tensor = torch.tensor([pos_weight_value], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_f1 = 0.0
    patience_counter = 0
    optimizer = None
    scheduler = None
    start_epoch = 1

    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "f1": [],
        "precision": [],
        "recall": [],
        "accuracy": []
    }

    # ── Resume from a FULL checkpoint (weights + optimizer + scheduler + epoch) ──
    if args.resume:
        if not os.path.exists(args.resume):
            print(f"Error: checkpoint file not found: {args.resume}")
            sys.exit(1)
        print(f"\nLoading full checkpoint from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt.get("best_f1", 0.0)
        patience_counter = ckpt.get("patience_counter", 0)
        saved_phase = ckpt.get("phase", 1)
        if "history" in ckpt:
            history = ckpt["history"]

        # Rebuild optimizer/scheduler to match the saved phase
        if saved_phase == 2:
            model.unfreeze_last_n_blocks(n=args.unfreeze_n)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            remaining_epochs = args.epochs - args.freeze_epochs
            optimizer = torch.optim.AdamW(trainable_params, lr=args.lr * 0.1, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(remaining_epochs, 1))
        else:
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        print(f"Resumed from epoch {ckpt['epoch']}  |  Best F1 so far: {best_f1:.4f}  |  Phase: {saved_phase}")
        print(f"Continuing from epoch {start_epoch}...\n")

    # ── Warm-start: load weights only (no optimizer state restored) ──────────
    elif args.resume_weights:
        if not os.path.exists(args.resume_weights):
            print(f"Error: weights file not found: {args.resume_weights}")
            sys.exit(1)
        print(f"\nLoading weights from: {args.resume_weights}")
        state = torch.load(args.resume_weights, map_location=device)
        # Support both raw state_dict and full checkpoint dicts
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        print("Weights loaded. Starting fresh training from epoch 1 (warm start).\n")

    print("Starting training pipeline...")
    for epoch in range(start_epoch, args.epochs + 1):

        # Staged unfreezing: train head only for the first `freeze_epochs`
        # epochs, then unfreeze the last N backbone params and fine-tune
        # at a lower LR for the rest.
        if epoch == 1 and optimizer is None:
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
            print(f"Phase 1: training head only ({sum(p.numel() for p in trainable_params):,} params)\n")

        elif epoch == args.freeze_epochs + 1:
            model.unfreeze_last_n_blocks(n=args.unfreeze_n)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=args.lr * 0.1, weight_decay=1e-4)
            remaining_epochs = args.epochs - args.freeze_epochs
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining_epochs)
            print(f"\nPhase 2: unfreezing last {args.unfreeze_n} backbone params, "
                  f"fine-tuning at lr={args.lr * 0.1:.2e} "
                  f"({sum(p.numel() for p in trainable_params):,} trainable params)\n")

        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for imgs, labels in pbar:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        tp, fp, fn, tn = 0, 0, 0, 0
        eps = 1e-7

        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]"):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(imgs)
                    loss = criterion(logits, labels)

                val_loss += loss.item()

                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()

                tp += ((preds == 1.0) & (labels == 1.0)).sum().item()
                fp += ((preds == 1.0) & (labels == 0.0)).sum().item()
                fn += ((preds == 0.0) & (labels == 1.0)).sum().item()
                tn += ((preds == 0.0) & (labels == 0.0)).sum().item()

        avg_val_loss = val_loss / len(val_loader)

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)
        accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

        print(f"\nEpoch {epoch} Results Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}  |  Val Loss: {avg_val_loss:.4f}")
        print(f"  Precision:  {precision:.4f}  |  Recall:   {recall:.4f}")
        print(f"  F1-Score:   {f1:.4f}  |  Accuracy: {accuracy*100:.2f}%")

        # Record metrics history
        history["epochs"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["f1"].append(f1)
        history["precision"].append(precision)
        history["recall"].append(recall)
        history["accuracy"].append(accuracy)

        # Save training curves plot after each epoch
        save_training_plots(history, save_path="training_metrics.png")

        # Determine current training phase for checkpoint metadata
        current_phase = 2 if epoch > args.freeze_epochs else 1

        ckpt_dir = Path("weights/checkpoints") if Path("weights/checkpoints").exists() else Path(".")
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if f1 > best_f1:
            best_f1 = f1
            patience_counter = 0
            torch.save(model.state_dict(), str(ckpt_dir / "best_person_classifier.pt"))
            torch.save(model.state_dict(), "best_person_classifier.pt")
            print(f"  [SAVED] New best F1-Score model saved to '{ckpt_dir / 'best_person_classifier.pt'}'")
            # Full checkpoint for true resume
            full_best_ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_f1": best_f1,
                "patience_counter": patience_counter,
                "phase": current_phase,
                "history": history,
            }
            torch.save(full_best_ckpt, str(ckpt_dir / "best_checkpoint.pt"))
            torch.save(full_best_ckpt, "best_checkpoint.pt")
            print(f"  [SAVED] Full best checkpoint saved to '{ckpt_dir / 'best_checkpoint.pt'}'")
        else:
            patience_counter += 1
            print(f"  Early stopping counter: {patience_counter}/{args.patience}")

        torch.save(model.state_dict(), str(ckpt_dir / "last_person_classifier.pt"))
        torch.save(model.state_dict(), "last_person_classifier.pt")
        # Full last checkpoint (always overwritten — use this to resume latest epoch)
        full_last_ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_f1": best_f1,
            "patience_counter": patience_counter,
            "phase": current_phase,
            "history": history,
        }
        torch.save(full_last_ckpt, str(ckpt_dir / "last_checkpoint.pt"))
        torch.save(full_last_ckpt, "last_checkpoint.pt")
        print("-" * 60)

        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered after {epoch} epochs. No improvement in val F1-Score for {args.patience} epochs.")
            break

    print("\nTraining completed successfully!")
    print(f"Best Validation F1-Score: {best_f1:.4f}")
    metrics_path = Path("results/metrics/training_metrics.png") if Path("results/metrics").exists() else Path("training_metrics.png")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    save_training_plots(history, save_path=str(metrics_path))

if __name__ == "__main__":
    default_data_yaml = "data/data.yaml" if os.path.exists("data/data.yaml") else "data.yaml"
    parser = argparse.ArgumentParser(description="Person Classifier Training Script")
    parser.add_argument("--data", type=str, default=default_data_yaml,
                         help="Path to dataset data.yaml file")
    parser.add_argument("--epochs", type=int, default=20,
                         help="Total number of training epochs")
    parser.add_argument("--freeze-epochs", type=int, default=8,
                         help="Number of epochs to train with backbone frozen (head only)")
    parser.add_argument("--unfreeze-n", type=int, default=20,
                         help="Number of backbone parameter tensors to unfreeze after freeze-epochs")
    parser.add_argument("--batch-size", type=int, default=32,
                         help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-4,
                         help="Learning rate for head-only phase (phase 2 uses lr * 0.1)")
    parser.add_argument("--pos-weight-cap", type=float, default=10.0,
                         help="Maximum allowed pos_weight, to avoid instability from extreme imbalance")
    parser.add_argument("--patience", type=int, default=4,
                         help="Patience epochs for early stopping (based on val F1-score)")
    parser.add_argument("--resume", type=str, default=None,
                         help="Path to a full checkpoint .pt (e.g. last_checkpoint.pt) to truly resume training "
                              "(restores epoch, optimizer, scheduler, scaler, best_f1)")
    parser.add_argument("--resume-weights", type=str, default=None,
                         help="Path to a weights-only .pt (e.g. best_person_classifier_epoch8.pt) for a warm-start "
                              "(loads model weights, fresh optimizer, starts from epoch 1)")

    args = parser.parse_args()

    if not os.path.exists(args.data):
        alternative_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "data.yaml")
        if os.path.exists(alternative_path):
            args.data = alternative_path
        else:
            print(f"Error: Dataset configuration file not found at '{args.data}'")
            sys.exit(1)

    train(args)