"""
Training Pipeline for Raven_v5 (Anchor-Free Multi-Scale YOLO Detector)
----------------------------------------------------------------------
Architecture:
  - Backbone : EfficientNet-Lite0 (2,958,848 params, warm-startable from Raven_v2.pt / Raven_v4.pt)
  - Neck     : Lightweight Bi-Directional FPN-PAN (P3/8, P4/16, P5/32)
  - Head     : Decoupled Anchor-Free YOLO Head predicting [x1, y1, x2, y2] + person logit
  - Total    : 5,294,223 parameters (~4.9x smaller than YOLOv8m)

Key Features:
  - Task-Aligned Label Assignment (TAL) + Complete IoU (CIoU) + Quality Focal BCE Loss
  - Optimizers: Muon (MomentUm Orthogonalized by Newton-Schulz) with AdamW fallback, or AdamW
  - Two-Phase Optimization: Phase 1 (Frozen Backbone) -> Phase 2 (Fine-tuning)
  - Fast multi-threaded YOLO bounding-box label caching
  - Evaluates both Box Detection (mAP@0.50, Box P/R/F1, Mean IoU) & Frame Presence (Acc/F1)
  - Exports production weights to weights/Raven_v5.pt and metrics to results/metrics/

Usage:
  python train_raven_v5.py --data data/data.yaml --epochs 30 --freeze-epochs 10 --batch-size 48 --optimizer muon
"""

import os
import sys
import math
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

repo_root = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from models.raven_v5 import RavenV5Detector


# ==============================================================================
# Muon Optimizer Implementation (Newton-Schulz Momentum Orthogonalization)
# ==============================================================================
@torch.no_grad()
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """
    Orthogonalizes matrix G using a 5th-order Newton-Schulz iteration (Keller Jordan).
    G: 2D matrix (or flattened 4D conv filter tensor).
    """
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
    """
    Muon (MomentUm Orthogonalized by Newton-Schulz) Optimizer.
    - Applies Newton-Schulz orthogonalization to matrix weights (2D Linear & 4D Conv filters).
    - Applies AdamW updates to 1D parameters (biases, BatchNorm weights/biases).
    - Fully compatible with PyTorch lr_schedulers (e.g. CosineAnnealingLR) and GradScaler (AMP).
    """
    def __init__(self, model_params, muon_lr=0.01, adamw_lr=1e-4, momentum=0.95,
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


# ==============================================================================
# Detection Dataset Definition
# ==============================================================================
def _parse_single_yolo_label(args):
    img_path, lbl_dir, existing_lbls = args
    txt_name = f"{img_path.stem}.txt"
    boxes = []
    if txt_name in existing_lbls:
        lbl_path = lbl_dir / txt_name
        if os.path.getsize(lbl_path) > 0:
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5 and int(parts[0]) == 0:
                        cx, cy, w, h = map(float, parts[1:5])
                        x1 = max(0.0, cx - w / 2.0)
                        y1 = max(0.0, cy - h / 2.0)
                        x2 = min(1.0, cx + w / 2.0)
                        y2 = min(1.0, cy + h / 2.0)
                        if x2 > x1 and y2 > y1:
                            boxes.append([x1, y1, x2, y2])
    if boxes:
        return torch.tensor(boxes, dtype=torch.float32)
    return torch.zeros((0, 4), dtype=torch.float32)


class PersonDetectionDataset(Dataset):
    """
    Loads images and ALL YOLO person bounding boxes ([x1, y1, x2, y2] normalized in [0, 1]).
    Empty label files (mined negatives) yield [0, 4] box tensors.
    """
    def __init__(self, img_dir, lbl_dir, img_size=320, is_train=True, multiplier=1):
        self.img_dir = Path(img_dir)
        self.lbl_dir = Path(lbl_dir)
        self.img_size = img_size
        self.is_train = is_train
        self.multiplier = max(1, int(multiplier))

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.img_dir}")

        valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        cache_file = self.lbl_dir / f"{self.img_dir.name}_det_labels_cache.pt"
        disk_img_count = sum(
            1 for entry in os.scandir(self.img_dir)
            if entry.is_file() and os.path.splitext(entry.name)[1].lower() in valid_extensions
        )

        loaded = False
        if cache_file.exists():
            try:
                cached = torch.load(cache_file, weights_only=False)
                if len(cached["img_files"]) == disk_img_count:
                    self.img_files = cached["img_files"]
                    self.boxes = cached["boxes"]
                    print(f"  [Cache Loaded] Loaded {len(self.boxes):,} detection label sets from {cache_file.name}")
                    loaded = True
                else:
                    print(f"  [Cache Stale] Disk has {disk_img_count:,} images vs {len(cached['img_files']):,} cached. Re-indexing...")
            except Exception:
                pass

        if not loaded:
            self.img_files = sorted([
                f for f in self.img_dir.iterdir() if f.suffix.lower() in valid_extensions
            ])
            existing_lbls = set(os.listdir(self.lbl_dir))
            tasks = [(p, self.lbl_dir, existing_lbls) for p in self.img_files]
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.boxes = list(tqdm(
                    pool.map(_parse_single_yolo_label, tasks, chunksize=128),
                    total=len(tasks),
                    desc=f"Indexing {self.img_dir.name} boxes",
                    leave=False,
                ))
            try:
                torch.save({"img_files": self.img_files, "boxes": self.boxes}, cache_file)
                print(f"  [Cache Saved] Saved detection box cache to {cache_file.name}")
            except Exception:
                pass

        self.color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2) if is_train else None
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def __len__(self):
        return len(self.img_files) * self.multiplier

    def dataset_stats(self):
        pos_imgs = sum(1 for b in self.boxes if len(b) > 0) * self.multiplier
        neg_imgs = len(self) - pos_imgs
        total_boxes = sum(len(b) for b in self.boxes) * self.multiplier
        return pos_imgs, neg_imgs, total_boxes

    def __getitem__(self, idx):
        actual_idx = idx % len(self.img_files)
        img_path = self.img_files[actual_idx]
        img = Image.open(img_path).convert("RGB")
        boxes = self.boxes[actual_idx].clone()

        img = TF.resize(img, [self.img_size, self.img_size])

        if self.is_train:
            if torch.rand(1).item() < 0.5:
                img = TF.hflip(img)
                if boxes.numel() > 0:
                    x1 = 1.0 - boxes[:, 2]
                    x2 = 1.0 - boxes[:, 0]
                    boxes[:, 0] = x1
                    boxes[:, 2] = x2
            if self.color_jitter is not None:
                img = self.color_jitter(img)

        tensor = TF.to_tensor(img)
        tensor = TF.normalize(tensor, mean=self.mean, std=self.std)
        return tensor, boxes


def detection_collate_fn(batch):
    imgs, box_lists = zip(*batch)
    imgs = torch.stack(imgs, dim=0)
    max_boxes = max(len(b) for b in box_lists)
    B = len(box_lists)
    gt_boxes = torch.zeros((B, max_boxes, 4), dtype=torch.float32)
    gt_mask = torch.zeros((B, max_boxes), dtype=torch.bool)
    for i, b in enumerate(box_lists):
        if len(b) > 0:
            gt_boxes[i, :len(b)] = b
            gt_mask[i, :len(b)] = True
    return imgs, gt_boxes, gt_mask


# ==============================================================================
# Box Geometry, CIoU & Task-Aligned Detection Loss
# ==============================================================================
def bbox_iou_pairwise(boxes1, boxes2, ciou=False, eps=1e-7):
    b1 = boxes1.unsqueeze(-2)
    b2 = boxes2.unsqueeze(-3)

    b1_x1, b1_y1, b1_x2, b1_y2 = b1.unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = b2.unbind(-1)

    inter_w = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp(min=0.0)
    inter_h = (torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1)).clamp(min=0.0)
    inter = inter_w * inter_h

    w1 = (b1_x2 - b1_x1).clamp(min=eps)
    h1 = (b1_y2 - b1_y1).clamp(min=eps)
    w2 = (b2_x2 - b2_x1).clamp(min=eps)
    h2 = (b2_y2 - b2_y1).clamp(min=eps)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    if not ciou:
        return iou

    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) / 4.0

    v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + (1.0 + eps))
    return iou - (rho2 / c2 + v * alpha)


def bbox_ciou_aligned(pred_boxes, target_boxes, eps=1e-7):
    px1, py1, px2, py2 = pred_boxes.unbind(-1)
    gx1, gy1, gx2, gy2 = target_boxes.unbind(-1)

    inter_w = (torch.minimum(px2, gx2) - torch.maximum(px1, gx1)).clamp(min=0.0)
    inter_h = (torch.minimum(py2, gy2) - torch.maximum(py1, gy1)).clamp(min=0.0)
    inter = inter_w * inter_h

    pw = (px2 - px1).clamp(min=eps)
    ph = (py2 - py1).clamp(min=eps)
    gw = (gx2 - gx1).clamp(min=eps)
    gh = (gy2 - gy1).clamp(min=eps)
    union = pw * ph + gw * gh - inter + eps
    iou = inter / union

    cw = torch.maximum(px2, gx2) - torch.minimum(px1, gx1)
    ch = torch.maximum(py2, gy2) - torch.minimum(py1, gy1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = ((gx1 + gx2 - px1 - px2).pow(2) + (gy1 + gy2 - py1 - py2).pow(2)) / 4.0

    v = (4.0 / (math.pi ** 2)) * (torch.atan(gw / gh) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + (1.0 + eps))
    return iou - (rho2 / c2 + v * alpha)


class RavenYOLOLoss(nn.Module):
    """
    Task-Aligned Anchor-Free YOLO Loss:
      - Dynamic top-k Task-Aligned Assigner (YOLOv8-style)
      - Quality-Focal BCE Loss for object/person confidence
      - Complete IoU (CIoU) + Smooth L1 LTRB Loss for box coordinates
    """
    def __init__(self, topk=10, box_weight=7.5, cls_weight=1.0, ltrb_weight=0.25):
        super().__init__()
        self.topk = topk
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.ltrb_weight = ltrb_weight

    def forward(self, outputs, gt_boxes, gt_mask):
        cls_logits = outputs["cls_logits"].squeeze(-1).float()
        pred_boxes = outputs["pred_boxes"].float()
        pred_ltrb = outputs["pred_ltrb"].float()
        anc_pts = outputs["anc_points"].float()
        anc_strides = outputs["anc_strides"].float()

        B, N = cls_logits.shape
        M = gt_boxes.shape[1]

        if M == 0 or gt_mask.sum() == 0:
            target_scores = torch.zeros((B, N), device=cls_logits.device, dtype=torch.float32)
            probs = torch.sigmoid(cls_logits).detach()
            bce = F.binary_cross_entropy_with_logits(cls_logits, target_scores, reduction="none")
            focal_mod = probs.pow(2.0)
            loss_cls = (bce * focal_mod).sum()
            loss_box = pred_boxes.sum() * 0.0
            return self.cls_weight * loss_cls + loss_box, {
                "loss_cls": loss_cls.item(),
                "loss_box": 0.0,
            }

        with torch.no_grad():
            gt_boxes_f = gt_boxes.float()
            pred_scores = torch.sigmoid(cls_logits).detach()

            ax = anc_pts[:, 0].view(1, 1, N)
            ay = anc_pts[:, 1].view(1, 1, N)
            gx1, gy1, gx2, gy2 = gt_boxes_f.unsqueeze(2).unbind(-1)

            in_box = (ax > gx1) & (ax < gx2) & (ay > gy1) & (ay < gy2)

            gt_cx = (gx1 + gx2) * 0.5
            gt_cy = (gy1 + gy2) * 0.5
            dist2 = (ax - gt_cx).pow(2) + (ay - gt_cy).pow(2)
            closest_idx = dist2.argmin(dim=-1, keepdim=True)
            has_in = in_box.any(dim=-1, keepdim=True)
            fallback_mask = torch.zeros_like(in_box).scatter_(-1, closest_idx, True)
            in_box = torch.where(has_in, in_box, fallback_mask)
            valid_candidates = in_box & gt_mask.unsqueeze(-1)

            ious = bbox_iou_pairwise(gt_boxes_f, pred_boxes.detach(), ciou=False)
            align_metric = (pred_scores.unsqueeze(1).clamp(min=1e-6) ** 0.5) * (ious.clamp(min=1e-6) ** 6.0)
            align_metric = align_metric * valid_candidates

            k = min(self.topk, N)
            _, topk_idxs = torch.topk(align_metric, k, dim=-1)
            mask_pos = torch.zeros_like(align_metric, dtype=torch.bool).scatter_(-1, topk_idxs, True)
            mask_pos = mask_pos & valid_candidates

            fg_count = mask_pos.sum(dim=1)
            if (fg_count > 1).any():
                max_iou_gt = (ious * mask_pos).argmax(dim=1)
                dedup = torch.zeros_like(mask_pos).scatter_(1, max_iou_gt.unsqueeze(1), True)
                mask_pos = torch.where((fg_count > 1).unsqueeze(1), dedup, mask_pos)

            fg_mask = mask_pos.any(dim=1)
            target_gt_idx = mask_pos.float().argmax(dim=1)

            max_iou_gt = (ious * mask_pos).amax(dim=-1, keepdim=True).clamp(min=1e-6)
            max_align_gt = (align_metric * mask_pos).amax(dim=-1, keepdim=True).clamp(min=1e-6)
            norm_align = align_metric * max_iou_gt / max_align_gt
            target_scores = (norm_align * mask_pos).amax(dim=1).clamp(0.0, 1.0)

        probs = torch.sigmoid(cls_logits).detach()
        bce = F.binary_cross_entropy_with_logits(cls_logits, target_scores, reduction="none")
        focal_mod = torch.abs(target_scores - probs).pow(2.0)
        norm_factor = target_scores.sum().clamp(min=1.0)
        loss_cls = (bce * focal_mod).sum() / norm_factor

        if fg_mask.any():
            batch_idx = torch.arange(B, device=cls_logits.device).unsqueeze(1).expand(B, N)
            pos_b = batch_idx[fg_mask]
            pos_gt_i = target_gt_idx[fg_mask]

            assigned_gt = gt_boxes_f[pos_b, pos_gt_i]
            pos_pred_boxes = pred_boxes[fg_mask]
            pos_weights = target_scores[fg_mask].clamp(min=0.05)
            w_sum = pos_weights.sum().clamp(min=1e-6)

            ciou_vals = bbox_ciou_aligned(pos_pred_boxes, assigned_gt)
            loss_ciou = ((1.0 - ciou_vals) * pos_weights).sum() / w_sum

            anc_xy_pos = anc_pts.unsqueeze(0).expand(B, N, 2)[fg_mask]
            anc_st_pos = anc_strides.unsqueeze(0).expand(B, N, 2)[fg_mask]
            target_lt = (anc_xy_pos - assigned_gt[:, :2]) / anc_st_pos
            target_rb = (assigned_gt[:, 2:] - anc_xy_pos) / anc_st_pos
            target_ltrb = torch.cat([target_lt, target_rb], dim=-1).clamp(min=0.0)
            pos_pred_ltrb = pred_ltrb[fg_mask]
            loss_l1 = (F.smooth_l1_loss(pos_pred_ltrb, target_ltrb, reduction="none").mean(dim=-1) * pos_weights).sum() / w_sum

            loss_box = self.box_weight * loss_ciou + self.ltrb_weight * loss_l1
        else:
            loss_box = pred_boxes.sum() * 0.0

        total_loss = self.cls_weight * loss_cls + loss_box
        return total_loss, {
            "loss_cls": loss_cls.item(),
            "loss_box": loss_box.item(),
        }


# ==============================================================================
# Helper functions for Parsing data.yaml & Computing mAP@0.50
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


def compute_ap50(all_preds, all_gts, eval_conf=0.25, iou_thresh=0.50):
    flat_preds = []
    total_gt = 0
    matched_gt_flags = []

    frame_tp = frame_fp = frame_fn = frame_tn = 0
    box_tp_eval = box_fp_eval = 0
    iou_sum = 0.0
    iou_count = 0

    for img_idx, (pred, gt) in enumerate(zip(all_preds, all_gts)):
        n_gt = len(gt)
        total_gt += n_gt
        matched_gt_flags.append(torch.zeros(n_gt, dtype=torch.bool))

        p_boxes = pred["boxes"].cpu()
        p_scores = pred["scores"].cpu()

        pred_present = bool((p_scores >= eval_conf).any().item()) if len(p_scores) > 0 else False
        gt_present = n_gt > 0
        if pred_present and gt_present:
            frame_tp += 1
        elif pred_present and not gt_present:
            frame_fp += 1
        elif not pred_present and gt_present:
            frame_fn += 1
        else:
            frame_tn += 1

        for b, s in zip(p_boxes, p_scores):
            flat_preds.append((float(s.item()), img_idx, b))

    flat_preds.sort(key=lambda x: x[0], reverse=True)
    tp_curve = torch.zeros(len(flat_preds), dtype=torch.float32)
    fp_curve = torch.zeros(len(flat_preds), dtype=torch.float32)

    for idx, (score, img_idx, pbox) in enumerate(flat_preds):
        gt = all_gts[img_idx]
        if len(gt) == 0:
            fp_curve[idx] = 1.0
            if score >= eval_conf:
                box_fp_eval += 1
            continue

        ious = bbox_iou_pairwise(pbox.unsqueeze(0), gt, ciou=False).squeeze(0)
        best_iou, best_j = ious.max(dim=0)
        best_iou_val = float(best_iou.item())
        j = int(best_j.item())

        if best_iou_val >= iou_thresh and not matched_gt_flags[img_idx][j]:
            matched_gt_flags[img_idx][j] = True
            tp_curve[idx] = 1.0
            if score >= eval_conf:
                box_tp_eval += 1
                iou_sum += best_iou_val
                iou_count += 1
        else:
            fp_curve[idx] = 1.0
            if score >= eval_conf:
                box_fp_eval += 1

    if total_gt == 0 or len(flat_preds) == 0:
        ap50 = 0.0
    else:
        tp_cum = torch.cumsum(tp_curve, dim=0)
        fp_cum = torch.cumsum(fp_curve, dim=0)
        recalls = tp_cum / (total_gt + 1e-7)
        precisions = tp_cum / (tp_cum + fp_cum + 1e-7)

        mrec = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
        mpre = torch.cat([torch.tensor([1.0]), precisions, torch.tensor([0.0])])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = torch.maximum(mpre[i], mpre[i + 1])
        idx_change = torch.where(mrec[1:] != mrec[:-1])[0]
        ap50 = float(((mrec[idx_change + 1] - mrec[idx_change]) * mpre[idx_change + 1]).sum().item())

    eps = 1e-7
    box_prec = box_tp_eval / (box_tp_eval + box_fp_eval + eps)
    box_rec = box_tp_eval / (total_gt + eps)
    box_f1 = 2.0 * box_prec * box_rec / (box_prec + box_rec + eps)
    mean_iou = iou_sum / max(iou_count, 1)

    frame_acc = (frame_tp + frame_tn) / (frame_tp + frame_tn + frame_fp + frame_fn + eps)
    frame_prec = frame_tp / (frame_tp + frame_fp + eps)
    frame_rec = frame_tp / (frame_tp + frame_fn + eps)
    frame_f1 = 2.0 * frame_prec * frame_rec / (frame_prec + frame_rec + eps)

    return {
        "map50": ap50,
        "box_prec": box_prec,
        "box_rec": box_rec,
        "box_f1": box_f1,
        "mean_iou": mean_iou,
        "frame_acc": frame_acc,
        "frame_f1": frame_f1,
        "frame_counts": (frame_tp, frame_fp, frame_fn, frame_tn),
    }


# ==============================================================================
# Training / Validation Loops
# ==============================================================================
def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    running_cls = 0.0
    running_box = 0.0

    pbar = tqdm(dataloader, desc="Training Batch", leave=False)
    for imgs, gt_boxes, gt_mask in pbar:
        imgs = imgs.to(device, non_blocking=True)
        gt_boxes = gt_boxes.to(device, non_blocking=True)
        gt_mask = gt_mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        device_type = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=(device.type == "cuda")):
            outputs = model(imgs)
            loss, parts = criterion(outputs, gt_boxes, gt_mask)

        if device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        bs = imgs.size(0)
        running_loss += loss.item() * bs
        running_cls += parts["loss_cls"] * bs
        running_box += parts["loss_box"] * bs
        pbar.set_postfix({
            "loss": f"{loss.item():.3f}",
            "cls": f"{parts['loss_cls']:.3f}",
            "box": f"{parts['loss_box']:.3f}",
        })

    n = len(dataloader.dataset)
    return running_loss / n, running_cls / n, running_box / n


@torch.no_grad()
def validate(model, dataloader, criterion, device, eval_conf=0.25, iou_thresh=0.45):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_gts = []

    for imgs, gt_boxes, gt_mask in tqdm(dataloader, desc="Validating Batch", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        gt_boxes_dev = gt_boxes.to(device, non_blocking=True)
        gt_mask_dev = gt_mask.to(device, non_blocking=True)

        device_type = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=(device.type == "cuda")):
            outputs = model(imgs)
            loss, _ = criterion(outputs, gt_boxes_dev, gt_mask_dev)

        running_loss += loss.item() * imgs.size(0)

        preds = model.predict(imgs, conf_thresh=0.05, iou_thresh=iou_thresh, max_det=100)
        all_preds.extend(preds)
        for i in range(imgs.size(0)):
            all_gts.append(gt_boxes[i][gt_mask[i]].cpu())

    val_loss = running_loss / len(dataloader.dataset)
    metrics = compute_ap50(all_preds, all_gts, eval_conf=eval_conf, iou_thresh=0.50)
    return val_loss, metrics


def save_training_plots(history, save_path="results/metrics/training_metrics_v5.png"):
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    epochs = history["epochs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    ax1.plot(epochs, history["val_loss"], label="Val Loss", marker="s")
    ax1.set_title("Raven_v5 Detector: Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    ax2.plot(epochs, history["map50"], label="mAP@0.50", marker="o", color="green")
    ax2.plot(epochs, history["box_f1"], label="Box F1", linestyle="--", color="purple")
    ax2.plot(epochs, history["frame_acc"], label="Frame Acc", linestyle=":", color="gray")
    ax2.set_title("Raven_v5 Detector: Detection & Presence Metrics")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim([0.0, 1.05])
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(str(out_file), dpi=300)
    plt.close()
    print(f" [SAVED] Training metrics plot saved to: {out_file}")


# ==============================================================================
# Main Execution
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Train Raven_v5 Anchor-Free YOLO Detector")
    parser.add_argument("--data", type=str, default="data/data.yaml", help="Path to data.yaml dataset config")
    parser.add_argument("--warm-start", type=str, default="weights/Raven_v2.pt", help="Path to Raven_v2/v4 weights to warm-start backbone")
    parser.add_argument("--no-warm-start", action="store_true", help="Start backbone from standard ImageNet weights")
    parser.add_argument("--img-size", type=int, default=320, help="Square input resolution (default: 320)")
    parser.add_argument("--epochs", type=int, default=30, help="Total epochs to train (default: 30)")
    parser.add_argument("--freeze-epochs", type=int, default=10, help="Epochs to train with backbone frozen (Phase 1, default: 10)")
    parser.add_argument("--unfreeze-n", type=int, default=40, help="Number of backbone parameter tensors to unfreeze in Phase 2")
    parser.add_argument("--batch-size", type=int, default=48, help="Batch size for training (default: 48)")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of CPU DataLoader workers")
    parser.add_argument("--optimizer", type=str, default="muon", choices=["muon", "adamw"], help="Optimizer: muon or adamw (default: muon)")
    parser.add_argument("--muon-lr", type=float, default=0.01, help="Learning rate for Muon matrix parameter updates (default: 0.01)")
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

    print("=" * 72)
    print("  RAVEN_v5 YOLO DETECTOR TRAINING PIPELINE")
    print("  Architecture     : EfficientNet-Lite0 + BiFPN-PAN + Anchor-Free YOLO Head")
    print(f"  Input Resolution : {args.img_size}x{args.img_size} (Strides: 8, 16, 32)")
    print(f"  Dataset Config   : {yaml_path}")
    print(f"  Optimizer        : {args.optimizer.upper()} (Muon LR: {args.muon_lr}, AdamW LR: {args.lr})")
    print(f"  Total Epochs     : {args.epochs} (Phase 1: {args.freeze_epochs} epochs, Phase 2: {args.epochs - args.freeze_epochs} epochs)")
    print(f"  Batch Size       : {args.batch_size}")
    print(f"  Data Multiplier  : {args.data_multiplier}x")
    print("=" * 72 + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Compute Device: {device}")

    train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir = parse_data_yaml(yaml_path)

    print("Loading Train Detection Dataset...")
    train_dataset = PersonDetectionDataset(
        train_img_dir, train_lbl_dir, img_size=args.img_size, is_train=True, multiplier=args.data_multiplier
    )
    tr_pos, tr_neg, tr_boxes = train_dataset.dataset_stats()
    print(f"  Train: {len(train_dataset):,} images (Person: {tr_pos:,} | No Person: {tr_neg:,} | Total Boxes: {tr_boxes:,})")

    print("Loading Validation Detection Dataset...")
    val_dataset = PersonDetectionDataset(
        val_img_dir, val_lbl_dir, img_size=args.img_size, is_train=False, multiplier=1
    )
    val_pos, val_neg, val_boxes = val_dataset.dataset_stats()
    print(f"  Val:   {len(val_dataset):,} images (Person: {val_pos:,} | No Person: {val_neg:,} | Total Boxes: {val_boxes:,})\n")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=detection_collate_fn,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=detection_collate_fn,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=(device.type == "cuda"),
    )

    model = RavenV5Detector(pretrained=True, freeze_backbone=True, neck_ch=128, head_ch=128)

    warm_start_path = Path(args.warm_start)
    if not warm_start_path.exists():
        for fb in [Path("weights/Raven_v4.pt"), Path("weights/Raven_v2.pt")]:
            if fb.exists():
                warm_start_path = fb
                break

    if not args.no_warm_start and warm_start_path.exists():
        model.load_backbone_from_v2(str(warm_start_path))
    elif not args.no_warm_start:
        print(f" [Notice] Warm start checkpoint '{args.warm_start}' not found. Starting from ImageNet pretrained backbone.")

    model.to(device)

    tot_params = sum(p.numel() for p in model.parameters())
    bb_params = sum(p.numel() for p in model.backbone.parameters())
    print(f"Backbone Parameters : {bb_params:,}")
    print(f"Neck + YOLO Head    : {tot_params - bb_params:,}")
    print(f"Total Parameters    : {tot_params:,} (~4.9x smaller than YOLOv8m)\n")

    criterion = RavenYOLOLoss(topk=10, box_weight=7.5, cls_weight=1.0, ltrb_weight=0.25)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    def build_optimizer(m, muon_lr, adamw_lr):
        if args.optimizer.lower() == "muon":
            return MuonOptimizer(m.parameters(), muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=1e-4)
        return torch.optim.AdamW(filter(lambda p: p.requires_grad, m.parameters()), lr=adamw_lr, weight_decay=1e-4)

    optimizer = build_optimizer(model, muon_lr=args.muon_lr, adamw_lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.freeze_epochs))

    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "map50": [],
        "box_f1": [],
        "frame_acc": [],
    }

    best_map50 = -1.0
    patience_counter = 0
    current_phase = 1

    ckpt_dir = Path("weights/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    print("-" * 72)
    print(f"PHASE 1: Training Neck + YOLO Head with Backbone Frozen (Epochs 1 to {args.freeze_epochs})")
    print("-" * 72)

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            current_phase = 2
            print("\n" + "=" * 72)
            print(f"PHASE 2: Fine-Tuning Top {args.unfreeze_n} Backbone Layers + YOLO Head (Epochs {epoch} to {args.epochs})")
            print("=" * 72)

            model.unfreeze_last_n_blocks(n=args.unfreeze_n)
            optimizer = build_optimizer(model, muon_lr=args.muon_lr * 0.1, adamw_lr=args.lr * 0.1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - args.freeze_epochs)
            )

        lr_info = ", ".join([f"{g.get('lr', 0.0):.2e}" for g in optimizer.param_groups])
        print(f"\nEpoch [{epoch}/{args.epochs}] (Phase {current_phase}) | LR(s): {lr_info}")

        train_loss, train_cls, train_box = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, m = validate(model, val_loader, criterion, device, eval_conf=0.25, iou_thresh=0.45)
        scheduler.step()

        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["map50"].append(m["map50"])
        history["box_f1"].append(m["box_f1"])
        history["frame_acc"].append(m["frame_acc"])

        tp, fp, fn, tn = m["frame_counts"]
        print(f"  Train Loss   : {train_loss:.4f} (cls: {train_cls:.4f} | box: {train_box:.4f}) | Val Loss: {val_loss:.4f}")
        print(f"  Detection    : mAP@0.50: {m['map50']:.4f} | Box P: {m['box_prec']:.4f} | Box R: {m['box_rec']:.4f} | Box F1: {m['box_f1']:.4f} | Mean IoU: {m['mean_iou']:.4f}")
        print(f"  Frame Status : Acc: {m['frame_acc']*100:.2f}% | Presence F1: {m['frame_f1']:.4f} | TP: {tp:,} | TN: {tn:,} | FP: {fp:,} | FN: {fn:,}")

        if m["map50"] > best_map50:
            best_map50 = m["map50"]
            patience_counter = 0
            print(f"  >>> [NEW BEST] Validation mAP@0.50 improved to {best_map50:.4f}! Saving Raven_v5 weights...")

            torch.save(model.state_dict(), str(weights_dir / "Raven_v5.pt"))

            full_ckpt = {
                "epoch": epoch,
                "img_size": args.img_size,
                "model_type": "RavenV5Detector",
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_map50": best_map50,
                "phase": current_phase,
                "history": history,
            }
            torch.save(full_ckpt, str(ckpt_dir / "best_checkpoint_v5.pt"))
        else:
            patience_counter += 1
            print(f"  Early stopping counter: {patience_counter}/{args.patience}")

        torch.save({
            "epoch": epoch,
            "img_size": args.img_size,
            "model_type": "RavenV5Detector",
            "model_state_dict": model.state_dict(),
            "best_map50": best_map50,
            "history": history,
        }, str(ckpt_dir / "last_checkpoint_v5.pt"))

        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered after {epoch} epochs.")
            break

    print("\n" + "=" * 72)
    print("  TRAINING COMPLETE!")
    print(f"  Best Validation mAP@0.50 : {best_map50:.4f}")
    print("  Production Model         : weights/Raven_v5.pt")
    print("=" * 72)

    save_training_plots(history, save_path="results/metrics/training_metrics_v5.png")


if __name__ == "__main__":
    main()
