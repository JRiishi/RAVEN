"""
Head-to-Head Benchmark: Raven_v5 vs YOLOv8m (Same Dataset, Exact Metrics)
--------------------------------------------------------------------------
1. Detection & Presence Accuracy on the same 4,919 COCO val2017 images:
   - mAP@0.50, Box Precision, Box Recall, Box F1, Mean IoU
   - Frame-Level Presence Accuracy, Presence F1, TP / TN / FP / FN
2. Individual CPU Utilization & Response Time Benchmark (4 threads, real images):
   - Mean/Median/P95 Latency (ms), FPS, Process CPU %, and RAM RSS
"""

import os
import sys
import time
import json
import threading
from pathlib import Path
import yaml
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from models.raven_v5 import RavenV5Detector
from train_raven_v5 import PersonDetectionDataset, detection_collate_fn, compute_ap50


class CPUMonitor:
    def __init__(self, interval=0.02):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.proc = psutil.Process()

    def _loop(self):
        self.proc.cpu_percent(interval=None)
        n_cpus = psutil.cpu_count() or 1
        while not self._stop.is_set():
            time.sleep(self.interval)
            try:
                raw = self.proc.cpu_percent(interval=None)
                self.samples.append(raw / n_cpus)
            except Exception:
                pass

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        if not self.samples:
            return 0.0, 0.0
        return float(np.mean(self.samples)), float(np.max(self.samples))


def eval_accuracy_comparison(raven_ckpt_path, yolo_weights_path, data_yaml="data/data.yaml", conf=0.25, iou=0.45):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base_path = Path(cfg["path"])
    val_img_dir = base_path / cfg["val"]
    val_lbl_dir = base_path / "labels" / "val"

    ckpt = torch.load(raven_ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    img_size = ckpt.get("img_size", 480) if isinstance(ckpt, dict) else 480

    val_ds = PersonDetectionDataset(val_img_dir, val_lbl_dir, img_size=img_size, is_train=False, multiplier=1)
    loader = DataLoader(
        val_ds,
        batch_size=32,
        shuffle=False,
        collate_fn=detection_collate_fn,
        num_workers=4,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
    )

    # 1. Evaluate Raven_v5
    print(f"\n[1/2] Evaluating Raven_v5 ({img_size}x{img_size}) on {len(val_ds):,} images ({device})...")
    raven = RavenV5Detector(pretrained=False, freeze_backbone=False).to(device)
    raven.load_state_dict(state)
    raven.eval()

    raven_preds, all_gts = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for imgs, gt_boxes, gt_mask in tqdm(loader, desc="Raven_v5 Val", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                preds = raven.predict(imgs, conf_thresh=0.05, iou_thresh=iou, max_det=100)
            raven_preds.extend(preds)
            for i in range(imgs.size(0)):
                all_gts.append(gt_boxes[i][gt_mask[i]].cpu())
    raven_gpu_time = time.perf_counter() - t0
    raven_metrics = compute_ap50(raven_preds, all_gts, eval_conf=conf, iou_thresh=0.50)
    raven_metrics["gpu_total_s"] = raven_gpu_time
    raven_metrics["gpu_fps"] = len(val_ds) / raven_gpu_time

    # 2. Evaluate YOLOv8m on exact same images & img_size
    print(f"[2/2] Evaluating YOLOv8m ({img_size}x{img_size}) on {len(val_ds):,} images ({device})...")
    yolo = YOLO(yolo_weights_path)
    img_paths = [str(p) for p in val_ds.img_files]

    yolo_preds = []
    batch_sz = 32
    t1 = time.perf_counter()
    for start in tqdm(range(0, len(img_paths), batch_sz), desc="YOLOv8m Val", leave=False):
        chunk = img_paths[start:start + batch_sz]
        results = yolo.predict(
            source=chunk,
            imgsz=img_size,
            conf=0.05,
            iou=iou,
            classes=[0],
            verbose=False,
            device=0 if device.type == "cuda" else "cpu",
        )
        for r in results:
            if r.boxes is not None and len(r.boxes) > 0:
                boxes = r.boxes.xyxyn.detach().cpu().float()
                scores = r.boxes.conf.detach().cpu().float()
            else:
                boxes = torch.zeros((0, 4), dtype=torch.float32)
                scores = torch.zeros((0,), dtype=torch.float32)
            yolo_preds.append({"boxes": boxes, "scores": scores})
    yolo_gpu_time = time.perf_counter() - t1

    yolo_metrics = compute_ap50(yolo_preds, all_gts, eval_conf=conf, iou_thresh=0.50)
    yolo_metrics["gpu_total_s"] = yolo_gpu_time
    yolo_metrics["gpu_fps"] = len(val_ds) / yolo_gpu_time
    return img_size, val_ds.img_files, raven_metrics, yolo_metrics


def benchmark_cpu_individual(raven_ckpt_path, yolo_weights_path, img_files, img_size=480, num_threads=4, warmup=10, runs=60):
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    torch.set_num_threads(num_threads)
    proc = psutil.Process()
    n_cpus = psutil.cpu_count() or 1

    step = max(1, len(img_files) // (warmup + runs))
    test_paths = [str(p) for p in img_files[::step][:warmup + runs]]
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # --- Benchmark Raven_v5 CPU ---
    ckpt = torch.load(raven_ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    raven = RavenV5Detector(pretrained=False, freeze_backbone=False).cpu().eval()
    raven.load_state_dict(state)
    raven_params = sum(p.numel() for p in raven.parameters())

    def run_raven_one(path):
        im = Image.open(path).convert("RGB")
        im = TF.resize(im, [img_size, img_size])
        t = TF.normalize(TF.to_tensor(im), mean=mean, std=std).unsqueeze(0)
        with torch.no_grad():
            _ = raven.predict(t, conf_thresh=0.25, iou_thresh=0.45)

    for p in test_paths[:warmup]:
        run_raven_one(p)

    lat_raven = []
    mon = CPUMonitor()
    mon.start()
    for p in test_paths[warmup:]:
        t0 = time.perf_counter()
        run_raven_one(p)
        lat_raven.append((time.perf_counter() - t0) * 1000.0)
    raven_cpu_avg, raven_cpu_peak = mon.stop()
    raven_ram_mb = proc.memory_info().rss / (1024 ** 2)
    del raven

    # --- Benchmark YOLOv8m CPU ---
    yolo = YOLO(yolo_weights_path)
    yolo_params = sum(p.numel() for p in yolo.model.parameters())

    def run_yolo_one(path):
        _ = yolo.predict(source=path, imgsz=img_size, conf=0.25, iou=0.45, classes=[0], device="cpu", verbose=False)

    for p in test_paths[:warmup]:
        run_yolo_one(p)

    lat_yolo = []
    mon = CPUMonitor()
    mon.start()
    for p in test_paths[warmup:]:
        t0 = time.perf_counter()
        run_yolo_one(p)
        lat_yolo.append((time.perf_counter() - t0) * 1000.0)
    yolo_cpu_avg, yolo_cpu_peak = mon.stop()
    yolo_ram_mb = proc.memory_info().rss / (1024 ** 2)

    return {
        "threads": num_threads,
        "logical_cpus": n_cpus,
        "runs": len(lat_raven),
        "raven": {
            "params": raven_params,
            "mean_ms": float(np.mean(lat_raven)),
            "p95_ms": float(np.percentile(lat_raven, 95)),
            "fps": 1000.0 / float(np.mean(lat_raven)),
            "cpu_avg_pct": raven_cpu_avg,
            "cpu_peak_pct": raven_cpu_peak,
            "ram_mb": raven_ram_mb,
        },
        "yolo": {
            "params": yolo_params,
            "mean_ms": float(np.mean(lat_yolo)),
            "p95_ms": float(np.percentile(lat_yolo, 95)),
            "fps": 1000.0 / float(np.mean(lat_yolo)),
            "cpu_avg_pct": yolo_cpu_avg,
            "cpu_peak_pct": yolo_cpu_peak,
            "ram_mb": yolo_ram_mb,
        },
    }


def main():
    raven_ckpt = "weights/checkpoints/best_checkpoint_v5.pt"
    yolo_weights = "weights/yolov8m.pt"
    img_size, val_files, r_m, y_m = eval_accuracy_comparison(raven_ckpt, yolo_weights, conf=0.25, iou=0.45)
    cpu_stats = benchmark_cpu_individual(raven_ckpt, yolo_weights, val_files, img_size=img_size, num_threads=4, warmup=10, runs=60)

    out_json = {
        "img_size": img_size,
        "num_val_images": len(val_files),
        "raven_v5": r_m,
        "yolov8m": y_m,
        "cpu": cpu_stats,
    }
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    with open("results/metrics/benchmark_v5_vs_yolov8m.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    print("\n" + "=" * 82)
    print(f"  ACCURACY RESULTS ({len(val_files):,} Val Images @ {img_size}x{img_size}, conf=0.25, iou=0.45)")
    print("=" * 82)
    for name, m in [("Raven_v5 (best)", r_m), ("YOLOv8m", y_m)]:
        tp, fp, fn, tn = m["frame_counts"]
        print(f"  {name:16s} | mAP@0.50: {m['map50']:.4f} | Box F1: {m['box_f1']:.4f} (P={m['box_prec']:.4f}, R={m['box_rec']:.4f}) | Mean IoU: {m['mean_iou']:.4f}")
        print(f"  {'':16s} | Frame Acc: {m['frame_acc']*100:.2f}% | Presence F1: {m['frame_f1']:.4f} | TP:{tp:,} TN:{tn:,} FP:{fp:,} FN:{fn:,} | GPU FPS: {m['gpu_fps']:.1f}")

    print("\n" + "=" * 82)
    print(f"  CPU RESPONSE TIME & UTILIZATION ({cpu_stats['runs']} real images, {cpu_stats['threads']} CPU threads / {cpu_stats['logical_cpus']} logical CPUs)")
    print("=" * 82)
    for name, s in [("Raven_v5 (best)", cpu_stats["raven"]), ("YOLOv8m", cpu_stats["yolo"])]:
        print(f"  {name:16s} | Params: {s['params']:,} | Mean: {s['mean_ms']:.2f} ms | P95: {s['p95_ms']:.2f} ms | FPS: {s['fps']:.2f} | CPU Avg: {s['cpu_avg_pct']:.1f}% (Peak: {s['cpu_peak_pct']:.1f}%)")


if __name__ == "__main__":
    main()
