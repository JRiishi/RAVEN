import os
import sys
import time
import argparse
import threading
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

# Try importing psutil for CPU & RAM monitoring
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# Try importing ultralytics for YOLOv8m comparison
try:
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except ImportError:
    HAS_ULTRALYTICS = False

# Import RAVEN PersonClassifier from train_script
try:
    from train_script import PersonClassifier
    HAS_RAVEN = True
except ImportError:
    HAS_RAVEN = False


class CPUMonitor:
    """Helper class to sample CPU usage % during benchmark loops."""
    def __init__(self, interval=0.02):
        self.interval = interval
        self.cpu_samples = []
        self._stop_event = threading.Event()
        self._thread = None

    def _sample_loop(self):
        if not HAS_PSUTIL:
            return
        proc = psutil.Process()
        proc.cpu_percent(interval=None)  # Initial call resets timer
        while not self._stop_event.is_set():
            time.sleep(self.interval)
            try:
                # System-wide or process CPU percent
                val = proc.cpu_percent(interval=None) / (psutil.cpu_count() or 1)
                self.cpu_samples.append(val)
            except Exception:
                pass

    def start(self):
        self.cpu_samples = []
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join()
        if self.cpu_samples:
            return float(np.mean(self.cpu_samples))
        elif HAS_PSUTIL:
            return float(psutil.cpu_percent(interval=None))
        return 0.0


def count_parameters(model):
    """Count total trainable + non-trainable parameters."""
    if isinstance(model, nn.Module):
        return sum(p.numel() for p in model.parameters())
    elif hasattr(model, 'model') and isinstance(model.model, nn.Module):
        return sum(p.numel() for p in model.model.parameters())
    return 0


def benchmark_raven_cpu(weights_path=None, num_warmup=10, num_runs=100, img_size=224, num_threads=4):
    """Benchmark RAVEN (EfficientNet-Lite0 Classifier) on CPU with thread restriction."""
    print("\n" + "="*60)
    print(f" Benchmarking RAVEN (EfficientNet-Lite0 Classifier) on CPU (Restricted to {num_threads} Cores/Threads)")
    print("="*60)

    # Force CPU device and set exact thread count
    device = torch.device("cpu")
    if num_threads:
        torch.set_num_threads(num_threads)
        os.environ["OMP_NUM_THREADS"] = str(num_threads)
        os.environ["MKL_NUM_THREADS"] = str(num_threads)

    print(f" Active PyTorch CPU Threads: {torch.get_num_threads()}")

    model = PersonClassifier(pretrained=False, freeze_backbone=False)
    if weights_path and os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location="cpu")
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict)
        print(f" Loaded weights from: {weights_path}")
    else:
        print(" Using initialized RAVEN architecture (no weights loaded)")

    model.to(device)
    model.eval()

    num_params = count_parameters(model)
    dummy_input = torch.randn(1, 3, img_size, img_size, device=device)

    # Warmup runs
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)

    # Monitor CPU & time inference
    cpu_monitor = CPUMonitor()
    cpu_monitor.start()

    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)  # to ms

    avg_cpu_usage = cpu_monitor.stop()
    ram_after = psutil.Process().memory_info().rss / (1024 * 1024) if HAS_PSUTIL else 0.0

    avg_latency = float(np.mean(latencies))
    std_latency = float(np.std(latencies))
    fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0

    print(f" Parameters:         {num_params:,}")
    print(f" Avg CPU Latency:    {avg_latency:.2f} ms ± {std_latency:.2f} ms")
    print(f" Throughput (FPS):   {fps:.2f} FPS")
    print(f" Avg System CPU %:   {avg_cpu_usage:.1f}%")
    print(f" RAM Usage (Process):{ram_after:.1f} MB")

    return {
        "name": "RAVEN (Classifier)",
        "params_m": num_params / 1e6,
        "latency_ms": avg_latency,
        "fps": fps,
        "cpu_usage_pct": avg_cpu_usage,
        "ram_mb": ram_after,
        "target_threads": num_threads
    }


def benchmark_yolov8m_cpu(num_warmup=10, num_runs=100, img_size=640, num_threads=4):
    """Benchmark YOLOv8m (Object Detector) on CPU with thread restriction."""
    print("\n" + "="*60)
    print(f" Benchmarking YOLOv8m (Object Detector) on CPU (Restricted to {num_threads} Cores/Threads)")
    print("="*60)

    if not HAS_ULTRALYTICS:
        print(" [WARNING] 'ultralytics' package not installed. Installing or skipping...")
        print(" Run `pip install ultralytics` to compare with YOLOv8m.")
        return None

    if num_threads:
        torch.set_num_threads(num_threads)
        os.environ["OMP_NUM_THREADS"] = str(num_threads)
        os.environ["MKL_NUM_THREADS"] = str(num_threads)

    print(f" Active PyTorch CPU Threads: {torch.get_num_threads()}")

    # Load YOLOv8m model
    yolo_weights = "weights/yolov8m.pt" if os.path.exists("weights/yolov8m.pt") else "yolov8m.pt"
    model = YOLO(yolo_weights)
    model.to("cpu")

    num_params = count_parameters(model)
    dummy_img = np.zeros((img_size, img_size, 3), dtype=np.uint8)

    # Warmup runs
    for _ in range(num_warmup):
        _ = model.predict(dummy_img, device="cpu", verbose=False)

    # Monitor CPU & time inference
    cpu_monitor = CPUMonitor()
    cpu_monitor.start()

    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = model.predict(dummy_img, device="cpu", verbose=False)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # to ms

    avg_cpu_usage = cpu_monitor.stop()
    ram_after = psutil.Process().memory_info().rss / (1024 * 1024) if HAS_PSUTIL else 0.0

    avg_latency = float(np.mean(latencies))
    std_latency = float(np.std(latencies))
    fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0

    print(f" Parameters:         {num_params:,}")
    print(f" Avg CPU Latency:    {avg_latency:.2f} ms ± {std_latency:.2f} ms")
    print(f" Throughput (FPS):   {fps:.2f} FPS")
    print(f" Avg System CPU %:   {avg_cpu_usage:.1f}%")
    print(f" RAM Usage (Process):{ram_after:.1f} MB")

    return {
        "name": "YOLOv8m (Detector)",
        "params_m": num_params / 1e6 if num_params > 0 else 25.9,
        "latency_ms": avg_latency,
        "fps": fps,
        "cpu_usage_pct": avg_cpu_usage,
        "ram_mb": ram_after,
        "target_threads": num_threads
    }


def print_comparison_table(raven_results, yolo_results, num_threads=4):
    """Print markdown comparison table."""
    print("\n" + "="*70)
    print(f" BENCHMARK COMPARISON SUMMARY (Restricted to {num_threads} CPU Cores/Threads)")
    print("="*70 + "\n")

    if not raven_results:
        print("RAVEN benchmark did not run.")
        return

    total_threads = psutil.cpu_count(logical=True) if HAS_PSUTIL else 1
    phys_cores = psutil.cpu_count(logical=False) if HAS_PSUTIL else 1

    # Active Cores out of allocated num_threads
    raven_active_cores = (raven_results['cpu_usage_pct'] / 100.0) * total_threads
    yolo_active_cores = (yolo_results['cpu_usage_pct'] / 100.0) * total_threads if yolo_results else 0.0

    # Usage percentage relative to allocated 4 cores limit
    raven_alloc_pct = (raven_active_cores / num_threads) * 100.0
    yolo_alloc_pct = (yolo_active_cores / num_threads) * 100.0 if yolo_results else 0.0

    print(f" System Specs:            {phys_cores} Physical Cores / {total_threads} Logical Threads")
    print(f" Thread Limit Enforced:  {num_threads} CPU Cores/Threads\n")

    if not yolo_results:
        print(f"RAVEN Latency: {raven_results['latency_ms']:.2f} ms ({raven_results['fps']:.1f} FPS)")
        print(f"RAVEN Active Cores: {raven_active_cores:.2f} / {num_threads} cores ({raven_alloc_pct:.1f}% core utilization)")
        print("Note: YOLOv8m benchmark skipped (ultralytics package needed).")
        return

    speedup = yolo_results['latency_ms'] / raven_results['latency_ms'] if raven_results['latency_ms'] > 0 else 0
    param_reduction = (1 - (raven_results['params_m'] / yolo_results['params_m'])) * 100 if yolo_results['params_m'] > 0 else 0

    table_md = f"""
| Metric | RAVEN (Classifier) | YOLOv8m (Detector) | Advantage / Difference |
| :--- | :---: | :---: | :---: |
| **CPU Core Limit** | **{num_threads} Cores** | **{num_threads} Cores** | Enforced restriction |
| **Task / Objective** | Binary Classification | Object Detection | Task-specific optimization |
| **Model Parameters** | **{raven_results['params_m']:.2f} M** | {yolo_results['params_m']:.2f} M | **{param_reduction:.1f}% fewer params** |
| **CPU Latency (per img)** | **{raven_results['latency_ms']:.2f} ms** | {yolo_results['latency_ms']:.2f} ms | **{speedup:.2f}x faster** |
| **Throughput (FPS)** | **{raven_results['fps']:.1f} FPS** | {yolo_results['fps']:.1f} FPS | **+{raven_results['fps'] - yolo_results['fps']:.1f} FPS higher** |
| **Active Cores Utilized**| **~{raven_active_cores:.2f} / {num_threads} Cores** | ~{yolo_active_cores:.2f} / {num_threads} Cores | **{raven_alloc_pct:.1f}% vs {yolo_alloc_pct:.1f}%** |
| **System-wide CPU %** | **{raven_results['cpu_usage_pct']:.1f}%** | {yolo_results['cpu_usage_pct']:.1f}% | Out of {total_threads} system threads |
| **Process RAM Footprint** | **{raven_results['ram_mb']:.1f} MB** | {yolo_results['ram_mb']:.1f} MB | Lightweight memory usage |
"""
    print(table_md)
    print("="*70)


def main():
    parser = argparse.ArgumentParser(description="CPU Benchmark: RAVEN vs YOLOv8m")
    default_w = "weights/Raven_v2.pt" if os.path.exists("weights/Raven_v2.pt") else ("Raven_v2.pt" if os.path.exists("Raven_v2.pt") else "weights/Raven.pt")
    parser.add_argument("--weights", type=str, default=default_w,
                        help="Path to RAVEN model weights (default: weights/Raven_v2.pt)")
    parser.add_argument("--runs", type=int, default=100,
                        help="Number of benchmark iterations (default: 100)")
    parser.add_argument("--warmup", type=int, default=10,
                        help="Number of warmup iterations (default: 10)")
    parser.add_argument("--threads", type=int, default=4,
                        help="Number of CPU cores/threads to restrict execution to (default: 4)")
    args = parser.parse_args()

    if not HAS_PSUTIL:
        print("[Notice] Installing psutil for exact CPU/RAM measurement is recommended: `pip install psutil`\n")

    raven_res = benchmark_raven_cpu(weights_path=args.weights, num_warmup=args.warmup, num_runs=args.runs, num_threads=args.threads)
    yolo_res = benchmark_yolov8m_cpu(num_warmup=args.warmup, num_runs=args.runs, num_threads=args.threads)

    print_comparison_table(raven_res, yolo_res, num_threads=args.threads)


if __name__ == "__main__":
    main()
