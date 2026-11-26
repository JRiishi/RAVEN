"""
Inference Script for RAVEN Models (v5 YOLO Detector, v4 Classifier, v2/v1 Classifier)
-------------------------------------------------------------------------------------
Runs inference using Raven weights on a target image, folder, or data.yaml.
Automatically detects whether the loaded checkpoint is Raven_v5 (box detector)
or a binary frame classifier (Raven_v4 / Raven_v2 / Raven).

Usage:
    python inference_raven.py --source samples/test.jpg --weights weights/Raven_v5.pt --conf 0.25 --output-dir results/preds
    python inference_raven.py --source samples/test.jpg --weights weights/Raven_v4.pt --conf 0.5
"""

import argparse
import sys
import time
from pathlib import Path
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import timm
from tqdm import tqdm
import yaml


class RavenClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_lite0",
            pretrained=False,
            features_only=True,
            out_indices=(2, 3, 4),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(320, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.backbone(x)
        c5_features = features[-1]
        pooled = self.pool(c5_features)
        prob = self.head(pooled)
        return prob


def load_model(weights_path: str, device: torch.device):
    """
    Loads Raven model (v5 Detector, v4 Classifier, or v2/v1 Classifier).
    Returns (model, description, is_detector, ckpt_img_size).
    """
    try:
        model = torch.jit.load(weights_path, map_location=device)
        model.eval()
        return model, "TorchScript", False, None
    except Exception:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        ckpt_img_size = ckpt.get("img_size", None) if isinstance(ckpt, dict) else None
        state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]

        is_detector = any(k.startswith("det_heads.") for k in state_dict.keys())
        if is_detector:
            try:
                from models.raven_v5 import RavenV5Detector
            except ImportError:
                from raven_v5 import RavenV5Detector
            model = RavenV5Detector(pretrained=False, freeze_backbone=False).to(device)
            load_desc = "Raven_v5 Anchor-Free YOLO Detector (Boxes + Presence)"
        elif "head.1.weight" in state_dict and state_dict["head.1.weight"].shape[0] == 512:
            try:
                from models.raven_v4 import RavenV4Classifier
            except ImportError:
                from raven_v4 import RavenV4Classifier
            model = RavenV4Classifier(pretrained=False, freeze_backbone=False).to(device)
            load_desc = "Raven_v4 State Dict (Classifier)"
        else:
            model = RavenClassifier().to(device)
            load_desc = "Raven_v2 State Dict (Classifier)"

        model.load_state_dict(state_dict)
        model.eval()
        return model, load_desc, is_detector, ckpt_img_size


def find_image_files(source_path: Path) -> list[Path]:
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    if source_path.is_file():
        if source_path.suffix.lower() == ".yaml":
            with open(source_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            test_rel = data.get("test", "test")
            root = source_path.parent
            source_path = root / test_rel if not Path(test_rel).is_absolute() else Path(test_rel)
        elif source_path.suffix.lower() in valid_exts:
            return [source_path]

    if not source_path.exists():
        print(f"Error: Path '{source_path}' does not exist.")
        return []

    imgs = sorted([p for p in source_path.glob("*") if p.suffix.lower() in valid_exts])
    if not imgs:
        imgs = sorted([p for p in source_path.rglob("*") if p.suffix.lower() in valid_exts])

    return imgs


class RavenInferenceDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        tensor = self.transform(img)
        return tensor, str(img_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference using RAVEN (v5 Detector or v4/v2 Classifier).")
    parser.add_argument("--source", type=str, default="samples/test.jpg", help="Path to image, folder, or data.yaml")
    parser.add_argument("--weights", type=str, default="weights/Raven_v5.pt", help="Path to model weights checkpoint")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold for box detection (default: 0.45)")
    parser.add_argument("--img-size", type=int, default=None, help="Input resolution override (default: 320 detector, 224 classifier)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for inference")
    parser.add_argument("--num-workers", type=int, default=0 if sys.platform == "win32" else 4, help="DataLoader workers")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save annotated images with boxes")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    weights_path = Path(args.weights)
    if not weights_path.exists():
        fallbacks = [
            Path("weights/Raven_v5.pt"),
            Path("../weights/Raven_v5.pt"),
            Path("weights/Raven_v4.pt"),
            Path("../weights/Raven_v4.pt"),
            Path("weights/Raven_v2.pt"),
            Path("../weights/Raven_v2.pt"),
            Path("weights/Raven.pt"),
            Path("../weights/Raven.pt"),
        ]
        for fb in fallbacks:
            if fb.exists():
                weights_path = fb
                break

    if not weights_path.exists():
        print(f"Error: Model weights checkpoint '{args.weights}' not found.")
        sys.exit(1)

    model, load_type, is_detector, ckpt_img_size = load_model(str(weights_path), device)
    img_size = args.img_size or ckpt_img_size or (320 if is_detector else 224)

    print("=======================================================")
    print("  RAVEN Inference")
    print(f"  Model Weights : {weights_path.name}")
    print(f"  Model Type    : {load_type}")
    print(f"  Resolution    : {img_size}x{img_size}")
    print(f"  Device        : {device}")
    print(f"  Conf Threshold: {args.conf}" + (f" | NMS IoU: {args.iou}" if is_detector else ""))
    print("=======================================================\n")

    source_path = Path(args.source)
    if not source_path.exists():
        sample_fallback = Path("samples") / args.source
        if sample_fallback.exists():
            source_path = sample_fallback

    image_paths = find_image_files(source_path)
    if not image_paths:
        print(f"No valid images found in: {source_path}")
        return

    print(f"Found {len(image_paths)} images to process...")

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = RavenInferenceDataset(image_paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    save_output = args.output_dir is not None
    if save_output:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    detected_frames = 0
    total_boxes = 0
    total_images = len(image_paths)
    t_start = time.perf_counter()

    with torch.no_grad():
        for batch_imgs, batch_paths in tqdm(loader, desc="Running Inference", unit="batch"):
            batch_imgs = batch_imgs.to(device, non_blocking=True)

            if is_detector:
                batch_preds = model.predict(batch_imgs, conf_thresh=args.conf, iou_thresh=args.iou, max_det=100)
                for i, pred in enumerate(batch_preds):
                    img_path = Path(batch_paths[i])
                    boxes = pred["boxes"].cpu()
                    scores = pred["scores"].cpu()
                    n_boxes = len(boxes)

                    if n_boxes > 0:
                        detected_frames += 1
                        total_boxes += n_boxes

                    if total_images <= 10:
                        print(f"  [{img_path.name}] {n_boxes} person(s) detected (max_prob={pred['presence_prob']:.3f})")
                        for b, s in zip(boxes, scores):
                            print(f"     -> norm xyxy=[{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}, {b[3]:.3f}] conf={s:.3f}")

                    if save_output:
                        frame = cv2.imread(str(img_path))
                        if frame is not None:
                            h, w = frame.shape[:2]
                            is_person = n_boxes > 0
                            banner_color = (0, 180, 0) if is_person else (50, 50, 50)
                            banner_text = f"PERSON DETECTED ({n_boxes} boxes)" if is_person else "NO PERSON"
                            for b, s in zip(boxes, scores):
                                x1, y1 = int(b[0] * w), int(b[1] * h)
                                x2, y2 = int(b[2] * w), int(b[3] * h)
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                tag = f"person {s:.2f}"
                                cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + 115, y1), (0, 255, 0), -1)
                                cv2.putText(frame, tag, (x1 + 4, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
                            cv2.rectangle(frame, (0, 0), (w, 38), banner_color, -1)
                            cv2.putText(frame, banner_text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
                            cv2.imwrite(str(out_dir / f"pred_{img_path.name}"), frame)
            else:
                logits = model(batch_imgs).squeeze(-1)
                probs = torch.sigmoid(logits) if "v4" in load_type.lower() else logits
                preds = (probs >= args.conf).long()

                for i in range(len(batch_paths)):
                    prob = probs[i].item()
                    pred = preds[i].item()
                    img_path = Path(batch_paths[i])
                    if pred == 1:
                        detected_frames += 1

                    if save_output:
                        frame = cv2.imread(str(img_path))
                        if frame is not None:
                            is_person = pred == 1
                            label_text = f"PERSON: {prob*100:.1f}%" if is_person else f"NO PERSON: {(1-prob)*100:.1f}%"
                            badge_color = (0, 200, 0) if is_person else (50, 50, 50)
                            h, w = frame.shape[:2]
                            cv2.rectangle(frame, (0, 0), (w, 40), badge_color, -1)
                            cv2.putText(frame, label_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                            cv2.imwrite(str(out_dir / f"pred_{img_path.name}"), frame)

    t_elapsed = time.perf_counter() - t_start
    avg_fps = total_images / t_elapsed if t_elapsed > 0 else 0.0

    print("\n" + "=" * 65)
    print("  INFERENCE SUMMARY")
    print(f"  Total Images Processed : {total_images}")
    print(f"  Frames w/ Person (>= {args.conf}) : {detected_frames}")
    if is_detector:
        print(f"  Total Predicted Boxes  : {total_boxes}")
    print(f"  Execution Speed        : {avg_fps:.1f} FPS ({t_elapsed:.2f}s)")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
