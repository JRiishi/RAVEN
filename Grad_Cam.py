"""
Grad-CAM for the person classifier.

Loads a trained checkpoint, runs one image through it, and produces
a heatmap showing which regions of the image most influenced the
"person" prediction.

Usage:
    python Grad_Cam.py --weights best_person_classifier.pt --image test.jpg
"""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms

from train_script import PersonClassifier  # Import from train_script where it is defined


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None

        # hooks: capture the feature map (forward) and its gradient (backward)
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor):
        self.model.eval()
        logit = self.model(input_tensor)          # forward pass
        prob = torch.sigmoid(logit)

        self.model.zero_grad()
        logit.backward()                            # backward pass w.r.t. the logit

        # weight each channel by how much it mattered (avg gradient per channel)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)                            # only keep positive influence

        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)  # normalize 0-1
        return cam, prob.item()


def overlay_heatmap(cam, original_image_path, save_path="gradcam_output.jpg"):
    img = cv2.imread(original_image_path)
    img = cv2.resize(img, (224, 224))

    heatmap = cv2.resize(cam, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    cv2.imwrite(save_path, overlay)
    print(f"Saved heatmap overlay to: {save_path}")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    # Ensure project root is in sys.path
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))

    parser = argparse.ArgumentParser(description="Generate Grad-CAM heatmaps for RAVEN model.")
    parser.add_argument("--weights", type=str, default="weights/Raven_v2.pt", help="Path to model weights checkpoint")
    parser.add_argument("--image", type=str, default="samples/test.jpg", help="Path to input image")
    parser.add_argument("--out", type=str, default="results/explainability/gradcam_output.jpg", help="Path to save output heatmap")
    args = parser.parse_args()

    # Find weights file
    weights_path = Path(args.weights)
    if not weights_path.exists():
        for fb in [
            repo_root / "weights" / "Raven_v2.pt",
            repo_root / "weights" / "Raven.pt",
            repo_root / "Raven_v2.pt",
            repo_root / "Raven.pt"
        ]:
            if fb.exists():
                weights_path = fb
                break

    # Find image file
    image_path = Path(args.image)
    if not image_path.exists():
        for fb in [
            repo_root / "samples" / "test.jpg",
            repo_root / "test.jpg",
            repo_root / "samples" / args.image
        ]:
            if fb.exists():
                image_path = fb
                break

    # Output directory
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading weights from: {weights_path}")
    print(f"Loading image from:   {image_path}")
    print(f"Device:               {device}")

    model = PersonClassifier(pretrained=False, freeze_backbone=False)
    state_dict = torch.load(str(weights_path), map_location=device)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    model.to(device)

    # target the LAST conv block inside the backbone (where spatial layout still exists)
    target_layer = model.backbone.blocks[-1]

    cam_extractor = GradCAM(model, target_layer)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img = Image.open(str(image_path)).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)
    input_tensor.requires_grad_()

    cam, prob = cam_extractor.generate(input_tensor)
    prediction = "Person Present" if prob >= 0.5 else "Person Absent"
    print(f"Person probability: {prob:.4f}")
    print(f"Prediction (threshold 0.5): {prediction}")

    overlay_heatmap(cam, str(image_path), save_path=str(out_path))
