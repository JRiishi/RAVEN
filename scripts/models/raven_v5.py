import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import timm


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU block."""
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, groups=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConvBlock(nn.Module):
    """Lightweight depthwise-separable residual-friendly fusion block."""
    def __init__(self, in_ch, out_ch, shortcut=True):
        super().__init__()
        self.cv1 = ConvBNAct(in_ch, out_ch, k=1, s=1)
        self.dw = ConvBNAct(out_ch, out_ch, k=3, s=1, groups=out_ch)
        self.pw = ConvBNAct(out_ch, out_ch, k=1, s=1)
        self.add = shortcut and (in_ch == out_ch)

    def forward(self, x):
        y = self.cv1(x)
        z = self.pw(self.dw(y))
        return y + z if self.add else z


class DecoupledScaleHead(nn.Module):
    """
    Anchor-free decoupled YOLO head for a single FPN-PAN feature scale.
    Predicts:
      - Box LTRB distances (4 channels, positive via softplus, in stride units)
      - Person presence logit (1 channel)
    """
    def __init__(self, in_ch, head_ch=128):
        super().__init__()
        self.box_tower = nn.Sequential(
            ConvBNAct(in_ch, head_ch, k=3, s=1),
            ConvBNAct(head_ch, head_ch, k=3, s=1),
        )
        self.box_pred = nn.Conv2d(head_ch, 4, kernel_size=1)

        self.cls_tower = nn.Sequential(
            ConvBNAct(in_ch, head_ch, k=3, s=1),
            ConvBNAct(head_ch, head_ch, k=3, s=1),
        )
        self.cls_pred = nn.Conv2d(head_ch, 1, kernel_size=1)

        self._init_biases()

    def _init_biases(self):
        # Focal-loss prior bias (~0.01 initial probability) prevents early FP flood
        prior_prob = 0.01
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_pred.bias, bias_val)
        nn.init.constant_(self.box_pred.bias, 1.0)

    def forward(self, feat):
        cls_out = self.cls_pred(self.cls_tower(feat))
        box_out = F.softplus(self.box_pred(self.box_tower(feat)))
        return cls_out, box_out


class RavenV5Detector(nn.Module):
    """
    Raven_v5: Lightweight Anchor-Free Multi-Scale YOLO Detector
    -----------------------------------------------------------
    Backbone : EfficientNet-Lite0 (2,958,848 params, warm-startable from Raven_v2.pt)
    Neck     : Lightweight Bi-Directional FPN-PAN across P3(s=8), P4(s=16), P5(s=32)
    Head     : Decoupled Anchor-Free YOLO Head predicting [x1, y1, x2, y2] + person logit
    Total    : 5,294,223 parameters (~4.9x smaller than YOLOv8m)
    """
    STRIDES = (8, 16, 32)

    def __init__(self, pretrained=True, freeze_backbone=True, neck_ch=128, head_ch=128):
        super().__init__()
        self.neck_ch = neck_ch
        self.head_ch = head_ch

        self.backbone = timm.create_model(
            "efficientnet_lite0",
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3, 4),
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        c3, c4, c5 = self.backbone.feature_info.channels()  # [40, 112, 320]

        self.lat_p3 = ConvBNAct(c3, neck_ch, k=1, s=1)
        self.lat_p4 = ConvBNAct(c4, neck_ch, k=1, s=1)
        self.lat_p5 = ConvBNAct(c5, neck_ch, k=1, s=1)

        # Top-down FPN fusion
        self.td_p4 = DWConvBlock(neck_ch * 2, neck_ch, shortcut=False)
        self.td_p3 = DWConvBlock(neck_ch * 2, neck_ch, shortcut=False)

        # Bottom-up PAN fusion
        self.down_p3 = ConvBNAct(neck_ch, neck_ch, k=3, s=2)
        self.bu_p4 = DWConvBlock(neck_ch * 2, neck_ch, shortcut=False)
        self.down_p4 = ConvBNAct(neck_ch, neck_ch, k=3, s=2)
        self.bu_p5 = DWConvBlock(neck_ch * 2, neck_ch, shortcut=False)

        self.det_heads = nn.ModuleList([
            DecoupledScaleHead(neck_ch, head_ch=head_ch) for _ in range(3)
        ])

    @staticmethod
    def make_anchors(feat_shapes, strides, img_h, img_w, device, dtype):
        """Generates normalized anchor grid centers (cx, cy) and normalized strides (sx, sy)."""
        anchor_points = []
        anchor_strides = []
        for (fh, fw), stride in zip(feat_shapes, strides):
            gy = (torch.arange(fh, device=device, dtype=dtype) + 0.5) * stride / img_h
            gx = (torch.arange(fw, device=device, dtype=dtype) + 0.5) * stride / img_w
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            pts = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
            st = torch.tensor([stride / img_w, stride / img_h], device=device, dtype=dtype).expand(pts.shape[0], 2)
            anchor_points.append(pts)
            anchor_strides.append(st)
        return torch.cat(anchor_points, dim=0), torch.cat(anchor_strides, dim=0)

    def forward(self, x):
        _, _, H, W = x.shape
        p3, p4, p5 = self.backbone(x)

        l3 = self.lat_p3(p3)
        l4 = self.lat_p4(p4)
        l5 = self.lat_p5(p5)

        n5 = l5
        n4 = self.td_p4(torch.cat([F.interpolate(n5, size=l4.shape[-2:], mode="nearest"), l4], dim=1))
        n3 = self.td_p3(torch.cat([F.interpolate(n4, size=l3.shape[-2:], mode="nearest"), l3], dim=1))

        o3 = n3
        o4 = self.bu_p4(torch.cat([self.down_p3(o3), n4], dim=1))
        o5 = self.bu_p5(torch.cat([self.down_p4(o4), n5], dim=1))

        outs = [o3, o4, o5]
        feat_shapes = [o.shape[-2:] for o in outs]

        cls_list, ltrb_list = [], []
        for feat, head in zip(outs, self.det_heads):
            cls_map, ltrb_map = head(feat)
            cls_list.append(cls_map.flatten(2).transpose(1, 2))
            ltrb_list.append(ltrb_map.flatten(2).transpose(1, 2))

        cls_logits = torch.cat(cls_list, dim=1)
        pred_ltrb = torch.cat(ltrb_list, dim=1)

        anc_pts, anc_strides = self.make_anchors(
            feat_shapes, self.STRIDES, H, W, x.device, pred_ltrb.dtype
        )

        lt = pred_ltrb[..., :2] * anc_strides.unsqueeze(0)
        rb = pred_ltrb[..., 2:] * anc_strides.unsqueeze(0)
        x1y1 = anc_pts.unsqueeze(0) - lt
        x2y2 = anc_pts.unsqueeze(0) + rb
        pred_boxes = torch.cat([x1y1, x2y2], dim=-1)

        return {
            "cls_logits": cls_logits,
            "pred_boxes": pred_boxes,
            "pred_ltrb": pred_ltrb,
            "anc_points": anc_pts,
            "anc_strides": anc_strides,
        }

    @torch.no_grad()
    def predict(self, x, conf_thresh=0.25, iou_thresh=0.45, max_det=100):
        """
        Runs detection + Non-Maximum Suppression (NMS).
        Returns a list of dicts (one per image in batch):
          - "boxes": Tensor[K, 4] normalized [x1, y1, x2, y2] in [0, 1]
          - "scores": Tensor[K] confidence probabilities
          - "presence_prob": float max detection score in frame
        """
        outputs = self.forward(x)
        probs = torch.sigmoid(outputs["cls_logits"]).squeeze(-1)
        boxes = outputs["pred_boxes"].clamp(0.0, 1.0)

        results = []
        for b in range(x.shape[0]):
            b_scores = probs[b]
            b_boxes = boxes[b]
            max_prob = float(b_scores.max().item()) if b_scores.numel() > 0 else 0.0

            keep_mask = b_scores >= conf_thresh
            b_scores = b_scores[keep_mask]
            b_boxes = b_boxes[keep_mask]

            if b_boxes.numel() > 0:
                valid = (b_boxes[:, 2] > b_boxes[:, 0]) & (b_boxes[:, 3] > b_boxes[:, 1])
                b_scores = b_scores[valid]
                b_boxes = b_boxes[valid]

            if b_boxes.numel() > 0:
                keep_idx = torchvision.ops.nms(b_boxes, b_scores, iou_thresh)[:max_det]
                b_boxes = b_boxes[keep_idx]
                b_scores = b_scores[keep_idx]

            results.append({
                "boxes": b_boxes,
                "scores": b_scores,
                "presence_prob": max_prob,
            })
        return results

    def load_backbone_from_v2(self, weights_path):
        """
        Transfers pre-trained surveillance backbone weights from Raven_v2.pt (or Raven_v4.pt),
        initializing the detector backbone with mature surveillance features.
        """
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

        bb_state_dict = {k: v for k, v in state_dict.items() if k.startswith("backbone.")}
        self.load_state_dict(bb_state_dict, strict=False)
        print(f" [Warm Start] Transferred {len(bb_state_dict)} backbone layers from {weights_path}.")

    def unfreeze_last_n_blocks(self, n=40):
        """Unfreezes the last n parameter tensors of the backbone for fine-tuning."""
        params = list(self.backbone.parameters())
        for param in params[-n:]:
            param.requires_grad = True
