import torch
import torch.nn as nn
import timm


class RavenV4Classifier(nn.Module):
    """
    Raven_v4: High-Capacity Human Presence Classifier
    -------------------------------------------------
    Backbone: EfficientNet-Lite0 (2,958,848 params)
    Classification Head: Scaled ~3x larger (313,857 params vs 99,329 in v2)
    Total Parameters: 3,272,705 (~3.27M params)

    Head Architecture:
      Input (320-D pooled feature)
          │
          ▼
      Linear(320 → 512) + BatchNorm1d + SiLU + Dropout(0.35)
          │
          ▼
      Linear(512 → 256) + BatchNorm1d + SiLU + Dropout(0.25)
          │
          ▼
      Linear(256 → 64)  + BatchNorm1d + SiLU + Dropout(0.15)
          │
          ▼
      Linear(64 → 1)    → Raw Logit
    """
    def __init__(self, pretrained=True, freeze_backbone=True, dropout_rate=0.35, use_dual_pooling=False):
        super().__init__()
        self.use_dual_pooling = use_dual_pooling

        self.backbone = timm.create_model(
            "efficientnet_lite0",
            pretrained=pretrained,
            features_only=True,
            out_indices=(4,),
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        in_channels = self.backbone.feature_info.channels()[-1]  # 320

        if use_dual_pooling:
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.max_pool = nn.AdaptiveMaxPool2d(1)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_channels * 2, 384),
                nn.BatchNorm1d(384),
                nn.SiLU(inplace=True),
                nn.Dropout(p=dropout_rate),
                nn.Linear(384, 128),
                nn.BatchNorm1d(128),
                nn.SiLU(inplace=True),
                nn.Dropout(p=dropout_rate * 0.7),
                nn.Linear(128, 1),
            )
        else:
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_channels, 512),
                nn.BatchNorm1d(512),
                nn.SiLU(inplace=True),
                nn.Dropout(p=dropout_rate),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.SiLU(inplace=True),
                nn.Dropout(p=dropout_rate * 0.7),
                nn.Linear(256, 64),
                nn.BatchNorm1d(64),
                nn.SiLU(inplace=True),
                nn.Dropout(p=dropout_rate * 0.4),
                nn.Linear(64, 1),
            )

    def forward(self, x):
        features = self.backbone(x)[0]
        if self.use_dual_pooling:
            pooled = torch.cat([self.avg_pool(features), self.max_pool(features)], dim=1)
        else:
            pooled = self.pool(features)
        return self.head(pooled)

    def load_backbone_from_v2(self, v2_weights_path):
        """
        Transfers pre-trained surveillance backbone weights from Raven_v2.pt,
        initializing the backbone with mature surveillance features while leaving
        the new 3x head fresh for rapid convergence.
        """
        state_dict = torch.load(v2_weights_path, map_location="cpu", weights_only=False)
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

        bb_state_dict = {k: v for k, v in state_dict.items() if k.startswith("backbone.")}
        self.load_state_dict(bb_state_dict, strict=False)
        print(f" [Warm Start] Transferred {len(bb_state_dict)} backbone layers from {v2_weights_path}.")

    def unfreeze_last_n_blocks(self, n=20):
        """Unfreezes the last n parameter layers of the backbone for fine-tuning."""
        params = list(self.backbone.parameters())
        for param in params[-n:]:
            param.requires_grad = True
