# RAVEN Model Architectures (`v1` → `v5`)

RAVEN (*Real-time Activity Vision & Entry Notifier*) evolved from an ultra-lightweight binary frame presence classifier (`v1`–`v4`) into an anchor-free multi-scale YOLO person detector (`v5`). Every generation shares the **EfficientNet-Lite0** backbone (`2,958,848` parameters), allowing mature surveillance weights to warm-start seamlessly across versions.

---

## 1. Architecture Evolution at a Glance

| Version | Class Name | Task | Neck | Head / Output | Total Params | Default Input | Weight File |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Raven v1** | `PersonClassifier` | Binary presence | — | `320 → 256 → 64 → 1` (Head-only, 8 ep) | `3,058,177` | `224×224` | `weights/Raven.pt` |
| **Raven v2** | `PersonClassifier` | Binary presence | — | `320 → 256 → 64 → 1` (Fine-tuned, 11 ep) | `3,058,177` | `224×224` | `weights/Raven_v2.pt` |
| **Raven v4** | [`RavenV4Classifier`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/models/raven_v4.py) | Binary presence | — | `320 → 512 → 256 → 64 → 1` (3.16× MLP + SiLU) | `3,272,705` | `224×224` | `weights/Raven_v4.pt` |
| **Raven v5** | [`RavenV5Detector`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/models/raven_v5.py) | **Box Detection + Presence** | **Bi-Dir FPN-PAN (128 ch)** | **Decoupled Anchor-Free YOLO Head (`P3/8, P4/16, P5/32`)** | **`5,294,223`** | `320×320` / `480×480` | `weights/Raven_v5.pt` |
| *YOLOv8m (ref)* | `YOLOv8m` | 80-class Box Detector | C2f PAN-FPN | Anchor-Free DFL + Cls Head | `~25.9M` | `480×480` / `640×640` | `weights/yolov8m.pt` |

---

## 2. Shared Backbone: EfficientNet-Lite0

Implemented via `timm.create_model("efficientnet_lite0", features_only=True)`:
* **Inverted Residual Blocks (`MBConv`)** with depthwise-separable convolutions for minimal edge latency and RAM footprint.
* **Warm-Start Portability**: All `288` backbone tensors share exact layer naming (`backbone.*`) across `v2`, `v4`, and `v5`, allowing [`load_backbone_from_v2()`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/models/raven_v5.py#L194-L204) to transfer pretrained surveillance representations directly into `Raven_v5`.
* **Extracted Multi-Scale Feature Pyramid (`out_indices=(2, 3, 4)`)**:
  * **`P3` (stride `8`)**: `40` channels — high spatial resolution for distant/small people.
  * **`P4` (stride `16`)**: `112` channels — balanced semantic + spatial features for mid-range people.
  * **`P5` (stride `32`)**: `320` channels — global scene context and large/close-up people.

---

## 3. `Raven_v5` Anchor-Free Multi-Scale YOLO Architecture

Defined in [`models/raven_v5.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/models/raven_v5.py):

```mermaid
flowchart TD
    IN["Input Frame (B, 3, H, W) — e.g. 480×480"] --> BB["EfficientNet-Lite0 Backbone (2.96M params)"]
    BB -->|"P3 (stride 8, 40ch)"| L3["1×1 ConvBNAct → 128ch"]
    BB -->|"P4 (stride 16, 112ch)"| L4["1×1 ConvBNAct → 128ch"]
    BB -->|"P5 (stride 32, 320ch)"| L5["1×1 ConvBNAct → 128ch"]

    L5 --> N5["N5 (128ch)"]
    N5 -->|"Upsample + Concat"| TD4["DWConvBlock → N4 (128ch)"]
    L4 --> TD4
    TD4 -->|"Upsample + Concat"| TD3["DWConvBlock → N3 / O3 (128ch)"]
    L3 --> TD3

    TD3 -->|"Conv 3×3 s=2 + Concat"| BU4["DWConvBlock → O4 (128ch)"]
    TD4 --> BU4
    BU4 -->|"Conv 3×3 s=2 + Concat"| BU5["DWConvBlock → O5 (128ch)"]
    N5 --> BU5

    TD3 --> H3["DecoupledScaleHead P3"]
    BU4 --> H4["DecoupledScaleHead P4"]
    BU5 --> H5["DecoupledScaleHead P5"]

    H3 --> OUT["Anchor-Free Predictions + NMS<br>• Bounding Boxes [x1, y1, x2, y2]<br>• Person Confidence & Presence Prob"]
    H4 --> OUT
    H5 --> OUT
```

### Neck & Head Components
1. **Bi-Directional FPN-PAN Neck (`128` channels)**:
   * `1×1` lateral projections (`ConvBNAct`) unify `P3/P4/P5` to `128` channels.
   * **Top-Down FPN** fuses high-level semantics from `P5` down into `P4` and `P3` via lightweight depthwise-separable `DWConvBlock`s (`1×1 → DW 3×3 → PW 1×1`).
   * **Bottom-Up PAN** propagates fine edge localization back up through stride-2 downsampling convolutions (`O3 → O4 → O5`).
2. **Decoupled Anchor-Free Scale Heads (`DecoupledScaleHead`)**:
   * At each scale (`P3`, `P4`, `P5`), classification and localization split into two independent towers (`Conv 3×3 → Conv 3×3 → Conv 1×1`):
     * **Box Regression Tower**: outputs positive `(l, t, r, b)` distances (via `F.softplus`) in stride units from each anchor center `(cx, cy)` to `[x1, y1, x2, y2]`.
     * **Personness Tower**: outputs 1 raw logit per cell (focal prior bias initialized to `p = 0.01` to avoid early false-positive explosions).
   * At `480×480` input resolution, `P3 (60×60) + P4 (30×30) + P5 (15×15)` yields **`4,725` anchor-free prediction points** (at `320×320`: `2,100` points).
3. **Post-Processing ([`RavenV5Detector.predict`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/models/raven_v5.py#L160-L192))**:
   * Applies `sigmoid`, filters boxes below `--conf`, removes degenerate boxes, applies `torchvision.ops.nms(..., iou_thresh)`, and computes frame-level `presence_prob = max(scores)`.

---

## 4. `Raven_v4` High-Capacity Classifier Architecture

Defined in [`models/raven_v4.py`](file:///c:/Users/Riishabh%20Jain/Desktop/Model_attempt_2/models/raven_v4.py):
* Preserved for ultra-fast **classification-only** deployment (`3.27M` params, `224×224` input, **no bounding boxes**).
* Applies `AdaptiveAvgPool2d(1)` on `P5` (`320-D`) followed by a 4-stage MLP head (`320 → 512 → 256 → 64 → 1` with `BatchNorm1d`, `SiLU`, and decaying `Dropout` `0.35 → 0.245 → 0.14`).
* Supports optional dual-pooling (`Avg + Max = 640-D`) via `--dual-pooling`.
