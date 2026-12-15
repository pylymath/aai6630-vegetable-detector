# Adding a class to torchvision detectors

Only the Faster R-CNN adapter is implemented and used. The other families are documented here
only. Every claim below was checked against the installed torchvision 0.29.2 source
(`torchvision/models/detection/*.py`).

## Faster R-CNN (implemented: `adapter.py`)
- `FastRCNNPredictor.cls_score = Linear(1024, 91)` has rows [background, COCO ids 1–90]. Its
  `bbox_pred = Linear(1024, 364)` is grouped 4 per class in the same order.
- `RoIHeads.postprocess_detections` takes `num_classes` from the logits' width, applies
  **softmax**, drops column 0 (background) and runs NMS per class.
- So appending row 91 adds a class, and the old indices keep their meaning. Because softmax
  couples classes, a new row can lower old scores. The identity test measures this.
- Measured on 20 COCO val photos (8 with people), 65 detections with score ≥ 0.5:
  - `small_normal`: largest score change 9.8e-5, no new-class detections.
  - `prior` (bias = log(0.01/0.99)): largest score change 1.0e-6, no new-class detections.
  - Both pass (tolerance 1e-3, IoU ≥ 0.99). **`small_normal` is chosen** as the least
    suppressive init that passes (`outputs/identity/identity.json`).

## RetinaNet (`retinanet.py`)
- `cls_logits = Conv2d(C, num_anchors * num_classes, 3)` is initialised with
  N(0, 0.01) weights and bias −log((1−p)/p), p = 0.01.
- The forward pass reshapes with `view(N, -1, num_classes, H, W)`, so channels are
  **anchor-major**: channel = a·K + k. A new class is not appended at the end. One channel must
  be inserted after every K channels (A insertions), copying the old ones around them.
- Scores are **sigmoid** (`torch.sigmoid` in postprocess; the loss is `sigmoid_focal_loss`). Classes
  are independent, so a new channel cannot change old scores. The prior-bias init is the natural
  choice.

## FCOS (`fcos.py`)
- Same `cls_logits` Conv2d and `view(N, -1, num_classes, H, W)` layout as RetinaNet, so the
  insertion is also anchor-major (FCOS has one anchor per location, so here it is an append).
- Sigmoid focal loss. The score is sigmoid(class) × sigmoid(centerness), so a new class cannot
  affect old scores.

## SSD / SSDlite (`ssd.py`, `ssdlite.py`)
- There is one classification conv per feature map, with `num_classes * anchors` output channels.
  `SSDScoringHead` reshapes to `(N, -1, num_columns, H, W)`, which is anchor-major, so the
  insertion goes in every map.
- Postprocess uses **softmax** and loops `for label in range(1, num_classes)`. Index 0 is
  background. As in Faster R-CNN, a new class couples with old scores through the softmax, so
  an identity test would be needed.
- SSDlite's heads are `_prediction_block` (depthwise conv, BN, then 1×1 conv). Only the final
  1×1 conv carries the class dimension.
