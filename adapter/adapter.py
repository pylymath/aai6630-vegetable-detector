"""Grow torchvision Faster R-CNN's FastRCNNPredictor by one class without disturbing old ones.

Layout verified against torchvision.models.detection.faster_rcnn.FastRCNNPredictor (source):
  cls_score: Linear(in, num_classes)        rows = [background, coco_1 .. coco_90]
  bbox_pred: Linear(in, num_classes * 4)    rows grouped 4-per-class in the same order
and RoIHeads.postprocess_detections derives num_classes from class_logits.shape[-1], drops
column 0 (background), and runs NMS per class. So appending a row at index 91 adds a class
while old indices keep their meaning.

Inits for the new row (cls_score):
  small_normal : W ~ N(0, 0.01), b = 0                      (least suppressive)
  prior        : W ~ N(0, 0.01), b = log(pi / (1 - pi)), pi = 0.01
bbox_pred rows for the new class: N(0, 0.001), b = 0 (torchvision's own default init).
"""
from __future__ import annotations

import math

import torch
from torch import nn

INITS = ("small_normal", "prior")


def load_base(device="cpu"):
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as W,
    )
    from torchvision.models.detection import (
        fasterrcnn_mobilenet_v3_large_320_fpn,
    )
    return fasterrcnn_mobilenet_v3_large_320_fpn(weights=W.COCO_V1).to(device).eval()


@torch.no_grad()
def add_class(model, init: str = "small_normal", prior: float = 0.01, seed: int = 0):
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS}")
    pred = model.roi_heads.box_predictor
    old_c, in_f = pred.cls_score.weight.shape
    g = torch.Generator().manual_seed(seed)
    cls = nn.Linear(in_f, old_c + 1)
    box = nn.Linear(in_f, (old_c + 1) * 4)
    cls.weight[:old_c] = pred.cls_score.weight
    cls.bias[:old_c] = pred.cls_score.bias
    cls.weight[old_c:] = torch.randn(1, in_f, generator=g) * 0.01
    cls.bias[old_c:] = 0.0 if init == "small_normal" else math.log(prior / (1 - prior))
    box.weight[: old_c * 4] = pred.bbox_pred.weight
    box.bias[: old_c * 4] = pred.bbox_pred.bias
    box.weight[old_c * 4:] = torch.randn(4, in_f, generator=g) * 0.001
    box.bias[old_c * 4:] = 0.0
    dev = pred.cls_score.weight.device
    pred.cls_score, pred.bbox_pred = cls.to(dev), box.to(dev)
    model.new_class_index = old_c
    return model


def protect_old_slots(model, include_background: bool = False):
    """Arm B: zero the gradient of the old classes' rows in cls_score and bbox_pred.
    Returns hook handles. Weight decay must be off for these params or the rows still drift."""
    pred = model.roi_heads.box_predictor
    k = model.new_class_index
    start = 0 if include_background else 1

    def mask_rows(n_per_class):
        def hook(grad):
            grad = grad.clone()
            grad[start * n_per_class: k * n_per_class] = 0
            return grad
        return hook

    return [p.register_hook(mask_rows(n)) for p, n in
            ((pred.cls_score.weight, 1), (pred.cls_score.bias, 1),
             (pred.bbox_pred.weight, 4), (pred.bbox_pred.bias, 4))]


@torch.no_grad()
def detect(model, images, batch_size: int = 4, device="cpu"):
    """Run in small batches (one 200-image batch used >12 GB). Returns list of CPU dicts."""
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        batch = [im.to(device) for im in images[i:i + batch_size]]
        out += [{k: v.cpu() for k, v in d.items()} for d in model(batch)]
    return out
