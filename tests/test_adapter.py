"""Fast adapter tests on a randomly initialised model (no weight download)."""
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn

from adapter.adapter import add_class, protect_old_slots


def _model():
    torch.manual_seed(0)
    return fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None, num_classes=91).eval()


def test_shapes_and_copy():
    m = _model()
    old = m.roi_heads.box_predictor
    w, bw = old.cls_score.weight.clone(), old.bbox_pred.weight.clone()
    add_class(m, init="prior")
    p = m.roi_heads.box_predictor
    assert p.cls_score.out_features == 92 and p.bbox_pred.out_features == 368
    assert torch.equal(p.cls_score.weight[:91], w) and torch.equal(p.bbox_pred.weight[:364], bw)
    assert m.new_class_index == 91


def test_protect_zeroes_old_rows_only():
    m = add_class(_model())
    protect_old_slots(m)
    p = m.roi_heads.box_predictor
    x = torch.randn(5, p.cls_score.in_features)
    (p.cls_score(x).sum() + p.bbox_pred(x).sum()).backward()
    g, gb = p.cls_score.weight.grad, p.bbox_pred.weight.grad
    assert g[1:91].abs().sum() == 0 and gb[4:364].abs().sum() == 0
    assert g[91].abs().sum() > 0 and g[0].abs().sum() > 0 and gb[364:].abs().sum() > 0
