"""Shared helpers: device, checkpoint I/O, image loading, AP@0.5 via pycocotools."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import torch

from adapter.adapter import add_class, load_base


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def save_ckpt(model, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_model(ckpt: Path | None, device, init: str = "small_normal"):
    """ckpt=None -> the untouched COCO model (91 slots)."""
    m = load_base(device)
    if ckpt is None:
        return m, {"name": "base"}
    blob = torch.load(ckpt, map_location=device)
    add_class(m, init=blob["meta"].get("init", init))
    m.load_state_dict(blob["state_dict"])
    return m.eval(), blob["meta"]


def load_image(path: Path) -> torch.Tensor:
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor
    return pil_to_tensor(Image.open(path).convert("RGB")).float() / 255


def ap50(gts: list[list[list[float]]], dets: list[dict], sizes: list[tuple[int, int]]) -> float:
    """Single-class AP@IoU0.5 (COCO 101-point, maxDets=100). gts[i]: xyxy boxes of image i;
    dets[i]: {'boxes': Nx4 xyxy, 'scores': N}."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, res = [], [], []
    for i, ((w, h), g, d) in enumerate(zip(sizes, gts, dets)):
        images.append({"id": i, "width": w, "height": h})
        for b in g:
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1, "iscrowd": 0,
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": (b[2] - b[0]) * (b[3] - b[1])})
        for b, s in zip(d["boxes"].tolist(), d["scores"].tolist()):
            res.append({"image_id": i, "category_id": 1, "score": s,
                        "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    if not anns:
        return float("nan")
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "vegetable"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        if not res:
            return 0.0
        dt = gt.loadRes(res)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[1])


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
