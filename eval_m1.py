"""M1: AP@0.5 for the new class 'vegetable' on the held-out split (default: test).

Also writes the collision table: for every ground-truth vegetable box, the highest-scoring
OLD-class detection (score >= --conf) overlapping it with IoU >= 0.5, counted by COCO class,
for the base model and for the trained model. This shows which COCO classes the detector
believes vegetables are, before and after training.
  python eval_m1.py --ckpt runs/A/final.pt [--split test]
  python eval_m1.py --smoke
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from torchvision.ops import box_iou

from adapter.adapter import detect
from common import ap50, load_image, load_model, pick_device, write_json
from data.dataset import load_split

NEW = 91


def new_class_dets(dets):
    return [{"boxes": d["boxes"][d["labels"] == NEW], "scores": d["scores"][d["labels"] == NEW]} for d in dets]


def m1_ap(model, items, root: Path, device) -> float:
    dets = detect(model, [load_image(root / it["file"]) for it in items], device=device)
    return ap50([it["boxes"] for it in items], new_class_dets(dets),
                [(it["width"], it["height"]) for it in items])


def collision_counts(dets, items, conf=0.5) -> Counter:
    c = Counter()
    for d, it in zip(dets, items):
        if not it["boxes"]:
            continue
        gt = torch.tensor(it["boxes"], dtype=torch.float32)
        old = (d["labels"] != NEW) & (d["scores"] >= conf)
        if not old.any():
            c["(none)"] += len(gt)
            continue
        ious = box_iou(gt, d["boxes"][old])
        sc = d["scores"][old][None].expand_as(ious).clone()
        sc[ious < 0.5] = -1
        best = sc.argmax(1)
        for g in range(len(gt)):
            c[int(d["labels"][old][best[g]]) if sc[g, best[g]] >= 0 else "(none)"] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--splits", type=Path, default=Path("outputs/dataset/splits.json"))
    ap.add_argument("--root", type=Path, default=Path("data/raw/v5"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.splits, a.root = Path("outputs/smoke/dataset/splits.json"), Path("outputs/smoke/raw")
        a.ckpt = a.ckpt or Path("outputs/smoke/runs/A/final.pt")
    if a.ckpt is None:
        ap.error("--ckpt is required")
    dev = pick_device(a.device)
    items = load_split(a.splits, a.split)
    imgs = [load_image(a.root / it["file"]) for it in items]
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as W
    names = W.COCO_V1.meta["categories"]

    base_model, _ = load_model(None, dev)
    base_dets = detect(base_model, imgs, device=dev)
    del base_model
    model, meta = load_model(a.ckpt, dev)
    dets = detect(model, imgs, device=dev)
    ap_ = ap50([it["boxes"] for it in items], new_class_dets(dets), [(it["width"], it["height"]) for it in items])

    def named(c):
        return {(names[k] if isinstance(k, int) else k): v for k, v in c.most_common()}
    res = {"ckpt": str(a.ckpt), "meta": meta, "split": a.split, "n_images": len(items),
           "n_boxes": sum(len(it["boxes"]) for it in items), "AP50_vegetable": ap_,
           "collision_table": {"conf": a.conf, "base": named(collision_counts(base_dets, items, a.conf)),
                               "trained": named(collision_counts(dets, items, a.conf))}}
    out = a.ckpt.parent / f"m1_{a.split}.json"
    write_json(out, res)
    print(f"M1 AP@0.5 (vegetable, {a.split}, {len(items)} images, {res['n_boxes']} boxes): {ap_:.4f} -> {out}")
    print("collision table (old-class label on GT vegetable boxes):")
    for k in ("base", "trained"):
        print(f"  {k:8s} {res['collision_table'][k]}")


if __name__ == "__main__":
    main()
