"""M2: how many of the ORIGINAL model's confident detections survive after training.

A base detection (score >= --conf, any COCO class) survives if the trained model produces a
detection of the same class with IoU >= --iou and score >= --conf (greedy one-to-one matching,
highest base score first). Also counts new-class ('vegetable') detections >= --conf on these
photos, which contain no food at all, so each one is a false positive.
  python eval_m2.py --ckpt runs/A/final.pt [--split m2]
  python eval_m2.py --smoke
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torchvision.ops import box_iou

from adapter.adapter import detect
from common import load_image, load_model, pick_device, write_json

NEW = 91


def survival(base: list[dict], new: list[dict], conf=0.5, iou=0.5) -> dict:
    tot, surv = defaultdict(int), defaultdict(int)
    for b, n in zip(base, new):
        used = torch.zeros(len(n["scores"]), dtype=torch.bool)
        order = torch.argsort(b["scores"], descending=True)
        for k in order:
            if b["scores"][k] < conf or int(b["labels"][k]) == NEW:
                continue
            lab = int(b["labels"][k])
            tot[lab] += 1
            cand = (n["labels"] == lab) & (n["scores"] >= conf) & ~used
            if cand.any():
                ious = box_iou(b["boxes"][k][None], n["boxes"])[0]
                ious[~cand] = -1
                j = int(ious.argmax())
                if ious[j] >= iou:
                    used[j] = True
                    surv[lab] += 1
    T, S = sum(tot.values()), sum(surv.values())
    fp = sum(int(((n["labels"] == NEW) & (n["scores"] >= conf)).sum()) for n in new)
    return {"confident_base_dets": T, "survived": S, "survival_rate": S / T if T else float("nan"),
            "new_class_dets_on_food_free_photos": fp,
            "per_class": {lab: {"base": tot[lab], "survived": surv[lab]} for lab in sorted(tot)}}


def photos(manifest: Path, split: str):
    m = json.loads(Path(manifest).read_text())
    return [manifest.parent / "images" / p["file"] for p in m[split]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=False)
    ap.add_argument("--manifest", type=Path, default=Path("data/m2/manifest.json"))
    ap.add_argument("--split", default="m2", choices=["m2", "dev"])
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.manifest, a.ckpt = Path("outputs/smoke/m2/manifest.json"), a.ckpt or Path("outputs/smoke/runs/A/final.pt")
    if a.ckpt is None:
        ap.error("--ckpt is required")
    dev = pick_device(a.device)
    imgs = [load_image(p) for p in photos(a.manifest, a.split)]
    base_model, _ = load_model(None, dev)
    base = detect(base_model, imgs, device=dev)
    del base_model
    model, meta = load_model(a.ckpt, dev)
    res = survival(base, detect(model, imgs, device=dev), a.conf, a.iou)
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as W
    names = W.COCO_V1.meta["categories"]
    res["per_class"] = {names[k]: v for k, v in res["per_class"].items()}
    res.update({"ckpt": str(a.ckpt), "meta": meta, "split": a.split, "n_photos": len(imgs),
                "conf": a.conf, "iou": a.iou})
    out = a.out or a.ckpt.parent / f"m2_{a.split}.json"
    write_json(out, res)
    print(f"M2 ({a.split}, {len(imgs)} photos): {res['survived']}/{res['confident_base_dets']} confident "
          f"detections survive = {res['survival_rate']:.3f}; vegetable FPs: "
          f"{res['new_class_dets_on_food_free_photos']}  -> {out}")


if __name__ == "__main__":
    main()
