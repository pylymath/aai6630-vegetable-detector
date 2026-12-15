"""Identity test: after add_class (before any training) the model must reproduce the original
model's detections on non-vegetable photos, and the new class must emit nothing.

Pass criteria, per init:
  * every original detection with score >= --conf is matched in the adapted output by the same
    label with IoU >= 0.99 and |score difference| <= --score_tol;
  * the adapted model emits no detection of the new class (score >= model's box_score_thresh).
Inits are tried from least to most suppressive; the first that passes is chosen.
  python -m adapter.identity_check                  # data/m2 dev photos (20)
  python -m adapter.identity_check --smoke          # 3 photos
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.ops import box_iou
from torchvision.transforms.functional import pil_to_tensor

from adapter.adapter import INITS, add_class, detect, load_base


def compare(base, new, new_idx, conf, tol):
    rows, ok, n_new, max_dscore = [], True, 0, 0.0
    for b, n in zip(base, new):
        n_new += int((n["labels"] == new_idx).sum())
        keep = b["scores"] >= conf
        for box, lab, sc in zip(b["boxes"][keep], b["labels"][keep], b["scores"][keep]):
            same = n["labels"] == lab
            if same.any():
                ious = box_iou(box[None], n["boxes"][same])[0]
                j = int(ious.argmax())
                iou, sc2 = float(ious[j]), float(n["scores"][same][j])
            else:
                iou, sc2 = 0.0, 0.0
            d = abs(sc2 - float(sc))
            max_dscore = max(max_dscore, d)
            match = iou >= 0.99 and d <= tol
            ok &= match
            rows.append((int(lab), float(sc), sc2, iou, match))
    return ok and n_new == 0, rows, n_new, max_dscore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/m2/manifest.json"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--score_tol", type=float, default=1e-3)
    ap.add_argument("--out", type=Path, default=Path("outputs/identity"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.manifest, a.n, a.out = Path("outputs/smoke/m2/manifest.json"), 3, Path("outputs/smoke/identity")
    man = json.loads(a.manifest.read_text())
    img_dir = a.manifest.parent / "images"
    photos = man["dev"][: a.n]
    if len(photos) < 10 and not a.smoke:
        raise SystemExit("identity test needs at least 10 photos")
    imgs = [pil_to_tensor(Image.open(img_dir / p["file"]).convert("RGB")).float() / 255 for p in photos]

    torch.manual_seed(0)
    base_model = load_base()
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as W
    names = W.COCO_V1.meta["categories"]
    base = detect(base_model, imgs)
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"photos": [p["file"] for p in photos], "with_person": sum(p["has_person"] for p in photos),
               "conf": a.conf, "score_tol": a.score_tol, "results": {}, "chosen": None}
    for init in INITS:
        m = add_class(copy.deepcopy(base_model), init=init)
        new = detect(m, imgs)
        passed, rows, n_new, mx = compare(base, new, m.new_class_index, a.conf, a.score_tol)
        print(f"\n=== init={init}: {'PASS' if passed else 'FAIL'}  "
              f"(new-class detections: {n_new}, max |dscore| on confident dets: {mx:.2e})")
        print(f"{'class':<16}{'before':>8}{'after':>8}{'IoU':>7}  ok")
        for lab, s1, s2, iou, okk in rows:
            print(f"{names[lab]:<16}{s1:8.4f}{s2:8.4f}{iou:7.3f}  {'y' if okk else 'N'}")
        summary["results"][init] = {"pass": passed, "n_confident": len(rows), "new_class_dets": n_new,
                                    "max_abs_score_diff": mx}
        if passed and summary["chosen"] is None:
            summary["chosen"] = init
    (a.out / "identity.json").write_text(json.dumps(summary, indent=2))
    print(f"\nchosen init: {summary['chosen']}  (written to {a.out / 'identity.json'})")
    if summary["chosen"] is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
