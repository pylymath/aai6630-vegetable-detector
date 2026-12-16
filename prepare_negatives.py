"""Pick food-free COCO photos to replay as negatives for arm E.

Uses COCO train2017, so the photos are disjoint from the val2017 photos M2 is measured on.
Excludes every image with any 'food' supercategory annotation (as for M2), keeps only images
with at least one annotation, samples --n of them with a fixed seed, and downloads them from the
official COCO bucket. Arm E's targets for these photos are the base model's own pseudo-labels.
  python prepare_negatives.py --n 600
  python prepare_negatives.py --smoke    # 4 val2017 photos (smoke only), avoiding the M2 smoke ids
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from prepare_m2_photos import BASE, fetch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", type=Path, default=Path("data/coco/annotations/instances_train2017.json"))
    ap.add_argument("--images_split", default="train2017")
    ap.add_argument("--out", type=Path, default=Path("data/neg"))
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--exclude_manifest", type=Path, default=Path("data/m2/manifest.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.ann, a.images_split = Path("data/coco/annotations/instances_val2017.json"), "val2017"
        a.out, a.n, a.exclude_manifest = Path("outputs/smoke/neg"), 4, Path("outputs/smoke/m2/manifest.json")

    d = json.loads(a.ann.read_text())
    food = {c["id"] for c in d["categories"] if c["supercategory"] == "food"}
    cats_of = {}
    for an in d["annotations"]:
        cats_of.setdefault(an["image_id"], set()).add(an["category_id"])
    exclude = set()
    if a.exclude_manifest.exists():
        m = json.loads(a.exclude_manifest.read_text())
        exclude = {x["id"] for k in ("dev", "m2") for x in m.get(k, [])}
    ok = sorted(i for i, cs in cats_of.items() if not cs & food and i not in exclude)
    rng = random.Random(a.seed)
    pick = rng.sample(ok, min(a.n, len(ok)))
    ims = {im["id"]: im for im in d["images"]}
    lic = {li["id"]: li for li in d["licenses"]}
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in pick:
        im = ims[i]
        fetch(f"{BASE}/{a.images_split}/{im['file_name']}", a.out / "images" / im["file_name"])
        rows.append({"id": i, "file": im["file_name"], "license": lic[im["license"]]["name"]})
    manifest = {"seed": a.seed, "split": a.images_split, "excluded_supercategory": "food",
                "n_candidates": len(ok), "images": rows}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(rows)} negatives from {a.images_split} ({len(ok)} food-free candidates) -> {a.out}")


if __name__ == "__main__":
    main()
