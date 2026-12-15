"""Pick ordinary COCO val2017 photos for M2 (forgetting) and the adapter identity test.

Excludes every image with any COCO 'food' supercategory annotation (this removes carrot and
broccoli and anything a vegetable detector could legitimately fire on). Sampling is seeded.
  --n_m2 200 photos for M2, --n_dev 20 disjoint dev photos (identity test, thresholds);
  at least --min_people dev photos contain a person.
Images come from the official COCO bucket (s3.amazonaws.com/images.cocodataset.org).
  python prepare_m2_photos.py --smoke     # 4 + 4 photos into outputs/smoke/m2
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

BASE = "https://s3.amazonaws.com/images.cocodataset.org"


def fetch(url, dest: Path, tries=4):
    if dest.exists() and dest.stat().st_size > 0:
        return
    for t in range(tries):
        try:
            urllib.request.urlretrieve(url, dest)
            return
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2 ** t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", type=Path, default=Path("data/coco/annotations/instances_val2017.json"))
    ap.add_argument("--out", type=Path, default=Path("data/m2"))
    ap.add_argument("--n_m2", type=int, default=200)
    ap.add_argument("--n_dev", type=int, default=20)
    ap.add_argument("--min_people", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_m2, a.n_dev, a.min_people, a.out = 4, 4, 2, Path("outputs/smoke/m2")

    d = json.loads(a.ann.read_text())
    food = {c["id"] for c in d["categories"] if c["supercategory"] == "food"}
    person = next(c["id"] for c in d["categories"] if c["name"] == "person")
    cats_of = {}
    for an in d["annotations"]:
        cats_of.setdefault(an["image_id"], set()).add(an["category_id"])
    ok = sorted(i for i, cs in cats_of.items() if not cs & food)  # images with >=1 object, no food
    rng = random.Random(a.seed)
    rng.shuffle(ok)
    with_p = [i for i in ok if person in cats_of[i]]
    dev = with_p[: a.min_people]
    dev += [i for i in ok if i not in set(dev)][: a.n_dev - len(dev)]
    m2 = [i for i in ok if i not in set(dev)][: a.n_m2]
    ims = {im["id"]: im for im in d["images"]}
    lic = {li["id"]: li for li in d["licenses"]}
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    manifest = {"seed": a.seed, "excluded_supercategory": "food", "dev": [], "m2": []}
    for name, ids in (("dev", dev), ("m2", m2)):
        for i in ids:
            im = ims[i]
            fetch(f"{BASE}/val2017/{im['file_name']}", a.out / "images" / im["file_name"])
            manifest[name].append({"id": i, "file": im["file_name"], "has_person": person in cats_of[i],
                                   "license": lic[im["license"]]["name"], "flickr_url": im.get("flickr_url")})
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"dev={len(manifest['dev'])} (with person: {sum(x['has_person'] for x in manifest['dev'])}) "
          f"m2={len(manifest['m2'])} -> {a.out}")


if __name__ == "__main__":
    main()
