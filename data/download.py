"""Download a Roboflow Universe export (COCO JSON) for test-on9hk/vegetables-kacga.

The API key is read ONLY from the ROBOFLOW_API_KEY environment variable, so it never lands
in a file, a command line, or shell history. Version metadata is saved with every field
whose name mentions "key" removed.

  PowerShell:  $env:ROBOFLOW_API_KEY = "<your key>"
               python -m data.download --version 5
  --smoke      writes a small fake export in Roboflow's layout (no network, no key).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

WORKSPACE, PROJECT = "test-on9hk", "vegetables-kacga"
FORBIDDEN_VERSIONS = {3, 4}  # stretched to 416x416 per the public page; user said do not use


def _scrub(obj):
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items() if "key" not in k.lower()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


def download(version: int, out: Path) -> Path:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("ROBOFLOW_API_KEY is not set. PowerShell: $env:ROBOFLOW_API_KEY = \"...\"")
    import requests
    from roboflow import Roboflow

    dest = out / f"v{version}"
    ds = Roboflow(api_key=key).workspace(WORKSPACE).project(PROJECT).version(version).download(
        "coco", location=str(dest), overwrite=True)
    r = requests.get(f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/{version}",
                     params={"api_key": key}, timeout=60)
    meta = _scrub(r.json()) if r.ok else {"error": f"HTTP {r.status_code}"}
    (dest / "version_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"downloaded to {ds.location}; metadata in {dest / 'version_meta.json'}")
    return dest


def make_fake_export(dest: Path, n_photos: int = 24, seed: int = 0) -> Path:
    """Fake export shaped like Roboflow's v5: all in train/, 3 augmented copies per photo
    (flips / 90-degree rotations), names '<stem>_jpg.rf.<hash>.jpg', one COCO json."""
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    classes = ["vegetables", "potato", "onion", "carrot", "broccoli", "eggplant"]  # id 0 = RF supercategory
    tdir = dest / "train"
    tdir.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for p in range(n_photos):
        w, h = rng.choice([(640, 480), (480, 640), (800, 600)])
        base = Image.new("RGB", (w, h), tuple(rng.randrange(256) for _ in range(3)))
        d = ImageDraw.Draw(base)
        for _ in range(30):  # texture so perceptual hashes differ between photos
            x, y = rng.randrange(w), rng.randrange(h)
            d.ellipse([x, y, x + rng.randrange(10, 120), y + rng.randrange(10, 120)],
                      fill=tuple(rng.randrange(256) for _ in range(3)))
        boxes = []
        for _ in range(rng.randint(1, 3)):
            bw, bh = rng.randint(8, 200), rng.randint(8, 200)
            x, y = rng.randint(0, w - bw), rng.randint(0, h - bh)
            cid = rng.choice([1, 2, 5]) if rng.random() > 0.15 else rng.choice([3, 4])
            boxes.append((x, y, x + bw, y + bh, cid))
            d.rectangle([x, y, x + bw, y + bh], outline=(255, 255, 255), width=3)
        for c in range(3):
            op = rng.choice(["none", "hflip", "vflip", "rot90", "rot270"])
            im, bx = base, list(boxes)
            W, H = w, h
            if op == "hflip":
                im = base.transpose(Image.FLIP_LEFT_RIGHT)
                bx = [(W - x2, y1, W - x1, y2, c_) for x1, y1, x2, y2, c_ in boxes]
            elif op == "vflip":
                im = base.transpose(Image.FLIP_TOP_BOTTOM)
                bx = [(x1, H - y2, x2, H - y1, c_) for x1, y1, x2, y2, c_ in boxes]
            elif op == "rot90":  # PIL ROTATE_90 is counter-clockwise
                im = base.transpose(Image.ROTATE_90)
                bx = [(y1, W - x2, y2, W - x1, c_) for x1, y1, x2, y2, c_ in boxes]
            elif op == "rot270":
                im = base.transpose(Image.ROTATE_270)
                bx = [(H - y2, x1, H - y1, x2, c_) for x1, y1, x2, y2, c_ in boxes]
            iid = len(images)
            fname = f"photo{p:03d}_jpg.rf.{rng.getrandbits(64):016x}.jpg"
            im.save(tdir / fname, quality=92)
            images.append({"id": iid, "file_name": fname, "width": im.width, "height": im.height})
            for x1, y1, x2, y2, c_ in bx:
                anns.append({"id": len(anns), "image_id": iid, "category_id": c_,
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    coco = {"images": images, "annotations": anns,
            "categories": [{"id": i, "name": n, "supercategory": "vegetables" if i else "none"}
                           for i, n in enumerate(classes)]}
    (tdir / "_annotations.coco.json").write_text(json.dumps(coco))
    (dest / "version_meta.json").write_text(json.dumps({"fake": True}))
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        d = make_fake_export(a.out / "smoke")
        print(f"fake export written to {d}")
        return
    if a.version in FORBIDDEN_VERSIONS:
        sys.exit(f"v{a.version} is stretched to a fixed square; not allowed (see DATASET.md).")
    download(a.version, a.out)


if __name__ == "__main__":
    main()
