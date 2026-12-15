"""Inspect an export: build splits.json, report counts, box sizes after the model's resize,
the stretched-image check, the collision drop, and a ten-image grid.

  python -m data.inspect_dataset --root data/raw/v5
  python -m data.inspect_dataset --smoke     # builds and inspects a fake export
Exits with code 2 (and writes nothing to splits.json's final path) if a stop condition fires:
  * the images look stretched to one fixed square size, or
  * more than --max_drop (default 0.25) of source photos are dropped for carrot/broccoli,
unless --ack_stop is passed after the user has looked.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from data.dataset import build_splits


def model_resize() -> tuple[int, int]:
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
    m = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None)
    return int(m.transform.min_size[0]), int(m.transform.max_size)


def resize_scale(w, h, min_size, max_size):  # same rule as GeneralizedRCNNTransform
    return min(min_size / min(w, h), max_size / max(w, h))


def stretched_check(root: Path, info: dict) -> dict:
    sizes = Counter()
    for js in Path(root).glob("*/_annotations.coco.json"):
        for im in json.loads(js.read_text())["images"]:
            sizes[(im["width"], im["height"])] += 1
    top, n_top = sizes.most_common(1)[0]
    total = sum(sizes.values())
    meta_p = Path(root) / "version_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    pre = meta.get("version", {}).get("preprocessing") if isinstance(meta.get("version"), dict) else None
    fmt = str(((pre or {}).get("resize") or {}).get("format", "")).lower()
    fixed_square = top[0] == top[1] and n_top / total > 0.9
    if "stretch" in fmt:
        mode = "stretched"
    elif "fit" in fmt:
        mode = "letterboxed"  # aspect ratio kept, padded to the square
    else:
        mode = "unknown_fixed_square" if fixed_square else "not_fixed_square"
    suspicious = mode in ("stretched", "unknown_fixed_square")
    return {"distinct_sizes": len(sizes), "most_common_size": list(top), "most_common_share": n_top / total,
            "resize_mode": mode,
            "preprocessing_from_api": pre, "looks_stretched_to_square": suspicious}


def grid(info, root: Path, out: Path, n=10, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as pa
    import matplotlib.pyplot as plt
    from PIL import Image

    items = info["splits"]["train"]
    pick = random.Random(seed).sample(items, min(n, len(items)))
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, it in zip(axes.flat, pick):
        ax.imshow(Image.open(root / it["file"]).convert("RGB"))
        for b, lab in zip(it["boxes"], it["source_labels"]):
            ax.add_patch(pa.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, color="lime", lw=2))
            ax.text(b[0], b[1], lab, color="black", backgroundcolor="lime", fontsize=7)
        ax.set_title(f"{Path(it['file']).name[:28]} ({len(it['copies'])} copies)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw/v5"))
    ap.add_argument("--out", type=Path, default=Path("outputs/dataset"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_drop", type=float, default=0.25)
    ap.add_argument("--ack_stop", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        from data.download import make_fake_export
        a.root = make_fake_export(Path("outputs/smoke/raw"))
        a.out = Path("outputs/smoke/dataset")
    a.out.mkdir(parents=True, exist_ok=True)

    info = build_splits(a.root, seed=a.seed)
    mn, mx = model_resize()
    st = stretched_check(a.root, info)
    copies = Counter(len(it["copies"]) for v in info["splits"].values() for it in v)
    copies.update(len(g) for g in info["dropped_collision_photos"])
    report = {"root": str(a.root),
              "copies_per_photo_histogram": {str(k): copies[k] for k in sorted(copies)}, "model_resize": {"min_size": mn, "max_size": mx}, "stretch_check": st,
              "n_files": info["n_files"], "n_source_photos": info["n_source_photos"],
              "collision_classes": info["collision_classes"],
              "n_dropped_photos": len(info["dropped_collision_photos"]),
              "dropped_fraction": info["dropped_fraction"], "per_split": {}}
    all_sides = []
    for k, items in info["splits"].items():
        sides = []
        for it in items:
            s = resize_scale(it["width"], it["height"], mn, mx)
            for b in it["boxes"]:
                w, h = (b[2] - b[0]) * s, (b[3] - b[1]) * s
                sides.append(((w * h) ** 0.5, min(w, h)))
        all_sides += sides
        report["per_split"][k] = {"source_photos": len(items), "boxes": len(sides),
                                  "images_without_boxes": sum(1 for it in items if not it["boxes"]),
                                  "source_classes": dict(Counter(lab for it in items for lab in it["source_labels"]))}
    nb = max(len(all_sides), 1)
    report["box_size_after_resize"] = {
        "n_boxes": len(all_sides),
        "share_sqrt_area_lt16": sum(s < 16 for s, _ in all_sides) / nb,
        "share_sqrt_area_lt32": sum(s < 32 for s, _ in all_sides) / nb,
        "share_min_side_lt16": sum(m < 16 for _, m in all_sides) / nb,
        "share_min_side_lt32": sum(m < 32 for _, m in all_sides) / nb,
    }
    (a.out / "dataset_report.json").write_text(json.dumps(report, indent=2))
    (a.out / "dropped_for_armC.json").write_text(json.dumps(info["dropped_collision_photos"], indent=2))
    grid(info, a.root, a.out / "grid10.png", seed=a.seed)
    print(json.dumps(report, indent=2))

    stops = []
    if max(copies) > 3:
        print(f"WARNING: some source photos have up to {max(copies)} files; v5 should have 3 per photo. "
              "These are exact or near-exact duplicate photos, or a grouping problem. Check the histogram.")
    if st["looks_stretched_to_square"]:
        stops.append(f"images look {st['resize_mode']} to {st['most_common_size']} (share {st['most_common_share']:.2%})")
    if info["dropped_fraction"] > a.max_drop:
        stops.append(f"carrot/broccoli drop removes {info['dropped_fraction']:.1%} of source photos "
                     f"(> {a.max_drop:.0%})")
    if report["box_size_after_resize"]["share_sqrt_area_lt32"] > 0.3:
        print("!!! LOUD FLAG: over 30% of vegetable boxes are under 32 px (sqrt area) after the "
              f"{mn}/{mx} resize. Small-object recall will cap AP@0.5. !!!")
    target = a.out / "splits.json"
    if stops and not a.ack_stop:
        (a.out / "splits.PENDING.json").write_text(json.dumps(info, indent=2))
        print("\nSTOP (show the user before continuing):\n  - " + "\n  - ".join(stops))
        print(f"splits written to {a.out / 'splits.PENDING.json'} only; rerun with --ack_stop once approved.")
        sys.exit(2)
    target.write_text(json.dumps(info, indent=2))
    print(f"\nwrote {target}, {a.out / 'dropped_for_armC.json'}, {a.out / 'grid10.png'}")


if __name__ == "__main__":
    main()
