"""Group, de-duplicate, filter and split the Roboflow export; torch Dataset for the result.

Rules (Gate A, option b):
  * every source class that is not a COCO class -> one new class "vegetable" (label id 91);
  * any source photo with a box of a class that IS a COCO class (expected: carrot, broccoli)
    is dropped from ALL splits, and the list is kept for arm C;
  * splits are 70/15/15 by source photo, never by file;
  * one canonical copy per source photo in every split (train adds a random h-flip at load time).
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from data.formats import ImageRecord, read_coco

VEGETABLE_ID = 91  # COCO_V1 head has indices 0..90; the new class takes the next slot
EXPECTED_COLLISIONS = {"carrot", "broccoli"}
HASH_THRESHOLD = 6  # max Hamming distance (of 64 bits) to call two differently named files the same photo
SAME_STEM_THRESHOLD = 12  # looser bar when the Roboflow name stems also agree
# A shared stem alone is NOT evidence: Roboflow replaces non-Latin (e.g. Cyrillic) characters
# with '-', so unrelated photos can share stems like '-------58_jpg'.


def coco_category_names() -> list[str]:
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as W
    return list(W.COCO_V1.meta["categories"])


def _norm(name: str) -> str:
    n = re.sub(r"[^a-z ]", " ", name.lower()).strip()
    n = re.sub(r"\s+", " ", n)
    return n[:-1] if n.endswith("s") and not n.endswith("ss") else n


def source_stem(file_name: str) -> str:
    name = Path(file_name).name
    return name.split(".rf.")[0] if ".rf." in name else Path(name).stem


def load_export(root: Path) -> list[tuple[ImageRecord, Path]]:
    out = []
    for js in sorted(Path(root).glob("*/_annotations.coco.json")):
        recs, dropped = read_coco(js)
        if dropped:
            print(f"[formats] {js.parent.name}: dropped {dropped} boxes under 1 px")
        out += [(r, js.parent / r.file_name) for r in recs]
    if not out:
        raise FileNotFoundError(f"no */_annotations.coco.json under {root}")
    return out


def class_map(source_names: set[str]) -> tuple[dict[str, str], set[str]]:
    """Return ({source name -> 'vegetable' or 'collision'}, collisions). Fails on unexpected collisions."""
    coco = {_norm(c) for c in coco_category_names() if c != "N/A"}
    m, coll = {}, set()
    for n in sorted(source_names):
        if _norm(n) in coco:
            m[n] = "collision"
            coll.add(n)
        else:
            m[n] = "vegetable"
    unexpected = {_norm(c) for c in coll} - EXPECTED_COLLISIONS
    if unexpected:
        raise RuntimeError(f"source classes also in COCO beyond carrot/broccoli: {sorted(unexpected)}. "
                           "This is a new Gate A situation; stop and ask.")
    return m, coll


def dihedral_hashes(path: Path) -> np.ndarray:
    """64-bit pHash of the image under all 8 flips/rotations, as uint64[8]."""
    import imagehash
    from PIL import Image

    im = Image.open(path).convert("L")
    T = Image.Transpose
    ims = [im, im.transpose(T.ROTATE_90), im.transpose(T.ROTATE_180), im.transpose(T.ROTATE_270)]
    ims += [x.transpose(T.FLIP_LEFT_RIGHT) for x in ims]
    out = []
    for x in ims:
        bits = imagehash.phash(x).hash.flatten()
        out.append(int("".join("1" if b else "0" for b in bits), 2))
    return np.array(out, dtype=np.uint64)


def _popcount(a: np.ndarray) -> np.ndarray:
    return np.bitwise_count(a) if hasattr(np, "bitwise_count") else \
        np.unpackbits(a.view(np.uint8).reshape(*a.shape, 8), axis=-1).sum(-1)


def group_files(files: list[Path], hashes: np.ndarray) -> list[int]:
    """Union-find: two files are one photo if their pHashes match under any of the 8 flips/rotations
    (distance <= SAME_STEM_THRESHOLD if name stems agree, else <= HASH_THRESHOLD)."""
    n = len(files)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    stems = np.array([source_stem(f.name) for f in files])
    ident = hashes[:, 0]
    for i in range(n):  # compare file i's 8 variants against everyone's identity hash
        d = _popcount(hashes[i][:, None] ^ ident[None, :]).min(0)
        thr = np.where(stems == stems[i], SAME_STEM_THRESHOLD, HASH_THRESHOLD)
        for j in np.nonzero(d <= thr)[0]:
            if j != i:
                union(i, int(j))
    return [find(i) for i in range(n)]


def build_splits(root: Path, seed: int = 0, ratios=(0.70, 0.15, 0.15)) -> dict:
    items = load_export(root)
    recs = [r for r, _ in items]
    files = [p for _, p in items]
    cmap, collisions = class_map({lab for r in recs for lab in r.labels})
    hashes = np.stack([dihedral_hashes(f) for f in files])
    gid = group_files(files, hashes)
    groups = defaultdict(list)
    for i, g in enumerate(gid):
        groups[g].append(i)

    rng = random.Random(seed)
    kept, dropped = [], []
    for g, idx in sorted(groups.items()):
        has_coll = any(cmap[lab] == "collision" for i in idx for lab in recs[i].labels)
        (dropped if has_coll else kept).append(sorted(idx, key=lambda i: files[i].name))
    rng.shuffle(kept)
    n = len(kept)
    n_tr, n_va = round(ratios[0] * n), round(ratios[1] * n)
    parts = {"train": kept[:n_tr], "val": kept[n_tr:n_tr + n_va], "test": kept[n_tr + n_va:]}

    def entry(idx):
        # Hashes alone cannot tell which augmented copy is upright, so the canonical copy is a
        # seeded pick; the choice is recorded so it is reproducible and auditable.
        c = rng.choice(idx)
        r = recs[c]
        boxes = [b for b, lab in zip(r.boxes, r.labels) if cmap[lab] == "vegetable"]
        return {"file": str(files[c].relative_to(root)), "width": r.width, "height": r.height,
                "boxes": boxes, "source_labels": [lab for lab in r.labels if cmap[lab] == "vegetable"],
                "copies": [str(files[i].relative_to(root)) for i in idx], "canonical_pick": "seeded"}

    splits = {k: [entry(idx) for idx in v] for k, v in parts.items()}
    coco_names = coco_category_names()
    coco_idx = {_norm(c): i for i, c in enumerate(coco_names) if c != "N/A"}

    def armc_entry(idx):  # dropped photos keep ALL boxes: carrot/broccoli -> COCO slot, rest -> 91
        c = rng.choice(idx)
        r = recs[c]
        labels = [coco_idx[_norm(lab)] if cmap[lab] == "collision" else VEGETABLE_ID for lab in r.labels]
        return {"file": str(files[c].relative_to(root)), "width": r.width, "height": r.height,
                "boxes": r.boxes, "labels": labels, "source_labels": r.labels, "canonical_pick": "seeded"}
    total_photos = len(kept) + len(dropped)
    return {
        "seed": seed, "ratios": list(ratios), "hash_threshold": HASH_THRESHOLD, "same_stem_threshold": SAME_STEM_THRESHOLD,
        "vegetable_label_id": VEGETABLE_ID, "class_map": cmap, "collision_classes": sorted(collisions),
        "n_files": len(files), "n_source_photos": total_photos,
        "dropped_collision_photos": [[str(files[i].relative_to(root)) for i in idx] for idx in dropped],
        "dropped_fraction": (len(dropped) / total_photos) if total_photos else 0.0,
        "splits": splits,
        "armC_extra": [armc_entry(idx) for idx in dropped],
    }


def item_path(it: dict, root: Path) -> Path:
    return Path(it["abs_path"]) if "abs_path" in it else Path(root) / it["file"]


def load_split(splits_json: Path, split: str) -> list[dict]:
    d = json.loads(Path(splits_json).read_text())
    return d["armC_extra"] if split == "armC_extra" else d["splits"][split]


class VegDataset:
    """torch-style dataset over a list of split entries. Images in [0,1], boxes xyxy.
    Labels: entry['labels'] if present, else 91 (vegetable) for every box. `extra` maps a file
    to additional (boxes, labels), e.g. pseudo-labels for arm C. Train mode adds a random h-flip."""

    def __init__(self, items: list[dict], root: Path, train: bool = False, seed: int = 0, extra=None):
        self.items, self.root, self.train = items, Path(root), train
        self.rng, self.extra = random.Random(seed), extra or {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor

        it = self.items[i]
        img = pil_to_tensor(Image.open(item_path(it, self.root)).convert("RGB")).float() / 255
        boxes = list(it["boxes"])
        labels = list(it.get("labels", [VEGETABLE_ID] * len(boxes)))
        eb, el = self.extra.get(it["file"], ([], []))
        boxes, labels = boxes + list(eb), labels + list(el)
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.train and self.rng.random() < 0.5:
            img = img.flip(-1)
            w = img.shape[-1]
            boxes = torch.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], 1)
        return img, {"boxes": boxes, "labels": torch.tensor(labels, dtype=torch.int64), "image_id": i}


def collate(batch):
    return tuple(zip(*batch))
