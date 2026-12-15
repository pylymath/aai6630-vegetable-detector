"""Box format readers for Roboflow exports (COCO JSON, YOLO txt, Pascal VOC xml).

Every reader returns boxes as absolute pixel [x1, y1, x2, y2] floats, clipped to the
image, plus a count of boxes dropped for being under 1 px wide or tall after clipping.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ImageRecord:
    file_name: str
    width: int
    height: int
    boxes: list[list[float]] = field(default_factory=list)  # xyxy, absolute px
    labels: list[str] = field(default_factory=list)  # source class names


def normalize_box(box, fmt: str, width: int, height: int):
    """Convert one box to clipped absolute xyxy. Returns None if under 1 px after clipping.

    fmt: 'xyxy' (absolute), 'xywh' (COCO absolute top-left + size),
         'cxcywh_norm' (YOLO, normalised to [0,1]).
    """
    if fmt == "xyxy":
        x1, y1, x2, y2 = map(float, box)
    elif fmt == "xywh":
        x, y, w, h = map(float, box)
        x1, y1, x2, y2 = x, y, x + w, y + h
    elif fmt == "cxcywh_norm":
        cx, cy, w, h = map(float, box)
        x1, x2 = (cx - w / 2) * width, (cx + w / 2) * width
        y1, y2 = (cy - h / 2) * height, (cy + h / 2) * height
    else:
        raise ValueError(f"unknown box format {fmt!r}")
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, x2 = min(max(x1, 0.0), width), min(max(x2, 0.0), width)
    y1, y2 = min(max(y1, 0.0), height), min(max(y2, 0.0), height)
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return [x1, y1, x2, y2]


def read_coco(json_path: Path) -> tuple[list[ImageRecord], int]:
    d = json.loads(Path(json_path).read_text())
    cats = {c["id"]: c["name"] for c in d["categories"]}
    recs = {im["id"]: ImageRecord(im["file_name"], im["width"], im["height"]) for im in d["images"]}
    dropped = 0
    for a in d.get("annotations", []):
        r = recs[a["image_id"]]
        b = normalize_box(a["bbox"], "xywh", r.width, r.height)
        if b is None:
            dropped += 1
            continue
        r.boxes.append(b)
        r.labels.append(cats[a["category_id"]])
    return list(recs.values()), dropped


def read_yolo(label_path: Path, class_names: list[str], width: int, height: int, file_name: str):
    rec, dropped = ImageRecord(file_name, width, height), 0
    p = Path(label_path)
    if p.exists():
        for line in p.read_text().split("\n"):
            parts = line.split()
            if len(parts) < 5:
                continue
            if len(parts) > 5:  # polygon row: take its bounding box
                xs, ys = list(map(float, parts[1::2])), list(map(float, parts[2::2]))
                b = normalize_box([min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height],
                                  "xyxy", width, height)
            else:
                b = normalize_box(parts[1:5], "cxcywh_norm", width, height)
            if b is None:
                dropped += 1
                continue
            rec.boxes.append(b)
            rec.labels.append(class_names[int(parts[0])])
    return rec, dropped


def read_voc(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w, h = int(float(size.find("width").text)), int(float(size.find("height").text))
    rec, dropped = ImageRecord(root.find("filename").text, w, h), 0
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        b = normalize_box([float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")], "xyxy", w, h)
        if b is None:
            dropped += 1
            continue
        rec.boxes.append(b)
        rec.labels.append(obj.find("name").text)
    return rec, dropped
