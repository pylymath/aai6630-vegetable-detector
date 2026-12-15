import json

import pytest

from data.formats import normalize_box, read_coco, read_voc, read_yolo


def test_xyxy_passthrough():
    assert normalize_box([10, 20, 30, 40], "xyxy", 100, 100) == [10, 20, 30, 40]


def test_xywh():
    assert normalize_box([10, 20, 5, 6], "xywh", 100, 100) == [10, 20, 15, 26]


def test_yolo_norm():
    assert normalize_box([0.5, 0.5, 0.2, 0.4], "cxcywh_norm", 200, 100) == pytest.approx([80, 30, 120, 70])


def test_clip():
    assert normalize_box([-5, -5, 150, 50], "xyxy", 100, 100) == [0, 0, 100, 50]


def test_swapped_corners():
    assert normalize_box([30, 40, 10, 20], "xyxy", 100, 100) == [10, 20, 30, 40]


def test_tiny_dropped():
    assert normalize_box([10, 10, 10.5, 30], "xyxy", 100, 100) is None
    assert normalize_box([200, 200, 300, 300], "xyxy", 100, 100) is None  # fully outside


def test_unknown_format():
    with pytest.raises(ValueError):
        normalize_box([0, 0, 1, 1], "nope", 10, 10)


def test_read_coco(tmp_path):
    d = {"categories": [{"id": 1, "name": "potato"}],
         "images": [{"id": 0, "file_name": "a.jpg", "width": 50, "height": 40}],
         "annotations": [{"image_id": 0, "category_id": 1, "bbox": [5, 5, 10, 10]},
                         {"image_id": 0, "category_id": 1, "bbox": [5, 5, 0.2, 10]}]}
    p = tmp_path / "c.json"
    p.write_text(json.dumps(d))
    recs, dropped = read_coco(p)
    assert recs[0].boxes == [[5, 5, 15, 15]] and recs[0].labels == ["potato"] and dropped == 1


def test_read_yolo(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.5 0.5 0.5 0.5\n1 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3\n")
    rec, dropped = read_yolo(p, ["a", "b"], 100, 100, "a.jpg")
    assert rec.boxes[0] == pytest.approx([25, 25, 75, 75])
    assert rec.boxes[1] == pytest.approx([10, 10, 30, 30]) and rec.labels == ["a", "b"] and dropped == 0


def test_read_voc(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text("<annotation><filename>a.jpg</filename><size><width>60</width><height>30</height></size>"
                 "<object><name>onion</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>70</xmax><ymax>20</ymax>"
                 "</bndbox></object></annotation>")
    rec, _ = read_voc(p)
    assert rec.boxes == [[1, 2, 60, 20]] and rec.labels == ["onion"]
