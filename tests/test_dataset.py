import json

from data.dataset import build_splits, source_stem
from data.download import make_fake_export


def test_source_stem():
    assert source_stem("IMG_12_jpg.rf.abcdef.jpg") == "IMG_12_jpg"
    assert source_stem("plain.jpg") == "plain"


def test_hash_merges_renamed_copies(tmp_path):
    root = make_fake_export(tmp_path / "raw", n_photos=8)
    js = root / "train" / "_annotations.coco.json"
    d = json.loads(js.read_text())
    for i, im in enumerate(d["images"]):  # break name-based grouping entirely
        new = f"file{i:03d}.jpg"
        (root / "train" / im["file_name"]).rename(root / "train" / new)
        im["file_name"] = new
    js.write_text(json.dumps(d))
    info = build_splits(root)
    assert info["n_files"] == 24 and info["n_source_photos"] == 8


def test_no_photo_in_two_splits(tmp_path):
    info = build_splits(make_fake_export(tmp_path / "raw", n_photos=20))
    seen = {}
    for k, items in info["splits"].items():
        for it in items:
            for c in it["copies"]:
                assert c not in seen
                seen[c] = k
    dropped = {c for g in info["dropped_collision_photos"] for c in g}
    assert not dropped & set(seen)
    for items in info["splits"].values():
        for it in items:
            assert all(lab not in ("carrot", "broccoli") for lab in it["source_labels"])


def test_shared_stem_does_not_merge_distinct_photos(tmp_path):
    # Roboflow turns Cyrillic names into dashes, so different photos can share one stem.
    root = make_fake_export(tmp_path / "raw", n_photos=8)
    js = root / "train" / "_annotations.coco.json"
    d = json.loads(js.read_text())
    for i, im in enumerate(d["images"]):
        new = f"-------58_jpg.rf.{i:016x}.jpg"
        (root / "train" / im["file_name"]).rename(root / "train" / new)
        im["file_name"] = new
    js.write_text(json.dumps(d))
    info = build_splits(root)
    assert info["n_files"] == 24 and info["n_source_photos"] == 8
