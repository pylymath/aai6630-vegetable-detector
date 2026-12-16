# AAI 6630 final project: teaching a COCO detector one new class

Base model: torchvision `fasterrcnn_mobilenet_v3_large_320_fpn`, weights `COCO_V1`.
New class: `vegetable`, at label index 91. Data: Roboflow Universe `test-on9hk/vegetables-kacga`
v5 (see `DATASET.md`). No Ultralytics.

- **M1:** AP@0.5 for `vegetable` on the held-out test split (`eval_m1.py`).
- **M2:** the share of the original model's confident detections (score ≥ 0.5) that survive, on 200
  food-free COCO val2017 photos (`eval_m2.py`).

## Layout
| Path | What |
|---|---|
| `data/formats.py` | COCO / YOLO / VOC readers → clipped xyxy; drops boxes under 1 px |
| `data/download.py` | Roboflow download (key from `ROBOFLOW_API_KEY` only); `--smoke` builds a fake export |
| `data/dataset.py` | grouping by photo (name stem + 8-way pHash), Gate A class map, 70/15/15 splits, `VegDataset` |
| `data/inspect_dataset.py` | report, `splits.json`, dropped list for arm C, box sizes after resize, 10-image grid, STOP checks |
| `adapter/adapter.py` | grows the Faster R-CNN predictor 91 → 92; `protect_old_slots`; batched `detect` |
| `adapter/identity_check.py` | before/after detections on dev photos; picks the init |
| `adapter/NOTES.md` | how RetinaNet, FCOS and SSD would differ (checked against source; documentation only) |
| `prepare_negatives.py` | seeded pick of 600 food-free COCO train2017 photos for arm E |
| `prepare_m2_photos.py` | seeded pick of 20 dev and 200 M2 COCO val photos with no food |
| `timing.py` | measured s/step and projection |
| `train.py` | arms A–D, LP→FT, LR sweep, budget guard (`--budget_minutes`, `--yes`) |
| `eval_m1.py`, `eval_m2.py` | the two metrics plus the collision table |
| `colab.ipynb` | the full run on a GPU |
| `tests/` | format, dataset-leak, hash-grouping and adapter tests |

Every script has `--smoke`, which runs on CPU in seconds against a fake Roboflow-style export.

## Arms
A naive LP-FT · B protected old slots (`--protect`) · C pseudo-label replay (`--replay`) ·
D surgical stage 2 (`--protect --surgical`) · E replay plus food-free COCO negatives. `--select constrained`
chooses the learning rate by val AP among rates that keep dev-photo survival above `--min_survival`.
See the docstring in `train.py`; results so far are in `RESULTS.md`.

## Status
Verified here on CPU:
- All tests pass and ruff is clean.
- Every `--smoke` passes, and all four arms train and save.
- Protected rows stay bit-identical in B and D.
- The budget guard refuses over-budget runs.
- The identity test passes on 20 real COCO photos.

Not yet run: anything on the real Roboflow data, and all GPU training and evaluation.
