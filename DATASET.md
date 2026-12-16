# Dataset: Roboflow Universe `test-on9hk/vegetables-kacga`

## Facts from the public page (NOT yet confirmed from downloaded files)
The page could not be fetched automatically (HTTP 403); these were read from it and must be
checked against the real export (`outputs/dataset/dataset_report.json`).
- 2,884 images, 26 classes, license CC BY 4.0.
- v5 is the latest version. It has no val or test split: 7,952 files, all in train, with
  3 augmented copies per photo (flips and 90° rotations).
- v3 and v4 are stretched to 416×416. **Not used.** `data/download.py` refuses them.
- 7,952 / 3 ≈ 2,651 photos, which is not 2,884. This is unexplained until the files are inspected.

## Confirmed from the v5 export (first inspection run)
- 7,952 image files, all in `train/`.
- All of them are 608×608. Roboflow's API reports the preprocessing as auto-orient plus
  resize to 608×608, **"Fit (black edges) in"**. That is letterboxing (aspect ratio kept and padded
  with black bars), **not** stretching. The 10-image grid shows the black bars.
- **Decision (user, after the STOP):** letterboxed v5 is accepted. Trade-offs: the originals'
  resolution is lost above 608 px on the longest side, and part of every 320×320 model input is
  black padding.
- The only source classes that are also COCO classes are carrot and broccoli, as expected.
- The first run's photo grouping was wrong. Roboflow replaced the Cyrillic characters in file
  names with `-`, so unrelated photos shared stems. Grouping now requires a pHash match; a shared
  stem only loosens the threshold. `tests/test_dataset.py` covers this case.
- **Corrected run** (`results/dataset/dataset_report.json`):
  - 2,839 distinct source photos from 7,952 files (the public page says 2,884).
  - Copies per photo: 3 for 2,135 photos, 2 for 644, 1 for 18, and 4–11 for 42. The larger
    groups are near-duplicate photos merged together. That is conservative: duplicates cannot
    straddle splits.
  - 264 photos (9.3%) are dropped for carrot/broccoli, under the 25% limit.
  - Leakage bound: only 3 pairs of short groups (2 + 1 copies, same name stem) sit in different
    splits, and 2 of the 387 test photos are involved. That is an upper bound; the pairs may be
    unrelated photos.

| Split | Source photos | Vegetable boxes |
|---|---|---|
| train | 1,802 | 6,041 |
| val | 386 | 1,285 |
| test | 387 | 1,243 |

- Box sizes after the model's resize (8,569 boxes): 0.27% have sqrt(area) under 16 px and 4.9%
  under 32 px. 0.65% have a shorter side under 16 px and 9.0% under 32 px. Small objects are not
  a major limit on AP.

## Decisions (Gate A, option b, chosen by the user)
- The 24 non-COCO vegetable classes collapse into one new class, `vegetable`, at label index 91.
  The COCO_V1 head uses 0–90.
- The source classes that are also COCO classes are carrot and broccoli. Any photo with a carrot
  or broccoli box is **dropped from all splits**. The list is kept in
  `outputs/dataset/dropped_for_armC.json` and as `armC_extra` in `splits.json`. Arm C trains on
  those photos with their real carrot/broccoli labels mapped to the COCO slots. They are never evaluated.
- If the drop removes more than 25% of distinct source photos, `inspect_dataset` stops with
  exit code 2 and writes only `splits.PENDING.json`, so the user can look first.
- The code does not hardcode the collision list. Class names are compared with torchvision's COCO
  category list, and the script stops if any class other than carrot or broccoli collides.
- **Meaning overlap:** `vegetable` overlaps in meaning with COCO `carrot` and `broccoli`. A carrot
  is a vegetable, but this model's `vegetable` was trained without any carrot or broccoli
  examples, and the COCO classes keep their own slots. A carrot may therefore be detected as
  `carrot`, `vegetable`, both or neither. The collision table in `eval_m1.py` reports which
  COCO classes fire on vegetable boxes.
- v5 is used only if it is not stretched to a fixed square (letterboxing accepted, see above). `inspect_dataset` checks the image
  size histogram and the API's preprocessing metadata. If more than 90% of images share one
  square size, it stops.

## Pipeline (`data/dataset.py`)
- Files are grouped into source photos by the Roboflow name stem (the text before `.rf.`). Groups
  are then merged when perceptual hashes match under any of the 8 flips and rotations (Hamming
  distance ≤ 6 of 64). This catches augmented copies with different names. It is tested in
  `tests/test_dataset.py`.
- Splits are 70/15/15 **by source photo**, seed 0. A test checks that no photo appears in two
  splits.
- Every split uses **one canonical copy per source photo**. Hashes cannot tell which augmented copy
  is upright, so the pick is seeded and recorded (`canonical_pick: "seeded"`, plus every copy's
  path) in `splits.json`. Train adds a random horizontal flip at load time.
- Boxes are converted to absolute xyxy, clipped to the image, and dropped if under 1 px. Drop
  counts are printed.

