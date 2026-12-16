# Results (Colab GPU run, uploaded as results.zip)

Every number below is read from the JSON files in `results/`. All four arms used the
`small_normal` init, batch size 4, 3 LP + 9 FT epochs, and the LR picked by val AP@0.5 from
{0.003, 0.01, 0.03}.

## Main table
| Arm | What changes | Chosen LR | M1: AP@0.5 vegetable (test, 387 photos, 1,243 boxes) | M2: confident COCO detections that survive (200 photos) | Vegetable detections ≥0.5 on the 200 food-free photos | Train min |
|---|---|---|---|---|---|---|
| A | naive LP-FT | 0.03 | 0.6283 | 40 / 675 = 0.0593 | 295 | 9.3 |
| B | protected old slots | 0.03 | 0.6351 | 57 / 675 = 0.0844 | 295 | 9.5 |
| C | pseudo-label replay (1,226 pseudo boxes + 264 carrot/broccoli photos) | 0.03 | 0.6263 | 397 / 675 = 0.5881 | 221 | 10.9 |
| D | protected + surgical stage 2 | 0.03 | 0.5694 | 66 / 675 = 0.0978 | 155 | 8.9 |

## M2 survival by class (most frequent classes in the base model's confident detections)
| Class | Base | A | B | C | D |
|---|---|---|---|---|---|
| person | 280 | 23 | 45 | 208 | 42 |
| car | 28 | 0 | 0 | 8 | 0 |
| sheep | 28 | 0 | 0 | 11 | 0 |
| chair | 16 | 0 | 0 | 3 | 0 |
| dog | 14 | 0 | 0 | 11 | 2 |
| truck | 12 | 0 | 0 | 7 | 1 |
| toilet | 12 | 0 | 0 | 7 | 0 |
| tv | 12 | 0 | 0 | 9 | 0 |

## LR sweep (25% schedule; val AP@0.5 / survival on the 20 dev photos, 65 confident detections)
| Arm | 0.003 | 0.01 | 0.03 |
|---|---|---|---|
| A | 0.5856 / 0.385 | 0.6208 / 0.246 | 0.6383 / 0.092 |
| B | 0.5853 / 0.369 | 0.6216 / 0.262 | 0.6440 / 0.108 |
| C | 0.5678 / 0.908 | 0.6058 / 0.846 | 0.6284 / 0.692 |
| D | 0.4896 / 0.385 | 0.5250 / 0.246 | 0.5356 / 0.138 |

## Collision table (old-class label at score ≥0.5 on ground-truth vegetable boxes, test split)
Before training, the base model labels 236 of the 1,243 boxes as a COCO class. The most common
are apple 63, banana 47, orange 45, bowl 26, donut 6, broccoli 5 and teddy bear 5. After
training, arms A, B and D put no COCO label on any vegetable box. Arm C still puts one on 37
boxes: banana 9, bowl 8, orange 7, carrot 5, dining table 4, broccoli 3, apple 1.

## Reading the results
- **The forgetting trap is real and large.** Naive training (A) keeps 5.9% of the original
  model's confident detections. Replay (C) keeps 58.8% and costs about 0.002 AP on the test
  split (0.6263 against A's 0.6283).
- **Protecting the old predictor rows (B, D) barely helps** (8.4%, 9.8%). The old rows are
  unchanged, but the shared features and the background row still learn that every unlabelled
  object is background. A softmax head lets a new class take probability from old ones, and
  the new class fires broadly (point below).
- **The new class over-fires.** There are 155–295 `vegetable` detections at score ≥0.5 on 200
  photos with no food in them. The only negatives in training are the unlabelled parts of
  vegetable photos.
- **LR selection is at the edge of the sweep, and it trades away M2.** Every arm picked the
  largest LR, 0.03. In every arm, survival falls as the LR rises. Selecting on val AP alone
  therefore picks the most-forgetting setting, and a larger LR has not been tried.
- **Caveat:** the dev-photo survival used for the sweep rests on 65 detections, so it is noisy.
  Arms A and D show identical dev survival at two LRs (0.385, 0.246). Their models differ (the
  val AP differs), so this may be a coincidence at this sample size, but it has not been checked.
