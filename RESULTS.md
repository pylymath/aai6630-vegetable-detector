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

# Fix run (`results/runs_v2/`): arm E and survival-constrained LR choice

Arm C was rerun and arm E added. Both tried LRs {0.003, 0.01, 0.03, 0.1} and used
`--select constrained --min_survival 0.6`: the best val AP@0.5 among LRs whose dev-photo
survival (25% schedule) was at least 0.6. Arm E is arm C plus 600 food-free COCO train2017
photos, whose only targets are the base model's pseudo-labels (1,969 boxes, on top of C's 1,226).

| Run | Chosen LR | M1: AP@0.5 vegetable (test) | M2: survival (200 photos) | Vegetable detections ≥0.5 on food-free photos | Train min |
|---|---|---|---|---|---|
| C, first run (val-AP rule) | 0.03 | 0.6263 | 397 / 675 = 0.5881 | 221 | 10.9 |
| C, rerun (constrained rule) | 0.03 | 0.6313 | 392 / 675 = 0.5807 | 226 | 12.7 |
| **E** (C + COCO negatives) | 0.03 | **0.6299** | **547 / 675 = 0.8104** | **19** | 15.9 |

M2 survival by class:

| Class | Base | C rerun | E |
|---|---|---|---|
| person | 280 | 201 | 243 |
| car | 28 | 8 | 24 |
| sheep | 28 | 11 | 18 |
| chair | 16 | 2 | 9 |
| dog | 14 | 12 | 14 |
| truck | 12 | 8 | 8 |
| toilet | 12 | 7 | 10 |
| tv | 12 | 8 | 11 |

LR sweep (val AP@0.5 / dev survival):

| Arm | 0.003 | 0.01 | 0.03 | 0.1 |
|---|---|---|---|---|
| C rerun | 0.5652 / 0.908 | 0.6048 / 0.831 | 0.6292 / 0.677 | 0.6343 / 0.154 |
| E | 0.5580 / 0.769 | 0.5937 / 0.831 | 0.6202 / 0.815 | 0.6362 / 0.585 |

## Reading the fix run
- **The negatives work.** E matches C on M1 (0.6299 against 0.6313). It keeps 81.0% of the
  original confident detections, against 58.1%, and false `vegetable` detections on food-free
  photos fall from 226 to 19. Car recovers from 8 to 24 of 28, and person from 201 to 243 of 280.
- **Run-to-run variation.** C's two runs used the same LR and settings (only the sweep grid and
  selection rule differ), and differ by 0.005 AP and 0.7 points of survival. Differences of
  that size between arms should not be read as real.
- **The sweep edge is now checked.** LR 0.1 adds very little val AP (C: 0.6343 against 0.6292)
  and collapses dev survival (C: 0.154; E: 0.585, below the floor). The constrained rule
  excluded it for both arms. 0.03 was chosen in both, so the rule did not change C's outcome.
- **Caveat on the floor.** It is applied to 25%-schedule sweep runs. The full-schedule model
  ends lower on the dev photos: C 0.477, E 0.754. The floor screens out bad LRs; it does not
  guarantee final survival.
