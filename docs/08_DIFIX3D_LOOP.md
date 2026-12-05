# Difix3D+ loop on Track B: no real gain, one round or three

Date: 2026-12-05. Track B (347 m, 360° rig). The model before the loop already had the transparency fix (doc 07).

## What we did

1. **Offset poses.** `scripts/difix3d_views.py` placed cameras where the car never drove: every 6 m, rig cameras 0/2/4/6, one lane (2.5 m) left and right, 0.5 m up. That gave 454 poses.
2. **Renders.** All 454 poses were rendered from the current model in the PlayCanvas bench page (`?splats=/bench/trackB_v2.sog`, `setView`).
3. **Repair.** Every second station was repaired with NVIDIA Difix (`nvidia/difix_ref`) on a Colab T4: 228 views, 512 px, 13.3 min, under 1 compute unit. Each view used the real photo from the same rig camera as its reference, with the own car blacked out.
   - Images travelled in 35 shards of at most 470 kB (`colab/difix3d_job.py`) and came back through the log (`colab/difix3d_fetch.py`).
   - Difix needs more than an 8 GB laptop GPU. Locally it spilled into shared memory and took about 50 min per image. `scripts/difix_local.py` remains for bigger cards.
4. **Training views.** `scripts/difix3d_collect.py` segmented the sky (alpha 0, as for real photos) and wrote RGBA training views.
5. **Retrain.** `training.extra_views_dir` fed them to the chunks that span them: +100 / +88 / +40 views on top of 302 / 232 / 132 real ones. Retrained with Brush, 20k steps per chunk.

## Result (`scripts/difix3d_compare.py`)

**Real poses.** PSNR against the photo, on kept pixels only (no sky, traffic or own car):

| View | Before | After |
|---|---|---|
| v0 | 14.19 | 13.16 |
| v1 | 17.80 | 17.16 |
| v2 | 20.43 | 17.77 |
| v3 | 16.71 | 18.33 |
| v4 | 17.84 | 17.03 |
| v5 | 14.58 | 15.05 |
| **mean** | **16.93** | **16.42** |

**Held-out offset views.** These are 16 poses at stations Difix never saw (`work/jakarta_360_test/difix3d/heldout_compare.jpg`). They look almost the same before and after:
- A few road patches and part of the dark smear under the flyover are slightly cleaner.
- The road streaks, dark blobs and smeared tower facades remain.

**Decision.** The previous model stays live in the viewer. The Difix3D+ model is kept in `work/backup_difix3d/`, and `extra_views_dir` is commented out in `config/test_360.yaml`.

## Why it did little, and what would

- **The training signal was weak.** 228 generated views at 512 px against about 670 real views at 1024 px, all in 20k steps. Each generated view gets little weight, and its pixels conflict with the real views wherever Difix invented detail (extra guardrail edges, tower windows).
- **The paper's gains are progressive.** Difix3D+ repeats render → repair → train over several rounds, moving the poses outward a little each round. The final "+" step is a Difix pass on every rendered frame at view time, which is where most of the visual gain comes from. We ran one round, two lanes out at once, and no viewer-side pass.
- **Most of the remaining artefacts are about coverage.** One pass of a single clip leaves gaps behind objects. A second drive in another lane fixes that with real pixels, and a 360° camera with GPS (doc 06, pilot slide) is the cheaper route to quality than generated views.

## Follow-up: three progressive rounds (2026-12-05)

The suggested retry, run in full:
- **Offsets:** 1 m, then 2 m, then 3 m, raised 0.2 / 0.35 / 0.5 m.
- **Renders:** each round rendered from the previous round's model.
- **Repair:** Difix at 768 px.
- **Training:** each round pooled every repaired view so far: 196, then 336, then 532 views.
- **Limits:** Brush cannot start from an existing model, so each round retrained from scratch.
- **Round 2 gap:** the Colab runtime dropped after 140 of 196 views, so round 2 used 140.
- **Cost:** about 3 Colab units, 26–29 min of T4 per round.

Usage: `difix3d_views.py --lane 2 --up 0.35 --tag r2`, `difix3d_job.py --tag r2 --size 768`, `difix3d_fetch.py --tag r2`, `difix3d_collect.py --tags r1,r2`.

| Model | Real-pose PSNR (mean, dB) |
|---|---|
| before (trackB_v2) | 16.93 |
| one round, 512 px (above) | 16.42 |
| round 1 (1 m) | 16.15 |
| round 2 (1 + 2 m) | 17.28 |
| round 3 (1 + 2 + 3 m) | 16.62 |

**Run-to-run spread.** A single view moves by up to 2.5 dB between retrains: v3 scored 16.7, 18.3, 19.2 and 18.9 across runs. Differences in the mean of a few tenths are therefore noise.

**Held-out offset views.** The result is mixed:
- Better: in later rounds, the dark smear under the flyover is somewhat lighter, and a few road patches are cleaner.
- Worse: at the 3 m round, Difix painted magenta and green patches onto the tower facades, and training baked them into the model.

The repaired images look much better than the renders. Even so, the trained model barely moves toward them, and once the offsets get large enough to matter, the repairs start inventing detail.

**Decision.** The original model stays live. Round models stay on the bench (`viewer/public/bench/trackB_r1/r2/r3.sog`) for comparison.

Difix (`nvidia/difix_ref`) is research-licensed. Generated pixels must never be used for measurement.
