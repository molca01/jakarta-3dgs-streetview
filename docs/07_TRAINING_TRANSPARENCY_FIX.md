# Washed-out splats: Brush's black training background

Date: 2026-12-04. Track B, Brush 0.3.

## Symptom

In both viewers (Cesium and PlayCanvas), Track B showed light, see-through patches with dark streaks:
- the flyover underside looked like a hole,
- buildings were lost in white haze,
- streaks ran across the sky.

The splats were not missing. Rendering the same pose over a **black** background matched the photo almost exactly.

## Cause

With a `masks/` folder, Brush treats masked pixels as ignored and composites every render over black while training. For a dark surface such as a flyover underside, the cheapest fit is therefore "few or faint splats": black shows through and still matches the photo. The viewers draw splats over a light map or sky, so every semi-transparent region shows up as washed-out haze.

Ruled out first: the masks themselves, export pruning (opacity and scale), SH truncation, and `--match-alpha-weight 0`.

## Fix (pipeline default since commit 149c1f3)

`training.brush_alpha_targets: true`. Each chunk dataset is written as RGBA PNGs whose alpha is the keep-mask:
- Kept pixels must be opaque, through Brush's alpha loss (`--match-alpha-weight`, default 0.1).
- Sky and masked traffic must be transparent.

**The own vehicle is cropped off, not set to alpha 0.** In 360 footage the car roof is at the bottom of every view. With alpha 0 there, the road under the car is pushed to transparent in every view, and the near road rendered as a hole. `build_chunk_dataset` crops each image above the own-vehicle band, less `dilation_px`. The band comes from `ego_below_elevation_deg` or `ego_vehicle_bottom_crop_ratio`, recomputed through `generate_masks.ego_masker`. Each image gets its own camera with a smaller height and the same fx, fy, cx, cy. Rows kept:

| Track | Kept rows |
|---|---|
| Track B | 709–847 of 1024, depending on the rig camera |
| Track A | 854 of 900 |

## Result (chunk_000, same poses)

`work/jakarta_360_test/difix/cmp_sheet.jpg`, columns:
1. masks folder (before)
2. RGBA with the car at alpha 0
3. RGBA with the car cropped (now)

With the car cropped:
- the flyover underside is solid and dark,
- the towers are real facades instead of haze,
- the sky streaks are gone,
- the road is intact.

This holds at the real poses and at poses moved 3 m sideways and 1 m up.

The full Track B retrain gave 2.16 M splats (was 2.0 M) and took 42 min for 347 m.

## Known leftovers

- **Masked moving traffic leaves dark blobs.** Brush 0.3 cannot mix "ignore" and "transparent" in one image: a masks folder switches the whole image to masked mode. As alpha 0, traffic turns into dark opaque splats.
  - On Track B these are small.
  - On Track A (one dashcam pass) they are large, person- and car-shaped.
  - `--match-alpha-weight 1.0` cleans the road but does not remove them (tested on Track A).
  - **Fixed (commit c646210):** `generate_masks` also writes `masks_dynamic/` (traffic only). `write_rgba` inpaints those pixels from their surroundings and keeps them opaque, so only the sky stays transparent. For existing runs, `generate_masks.write_dynamic_masks` creates them without redoing the sky model or SfM.
  - On Track A this removed the person-shaped blobs and shrank the parked-car blob to a small dark patch (`work/jakarta_360_test/difix/cmpA2.jpg`: top row before, bottom row after). A few dark flecks remain at the sky edge.
  - Another option is a trainer with real per-pixel ignore plus a random background (gsplat).
- **Checking a new trainer.** Render a training pose over black and over a light background. If they differ, the model is leaning on the background.
