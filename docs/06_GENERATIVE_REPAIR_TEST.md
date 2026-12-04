# Generative repair test: Difix on Track B (2026-12-04)

Can a generative model make our splat renders look better and fill what the camera never saw? We tested NVIDIA **Difix** (`nvidia/difix_ref`), the single-step diffusion "fixer" from Difix3D+. It was used with the real photo as a reference.

## Method

1. `scripts/difix_views.py` picks 6 Track B training views at s ≈ 41–301 m, alternating side-looking and forward-looking. For each it writes the real pose and a pose the car never drove: **3 m over** (one lane toward the facade or to the right) and **1 m up**.
2. `viewer/bench.html` (PlayCanvas) renders the 2.0M-splat corridor at those poses, at 768², 90° FOV. The renders at the real poses line up with the photos to the pixel.
3. `colab/difix_job.py` runs Difix on a Colab T4: **2.5 s per image** at 512², 2.2 min for the whole run including install. Hive's 500 kB script limit means the images go up in shards to one kept-alive runtime.
4. `colab/difix_fetch.py` decodes the log and builds `work/jakarta_360_test/difix/difix_sheet.jpg`. Its columns are: photo | render | Difix | never-driven render | Difix | changed pixels.

## Findings

- **Much cleaner pictures.** Floaters, needle-like streaks and the washed-out skyline towers mostly disappear. Sky turns blue, towers get windows, and trees get leaves. At the never-driven poses, Difix changed 7–30% of the pixels.
- **It invents, and gets things wrong.** Under the flyover the splats have a hole (the dark underside was masked as sky). Difix fills it with plausible pale concrete beams, but the real underside is dark, with a different structure. Tower facades get a regular window pattern that looks right but isn't the real building.
- **The reference photo leaks in.** On real-pose renders, Difix copies **the ego car's bonnet** from the reference photo into the bottom of the image (rows 1 and 3). Any production use needs the reference photos masked, using the same ego masks as training.
- **Viewpoint limit.** One lane over still works. Much further than that and the single reference photo stops helping, so the output is mostly invention.

## What it means for J-DTP

- Good for **visual quality** and demos: cleaner street views and fewer "broken 3D" moments for viewers.
- **Not** good for measurement, inspection or asset records. Anything Difix touched has to be flagged as generated in the data and the UI. The changed-pixel map in the sheet is a starting point for that flag.
- The full Difix3D+ loop would go further. It renders novel views, fixes them, and adds them back to training, so the repaired look is baked into the splats and needs no model at view time. Next step if pursued: retrain one Track B chunk with ~200 fixed views on Colab, with the reference photos masked first.
- **Licence:** Difix is released by NVIDIA for research. That covers this feasibility test and proposal visuals; check the terms before shipping it in a product.
