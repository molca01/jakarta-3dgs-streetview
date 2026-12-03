# Jakarta 3D Map → Street View (video → 3DGS)

Turns Jakarta driving video into georeferenced 3D Gaussian Splatting street corridors and shows them inside Google Photorealistic 3D Tiles. You fly in from the city view to a street-level drive. The full spec is in [`docs/`](docs/) (original handover in [`docs/spec/`](docs/spec/)).

```
pipeline/   Python offline pipeline (CLI: python -m pipeline.cli)
viewer/     Vite + TypeScript + CesiumJS viewer
config/     test_regular.yaml (Track A), test_360.yaml (Track B)
schemas/    pipeline config + corridor_manifest contract
data/raw/   input videos (git-ignored)    data/anchors/  manual geo-anchors
work/       per-corridor intermediates (git-ignored)
```

## Setup

Requires Python 3.10–3.12 via `uv`, Node 20+, ffmpeg and an NVIDIA GPU (8 GB is enough).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -e ".[ml,dev]"      # + ".[gsplat]" where gsplat builds
cd viewer && npm install && cp .env.example .env                    # add VITE_GOOGLE_MAPS_API_KEY
```

External tools, found on PATH or through an env var / the `tools:` config section:

| Tool | Needed for | Env var |
|---|---|---|
| COLMAP 3.9+ (CUDA build) | `run_colmap`, `georeference` | `COLMAP_BIN` |
| GLOMAP (optional) | `sfm.use_glomap: true` | `GLOMAP_BIN` |
| Brush (optional trainer) | `training.backend: brush` | `BRUSH_BIN` |
| exiftool (optional) | `gps_source: embedded` | `EXIFTOOL_BIN` |

On Windows, gsplat needs the CUDA toolkit and MSVC to compile. If you don't have them, use `backend: brush` or train on a Linux/Colab GPU.

## Run

```bash
python -m pipeline.cli run --config config/test_regular.yaml          # all stages, cached
python -m pipeline.cli run --config config/test_regular.yaml --from georeference
python -m pipeline.cli status --config config/test_regular.yaml
python -m pipeline.cli demo                                           # synthetic corridor for the viewer
python -m pipeline.cli benchmark --configs config/test_regular.yaml config/test_360.yaml
cd viewer && npm run dev
```

Stages: `extract_frames → slice_360 → generate_masks → run_colmap → georeference → train_3dgs → export_manifest`. Each stage writes `work/<corridor>/.done_<stage>` with a hash of the config sections it depends on. A stage re-runs only when that hash, or an upstream stage, changes, or when you pass `--force` / `--from`.

### GPS for the test videos

Both test videos are YouTube downloads with **no GPS**. Open `data/anchors/*.json`, then for at least 2 moments in the clip (start, end, and any turns) write down the video time `t_sec` and the matching `lat`/`lon` from a pin in Google Maps. Then run `--from georeference`; SfM doesn't need to be re-run. Hints for each clip are in the files.

## Viewer controls

| Key / UI | Action |
|---|---|
| Click cyan path / *Enter Street View* | 3 s Hermite fly-in to eye level |
| W/S, ↑/↓, scrubber | Rail drive (Shift = fast) |
| Drag, ←/→ | 360° look-around |
| G | Free roam (WASD + R/F, clamped ±8 m, 1–8 m height) |
| C | Calibration gizmo (E/N/U, heading/pitch/roll, scale, clip margin, snap to ground, copy JSON) |
| Esc | Back to the 3D map |

The calibration is saved in localStorage. Use *Copy Calibrated JSON* and paste it into `corridor_manifest.json` to make it permanent; re-exports keep it.

## Key design decisions

- **ENU everywhere.** Splats are trained and stored in local East-North-Up meters around the corridor anchor, which avoids float32 jitter. The 3D Tiles `root.transform` holds the ENU→ECEF matrix, and the viewer layers calibration on top through `tileset.modelMatrix`.
- **Cesium splat tiles.** Each chunk is written as `tileset.json` + `content.glb` with `KHR_gaussian_splatting` + `KHR_gaussian_splatting_compression_spz_2`, the format CesiumJS 1.148 loads. The glTF node matrix cancels Cesium's Y-up→Z-up correction, so geometry and SH stay in ENU.
- **Gravity-constrained georeferencing.** A straight road makes a plain 7-DOF GPS alignment degenerate: roll about the road axis is free. The pipeline levels the model using the camera up vectors, then fits yaw, scale and translation with RANSAC.
- **360 rig.** Equirect frames are sliced into 8 × 90° pinhole views (shared PINHOLE intrinsics) and matched with an explicit pair list (`rig_pairs.txt`). The car roof is masked by elevation (`ego_below_elevation_deg`).

## Tests

```bash
.venv/Scripts/python.exe -m pytest        # pipeline
cd viewer && npm test && npm run build    # viewer
```
