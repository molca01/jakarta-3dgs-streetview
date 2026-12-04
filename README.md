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
python -m pipeline.cli overlays --corridor-dir viewer/public/corridors/<id>   # OSM roads/signals (export does this too)
python -m pipeline.cli colab-prep --config config/test_regular.yaml   # gsplat jobs for Colab, see colab/README.md
cd viewer && npm run dev
```

Stages: `extract_frames → slice_360 → generate_masks → run_colmap → georeference → train_3dgs → export_manifest`. Each stage writes `work/<corridor>/.done_<stage>` with a hash of the config sections it depends on. A stage re-runs only when that hash, or an upstream stage, changes, or when you pass `--force` / `--from`.

### GPS for the test videos

Both test videos are YouTube downloads with **no GPS**. Open `data/anchors/*.json`, then for at least 2 moments in the clip (start, end, and any turns) write down the video time `t_sec` and the matching `lat`/`lon` from a pin in Google Maps. Then run `--from georeference`; SfM doesn't need to be re-run. Hints for each clip are in the files.

Both anchor files currently hold **provisional** estimates from the video plus OSM (`"provisional": true`). They show up as `gps_source: manual_anchors_provisional` in stats and the manifest. Each file's `_provisional` note says how it was derived:
- **Track A**, Jl. Sudirman southbound at Dukuh Atas: the statue and the footbridge (found in the SfM point cloud) fix the scale to about 3%, and the OSM carriageway fixes the heading. Position is good to about 5 m.
- **Track B**, the Sunter toll gate on-ramp onto the Wiyoto Wiyono toll road: the booth departure and the ramp gore are fixed, and the SfM path matches the OSM ramp to about 1 m cross-track. Along-track error is about 15 m. The SfM frames after about 109 s are disconnected, so georeference drops them and the corridor ends at the merge.

Real GPS pins still beat these estimates. Georeference drops frames that are GPS outliers or spikes off the path, and training skips their views.

### Training backends

`training.backend`: `brush` (local, any GPU via wgpu; Brush v0.3 `brush_app.exe`, set `BRUSH_BIN`), `gsplat` (needs a CUDA toolchain, so on this PC it runs on Colab: see [colab/README.md](colab/README.md)), or `import` (picks up chunk PLYs trained elsewhere).

## Viewer controls

| Key / UI | Action |
|---|---|
| Click cyan path / *Enter Street View* | 3 s Hermite fly-in to eye level |
| W/S, ↑/↓, scrubber | Rail drive (Shift = fast) |
| Drag, ←/→ | 360° look-around |
| G | Free roam (WASD + R/F, clamped ±8 m, 1–8 m height) |
| V | Drive a car with a chase camera (W/S throttle and brake/reverse, A/D steer, Space handbrake, drag to swing the camera). The car stays on the reconstructed strip and slides along its edges. |
| C | Calibration gizmo (E/N/U, heading/pitch/roll, scale, clip margin, snap to ground, copy JSON) |
| Esc | Back to the 3D map |

**Map style** (toolbar, remembered between visits):
- *Clean* (default) and *Dark* use Esri's keyless Light/Dark Gray Canvas. They need attribution, and production use needs an ArcGIS account.
- *Satellite 3D* uses Google Photorealistic 3D Tiles. They load only when this style is picked, because each load costs one Google root request.
- *OSM* is the standard OSM tile map.

The flat styles draw the map at ellipsoid height 0, about 27 m below Jakarta's real ground, so the corridor gets a display-only lift that sits its road on the map. Calibration is untouched, and *Snap to ground* needs Satellite 3D.

**Layers panel** (right): *3D buildings* (on by default) extrudes OSM footprints within ~700 m of the corridor. Heights come from `height` or `building:levels` × 3.2 m, with a 6–8 m default when untagged; `building:part`s replace their outline. In Street View, footprints within 30 m of the path are hidden so the boxes never cover the real splat facades. This layer is needed because Google Photorealistic 3D Tiles have **no 3D mesh for Jakarta**: they show satellite imagery on terrain, which looks flat, while cities like Singapore are fully 3D. `pipeline.cli overlays --corridor-dir … [--only buildings]` refreshes it. If Google returns HTTP 429 (quota or rate limit), the viewer says so and falls back to the OSM map. *Roads & signals* draws OSM roads as lane-width bands (lanes × 3.3 m, or the tagged width), with signals as red dots and crossings as white dots. *Flood scenario* is a uniform water depth over the corridor with a 0–2 m slider. It is a what-if visual, not a hydraulic model. *Sensors* are **simulated** placeholders by default and labelled so. Point the viewer at a live feed with `?sensors=<url>` or `manifest.overlays.sensors` (JSON `[{id, kind, label, value, unit, lon, lat, updated}]`).

In street view, the hole cut in the Google mesh is filled with an asphalt surface at road level, so thin splats show road instead of empty space.

The calibration is saved in localStorage. Use *Copy Calibrated JSON* and paste it into `corridor_manifest.json` to make it permanent; re-exports keep it.

## Key design decisions

- **ENU everywhere.** Splats are trained and stored in local East-North-Up meters around the corridor anchor, which avoids float32 jitter. The 3D Tiles `root.transform` holds the ENU→ECEF matrix, and the viewer layers calibration on top through `tileset.modelMatrix`.
- **Cesium splat tiles.** Each chunk is written as `tileset.json` + `content.glb` with `KHR_gaussian_splatting` + `KHR_gaussian_splatting_compression_spz_2`, the format CesiumJS 1.148 loads. The glTF node matrix cancels Cesium's Y-up→Z-up correction, so geometry and SH stay in ENU.
- **Gravity-constrained georeferencing.** A straight road makes a plain 7-DOF GPS alignment degenerate: roll about the road axis is free. The pipeline levels the model using the camera up vectors, then fits yaw, scale and translation with RANSAC. Camera up vectors are first levelled along the travel direction, because helmet/dash cameras are pitched (Track A by about 11°), and on a straight road a pitch error can't be seen by the GPS fit.
- **360 rig.** Equirect frames are sliced into 8 × 90° pinhole views (shared PINHOLE intrinsics) and matched with an explicit pair list (`rig_pairs.txt`). The car roof is masked by elevation (`ego_below_elevation_deg`).

## Tests

```bash
.venv/Scripts/python.exe -m pytest        # pipeline
cd viewer && npm test && npm run build    # viewer
```
