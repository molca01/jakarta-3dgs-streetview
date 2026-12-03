# 04. Phased Implementation Plan & A/B Evaluation Rubric

## Phase 1: Pipeline Foundation & Track A (Regular Video)
**Goal**: Validate the complete offline pipeline on a 15–30s clip of the regular Jakarta video.
- [ ] **1.1** Set up Python environment (`opencv-python`, `ultralytics`, `transformers`, `pyproj`, `scipy`, `pyyaml`, `jsonschema`, `gsplat` or `nerfstudio`). Verify CUDA availability.
- [ ] **1.2** Implement `extract_frames.py` (optical-flow stationary filter + Laplacian sharpness selector + GPS timestamp interpolation).
- [ ] **1.3** Implement `generate_masks.py` (YOLO11-seg dynamic vehicles/people + SegFormer sky + static ego-hood polygon + dilation).
- [ ] **1.4** Implement `run_colmap.py` (SIFT extraction with masks, sequential matcher, mapper, `model_aligner` to local ENU).
- [ ] **1.5** Implement `train_3dgs.py` & `export_tiles.py` (train with masks + appearance embedding, prune floaters, export `.spz` + 3D Tiles + `corridor_manifest.json`).
- **Acceptance Criteria**:
  - `>= 85%` extracted frames registered in COLMAP.
  - Zero major ghost vehicles floating in the road.
  - Valid `corridor_manifest.json` passing `schemas/corridor_manifest.schema.json`.

## Phase 2: Interactive Web Viewer & Seamless Transition
**Goal**: Load Track A inside Google Photorealistic 3D Tiles and nail the map-to-street transition.
- [ ] **2.1** Scaffold Vite + TypeScript + CesiumJS app with `.env` API key loading.
- [ ] **2.2** Load Google Photorealistic 3D Tiles centered on Jakarta.
- [ ] **2.3** Implement `CorridorLoader` to mount 3DGS tileset at ENU-to-ECEF matrix.
- [ ] **2.4** Implement `CalibrationGizmo` (`Key: C`) to fine-tune GPS alignment against Google 3D buildings and export calibrated offsets.
- [ ] **2.5** Implement `TransitionController` (altitude fade + `ClippingPolygonCollection` carve-out + click-to-fly-in).
- [ ] **2.6** Implement `RailDriveController` and `FreeRoamController`.
- **Acceptance Criteria**:
  - Smooth fly-in from 500m Jakarta overview to 2m street level in `< 3.5s`.
  - No Z-fighting between Google 3D Tiles and 3DGS road/facades.
  - `>= 30 FPS` steady at 1080p in Chrome/Edge.

## Phase 3: Track B (360° Video Rig Pipeline)
**Goal**: Unlock true 360° street-level exploration using the 360° Jakarta video.
- [ ] **3.1** Implement `slice_360.py` (vectorized equirectangular → 8-view horizontal pinhole ring, `90°` HFOV, `+5°` pitch, excluding nadir).
- [ ] **3.2** Update `run_colmap.py` with explicit rig pair-list matching (linking adjacent views at timestamp `t` and same views across `t±5`) + shared pinhole intrinsics.
- [ ] **3.3** Run full pipeline on a 30–60s clip of Track B (`config/test_360.yaml`).
- [ ] **3.4** Calibrate alignment in viewer and verify full 360° yaw/pitch look-around.
- **Acceptance Criteria**:
  - Seamless 360° rotation at street level with complete building facades on both sides and behind the vehicle.
  - No visible seam lines between the 8 virtual rig views in the final splat.

## Phase 4: Spatial Chunking & A/B Benchmark Report
**Goal**: Support longer drives (`> 200m`) and objectively compare Track A vs Track B.
- [ ] **4.1** Implement trajectory chunking (`150m` blocks, `25m` overlap) in `train_3dgs.py` and multi-chunk loading in the viewer.
- [ ] **4.2** Add A/B Corridor Switcher and Telemetry HUD to the viewer.
- [ ] **4.3** Generate `reports/ab_benchmark.md` using the rubric below.

---

## A/B Evaluation Rubric (Track A Regular vs Track B 360°)

| Metric | How to Measure | Target (Good) |
|---|---|---|
| **COLMAP Registration Rate** | `registered_images / extracted_images` | `>= 90%` |
| **GPS Alignment RMSE** | `colmap model_aligner` residual error | `< 2.0 m` |
| **Hold-out Visual Quality** | PSNR / SSIM on every 10th unmasked validation frame | PSNR `>= 24 dB` |
| **360° Look-Around Completeness** | Qualitative score (1–5) when turning 90° and 180° off-axis | Track B `>= 4.5` |
| **Traffic Artifact Cleanliness** | Visual count of ghost cars/motorcycles per 50m | `0` major floaters |
| **Asset Payload Size** | Compressed `.spz` size per 100m of street | `< 25 MB / 100m` |
| **Browser Render Performance** | Median FPS at 1080p during Rail Drive | `>= 45 FPS` |

---

## Risk Matrix & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **Dense Jakarta motorcycle traffic occludes road** | High | High | Aggressive YOLO11-seg masking + dilation; pick off-peak 30s test segment; optionally blend ground-plane prior. |
| **Urban canyon GPS drift (5–15m)** | High | Medium | Use `robust_alignment` in COLMAP + Viewer's `CalibrationGizmo` to lock final ENU offset to Google 3D buildings. |
| **8GB–12GB VRAM OOM during 3DGS training** | Medium | High | Cap Gaussians via MCMC (`1.5M/chunk`), downsample inputs to `1024px–1600px`, chunk drives `> 150m`. |
| **Auto-exposure / sunlight flicker along drive** | Medium | Medium | Enable per-image appearance embeddings or bilateral grid during 3DGS training. |
| **Missing GPS metadata in video file** | Medium | Medium | Support `.gpx` sidecar or manual 2-point/N-point Geo-Anchor JSON fallback. |
