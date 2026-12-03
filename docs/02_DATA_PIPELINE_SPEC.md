# 02. Offline Data & 3DGS Reconstruction Pipeline Specification

## Stage 0: Input Normalization & Telemetry Extraction
- **Supported Video**: `.mp4`, `.mov`, `.insv` (converted to equirectangular `.mp4` via Insta360 Studio / FFmpeg before ingestion).
- **Telemetry Extraction**:
  1. Attempt embedded GPS extraction via `exiftool -ee -G3` or `gpmf-parser` (GoPro/Insta360).
  2. Fallback to external `.gpx` / `.csv` track synchronized by start timestamp + configurable `gps_time_offset_sec`.
  3. **Fallback if GPS is completely missing**: Support manual 2-point or N-point Geo-Anchor JSON (start/end/turn lat-lon picked from Google Maps) interpolated by frame timestamp.

## Stage 1: Adaptive Sharpness-Filtered Frame Extraction
Driving footage in Jakarta has variable speed (stop-and-go traffic vs 40–60 km/h cruising). Naive fixed-FPS extraction produces redundant frames at red lights and motion-blurred frames at speed.

- **Algorithm**:
  1. Decode video at candidate rate (e.g., `4 fps`).
  2. **Stationary Deduplication**: Compute optical flow magnitude (Farneback or Lucas-Kanade on downscaled 320px frames) or GPS displacement. Skip frames if vehicle moved `< min_displacement_m` (default `0.4m`) or median optical flow `< 2.0 px`.
  3. **Motion Blur Rejection**: Within each temporal window (e.g., `0.5s`), compute Laplacian variance `cv2.Laplacian(gray, cv2.CV_64F).var()` on the middle horizontal band (ignoring sky and car hood). Select the sharpest frame in the window.
  4. **Resolution Cap**:
     - Track A (Regular): Resize long edge to max `1920px` (or `1600px` for 8GB VRAM).
     - Track B (360°): Keep source equirectangular resolution (`5.7K` or `4K`) until Stage 2 slicing.

## Stage 2: 360° Equirectangular-to-Perspective Slicing (Track B Only)
COLMAP and standard 3DGS assume pinhole camera geometry.

- **Virtual Rig Layout (Default: 8-View Horizontal Ring)**:
  - `8` horizontal views spaced every `45°` yaw (`0°, 45°, 90°, ..., 315°`), pitch = `+5°` (slightly elevated to reduce car roof and capture Jakarta high-rise facades), HFOV = `90°` (provides `50%` overlap between adjacent views).
  - Optional `2` upward views (pitch `+45°`, yaw `0°` and `180°`) for tall buildings/overpasses.
  - **Nadir Exclusion**: Do NOT generate a `-90°` downward view (only shows the ego-vehicle).
- **Output Resolution**: `1024 x 1024` per perspective crop.
- **Implementation**: Use vectorized `cv2.remap` equirectangular-to-gnomonic projection (fast, deterministic, pure Python/OpenCV).
- **Naming Convention**: `frame_{timestamp_ms:08d}_cam{view_idx:02d}.jpg` so COLMAP and downstream rig scripts can group simultaneous captures.

## Stage 3: AI Semantic Masking (Critical for Jakarta Traffic)
Moving motorcycles, cars, bajaj, pedestrians, sky, and the ego-vehicle roof/hood MUST be masked out before SfM and 3DGS training.

- **Segmentation Stack**:
  - **Dynamic Objects**: `YOLO11m-seg` or `YOLO11l-seg` (COCO classes: `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`).
  - **Sky Segmentation**: `SegFormer-b2` (ADE20K / Cityscapes `sky` class) or `OneFormer`.
  - **Static Ego-Car Mask**: Optional user-supplied static polygon mask (e.g., car hood at bottom 15% of regular video, or tripod/roof mount in 360° crops).
- **Mask Dilation**: Dilate dynamic object masks by `8–12 px` (`cv2.dilate`) to cover vehicle shadows and motion-blurred edges.
- **Mask Polarity Convention**:
  - **COLMAP format**: `255` (white) = valid static pixels to keep; `0` (black) = ignored/masked pixels. Saved as `{image_name}.png` in `masks/` directory.
  - **3DGS trainer format**: Verify whether trainer expects `0=ignore` or `1=ignore` and map cleanly in the trainer wrapper.

## Stage 4: COLMAP Structure-from-Motion & GPS Alignment
- **Feature Extraction**:
  - `SiftExtraction.use_gpu = 1`, `max_num_features = 8192`.
  - Pass `--ImageReader.mask_path masks/` so zero SIFT keypoints are extracted on moving traffic or sky.
  - Camera model: `OPENCV` (for Track A regular video) or `PINHOLE` with shared intrinsics across all virtual rig views (for Track B 360° crops, since gnomonic projection has zero distortion).
- **Feature Matching**:
  - Use `sequential_matcher` (`overlap = 15`, `quadratic_overlap = 1`).
  - For Track B (8 views per timestamp), increase `overlap` to `8 * 10 = 80` or use a custom `vocab_tree_matcher` / pair-list generator linking `(t, cam_i)` with `(t, cam_{i±1})` and `(t±1..5, cam_i)`. **A custom explicit pair list (`matches_importer` / `custom_matcher`) is strongly recommended for Track B**—it is 5x faster and prevents cross-street false matches.
- **Sparse Reconstruction**:
  - Run `colmap mapper` (or `glomap` if installed, which is 10–50x faster for global SfM).
- **Metric Scaling & Georeferencing**:
  - Convert frame GPS `(lat, lon, alt)` to local ENU `(e, n, u)` relative to anchor `(lat0, lon0, alt0)`.
  - Run `colmap model_aligner` with `--ref_images_path gps_enu.txt --alignment_type enu --robust_alignment 1 --robust_alignment_max_error 3.0`.
  - Export aligned sparse model + compute residual alignment RMSE (meters). Log warning if RMSE > 2.5m.

## Stage 5: Spatial Chunking & 3DGS Training
- **Chunking Threshold**:
  - If corridor length `<= 200m`: Train as a single chunk (`chunk_000`).
  - If corridor length `> 200m`: Partition GPS trajectory into `150m` chunks with `25m` overlap between adjacent chunks. Filter COLMAP images & points per chunk bounding box.
- **Recommended 3DGS Trainers (in order of automation friendliness)**:
  1. **`gsplat` (Nerfstudio `splatfacto` or standalone `gsplat` CLI)**: Best Python integration, supports per-image masks, appearance embeddings (crucial for auto-exposure changes in bright Jakarta sun/shade), and MCMC densification (`--strategy mcmc` caps total splat count cleanly for 8GB–12GB VRAM).
  2. **Brush (Rust/WebGPU)** or **LichtFeld Studio**: Fast standalone alternatives if CUDA/PyTorch compilation issues arise.
- **Training Hyperparameters (8GB–12GB VRAM Safe Defaults)**:
  - `iterations = 15000` (fast test) / `30000` (production)
  - `max_gaussians = 1_500_000` (per chunk, via MCMC cap)
  - `sh_degree = 3` (export at `sh_degree = 1` or `2` for web to cut file size by ~50% with minimal visual loss)
  - `appearance_embedding = true` (absorbs camera auto-exposure shifts)
  - `bilateral_grid = true` (if supported by trainer)
- **Web Export & Compression**:
  - Prune low-opacity floaters (`opacity < 0.05`) and oversized sky/background splats (`scale > 5.0m`).
  - Convert `.ply` → **`.spz`** (Niantic SPZ format, ~10x compression) and wrap into a **3D Tiles `tileset.json` + `.glb` (`KHR_gaussian_splatting`)** using `3d-tiles-tools` / `spz-tools` so CesiumJS streams it natively.
