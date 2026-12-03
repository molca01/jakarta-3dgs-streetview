# Engineering Agent Handover & Execution Runbook

## Role & Objective
You are tasked with implementing the **Jakarta 3D Map-to-StreetView** system described in `docs/`. Build a reproducible, modular Python offline processing pipeline and a TypeScript WebGL viewer connected via the `corridor_manifest.json` contract.

## Strict Execution Order
Do **not** skip ahead to 360° processing or full-length videos until the baseline vertical slice passes all verification gates:

1. **Bootstrap Workspace**:
   - Create `pipeline/` (Python 3.10+, managed with `uv` or `venv`) and `viewer/` (Node 20+, Vite + TypeScript).
   - Copy interfaces from `scaffold/` as starting points.
2. **Vertical Slice (Track A — Regular Video, 15–30s clip)**:
   - Implement Stage 1 (Frame Extraction + Sharpness Filter) → Stage 3 (AI Masking) → Stage 4 (COLMAP Sequential SfM + GPS Alignment) → Stage 5 (3DGS Training & Export).
   - **Gate 1**: Verify `>= 85%` of extracted frames register in COLMAP and visual inspection of exported `.ply`/`.spz` has no major ghosting from moving cars/motorcycles.
3. **Web Viewer Integration**:
   - Implement CesiumJS + Google Photorealistic 3D Tiles viewer loading `corridor_manifest.json`.
   - Implement the **Calibration Gizmo** (manual fine-tuning of lat/lon/alt/heading/pitch/roll) because consumer GPS in Jakarta urban canyons has 3–10m drift.
   - Implement Altitude-driven Fade + `ClippingPolygonCollection` to prevent Z-fighting with Google 3D Tiles.
   - **Gate 2**: Smooth 60 FPS (or >= 30 FPS on integrated/mid-range GPUs) fly-in from 500m altitude to 2m street level with zero Z-fighting.
4. **Track B Expansion (360° Video, 30–60s clip)**:
   - Implement Stage 2 (`slice_360.py` equirectangular-to-8-view horizontal ring + upward tilt).
   - Enable COLMAP camera-rig / shared intrinsics handling.
   - **Gate 3**: Full 360° yaw/pitch look-around at street level without empty back-facing voids.
5. **A/B Comparison & Chunking**:
   - Add viewer switcher between Track A and Track B.
   - Implement spatial chunking for drives exceeding 200 meters.

## Hardware & Environment Guardrails
- **VRAM Awareness**: Default all training and segmentation configs to fit safely inside **8GB–12GB VRAM** (e.g., max 1.5M–2M Gaussians per chunk, FP16 inference for segmentation, sequential COLMAP matching instead of exhaustive). Make GPU memory limits configurable via YAML.
- **Cross-Platform**: Avoid Linux-only shell assumptions where possible; use `pathlib` and `subprocess` cleanly so scripts run on both Windows (CUDA) and Linux.
- **Determinism & Caching**: Every pipeline stage must be idempotent and resumable (skip completed stages if output artifacts and config hash match, unless `--force` is passed).
- **No Hardcoded API Keys**: Read `VITE_GOOGLE_MAPS_API_KEY` and `VITE_CESIUM_ION_TOKEN` from `.env`.

## Required Deliverables Upon Completion
- Working CLI: `python -m pipeline.cli run --config config/test_regular.yaml`
- Working Viewer: `npm run dev` serving both Track A and Track B corridors with HUD metrics and Calibration UI.
- Automated benchmark report (`reports/ab_benchmark.md`) comparing Track A vs Track B using the metrics defined in `docs/04_IMPLEMENTATION_PLAN.md`.
