# 03. Interactive Web Viewer Specification

## 1. Tech Stack
- **Framework**: TypeScript + Vite (vanilla TS or lightweight React/Preact for HUD controls)
- **3D Globe & Map Engine**: `cesium` (latest 2026 release supporting `KHR_gaussian_splatting` / SPZ 3D Tiles and `ClippingPolygonCollection`)
- **Base 3D Map**: Google Photorealistic 3D Tiles (`Cesium.createGooglePhotorealistic3DTileset()`)

## 2. Core Features

### A. Multi-Corridor Loader & A/B Switcher
- Reads a root `corridors_index.json` listing available reconstructed corridors (e.g., `jakarta_regular`, `jakarta_360`).
- Selecting a corridor:
  1. Loads its `corridor_manifest.json`.
  2. Computes the ENU-to-ECEF `4x4` model matrix from `anchor_wgs84` + `calibration_offset`.
  3. Mounts the 3DGS tileset(s) and registers the corridor's `clipping_polygon_wgs84` on the Google 3D Tileset (initially disabled until camera enters `APPROACH_BLEND`).
  4. Flies the camera smoothly to an overview vantage point (`300m` altitude) facing the corridor, with a glowing 3D polyline ribbon showing the drivable street path.

### B. Seamless Map-to-Street Transition Controller
Implemented in `scaffold/viewer/src/transition_controller.ts`:
- **One-Click "Enter Street View"**: Clicking anywhere on the glowing street polyline flies the camera along a smooth cubic Hermite spline from current globe position directly down to the nearest GPS waypoint at eye-level (`1.8m` above road surface), oriented along the driving heading.
- **Continuous Altitude Blending**:
  - Even if the user zooms in manually with the mouse wheel, the controller monitors altitude above corridor (`h`) and horizontal distance (`d`).
  - Between `120m` and `35m`: 3DGS opacity smoothly fades from `0.0 → 1.0`.
  - Below `45m`: Google 3D Tiles clipping polygon activates so coarse photogrammetry buildings/roads inside the corridor disappear cleanly behind the crisp 3DGS street.
- **Exit to 3D Map**: Pressing `Esc`, clicking "Exit Street View", or zooming out past `50m` smoothly disables the clipping polygon and hands control back to the globe orbit camera.

### C. Dual Street-Level Navigation Modes
1. **Rail Drive Mode (Default)**:
   - Camera position is parameterized by `s ∈ [0, total_length_m]` along the smoothed Catmull-Rom GPS spline.
   - `W / S` or `Up / Down` arrows (or UI playback scrubber) drive forward/backward along the street.
   - Mouse drag performs full 360° yaw/pitch look-around (clamped appropriately in Track A if user wants to avoid looking into uncaptured rear voids, or unconstrained with a subtle warning).
2. **Free-Roam 3D Mode**:
   - `WASD` + Mouse Look lets the user step sideways onto sidewalks or elevate up to `6m` to inspect facades in true 3D.
   - Soft boundary clamping keeps the camera within `±8m` laterally of the GPS trajectory and `[1.0m, 8.0m]` vertically so the user doesn't wander into untrained empty space.

### D. Alignment Calibration Gizmo (Essential Dev Tool)
Consumer GPS in Jakarta often has `3–10m` horizontal and `5–15m` vertical error relative to Google Photorealistic 3D Tiles.
- Toggleable panel (`Key: C`) exposing live sliders for:
  - `East / North / Up` offset (`±25m`, `0.05m` step)
  - `Heading / Pitch / Roll` (`±15°`, `0.05°` step)
  - `Scale Multiplier` (`0.90 – 1.10`, `0.001` step)
  - `Clipping Polygon Margin` (`5m – 35m`)
- **"Copy Calibrated JSON" button**: Copies the updated `calibration_offset` block to clipboard so it can be pasted directly back into `corridor_manifest.json`.

### E. Telemetry & A/B Benchmark HUD
Displays real-time diagnostics:
- Current Corridor ID & Track Type (`REGULAR` vs `360_RIG`)
- FPS & Frame Time (ms)
- Active State (`MACRO_ORBIT` / `APPROACH_BLEND` / `STREET_RAIL` / `STREET_FREE_ROAM`)
- Camera Altitude & Distance along corridor (`m`)
- Active 3DGS Chunk(s) & Loaded Splat Count
