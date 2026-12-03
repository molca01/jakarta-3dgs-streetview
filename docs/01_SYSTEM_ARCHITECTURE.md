# 01. System Architecture Specification

## 1. High-Level Overview
The system is split into two decoupled subsystems communicating through a static **Corridor Manifest (`corridor_manifest.json`)** and georeferenced 3DGS assets:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     OFFLINE RECONSTRUCTION PIPELINE                     │
│  [Raw Video + GPS]                                                      │
│         │                                                               │
│         ├──► (Track A: Regular) ──► Sharpness Filter                    │
│         └──► (Track B: 360°)    ──► Sharpness Filter ──► Rig Slicer     │
│                                                               │         │
│         ┌─────────────────────────────────────────────────────┘         │
│         ▼                                                               │
│  [AI Semantic Masking] (Vehicles, Motorcycles, Pedestrians, Sky, Car)   │
│         │                                                               │
│         ▼                                                               │
│  [COLMAP SfM + GPS Alignment] (Sequential Match + WGS84/ENU Transform)  │
│         │                                                               │
│         ▼                                                               │
│  [Spatial Chunking + 3DGS Trainer] (gsplat / Splatfacto / LichtFeld)    │
│         │                                                               │
│         ▼                                                               │
│  [Export & Packaging] (SPZ / 3D Tiles glTF + corridor_manifest.json)    │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Static Assets (CDN / Local HTTP)
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        INTERACTIVE WEB VIEWER                           │
│  ┌──────────────────────────┐       ┌────────────────────────────────┐  │
│  │ Google Photorealistic    │       │ Georeferenced 3DGS Corridor    │  │
│  │ 3D Tiles (Macro Jakarta) │◄─────►│ (Micro Street-Level Splats)    │  │
│  └────────────┬─────────────┘       └───────────────┬────────────────┘  │
│               └──────────────────┬──────────────────┘                   │
│                                  ▼                                      │
│            [Transition Controller & Clipping Polygon Engine]            │
│            [Rail Drive Controller | Free-Roam | Calibration UI]         │
└─────────────────────────────────────────────────────────────────────────┘
```

## 2. Coordinate Reference System (CRS) Strategy
Accurate alignment between the macro 3D map and micro 3DGS street requires strict coordinate transformations:

1. **COLMAP Local Frame (`C`)**: Arbitrary origin, arbitrary scale, arbitrary orientation.
2. **Local Tangent Plane / ENU (`E`)**: East-North-Up Cartesian frame in **meters**, anchored at the corridor's starting GPS coordinate `(lat0, lon0, alt0)`.
   - *Why ENU?* 3DGS trainers and WebGL shaders suffer from single-precision (`float32`) jitter if trained directly in Earth-Centered Earth-Fixed (ECEF) coordinates (~6,378 km from origin). All 3DGS coordinates MUST be stored in local ENU meters centered at `(0,0,0)`.
3. **WGS84 / ECEF (`W`)**: Global geocentric coordinates used by CesiumJS and Google Photorealistic 3D Tiles.
   - The `corridor_manifest.json` stores the anchor `(lat0, lon0, alt0)` plus a 6-DOF fine-tuning offset (`delta_east, delta_north, delta_up, heading_deg, pitch_deg, roll_deg`).
   - At runtime, the viewer computes the exact `4x4` ENU-to-ECEF model matrix and applies it to the 3DGS tileset root node.

## 3. Web Rendering Stack Decision (ADR-001)

### Primary Choice: **CesiumJS + Google Photorealistic 3D Tiles + 3D Tiles Gaussian Splatting**
- **Pros**:
  - Native WGS84/ECEF globe, camera flight splines, and Screen-Space Error (SSE) streaming for Google Photorealistic 3D Tiles.
  - Native `ClippingPolygonCollection` API to cleanly carve out coarse Google 3D Tiles geometry along the driven street corridor.
  - Native support for `KHR_gaussian_splatting` glTF / 3D Tiles and Niantic's **SPZ** compression (~10x smaller than raw `.ply`).
- **Cons**:
  - Less flexible for custom Three.js post-processing shaders.

### Secondary / Fallback Choice: **Three.js + `3d-tiles-renderer` + SparkJS 2.0**
- **When to use**: If the engineering agent encounters browser-specific rendering bugs with CesiumJS splat sorting or wants a strict global splat budget with `.rad` chunk streaming.
- **Requirement**: The `corridor_manifest.json` schema is engine-agnostic so either viewer can consume the exact same pipeline outputs.

## 4. Seamless Map-to-Street Transition State Machine
The viewer manages 4 continuous states driven by camera altitude above the corridor (`h`) and horizontal distance to the corridor centerline (`d`):

| State | Trigger Condition | Google 3D Tiles | 3DGS Corridor | Camera Mode |
|---|---|---|---|---|
| `MACRO_ORBIT` | `h > 120m` or `d > 150m` | Full opacity, unclipped | Hidden (`show = false`) | Free Globe Orbit |
| `APPROACH_BLEND` | `35m < h <= 120m` and `d <= 150m` | Full opacity, clipping ramps in | Opacity lerps `0.0 → 1.0` | Fly-to / Guided Descent |
| `STREET_RAIL` | `h <= 35m` (default entry) | Clipped inside corridor polygon | Full opacity (`1.0`) | Attached to GPS spline + 360° look |
| `STREET_FREE_ROAM` | User toggles Free Roam while in street | Clipped inside corridor polygon | Full opacity (`1.0`) | WASD / Mouse constrained to corridor bbox |

### Avoiding Z-Fighting & Popping
- **Corridor Clipping Polygon**: Generated automatically by buffering the GPS trajectory by `corridor_width_m` (default `18m` left/right of centerline) and exporting as a closed GeoJSON/WGS84 polygon in `corridor_manifest.json`.
- **Hysteresis**: Use a 5m hysteresis band on state transitions to prevent flickering when hovering near `35m` or `120m`.
