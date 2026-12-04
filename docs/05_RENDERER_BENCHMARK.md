# Renderer benchmark: Cesium vs PlayCanvas (2026-12-04)

The question: is CesiumJS the right engine for the splats, or would PlayCanvas be faster?

## Setup

- **Data:** Track B (Sunter ramp, 347 m), all three chunks. Both engines draw **the same 2,008,090 splats**: the export's prune and SH degree 2 (`scripts/bench_sog.py`).
- **Path:** the camera drives the whole path at 10 m/s, 1.8 m above the road line, with a 60° horizontal FOV, after a 3 s warm-up.
- **Window:** both canvases are 838×1092.
- **Cesium:** `await app.bench()` in the main viewer. Overlays are hidden and the clean map style is used.
- **PlayCanvas 2.24.3:** `viewer/bench.html?run=1`, with `&device=webgl2` to force WebGL2.
- **Browser and GPU:** Chromium (Hive browser) on the laptop's **Intel UHD integrated GPU**. The browser did not use the RTX 4070. So this is a worst case; a discrete GPU will be much faster for both engines.

## Results

| Engine | API | Driving: median FPS | Driving: p95 frame | Driving: 1% low | Standing still | Payload |
|---|---|---|---|---|---|---|
| Cesium 1.148 | WebGL2 | **6.3 / 6.7** (2 runs) | 249 ms | 4 FPS | 60 FPS (vsync) | 40.6 MB (SPZ in 3D Tiles) |
| PlayCanvas 2.24 | WebGL2 | **17.3** | 89 ms | 8 FPS | – | 24.2 MB (SOG) |
| PlayCanvas 2.24 | WebGPU | **25.1** | 61 ms | 13 FPS | 31 FPS | 24.2 MB (SOG) |

Screenshots of the same pose: `work/bench/cesium_s60.png` and `work/bench/pc_s60.png`. Their quality is about the same, since it is the same data. PlayCanvas gives slightly crisper small detail (signs). Cesium shows the asphalt fill near the camera.

## Reading

- **Cesium:** a still camera is cheap (60 FPS), but a moving camera falls to about 6 FPS. Its splat sort and re-upload runs again every time the view changes, which is exactly the street-drive case.
- **PlayCanvas:** it is about 4× faster while driving (2.7× on the same WebGL2 API), and its compressed format is 40% smaller.
- **What PlayCanvas lacks:** a globe, geo-referencing, map/3D Tiles streaming, and the city-to-street transition. All of those live in Cesium.

**Recommendation:**
- Use a hybrid. Cesium stays for the city view, the fly-in and the overlays. At street level, hand the drive to a PlayCanvas canvas, with the same ENU frame, trajectory and eye height (the bench page already uses them).
- Re-run on the RTX 4070 before deciding (Windows Graphics settings → set the browser to "High performance"). Also test a mid-range phone, since the J-DTP demo audience will use whatever they have.
