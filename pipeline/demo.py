"""
Synthetic demo corridor (procedural street of Gaussians) so the viewer, the
tiles writer and the manifest contract can be exercised without COLMAP or a GPU.
Placed on Jl. M.H. Thamrin heading north from Bundaran HI.
"""
from __future__ import annotations

import math
from pathlib import Path

import jsonschema
import numpy as np

from .common import log, write_json
from .config import REPO_ROOT, load_schema
from .export_manifest import build_trajectory, clipping_polygon, update_index
from .splats import SH_C0, Splats
from .tiles import write_tileset

DEMO_ID = "demo_synthetic"
ANCHOR = {"lat": -6.19500, "lon": 106.82302, "alt_m": 0.0}
LENGTH_M = 160.0


def _centerline(n: int = 161) -> np.ndarray:
    s = np.linspace(0, LENGTH_M, n)
    return np.column_stack([4.0 * np.sin(s / LENGTH_M * math.pi), s, np.zeros(n)])


def _splats(points: np.ndarray, rgb: np.ndarray, scale: np.ndarray) -> Splats:
    n = len(points)
    return Splats(points.astype(np.float32), np.log(scale).astype(np.float32),
                  np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float32), np.full(n, 3.0, np.float32),
                  ((rgb - 0.5) / SH_C0).astype(np.float32), np.zeros((n, 3, 3), np.float32))


def build_demo_splats(seed: int = 0) -> Splats:
    rng = np.random.default_rng(seed)
    line = _centerline()
    from .geo import forward_vectors
    fwd = forward_vectors(line)
    left = np.column_stack([-fwd[:, 1], fwd[:, 0], np.zeros(len(fwd))])
    parts = []
    # Road surface + lane dashes
    idx = rng.integers(0, len(line), 60000)
    lat = rng.uniform(-9, 9, len(idx))
    pts = line[idx] + left[idx] * lat[:, None] + [0, 0, 0.02]
    col = np.full((len(idx), 3), 0.32) + rng.normal(0, 0.02, (len(idx), 1))
    dash = (np.abs(lat) < 0.15) & ((line[idx, 1] % 6) < 3)
    col[dash] = 0.95
    parts.append(_splats(pts, col, np.tile([0.12, 0.12, 0.01], (len(idx), 1))))
    # Building facades on both sides with window grids
    for side, hue in ((1, [0.55, 0.62, 0.72]), (-1, [0.78, 0.70, 0.58])):
        idx = rng.integers(0, len(line), 70000)
        h = rng.uniform(0, 24, len(idx))
        pts = line[idx] + left[idx] * (side * 13.0) + np.column_stack([np.zeros((len(idx), 2)), h])
        col = np.tile(hue, (len(idx), 1)) + rng.normal(0, 0.02, (len(idx), 1))
        window = ((h % 3.5) > 1.2) & ((h % 3.5) < 2.6) & ((line[idx, 1] % 4) > 1.5)
        col[window] = [0.15, 0.22, 0.3]
        parts.append(_splats(pts, col, np.tile([0.15, 0.15, 0.15], (len(idx), 1))))
    # Trees along the kerb
    for side in (1, -1):
        for s0 in np.arange(5, LENGTH_M, 12):
            k = int(s0)
            c = line[k] + left[k] * side * 10.5
            trunk = c + np.column_stack([rng.normal(0, 0.1, (300, 2)), rng.uniform(0, 3, 300)])
            crown = c + [0, 0, 4.5] + rng.normal(0, 1.4, (1500, 3))
            parts.append(_splats(trunk, np.tile([0.35, 0.25, 0.15], (300, 1)), np.full((300, 3), 0.1)))
            parts.append(_splats(crown, np.tile([0.18, 0.45, 0.2], (1500, 1)) + rng.normal(0, 0.04, (1500, 1)),
                                 np.full((1500, 3), 0.25)))
    from .splats import concat
    return concat(parts)


def write_demo_corridor(out: Path | None = None) -> dict:
    out = out or REPO_ROOT / "viewer" / "public" / "corridors" / DEMO_ID
    sp = build_demo_splats()
    path = write_tileset(sp, out / "chunks" / "chunk_000", ANCHOR)
    lo, hi = sp.bbox()
    trajectory = build_trajectory(_centerline())
    size = (path.parent / "content.glb").stat().st_size
    manifest = {
        "corridor_id": DEMO_ID,
        "display_name": "Demo (synthetic street, Jl. Thamrin)",
        "camera_type": "regular",
        "anchor_wgs84": ANCHOR,
        "calibration_offset": {"east_m": 0.0, "north_m": 0.0, "up_m": 0.0, "heading_deg": 0.0,
                               "pitch_deg": 0.0, "roll_deg": 0.0, "scale": 1.0},
        "chunks": [{"chunk_id": "chunk_000", "tileset_url": "chunks/chunk_000/tileset.json",
                    "splat_count": len(sp), "bbox_enu": {"min": lo, "max": hi},
                    "s_range_m": [0.0, LENGTH_M], "format": "3dtiles_spz", "size_bytes": size}],
        "trajectory_enu": trajectory,
        "clipping_polygon_wgs84": clipping_polygon(np.array([t["pos"] for t in trajectory]), 18.0, ANCHOR),
        "transition": {"fade_start_altitude_m": 120.0, "fade_end_altitude_m": 35.0,
                       "clip_activate_altitude_m": 45.0, "street_eye_height_m": 1.8,
                       "free_roam_lateral_limit_m": 8.0},
        "metrics": {"corridor_length_m": trajectory[-1]["s_m"], "payload_bytes": size, "synthetic": True},
    }
    jsonschema.validate(manifest, load_schema("corridor_manifest.schema.json"))
    write_json(out / "corridor_manifest.json", manifest)
    update_index(out.parent / "corridors_index.json",
                 {"id": DEMO_ID, "display_name": manifest["display_name"], "camera_type": "regular",
                  "manifest_url": f"{out.name}/corridor_manifest.json"})
    log("demo", f"{len(sp)} splats, {size / 1e6:.1f} MB -> {out}")
    return manifest
