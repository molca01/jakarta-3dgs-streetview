"""
Occupancy grid: what of a reconstruction is solid, for analysis rather than display (lines of sight, coverage,
clearance). Published beside the splats (schemas/catalog.schema.json, `occupancy`).

The grid is in the reconstruction's own local frame (east, north, up metres; the catalog's `local_to_ecef` places
it), axis-aligned, `voxel_m` a side. A voxel is solid where at least `min_splats` splats with opacity >= `min_opacity`
and size <= `max_size_m` have their centre in it: lone floaters and the large soft sky and background blobs do not
count. It covers what was captured from close up, `reach_m` either side of the capture path, from `below_m` under the
road to `top_m` above it.

Binary: a bitset, x fastest then y then z, least significant bit first within each byte.
"""
from __future__ import annotations

import numpy as np

from .splats import Splats, sigmoid


def build_occupancy(s: Splats, path_xyz: np.ndarray, voxel_m: float = 0.5, reach_m: float = 40.0,
                    below_m: float = 2.0, top_m: float = 40.0, min_opacity: float = 0.3,
                    max_size_m: float = 1.5, min_splats: int = 2) -> tuple[bytes, dict]:
    """The occupancy bitset and its catalog entry (without the url). path_xyz: the capture path, local metres."""
    from scipy.spatial import cKDTree

    path_xyz = np.asarray(path_xyz, float)
    ground_z = float(np.median(path_xyz[:, 2]))
    x = s.means.astype(np.float64)
    keep = (sigmoid(s.opacities) >= min_opacity) & (np.exp(s.scales).max(1) <= max_size_m) & np.isfinite(x).all(1)
    d, _ = cKDTree(path_xyz[:, :2]).query(x[:, :2])
    keep &= (d <= reach_m) & (x[:, 2] >= ground_z - below_m) & (x[:, 2] <= ground_z + top_m)
    x = x[keep]

    lo_xy = path_xyz[:, :2].min(0) - reach_m
    hi_xy = path_xyz[:, :2].max(0) + reach_m
    origin = np.array([*np.floor(lo_xy / voxel_m) * voxel_m, ground_z - below_m])
    dims = np.ceil((np.array([*hi_xy, ground_z + top_m]) - origin) / voxel_m).astype(int)
    ijk = np.floor((x - origin) / voxel_m).astype(np.int64)
    inside = ((ijk >= 0) & (ijk < dims)).all(1)
    flat = ijk[inside, 0] + dims[0] * (ijk[inside, 1] + dims[1] * ijk[inside, 2])
    counts = np.bincount(flat, minlength=int(dims.prod()))
    solid = counts >= min_splats
    bits = np.packbits(solid.astype(np.uint8), bitorder="little").tobytes()
    meta = {
        "voxel_m": voxel_m,
        "origin": [round(float(v), 3) for v in origin],
        "dims": [int(v) for v in dims],
        "ground_z": round(ground_z, 3),
        "encoding": "bitset, x fastest then y then z, LSB first",
        "rule": f">= {min_splats} splats with opacity >= {min_opacity} and size <= {max_size_m} m",
        "solid": int(solid.sum()),
    }
    return bits, meta
