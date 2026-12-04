"""
Road-surface seed points for 3DGS initialisation.

Plain asphalt gives SfM almost no features, and the road right next to the
camera never appears in any frame, so the trained splats leave a dark hole
under the viewer's eye. This samples a grid at road level along the drive
path (camera centres minus camera height) and colours each point by
projecting it into the frames that saw it from 2-30 m away. Masked pixels
(ego vehicle, dynamic objects) are skipped, and points whose colours disagree
across views are dropped. The trainer refines these like any SfM point.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .colmap_io import Model
from .common import log
from .geo import forward_vectors, resample_polyline, smooth_polyline

STAGE = "train_3dgs"


def parse_cameras(text: str) -> dict[int, tuple[np.ndarray, np.ndarray, int, int]]:
    """camera_id -> (K, dist[k1,k2,p1,p2], width, height)."""
    out = {}
    for line in text.splitlines():
        p = line.split()
        if not p or line.startswith("#"):
            continue
        cid, model, w, h, prm = int(p[0]), p[1], int(p[2]), int(p[3]), [float(v) for v in p[4:]]
        dist = np.zeros(4)
        if model == "SIMPLE_PINHOLE":
            fx = fy = prm[0]; cx, cy = prm[1:3]
        elif model == "PINHOLE":
            fx, fy, cx, cy = prm[:4]
        elif model == "OPENCV":
            fx, fy, cx, cy = prm[:4]; dist = np.array(prm[4:8])
        elif model in ("SIMPLE_RADIAL", "RADIAL"):
            fx = fy = prm[0]; cx, cy = prm[1:3]
            dist = np.array([prm[3], prm[4] if model == "RADIAL" else 0.0, 0.0, 0.0])
        else:
            raise ValueError(f"camera model {model} not supported for ground seeding")
        out[cid] = (np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), dist, w, h)
    return out


def _grid_axes(centers: np.ndarray, camera_height: float, half_width: float, spacing: float):
    """(road line, unit right-hand side vectors, lateral offsets) of the road-level grid."""
    line = resample_polyline(smooth_polyline(centers, 5), spacing)
    fwd = forward_vectors(line)
    side = np.column_stack([fwd[:, 1], -fwd[:, 0], np.zeros(len(fwd))])
    side /= np.linalg.norm(side, axis=1, keepdims=True).clip(1e-9)
    road = line - np.array([0, 0, camera_height])
    offs = np.arange(-half_width, half_width + 1e-6, spacing)
    return road, side, offs


def road_grid(centers: np.ndarray, camera_height: float, half_width: float, spacing: float) -> np.ndarray:
    """Road-level grid: the drive path dropped by camera_height, extended sideways ±half_width."""
    road, side, offs = _grid_axes(centers, camera_height, half_width, spacing)
    return (road[:, None, :] + offs[None, :, None] * side[:, None, :]).reshape(-1, 3)


def surface_extent(ok: np.ndarray, offs: np.ndarray, max_gap: int = 4, min_half: float = 2.0,
                   smooth_rows: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Per grid row, how far the colour-consistent road surface reaches right (+) and left (-).

    Grows outward from the centre column through gaps of up to `max_gap` cells; beyond a bridge
    edge the grid hangs in the air, views disagree, and the run stops. A running median over
    ±`smooth_rows` rows removes holes from cars and shadows."""
    rows, cols = ok.shape
    c0 = int(np.argmin(np.abs(offs)))
    right, left = np.full(rows, min_half), np.full(rows, -min_half)
    for r in range(rows):
        for direction, out in ((1, right), (-1, left)):
            last, gap, c = c0, 0, c0
            while 0 <= c + direction < cols and gap <= max_gap:
                c += direction
                if ok[r, c]:
                    last, gap = c, 0
                else:
                    gap += 1
            out[r] = offs[last]
    k = smooth_rows
    med = lambda a: np.array([np.median(a[max(0, i - k): i + k + 1]) for i in range(rows)])
    return np.maximum(med(right), min_half), np.minimum(med(left), -min_half)


def barrier_extent(road: np.ndarray, side: np.ndarray, points: np.ndarray, half_width: float,
                   along_win: float = 2.0, h_range: tuple[float, float] = (0.25, 2.0),
                   min_lat: float = 1.5, min_pts: int = 3, smooth_rows: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Per grid row, the nearest raised structure (guardrail, jersey barrier, curb wall, parapet) on each
    side, from sparse SfM points 0.25-2 m above road level. Colour consistency alone can't see a
    bridge edge: grey concrete and sky beyond it look alike from every view."""
    from scipy.spatial import cKDTree
    right, left = np.full(len(road), half_width), np.full(len(road), -half_width)
    if len(points):
        tree = cKDTree(road[:, :2])
        d, row = tree.query(points[:, :2])
        rel = points - road[row]
        lat = np.einsum("ij,ij->i", rel, side[row])
        h = rel[:, 2]
        raised = (h > h_range[0]) & (h < h_range[1]) & (np.abs(lat) > min_lat) & (np.abs(lat) <= half_width) & (d <= half_width + 0.5)
        win = max(1, int(round(along_win / max(np.median(np.linalg.norm(np.diff(road[:, :2], axis=0), axis=1)), 1e-6))))
        for sgn, out in ((1, right), (-1, left)):
            sel = raised & (np.sign(lat) == sgn)
            rows_s, lat_s = row[sel], np.abs(lat[sel])
            order = np.argsort(rows_s)
            rows_s, lat_s = rows_s[order], lat_s[order]
            for r in range(len(road)):
                lo, hi = np.searchsorted(rows_s, [r - win, r + win + 1])
                if hi - lo >= min_pts:
                    out[r] = sgn * np.partition(lat_s[lo:hi], min_pts - 1)[min_pts - 1]
    k = smooth_rows
    med = lambda a: np.array([np.median(a[max(0, i - k): i + k + 1]) for i in range(len(a))])
    return med(right), med(left)


def road_profile(model: Model, centers: np.ndarray, images_dir: Path, masks_dir: Path, gcfg: dict,
                 camera_height: float, every_m: float = 2.0) -> dict:
    """Road-surface strip edges (corridor ENU, road level) sampled every `every_m` metres:
    the colour-consistent surface, cut at the first raised barrier."""
    spacing = float(gcfg["spacing_m"])
    half = float(gcfg["half_width_m"])
    road, side, offs = _grid_axes(centers, camera_height, half, spacing)
    pts = (road[:, None, :] + offs[None, :, None] * side[:, None, :]).reshape(-1, 3)
    ok, _ = color_points(model, images_dir, masks_dir, pts, max_dist=float(gcfg["max_view_dist_m"]))
    right, left = surface_extent(ok.reshape(len(road), len(offs)), offs)
    b_right, b_left = barrier_extent(road, side, np.asarray(model.points_xyz, float), half)
    right = np.maximum(np.minimum(right, b_right - 0.2), 2.0)
    left = np.minimum(np.maximum(left, b_left + 0.2), -2.0)
    step = max(1, int(round(every_m / spacing)))
    idx = np.unique(np.r_[np.arange(0, len(road), step), len(road) - 1])
    r_pts = road[idx] + right[idx, None] * side[idx]
    l_pts = road[idx] + left[idx, None] * side[idx]
    log(STAGE, f"road profile: width median {np.median(right - left):.1f} m "
               f"(min {np.min(right - left):.1f}, max {np.max(right - left):.1f})")
    return {"left": np.round(l_pts, 3).tolist(), "right": np.round(r_pts, 3).tolist()}


def color_points(model: Model, images_dir: Path, masks_dir: Path, pts: np.ndarray,
                 min_dist: float = 2.0, max_dist: float = 30.0, max_std: float = 35.0,
                 min_views: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Median colour per point over the views that see it unmasked; returns (keep_mask, rgb uint8)."""
    cams = parse_cameras(model.cameras_txt)
    samples: list[list[np.ndarray]] = [[] for _ in range(len(pts))]
    for im in model.images.values():
        K, dist, w, h = cams[im.camera_id]
        pc = pts @ im.R.T + im.tvec
        vis = (pc[:, 2] > min_dist) & (np.linalg.norm(pc, axis=1) < max_dist)
        if not vis.any():
            continue
        idx = np.flatnonzero(vis)
        uv, _ = cv2.projectPoints(pc[idx], np.zeros(3), np.zeros(3), K, dist)
        uv = uv.reshape(-1, 2)
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        if not inb.any():
            continue
        img = cv2.imread(str(images_dir / im.name), cv2.IMREAD_COLOR)
        if img is None:
            continue
        mpath = masks_dir / f"{im.name}.png"
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE) if mpath.exists() else None
        idx, uv = idx[inb], uv[inb].astype(int)
        keep = mask[uv[:, 1], uv[:, 0]] > 127 if mask is not None else np.ones(len(idx), bool)
        cols = img[uv[keep, 1], uv[keep, 0], ::-1]  # BGR -> RGB
        for i, c in zip(idx[keep], cols):
            samples[i].append(c)
    rgb = np.zeros((len(pts), 3), np.uint8)
    ok = np.zeros(len(pts), bool)
    for i, s in enumerate(samples):
        if len(s) < min_views:
            continue
        a = np.asarray(s, float)
        if a.std(0).max() > max_std:  # moving object or occlusion: views disagree
            continue
        rgb[i] = np.median(a, 0).astype(np.uint8)
        ok[i] = True
    return ok, rgb


def seed_model(model: Model, centers: np.ndarray, images_dir: Path, masks_dir: Path, gcfg: dict,
               camera_height: float) -> int:
    """Append coloured road seed points to model (in place); returns how many were added."""
    pts = road_grid(centers, camera_height, float(gcfg["half_width_m"]), float(gcfg["spacing_m"]))
    ok, rgb = color_points(model, images_dir, masks_dir, pts, max_dist=float(gcfg["max_view_dist_m"]))
    pts, rgb = pts[ok], rgb[ok]
    start = (max(model.points_ids) + 1) if model.points_ids else 1
    model.points_xyz = np.vstack([model.points_xyz, pts]) if len(model.points_xyz) else pts
    model.points_ids = list(model.points_ids) + list(range(start, start + len(pts)))
    model.points_rest = list(model.points_rest) + [f"{r} {g} {b} 1.0" for r, g, b in rgb]
    log(STAGE, f"ground seed: {len(pts)} road points kept of {len(ok)} sampled")
    return len(pts)
