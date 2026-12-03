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


def road_grid(centers: np.ndarray, camera_height: float, half_width: float, spacing: float) -> np.ndarray:
    """Road-level grid: the drive path dropped by camera_height, extended sideways ±half_width."""
    line = resample_polyline(smooth_polyline(centers, 5), spacing)
    fwd = forward_vectors(line)
    side = np.column_stack([fwd[:, 1], -fwd[:, 0], np.zeros(len(fwd))])
    side /= np.linalg.norm(side, axis=1, keepdims=True).clip(1e-9)
    road = line - np.array([0, 0, camera_height])
    offs = np.arange(-half_width, half_width + 1e-6, spacing)
    return (road[:, None, :] + offs[None, :, None] * side[:, None, :]).reshape(-1, 3)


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
