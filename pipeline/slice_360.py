"""
Stage 2: build the COLMAP `images/` set.

Track B (equirectangular_360): slice each frame into a virtual pinhole rig
(N horizontal views every 360/N deg at `pitch_deg`, optional +45 deg upward
views, never a nadir view) with precomputed cv2.remap lookup tables, and write
rig_pairs.txt for COLMAP's matches_importer.

Track A (regular): link frames_raw/* into images/ unchanged.

Both write images_meta.json:
    {"camera": {"model", "width", "height", "params"} | null,
     "rig": [{"cam", "yaw_deg", "pitch_deg"}] | null,
     "images": [{"name", "frame_id", "timestamp_sec", "cam"}]}
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .common import WorkDirs, link_or_copy, log, read_json, reset_dir, write_json

STAGE = "slice_360"
TEMPORAL_NEIGHBORS = 5


def rotation_yaw_pitch(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """
    Camera-to-world rotation in the equirect frame (+X right, +Y down, +Z forward
    at yaw 0). Positive yaw turns right, positive pitch looks up.
    """
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    # Looking up = rotating forward (+Z) toward -Y: rotation about +X by +p maps Z to (0, -sin p, cos p).
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    return ry @ rx


def pinhole_focal(out_size: int, hfov_deg: float) -> float:
    return 0.5 * out_size / math.tan(math.radians(hfov_deg) * 0.5)


def build_equirect_to_pinhole_map(eq_w: int, eq_h: int, out_size: int, hfov_deg: float,
                                  yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """float32 (map_x, map_y) for cv2.remap; computed once per virtual camera."""
    f = pinhole_focal(out_size, hfov_deg)
    c = (out_size - 1) * 0.5
    u, v = np.meshgrid(np.arange(out_size, dtype=np.float64), np.arange(out_size, dtype=np.float64))
    dirs = np.stack([(u - c) / f, (v - c) / f, np.ones_like(u)], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    world = dirs @ rotation_yaw_pitch(yaw_deg, pitch_deg).T
    lon = np.arctan2(world[..., 0], world[..., 2])                 # 0 at image centre, + to the right
    lat = np.arcsin(np.clip(-world[..., 1], -1.0, 1.0))            # + up
    map_x = (lon / (2 * math.pi) + 0.5) * eq_w - 0.5
    map_y = (0.5 - lat / math.pi) * eq_h - 0.5
    return map_x.astype(np.float32), map_y.astype(np.float32)


def rig_layout(rig_cfg: dict) -> list[dict]:
    n = int(rig_cfg["num_horizontal_views"])
    views = [{"cam": i, "yaw_deg": 360.0 * i / n, "pitch_deg": float(rig_cfg["pitch_deg"])} for i in range(n)]
    if rig_cfg.get("include_upward_views"):
        views += [{"cam": n, "yaw_deg": 0.0, "pitch_deg": 45.0},
                  {"cam": n + 1, "yaw_deg": 180.0, "pitch_deg": 45.0}]
    return views


def _yaw_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def rig_pairs(frame_ids: list[str], views: list[dict], hfov_deg: float,
              temporal: int = TEMPORAL_NEIGHBORS) -> list[tuple[str, str]]:
    """Explicit pair list: overlapping views at the same instant and across nearby instants."""
    def name(fid: str, cam: int) -> str:
        return f"{fid}_cam{cam:02d}.jpg"

    overlapping = [
        (a["cam"], b["cam"]) for a in views for b in views
        if a["cam"] < b["cam"] and _yaw_gap(a["yaw_deg"], b["yaw_deg"]) < hfov_deg * 0.999
        and abs(a["pitch_deg"] - b["pitch_deg"]) < hfov_deg
    ]
    pairs: list[tuple[str, str]] = []
    for t, fid in enumerate(frame_ids):
        for a, b in overlapping:
            pairs.append((name(fid, a), name(fid, b)))
        for dt in range(1, temporal + 1):
            if t + dt >= len(frame_ids):
                break
            nxt = frame_ids[t + dt]
            for v in views:
                pairs.append((name(fid, v["cam"]), name(nxt, v["cam"])))
            if dt <= 2:  # neighbouring views also overlap once the car has moved a bit
                for a, b in overlapping:
                    pairs.append((name(fid, a), name(nxt, b)))
                    pairs.append((name(fid, b), name(nxt, a)))
    return pairs


def slice_frames(cfg: dict, wd: WorkDirs) -> dict:
    rig_cfg = cfg["rig_360"]
    meta = read_json(wd.frames_meta)
    out_dir = reset_dir(wd.images)
    size, hfov = int(rig_cfg["crop_size_px"]), float(rig_cfg["hfov_deg"])
    views = rig_layout(rig_cfg)
    luts: dict[tuple[int, int], list] = {}
    images = []
    for fr in meta["frames"]:
        eq = cv2.imread(str(wd.frames_raw / fr["image"]), cv2.IMREAD_COLOR)
        h, w = eq.shape[:2]
        if abs(w / h - 2.0) > 0.02:
            log(STAGE, f"warning: {fr['image']} is {w}x{h}, not 2:1 equirect (letterbox_crop?)")
        if (w, h) not in luts:
            luts[(w, h)] = [build_equirect_to_pinhole_map(w, h, size, hfov, v["yaw_deg"], v["pitch_deg"])
                            for v in views]
        for v, (mx, my) in zip(views, luts[(w, h)]):
            crop = cv2.remap(eq, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
            name = f"{fr['frame_id']}_cam{v['cam']:02d}.jpg"
            cv2.imwrite(str(out_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            images.append({"name": name, "frame_id": fr["frame_id"], "timestamp_sec": fr["timestamp_sec"],
                           "cam": v["cam"]})

    f = pinhole_focal(size, hfov)
    c = (size - 1) * 0.5
    frame_ids = [fr["frame_id"] for fr in meta["frames"]]
    pairs = rig_pairs(frame_ids, views, hfov)
    (wd.root / "rig_pairs.txt").write_text("".join(f"{a} {b}\n" for a, b in pairs), encoding="utf-8")
    result = {
        "camera": {"model": "PINHOLE", "width": size, "height": size, "params": [f, f, c, c]},
        "rig": views,
        "images": images,
    }
    write_json(wd.images_meta, result)
    log(STAGE, f"{len(frame_ids)} frames x {len(views)} views -> {len(images)} crops, {len(pairs)} pairs")
    return result


def link_regular(wd: WorkDirs) -> dict:
    meta = read_json(wd.frames_meta)
    out_dir = reset_dir(wd.images)
    images = []
    for fr in meta["frames"]:
        link_or_copy(wd.frames_raw / fr["image"], out_dir / fr["image"])
        images.append({"name": fr["image"], "frame_id": fr["frame_id"], "timestamp_sec": fr["timestamp_sec"],
                       "cam": 0})
    result = {"camera": None, "rig": None, "images": images}
    write_json(wd.images_meta, result)
    log(STAGE, f"regular camera: linked {len(images)} frames into images/")
    return result


def prepare_images(cfg: dict, wd: WorkDirs) -> dict:
    if cfg["rig_360"].get("enabled"):
        return slice_frames(cfg, wd)
    return link_regular(wd)
