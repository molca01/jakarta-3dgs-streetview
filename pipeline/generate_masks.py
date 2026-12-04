"""
Stage 3: semantic masks for moving traffic, sky and the ego vehicle.

COLMAP convention: 255 = static pixel to keep, 0 = ignore.
Saved as masks/{image_name}.png (e.g. masks/frame_00120000.jpg.png).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .common import WorkDirs, log, read_json, reset_dir, write_json

STAGE = "generate_masks"


def static_ego_mask(h: int, w: int, bottom_ratio: float, polygons: list) -> np.ndarray:
    """1 where the ego vehicle is (bottom strip + normalized polygons)."""
    m = np.zeros((h, w), np.uint8)
    if bottom_ratio > 0:
        m[h - int(round(h * bottom_ratio)):, :] = 1
    for poly in polygons or []:
        pts = np.round(np.asarray(poly, np.float64) * [w - 1, h - 1]).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return m


def elevation_threshold(yaw_deg: np.ndarray, profile) -> np.ndarray:
    """Roof cutoff per ray yaw: a constant, or [[yaw, elev], ...] interpolated around the circle."""
    if np.isscalar(profile):
        return np.full_like(yaw_deg, float(profile), dtype=np.float64)
    pts = sorted(((float(y) % 360.0, float(e)) for y, e in profile))
    ys = np.array([y for y, _ in pts])
    es = np.array([e for _, e in pts])
    ys = np.concatenate([ys - 360.0, ys, ys + 360.0])
    es = np.tile(es, 3)
    return np.interp(np.mod(yaw_deg, 360.0), ys, es)


def below_elevation_mask(size: int, hfov_deg: float, yaw_deg: float, pitch_deg: float,
                         min_elev_deg) -> np.ndarray:
    """1 where a rig crop's pixel ray points below the roof cutoff (car roof/hood in 360 footage).
    `min_elev_deg` is a number or a [[yaw_deg, elev_deg], ...] profile (the camera is rarely centred)."""
    from .slice_360 import pinhole_focal, rotation_yaw_pitch
    f = pinhole_focal(size, hfov_deg)
    c = (size - 1) * 0.5
    u, v = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    d = np.stack([(u - c) / f, (v - c) / f, np.ones_like(u)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    world = d @ rotation_yaw_pitch(yaw_deg, pitch_deg).T
    elev = np.degrees(np.arcsin(np.clip(-world[..., 1], -1, 1)))
    ray_yaw = np.degrees(np.arctan2(world[..., 0], world[..., 2]))
    return (elev < elevation_threshold(ray_yaw, min_elev_deg)).astype(np.uint8)


def ego_masker(cfg: dict, meta: dict):
    """(image meta, h, w) -> 1 where the own vehicle is, from the masking config alone (no models)."""
    mcfg = cfg["masking"]
    # 360 crops have no fixed car hood; the polygon list only applies to regular footage.
    is_rig = meta.get("rig") is not None
    min_elev = mcfg.get("ego_below_elevation_deg")
    elev_masks: dict[int, np.ndarray] = {}
    if is_rig and min_elev is not None:
        size = int(meta["camera"]["width"])
        hfov = float(cfg["rig_360"]["hfov_deg"])
        for v in meta["rig"]:
            elev_masks[v["cam"]] = below_elevation_mask(size, hfov, v["yaw_deg"], v["pitch_deg"], min_elev)
    ratio = float(mcfg.get("ego_vehicle_bottom_crop_ratio") or 0.0)
    polys = [] if is_rig else mcfg.get("ego_mask_polygons", [])

    def ego(im: dict, h: int, w: int) -> np.ndarray:
        m = static_ego_mask(h, w, ratio, polys)
        if im.get("cam") in elev_masks:
            m |= elev_masks[im["cam"]]
        return m
    return ego


def dilate(m: np.ndarray, px: int) -> np.ndarray:
    d = m.astype(np.uint8)
    if px > 0 and d.any():
        d = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))
    return d


def dynamic_dir(wd: WorkDirs) -> Path:
    """masks_dynamic/<image>.png: 255 where moving traffic was masked (dilated), for trainers that must
    tell traffic (unknown, fill in) from sky (transparent)."""
    return wd.root / "masks_dynamic"


def write_dynamic_masks(cfg: dict, wd: WorkDirs) -> int:
    """Traffic-only masks for an existing run, without redoing the sky model or invalidating SfM."""
    mcfg = cfg["masking"]
    dyn = DynamicSegmenter(mcfg["dynamic_model"], mcfg["dynamic_classes"], _device(mcfg.get("device", "auto")))
    out = reset_dir(dynamic_dir(wd))
    meta = read_json(wd.images_meta)
    for i, im in enumerate(meta["images"]):
        d = dilate(dyn(cv2.imread(str(wd.images / im["name"]), cv2.IMREAD_COLOR)), int(mcfg["dilation_px"]))
        cv2.imwrite(str(out / f"{im['name']}.png"), d * 255)
        if (i + 1) % 200 == 0:
            log(STAGE, f"{i + 1}/{len(meta['images'])} traffic masks")
    return len(meta["images"])


def combine_mask(h: int, w: int, dynamic: np.ndarray | None, sky: np.ndarray | None,
                 ego: np.ndarray | None, dilation_px: int) -> np.ndarray:
    """Merge ignore-regions (each 0/1) into a COLMAP keep-mask (255 keep / 0 ignore)."""
    ignore = np.zeros((h, w), np.uint8)
    if dynamic is not None and dynamic.any():
        ignore |= dilate(dynamic, dilation_px)
    if sky is not None:
        ignore |= sky.astype(np.uint8)
    if ego is not None:
        ignore |= ego.astype(np.uint8)
    return np.where(ignore > 0, 0, 255).astype(np.uint8)


def _device(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class DynamicSegmenter:
    def __init__(self, model_name: str, classes: list[str], device: str):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError("masking needs the ML extras: uv pip install -e .[ml] (plus CUDA torch)") from e
        self.model = YOLO(model_name)
        names = self.model.names
        self.class_ids = [i for i, n in names.items() if n in set(classes)]
        missing = set(classes) - {names[i] for i in self.class_ids}
        if missing:
            raise ValueError(f"classes not in {model_name}: {sorted(missing)}")
        self.device = device

    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        res = self.model.predict(img, classes=self.class_ids, device=self.device,
                                 retina_masks=True, conf=0.25, verbose=False)[0]
        out = np.zeros((h, w), np.uint8)
        if res.masks is not None:
            m = res.masks.data.cpu().numpy()
            if m.shape[1:] != (h, w):
                m = np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST) for x in m])
            out[(m > 0.5).any(axis=0)] = 1
        return out


class SkySegmenter:
    def __init__(self, model_name: str, device: str):
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(device).eval()
        if device != "cpu":
            self.model = self.model.half()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        if "sky" not in labels:
            raise ValueError(f"{model_name} has no 'sky' label")
        self.sky_id = labels["sky"]
        self.device = device

    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        inputs = self.proc(images=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), return_tensors="pt").to(self.device)
        if self.device != "cpu":
            inputs["pixel_values"] = inputs["pixel_values"].half()
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
        up = self.torch.nn.functional.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
        return (up.argmax(1)[0] == self.sky_id).cpu().numpy().astype(np.uint8)


def generate_masks(cfg: dict, wd: WorkDirs) -> dict:
    mcfg = cfg["masking"]
    meta = read_json(wd.images_meta)
    out_dir = reset_dir(wd.masks)
    device = _device(mcfg.get("device", "auto"))
    dyn = DynamicSegmenter(mcfg["dynamic_model"], mcfg["dynamic_classes"], device) \
        if mcfg.get("dynamic_classes") else None
    sky = SkySegmenter(mcfg["sky_model"], device) if mcfg.get("mask_sky") else None
    log(STAGE, f"device={device} dynamic={'on' if dyn else 'off'} sky={'on' if sky else 'off'}")

    ego_of = ego_masker(cfg, meta)
    dyn_dir = reset_dir(dynamic_dir(wd))
    stats = []
    for i, im in enumerate(meta["images"]):
        img = cv2.imread(str(wd.images / im["name"]), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        ego = ego_of(im, h, w)
        dynamic = dyn(img) if dyn else None
        sky_m = sky(img) if sky else None
        mask = combine_mask(h, w, dynamic, sky_m, ego, int(mcfg["dilation_px"]))
        cv2.imwrite(str(out_dir / f"{im['name']}.png"), mask)
        if dynamic is not None:
            cv2.imwrite(str(dyn_dir / f"{im['name']}.png"), dilate(dynamic, int(mcfg["dilation_px"])) * 255)
        stats.append(float((mask == 0).mean()))
        if (i + 1) % 50 == 0:
            log(STAGE, f"{i + 1}/{len(meta['images'])} masks")
    summary = {"images": len(stats), "mean_ignored_fraction": float(np.mean(stats)) if stats else 0.0,
               "max_ignored_fraction": float(np.max(stats)) if stats else 0.0}
    write_json(wd.root / "masks_summary.json", summary)
    log(STAGE, f"{summary['images']} masks, mean ignored {summary['mean_ignored_fraction']:.1%}")
    return summary
