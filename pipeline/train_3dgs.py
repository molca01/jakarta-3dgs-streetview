"""
Stage 5: chunked 3DGS training on the ENU-aligned COLMAP model.

Per chunk: build train/<chunk>/data/{images,masks,sparse/0}, train with the
configured backend to train/<chunk>/point_cloud.ply, then crop to the chunk's
core span -> train/<chunk>/core.ply. Summary in train/chunks.json.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from .chunking import TrajectoryIndex, core_mask, plan_chunks, select_for_chunk
from .colmap_io import Image, Model, qvec2rotmat, read_model_txt, write_model_txt
from .common import WorkDirs, link_or_copy, log, read_json, reset_dir, write_json
from .generate_masks import dynamic_dir
from .splats import read_ply, write_ply

STAGE = "train_3dgs"


def ego_crop_rows(ego: np.ndarray, margin_px: int = 0, max_frac: float = 0.45) -> int:
    """Rows to keep: everything above the bottom band that touches the own vehicle (roof/bonnet), less a margin.

    As alpha targets a masked pixel means "transparent", which would erase the road under the car;
    cropping the band away leaves that road to the views that see it ahead."""
    h = ego.shape[0]
    hit = ego.any(1)
    keep = h
    while keep > 0 and hit[keep - 1]:
        keep -= 1
    if keep < h:
        keep -= margin_px
    return int(max(keep, round(h * (1 - max_frac))))


def write_rgba(image: Path, mask: Path | None, out: Path, keep_rows: int | None = None,
               traffic: Path | None = None) -> int:
    """PNG with alpha = keep-mask (255 keep / 0 sky), cut to `keep_rows`; returns its height.

    Traffic (`traffic`, 255 = masked vehicle/person) is painted over from its surroundings and kept
    opaque: as alpha 0 Brush fills it with dark opaque splats, worst where a single pass never sees behind it."""
    bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    alpha = np.full(bgr.shape[:2], 255, np.uint8)
    if mask is not None and mask.exists():
        alpha = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
    if traffic is not None and traffic.exists():
        t = cv2.imread(str(traffic), cv2.IMREAD_GRAYSCALE) > 127
        if t.any():
            bgr = cv2.inpaint(bgr, t.astype(np.uint8), 5, cv2.INPAINT_TELEA)
            alpha = np.where(t, 255, alpha).astype(np.uint8)
    rgba = np.dstack([bgr, alpha])[:keep_rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), rgba)
    return rgba.shape[0]


def _camera_lines(cameras_txt: str) -> dict[int, list[str]]:
    return {int(p[0]): p for p in (l.split() for l in cameras_txt.splitlines()) if p and not p[0].startswith("#")}


def ego_rows_fn(cfg: dict, meta: dict):
    """(image name, h, w) -> rows to keep once the own-vehicle band is cropped off (cached per rig camera)."""
    from .generate_masks import ego_masker
    masker, by_name, cache = ego_masker(cfg, meta), {m["name"]: m for m in meta["images"]}, {}
    margin = int(cfg["masking"].get("dilation_px", 0))

    def rows(name: str, h: int, w: int) -> int:
        im = by_name.get(name, {})
        key = (im.get("cam"), h, w)
        if key not in cache:
            cache[key] = ego_crop_rows(masker(im, h, w), margin)
        return cache[key]
    return rows


def load_extra_views(cfg: dict, index: TrajectoryIndex) -> tuple[list[dict], Path | None, np.ndarray]:
    """training.extra_views_dir: generated training views (Difix3D+), views.json + images/*.png (RGBA).

    views.json: [{name, qvec, tvec (COLMAP world->cam), camera: "PINHOLE w h fx fy cx cy"}]. Returns the
    views, their folder and each view's path distance s (to give it to the chunks that span it)."""
    from .config import resolve_path
    d = cfg["training"].get("extra_views_dir")
    if not d:
        return [], None, np.zeros(0)
    d = resolve_path(d.format(corridor_id=cfg["corridor_id"]))
    if not (d / "views.json").exists():
        log(STAGE, f"extra_views_dir {d} has no views.json; training without generated views")
        return [], None, np.zeros(0)
    views = list({v["name"]: v for v in read_json(d / "views.json")}.values())  # one entry per image
    centers = np.array([-qvec2rotmat(v["qvec"]).T @ np.array(v["tvec"], float) for v in views]).reshape(-1, 3)
    s, _ = index.project(centers) if len(views) else (np.zeros(0), None)
    return views, d, s


def build_chunk_dataset(model: Model, cam_keep: np.ndarray, pt_keep: np.ndarray, wd: WorkDirs, out: Path,
                        alpha_targets: bool = False, ego_rows=None, extra: list[dict] | None = None,
                        extra_dir: Path | None = None) -> int:
    """images/ + masks/<stem>.png (ignore regions), or with `alpha_targets` RGBA PNGs whose alpha is the mask.

    Brush composites over black while training: with a masks folder (ignore mode) dark surfaces such as a
    flyover underside come out semi-transparent and wash out on the light map. As alpha targets, kept
    pixels must be opaque and masked sky transparent (Brush --match-alpha-weight); the own vehicle is
    cropped off instead (`ego_rows`: image name -> rows to keep)."""
    ims = [im for im, k in zip(sorted(model.images.values(), key=lambda x: x.name), cam_keep) if k]
    reset_dir(out)
    cams_txt, images = model.cameras_txt, {im.id: im for im in ims}
    if alpha_targets:
        # one camera per image: cropping the bottom keeps fx, fy, cx, cy and changes only the height
        base, lines = _camera_lines(model.cameras_txt), []
        for i, im in enumerate(ims, 1):
            name = f"{Path(im.name).stem}.png"
            p = base[im.camera_id]
            h = write_rgba(wd.images / im.name, wd.masks / f"{im.name}.png", out / "images" / name,
                           ego_rows(im.name, int(p[3]), int(p[2])) if ego_rows else None,
                           dynamic_dir(wd) / f"{im.name}.png")
            lines.append(" ".join([str(i), p[1], p[2], str(h), *p[4:]]))
            images[im.id] = replace(im, name=name, camera_id=i)
        next_id = max([im.id for im in model.images.values()], default=0) + 1
        for k, ev in enumerate(extra or []):
            # generated views (Difix3D+): already RGBA, one camera each
            cid = len(lines) + 1
            link_or_copy(extra_dir / "images" / ev["name"], out / "images" / ev["name"])
            lines.append(f"{cid} {ev['camera']}")
            images[next_id + k] = Image(next_id + k, np.array(ev["qvec"], float), np.array(ev["tvec"], float),
                                        cid, ev["name"])
        cams_txt = "\n".join(lines) + "\n"
    sub = Model(cams_txt)
    sub.images = images
    sub.points_xyz = model.points_xyz[pt_keep]
    sub.points_rest = [r for r, k in zip(model.points_rest, pt_keep) if k]
    sub.points_ids = [i for i, k in zip(model.points_ids, pt_keep) if k]
    write_model_txt(sub, out / "sparse" / "0")
    for im in [] if alpha_targets else ims:
        mask = wd.masks / f"{im.name}.png"
        link_or_copy(wd.images / im.name, out / "images" / im.name)
        if mask.exists():
            # masks/<image stem>.png is what Brush (and nerfstudio) look up
            link_or_copy(mask, out / "masks" / f"{Path(im.name).stem}.png")
    return len(sub.images)


def _train_brush(cfg: dict, data: Path, out_ply: Path) -> dict:
    t = cfg["training"]
    exe = os.environ.get("BRUSH_BIN") or cfg["tools"]["brush_bin"]
    if not (shutil.which(exe) or Path(exe).exists()):
        raise RuntimeError(f"brush executable {exe!r} not found (set BRUSH_BIN or tools.brush_bin)")
    export_dir = out_ply.parent / "brush_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    args = [exe, str(data), "--total-steps", str(t["iterations"]), "--max-splats", str(t["max_gaussians_per_chunk"]),
            "--sh-degree", str(t.get("sh_degree", 3)), "--export-every", str(t["iterations"]),
            "--export-path", str(export_dir), *map(str, t.get("brush_extra_args", []))]
    log(STAGE, "brush " + " ".join(args[1:]))
    with (out_ply.parent / "brush.log").open("w", encoding="utf-8") as f:
        r = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"brush failed (exit {r.returncode}); see {out_ply.parent / 'brush.log'}")
    plys = sorted(export_dir.glob("*.ply"), key=lambda p: p.stat().st_mtime)
    if not plys:
        raise RuntimeError(f"brush wrote no .ply into {export_dir}")
    shutil.copy2(plys[-1], out_ply)
    return {"splat_count": len(read_ply(out_ply)), "val_psnr_db": None}


def train_chunk(cfg: dict, data: Path, out_ply: Path) -> dict:
    backend = cfg["training"]["backend"]
    if backend == "gsplat":
        from .trainers.gsplat_trainer import train
        return train(data, out_ply, cfg["training"], int(cfg["training"].get("holdout_every", 10)))
    if backend == "brush":
        return _train_brush(cfg, data, out_ply)
    if backend == "import":
        return _import_trained(cfg, out_ply)
    raise NotImplementedError(f"training backend {backend!r} is not wired up; use gsplat or brush")


def _import_trained(cfg: dict, out_ply: Path) -> dict:
    from .config import resolve_path
    chunk_id = out_ply.parent.name
    src_dir = resolve_path(cfg["training"]["import_dir"].format(corridor_id=cfg["corridor_id"]))
    src = src_dir / f"{chunk_id}.ply"
    if not src.exists():
        raise RuntimeError(f"backend 'import': {src} not found. Train {out_ply.parent / 'data'} elsewhere "
                           f"(python colab/build_job.py --chunk ...) and save its point_cloud.ply there")
    shutil.copy2(src, out_ply)
    res_json = src_dir / f"{chunk_id}.json"
    extra = read_json(res_json) if res_json.exists() else {}
    return {"splat_count": len(read_ply(out_ply)), "val_psnr_db": extra.get("val_psnr_db"), "trained_by": "import"}


def prepare_chunks(cfg: dict, wd: WorkDirs) -> list[Path]:
    """Build the per-chunk datasets only (for training elsewhere, e.g. Colab)."""
    return train_3dgs(cfg, wd, prepare_only=True)


def train_3dgs(cfg: dict, wd: WorkDirs, prepare_only: bool = False) -> list:
    t = cfg["training"]
    model = read_model_txt(wd.colmap / "aligned")
    traj = read_json(wd.colmap / "trajectory_enu.json")
    index = TrajectoryIndex(np.array([p["pos"] for p in traj]))
    gs = {"enabled": True, "spacing_m": 0.25, "half_width_m": 8.0, "max_view_dist_m": 30.0, **t.get("ground_seed", {})}
    if gs["enabled"]:
        from .ground_seed import seed_model
        seed_model(model, np.array([p["pos"] for p in traj]), wd.images, wd.masks, gs,
                   float(cfg["export"]["camera_height_m"]))
    chunks = plan_chunks(index.length, float(t["chunk_length_m"]), float(t["chunk_overlap_m"]))
    log(STAGE, f"corridor {index.length:.0f} m -> {len(chunks)} chunk(s)")

    ims = sorted(model.images.values(), key=lambda x: x.name)
    centers = np.array([im.center for im in ims])
    # views of frames georeference dropped as outliers have bad poses: never train on them
    on_path = {p["frame_id"] for p in traj}
    frame_of = {m["name"]: m["frame_id"] for m in read_json(wd.images_meta)["images"]}
    good = np.array([frame_of.get(im.name) in on_path for im in ims])
    if not good.all():
        log(STAGE, f"skipping {int((~good).sum())} view(s) of outlier frames")
    if not prepare_only:
        reset_dir(wd.train)
    results, prepared = [], []
    alpha = t["backend"] == "brush" and bool(t.get("brush_alpha_targets", True)) and not prepare_only
    ego_rows = ego_rows_fn(cfg, read_json(wd.images_meta)) if alpha else None
    extra, extra_dir, extra_s = load_extra_views(cfg, index) if alpha else ([], None, np.zeros(0))
    for ch in chunks:
        cams, pts = select_for_chunk(ch, index, centers, model.points_xyz)
        cams = cams & good
        cdir = wd.train / ch.chunk_id
        ex = [e for e, s in zip(extra, extra_s) if ch.s0 <= s <= ch.s1]
        n_imgs = build_chunk_dataset(model, cams, pts, wd, cdir / "data", alpha_targets=alpha, ego_rows=ego_rows,
                                     extra=ex, extra_dir=extra_dir)
        if ex:
            log(STAGE, f"{ch.chunk_id}: + {len(ex)} generated view(s)")
        log(STAGE, f"{ch.chunk_id}: s=[{ch.s0:.0f},{ch.s1:.0f}] m, {n_imgs} images, {int(pts.sum())} points")
        if prepare_only:
            prepared.append(cdir / "data")
            continue
        res = train_chunk(cfg, cdir / "data", cdir / "point_cloud.ply")
        splats = read_ply(cdir / "point_cloud.ply")
        core = splats.subset(core_mask(ch, index, splats.means))
        write_ply(core, cdir / "core.ply")
        results.append({**asdict(ch), **res, "images": n_imgs, "core_splat_count": len(core)})
    if prepare_only:
        return prepared
    write_json(wd.train / "chunks.json", {"length_m": index.length, "chunks": results})
    return results
