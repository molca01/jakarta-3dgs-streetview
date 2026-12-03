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
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import TrajectoryIndex, core_mask, plan_chunks, select_for_chunk
from .colmap_io import Model, read_model_txt, write_model_txt
from .common import WorkDirs, link_or_copy, log, read_json, reset_dir, write_json
from .splats import read_ply, write_ply

STAGE = "train_3dgs"


def build_chunk_dataset(model: Model, cam_keep: np.ndarray, pt_keep: np.ndarray, wd: WorkDirs, out: Path) -> int:
    ims = sorted(model.images.values(), key=lambda x: x.name)
    sub = Model(model.cameras_txt)
    sub.images = {im.id: im for im, k in zip(ims, cam_keep) if k}
    sub.points_xyz = model.points_xyz[pt_keep]
    sub.points_rest = [r for r, k in zip(model.points_rest, pt_keep) if k]
    sub.points_ids = [i for i, k in zip(model.points_ids, pt_keep) if k]
    reset_dir(out)
    write_model_txt(sub, out / "sparse" / "0")
    for im in sub.images.values():
        link_or_copy(wd.images / im.name, out / "images" / im.name)
        mask = wd.masks / f"{im.name}.png"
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
    for ch in chunks:
        cams, pts = select_for_chunk(ch, index, centers, model.points_xyz)
        cams = cams & good
        cdir = wd.train / ch.chunk_id
        n_imgs = build_chunk_dataset(model, cams, pts, wd, cdir / "data")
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
