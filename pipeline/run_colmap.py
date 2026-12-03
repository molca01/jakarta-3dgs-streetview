"""
Stage 4: COLMAP SfM with masks (run_sfm), then georeferencing into local ENU
meters (georeference). They are separate CLI stages so GPS/anchors can be added
or corrected without re-running SfM.

Outputs (work/<id>/colmap/):
  database.db, sparse/<k>/        raw COLMAP output
  aligned/                        model in ENU meters (TXT + BIN)
  stats.json                      registration rate, alignment RMSE, anchor
  trajectory_enu.json             per-frame aligned camera centres (rail-drive path)
"""
from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from .align import align_gravity_ransac, rmse
from .colmap_io import read_model_txt, write_model_txt, apply_similarity
from .common import WorkDirs, log, read_json, reset_dir, write_json
from .geo import geodetic_to_enu
from .slice_360 import rotation_yaw_pitch
from .telemetry import load_gps

STAGE = "run_colmap"
RMSE_WARN_M = 2.5


def colmap_exe(cfg: dict, key: str = "colmap_bin", env: str = "COLMAP_BIN") -> str:
    exe = os.environ.get(env) or cfg["tools"][key]
    if not (shutil.which(exe) or Path(exe).exists()):
        raise RuntimeError(f"{exe!r} not found. Install COLMAP (CUDA build) and put it on PATH "
                           f"or set {env} / tools.{key} in the config.")
    return exe


@lru_cache(maxsize=None)
def _help_text(exe: str, cmd: str) -> str:
    r = subprocess.run([exe, cmd, "-h"], capture_output=True, text=True)
    return r.stdout + r.stderr


def _opt(exe: str, cmd: str, *candidates: str) -> str:
    """COLMAP renamed options across versions (e.g. SiftExtraction.use_gpu -> FeatureExtraction.use_gpu)."""
    text = _help_text(exe, cmd)
    for c in candidates:
        if f"--{c}" in text:
            return f"--{c}"
    return f"--{candidates[0]}"


def _run(args: list[str], log_file: Path) -> None:
    log(STAGE, " ".join(Path(args[0]).name if i == 0 else a for i, a in enumerate(args)))
    with log_file.open("a", encoding="utf-8") as f:
        f.write("\n$ " + " ".join(args) + "\n")
        f.flush()
        r = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(args[0]).name} {args[1]} failed (exit {r.returncode}); see {log_file}")


def _largest_model(sparse: Path) -> Path:
    models = [d for d in sparse.iterdir() if d.is_dir() and (d / "images.bin").exists()]
    if not models:
        raise RuntimeError(f"mapper produced no model in {sparse}")
    return max(models, key=lambda d: (d / "images.bin").stat().st_size)


def run_sfm(cfg: dict, wd: WorkDirs) -> Path:
    sfm = cfg["sfm"]
    exe = colmap_exe(cfg)
    meta = read_json(wd.images_meta)
    out = reset_dir(wd.colmap)
    db, lf = out / "database.db", out / "colmap.log"

    fe = "feature_extractor"
    args = [exe, fe, "--database_path", str(db), "--image_path", str(wd.images),
            "--ImageReader.single_camera", "1",
            _opt(exe, fe, "FeatureExtraction.use_gpu", "SiftExtraction.use_gpu"), "1",
            _opt(exe, fe, "SiftExtraction.max_num_features"), str(sfm["max_features"])]
    if wd.masks.exists():
        args += ["--ImageReader.mask_path", str(wd.masks)]
    cam = meta.get("camera")
    if cam:  # 360 rig: shared, distortion-free intrinsics known exactly from the slicer
        args += ["--ImageReader.camera_model", cam["model"],
                 "--ImageReader.camera_params", ",".join(f"{v:.6f}" for v in cam["params"])]
    else:
        args += ["--ImageReader.camera_model", "OPENCV"]
    _run(args, lf)

    matcher = sfm["matcher"]
    gpu = lambda cmd: [_opt(exe, cmd, "FeatureMatching.use_gpu", "SiftMatching.use_gpu"), "1"]
    if matcher == "rig_custom":
        pairs = wd.root / "rig_pairs.txt"
        if not pairs.exists():
            raise RuntimeError("matcher=rig_custom needs rig_pairs.txt from the 360 slicer")
        _run([exe, "matches_importer", "--database_path", str(db), "--match_list_path", str(pairs),
              "--match_type", "pairs", *gpu("matches_importer")], lf)
    elif matcher == "vocab_tree":
        tree = sfm.get("vocab_tree_path")
        if not tree:
            raise RuntimeError("matcher=vocab_tree needs sfm.vocab_tree_path")
        _run([exe, "vocab_tree_matcher", "--database_path", str(db),
              "--VocabTreeMatching.vocab_tree_path", str(tree), *gpu("vocab_tree_matcher")], lf)
    else:
        _run([exe, "sequential_matcher", "--database_path", str(db),
              "--SequentialMatching.overlap", "15", "--SequentialMatching.quadratic_overlap", "1",
              *gpu("sequential_matcher")], lf)

    sparse = out / "sparse"
    sparse.mkdir()
    if sfm.get("use_glomap"):
        _run([colmap_exe(cfg, "glomap_bin", "GLOMAP_BIN"), "mapper", "--database_path", str(db),
              "--image_path", str(wd.images), "--output_path", str(sparse)], lf)
    else:
        _run([exe, "mapper", "--database_path", str(db), "--image_path", str(wd.images),
              "--output_path", str(sparse)], lf)
    model = _largest_model(sparse)
    txt = out / "sparse_txt"
    txt.mkdir()
    _run([exe, "model_converter", "--input_path", str(model), "--output_path", str(txt),
          "--output_type", "TXT"], lf)
    return txt


def level_up_vectors(ups: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Remove the travel-direction component from camera up vectors.

    Dash/helmet cameras are usually pitched (Track A: ~11 deg up), so camera-up is
    not gravity, and a straight-road GPS fit cannot recover pitch (collinear points).
    Treating the mean travel direction (principal axis of the centres) as level keeps
    roll from the cameras and drops mount pitch.
    """
    if len(centers) < 3:
        return ups
    c = centers - centers.mean(0)
    d = np.linalg.svd(c, full_matrices=False)[2][0]
    out = ups - np.outer(ups @ d, d)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def trajectory_from_views(names: list[str], centers: np.ndarray, inliers: np.ndarray,
                          by_name: dict) -> list[dict]:
    """Rail-drive path: one centre per captured instant (rig views share a centre).

    Frames whose views are mostly GPS outliers are left out: a single misregistered
    frame can sit hundreds of metres off the road and would wreck the path length."""
    per_frame: dict[str, list] = {}
    for n, c, ok in zip(names, centers, inliers):
        fr = by_name[n]
        per_frame.setdefault(fr["frame_id"], [fr["timestamp_sec"], [], 0])
        per_frame[fr["frame_id"]][1].append(c)
        per_frame[fr["frame_id"]][2] += int(ok)
    kept = {fid: v for fid, v in per_frame.items() if 2 * v[2] >= len(v[1])}
    traj = [{"frame_id": fid, "t_sec": t, "pos": np.mean(cs, axis=0).tolist()}
            for fid, (t, cs, _) in sorted(kept.items(), key=lambda kv: kv[1][0])]
    # a frame can pass the GPS test (loose threshold) yet jump off the path: drop spikes
    while len(traj) >= 3:
        p = np.array([f["pos"] for f in traj])
        step = np.median(np.linalg.norm(np.diff(p, axis=0), axis=1))
        dev = np.linalg.norm(p[1:-1] - 0.5 * (p[:-2] + p[2:]), axis=1)
        worst = int(np.argmax(dev))
        if dev[worst] <= max(5.0, 2.5 * step):
            break
        del traj[worst + 1]
    if len(traj) < len(per_frame):
        log(STAGE, f"trajectory: dropped {len(per_frame) - len(traj)} outlier frame(s)")
    return traj


def georeference(cfg: dict, wd: WorkDirs) -> dict:
    model_txt = wd.colmap / "sparse_txt"
    if not (model_txt / "images.txt").exists():
        raise RuntimeError(f"no SfM model at {model_txt}; run the run_colmap stage first")
    meta = read_json(wd.images_meta)
    by_name = {im["name"]: im for im in meta["images"]}
    rig = {v["cam"]: v for v in (meta.get("rig") or [])}
    model = read_model_txt(model_txt)

    gps = load_gps(cfg)
    ts = np.array([im["timestamp_sec"] for im in meta["images"]])
    lla = gps.interpolate(ts)
    lat0, lon0, alt0 = (float(v) for v in lla[np.argmin(ts)])
    enu_all = geodetic_to_enu(lla[:, 0], lla[:, 1], lla[:, 2], lat0, lon0, alt0)
    enu_by_name = {im["name"]: enu_all[i] for i, im in enumerate(meta["images"])}

    names, centers, refs, ups = [], [], [], []
    world_up_eq = np.array([0.0, -1.0, 0.0])  # "up" in the (level) camera / equirect frame
    for im in model.images.values():
        if im.name not in enu_by_name:
            continue
        v = rig.get(by_name[im.name]["cam"])
        up_cam = (rotation_yaw_pitch(v["yaw_deg"], v["pitch_deg"]).T @ world_up_eq) if v else world_up_eq
        names.append(im.name)
        centers.append(im.center)
        refs.append(enu_by_name[im.name])
        ups.append(im.R.T @ up_cam)
    centers, refs = np.array(centers), np.array(refs)
    ups = level_up_vectors(np.array(ups), centers)

    sim, inliers = align_gravity_ransac(centers, refs, ups, float(cfg["sfm"]["gps_robust_max_error_m"]))
    aligned_centers = sim.apply(centers)
    err = rmse(aligned_centers[inliers], refs[inliers])
    apply_similarity(model, sim.scale, sim.rot, sim.trans)
    aligned = wd.colmap / "aligned"
    write_model_txt(model, aligned)
    try:
        exe = colmap_exe(cfg)
        _run([exe, "model_converter", "--input_path", str(aligned), "--output_path", str(aligned),
              "--output_type", "BIN"], wd.colmap / "colmap.log")
    except RuntimeError as e:
        log(STAGE, f"warning: could not write BIN model ({e}); TXT is still available")

    # Rail-drive path: one aligned centre per captured instant (rig views share a centre).
    traj = trajectory_from_views(names, aligned_centers, inliers, by_name)
    write_json(wd.colmap / "trajectory_enu.json", traj)

    n_total = len(meta["images"])
    stats = {
        "registered_images": len(model.images),
        "total_images": n_total,
        "registration_rate": len(model.images) / max(n_total, 1),
        "gps_alignment_rmse_m": err,
        "gps_inliers": int(inliers.sum()),
        "gps_source": gps.source,
        "scale": sim.scale,
        "anchor_wgs84": {"lat": lat0, "lon": lon0, "alt_m": alt0},
        "num_points3d": len(model.points_xyz),
    }
    write_json(wd.colmap / "stats.json", stats)
    log(STAGE, f"registered {stats['registered_images']}/{n_total} ({stats['registration_rate']:.1%}), "
               f"GPS RMSE {err:.2f} m on {stats['gps_inliers']} inliers")
    if stats["registration_rate"] < 0.85:
        log(STAGE, "warning: registration below the 85% Gate 1 threshold")
    if err > RMSE_WARN_M:
        log(STAGE, f"warning: GPS alignment RMSE {err:.2f} m > {RMSE_WARN_M} m")
    return stats
