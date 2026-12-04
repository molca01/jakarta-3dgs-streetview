"""
Stage 6: prune/compress chunks, write 3D Tiles (or SPZ/PLY), the
corridor_manifest.json contract, and register the corridor in
corridors_index.json next to it.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import jsonschema
import numpy as np

from .common import WorkDirs, log, read_json, write_json
from .config import load_schema, resolve_path
from .geo import buffer_polyline_2d, cumulative_length, enu_to_geodetic, forward_vectors, resample_polyline, smooth_polyline
from .splats import encode_spz, prune, read_ply, write_ply
from .tiles import write_tileset

STAGE = "export_manifest"
TRAJECTORY_STEP_M = 1.0


def build_trajectory(positions: np.ndarray) -> list[dict]:
    pts = resample_polyline(smooth_polyline(np.asarray(positions, float), 5), TRAJECTORY_STEP_M)
    s = cumulative_length(pts)
    fwd = forward_vectors(pts)
    return [{"s_m": round(float(si), 3), "pos": [round(float(v), 3) for v in p], "forward": [round(float(v), 5) for v in f]}
            for si, p, f in zip(s, pts, fwd)]


def clipping_polygon(trajectory_pos: np.ndarray, half_width: float, anchor: dict) -> list[list[float]]:
    ring = buffer_polyline_2d(trajectory_pos[:, :2], half_width)
    enu = np.column_stack([ring, np.zeros(len(ring))])
    lla = enu_to_geodetic(enu, anchor["lat"], anchor["lon"], anchor["alt_m"])
    return [[round(float(lon), 8), round(float(lat), 8)] for lat, lon, _ in lla]


def update_index(index_path: Path, entry: dict) -> None:
    data = read_json(index_path) if index_path.exists() else {"corridors": []}
    data["corridors"] = [c for c in data["corridors"] if c["id"] != entry["id"]] + [entry]
    data["corridors"].sort(key=lambda c: c["id"])
    write_json(index_path, data)


def export_manifest(cfg: dict, wd: WorkDirs) -> dict:
    ex = cfg["export"]
    out = resolve_path(ex["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    stats = read_json(wd.colmap / "stats.json")
    anchor = stats["anchor_wgs84"]
    chunks_info = read_json(wd.train / "chunks.json")["chunks"]

    chunks, total_bytes, psnrs = [], 0, []
    for ch in chunks_info:
        sp = read_ply(wd.train / ch["chunk_id"] / "core.ply")
        sp = prune(sp, float(ex["prune_min_opacity"]), float(ex["prune_max_scale_m"]))
        sp = sp.with_sh_degree(int(ex["export_sh_degree"]))
        cdir = out / "chunks" / ch["chunk_id"]
        fmt = ex["format"]
        if fmt == "3dtiles_spz":
            path = write_tileset(sp, cdir, anchor)
            size = (cdir / "content.glb").stat().st_size
        elif fmt == "spz":
            cdir.mkdir(parents=True, exist_ok=True)
            path = cdir / "splats.spz"
            path.write_bytes(encode_spz(sp))
            size = path.stat().st_size
        else:
            path = cdir / "splats.ply"
            write_ply(sp, path)
            size = path.stat().st_size
        total_bytes += size
        if ch.get("val_psnr_db") is not None:
            psnrs.append(ch["val_psnr_db"])
        lo, hi = sp.bbox()
        chunks.append({"chunk_id": ch["chunk_id"], "tileset_url": path.relative_to(out).as_posix(),
                       "splat_count": len(sp), "bbox_enu": {"min": lo, "max": hi},
                       "s_range_m": [ch["core0"], ch["core1"]], "format": fmt, "size_bytes": size})
        log(STAGE, f"{ch['chunk_id']}: {len(sp)} splats, {size / 1e6:.1f} MB")

    # Camera centres -> road surface, so the viewer can add its own eye height.
    traj_pos = np.array([p["pos"] for p in read_json(wd.colmap / "trajectory_enu.json")])
    traj_pos[:, 2] -= float(ex["camera_height_m"])
    trajectory = build_trajectory(traj_pos)
    length = trajectory[-1]["s_m"] if trajectory else 0.0
    manifest = {
        "corridor_id": cfg["corridor_id"],
        "display_name": cfg.get("display_name", cfg["corridor_id"]),
        "camera_type": cfg["input"]["camera_type"],
        "created_at_iso": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "anchor_wgs84": anchor,
        "calibration_offset": _existing_calibration(out / "corridor_manifest.json"),
        "chunks": chunks,
        "trajectory_enu": trajectory,
        "clipping_polygon_wgs84": clipping_polygon(np.array([t["pos"] for t in trajectory]),
                                                   float(ex["corridor_clip_half_width_m"]), anchor),
        "transition": {"fade_start_altitude_m": 120.0, "fade_end_altitude_m": 35.0,
                       "clip_activate_altitude_m": 45.0, "street_eye_height_m": 1.8,
                       "free_roam_lateral_limit_m": 8.0,
                       "clip_half_width_m": float(ex["corridor_clip_half_width_m"])},
        "metrics": {
            "colmap_registration_rate": stats["registration_rate"],
            "gps_alignment_rmse_m": stats["gps_alignment_rmse_m"],
            **({"val_psnr_db": float(np.mean(psnrs))} if psnrs else {}),
            "corridor_length_m": length,
            "payload_bytes": total_bytes,
            "mb_per_100m": total_bytes / 1e6 / max(length, 1e-6) * 100.0,
            "gps_source": stats.get("gps_source"),
        },
    }
    gs = {"enabled": True, "spacing_m": 0.25, "half_width_m": 8.0, "max_view_dist_m": 30.0,
          **cfg.get("training", {}).get("ground_seed", {})}
    if gs["enabled"] and ex.get("road_profile", True) and (wd.colmap / "aligned").exists():
        # the viewer's asphalt fill follows the real road edges (bridges, ramps) instead of a fixed width
        from .colmap_io import read_model_txt
        from .ground_seed import road_profile
        centers = np.array([p["pos"] for p in read_json(wd.colmap / "trajectory_enu.json")])
        manifest["road_surface"] = road_profile(read_model_txt(wd.colmap / "aligned"), centers, wd.images,
                                                wd.masks, gs, float(ex["camera_height_m"]))
    old = out / "corridor_manifest.json"
    if old.exists():  # keep overlays already fetched, as long as their files are still there
        kept = {k: v for k, v in read_json(old).get("overlays", {}).items() if (out / v).exists()}
        if kept:
            manifest["overlays"] = kept
    jsonschema.validate(manifest, load_schema("corridor_manifest.schema.json"))
    write_json(out / "corridor_manifest.json", manifest)
    from . import overlays as ov
    for key, flag, write in (("roads", "road_overlay", ov.write_road_overlay),
                             ("buildings", "building_overlay", ov.write_building_overlay)):
        if not ex.get(flag, True) or key in manifest.get("overlays", {}):
            continue
        try:
            write(out)
            manifest = read_json(out / "corridor_manifest.json")
        except OSError as e:  # network is optional; `pipeline.cli overlays` can retry later
            log(STAGE, f"warning: {key} overlay skipped ({e})")

    index_path = out.parent / "corridors_index.json"
    update_index(index_path, {"id": cfg["corridor_id"], "display_name": manifest["display_name"],
                              "camera_type": manifest["camera_type"],
                              "manifest_url": f"{out.name}/corridor_manifest.json"})
    log(STAGE, f"manifest -> {out / 'corridor_manifest.json'} ({length:.0f} m, {total_bytes / 1e6:.1f} MB)")
    return manifest


def _existing_calibration(path: Path) -> dict:
    """Keep hand-tuned calibration across re-exports."""
    default = {"east_m": 0.0, "north_m": 0.0, "up_m": 0.0, "heading_deg": 0.0, "pitch_deg": 0.0,
               "roll_deg": 0.0, "scale": 1.0}
    if path.exists():
        try:
            return {**default, **read_json(path).get("calibration_offset", {})}
        except (ValueError, OSError):
            pass
    return default
