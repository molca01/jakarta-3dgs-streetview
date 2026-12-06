"""
Publish an exported corridor into the shared tile store (schemas/catalog.schema.json):

    <store>/index.json                         which grid chunks have reconstructions
    <store>/<chunk>/catalog.json               the reconstructions of one chunk
    <store>/<chunk>/<capture>/tileset.json     one 3D Tiles 1.1 tileset, calibration baked in
    <store>/<chunk>/<capture>/<part>.glb       its splat contents (copied as exported)
    <store>/<chunk>/<capture>/occupancy.bin    what of it is solid, for analysis (pipeline/occupancy.py)

The chunk is the cell of the indonesia-3d national build grid that DT Traffic uses (0.05 deg,
ids like c256_115). The published tileset is self-contained: root.transform is the calibrated
ENU -> ECEF matrix, so a consumer needs no corridor math. The store is plain files: serve it
from object storage + CDN, or from a local folder in development. Never from git.
"""
from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import struct

import numpy as np

from .geo import enu_to_ecef_matrix, ecef_to_geodetic
from .occupancy import build_occupancy
from .splats import concat, decode_spz

GRID_DEG = 0.05
GRID_LON0, GRID_LAT0 = 94.0, -12.0  # origin of the indonesia-3d grid (c256_115 = 106.80..106.85 E, 6.25..6.20 S)
CATALOG_SCHEMA = "jdtp.catalog/0"
INDEX_SCHEMA = "jdtp.tiles-index/0"


def grid_chunk(lon: float, lat: float) -> tuple[str, list[float]]:
    col = math.floor((lon - GRID_LON0) / GRID_DEG + 1e-9)
    row = math.floor((lat - GRID_LAT0) / GRID_DEG + 1e-9)
    w, s = GRID_LON0 + col * GRID_DEG, GRID_LAT0 + row * GRID_DEG
    return f"c{col}_{row}", [round(w, 6), round(s, 6), round(w + GRID_DEG, 6), round(s + GRID_DEG, 6)]


def calibration_matrix(c: dict) -> np.ndarray:
    """Same as viewer/src/enu.ts calibrationMatrix: T * Rz(-heading) * Rx(pitch) * Ry(roll) * scale."""
    h, p, r = math.radians(-c.get("heading_deg", 0)), math.radians(c.get("pitch_deg", 0)), math.radians(-c.get("roll_deg", 0))
    rz = np.array([[math.cos(h), -math.sin(h), 0], [math.sin(h), math.cos(h), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])
    m = np.eye(4)
    m[:3, :3] = rz @ rx @ ry * c.get("scale", 1.0)
    m[:3, 3] = [c.get("east_m", 0), c.get("north_m", 0), c.get("up_m", 0)]
    return m


def _to_wgs84(local: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(-1, 3)
    ecef = (local @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
    return ecef_to_geodetic(ecef)  # lat, lon, h


def spz_from_glb(glb: bytes) -> bytes:
    """The SPZ stream a tiles.build_glb GLB carries (its only bufferView), for engines that read .spz directly."""
    magic, _, _ = struct.unpack_from("<III", glb)
    if magic != 0x46546C67:
        raise ValueError("not a GLB")
    jlen, _ = struct.unpack_from("<II", glb, 12)
    gltf = json.loads(glb[20:20 + jlen])
    bv = gltf["bufferViews"][0]
    blen, _ = struct.unpack_from("<II", glb, 20 + jlen)
    start = 20 + jlen + 8 + bv.get("byteOffset", 0)
    return glb[start:start + bv["byteLength"]]


def publish_corridor(corridor_dir: Path, store: Path, capture_id: str | None = None,
                     captured: str | None = None, licence: str = "internal") -> Path:
    corridor_dir, store = Path(corridor_dir), Path(store)
    man = json.loads((corridor_dir / "corridor_manifest.json").read_text(encoding="utf-8"))
    a = man["anchor_wgs84"]
    chunk_id, box = grid_chunk(a["lon"], a["lat"])
    captured = captured or man.get("created_at_iso", "")[:10]
    capture_id = capture_id or f"{captured}_{man['corridor_id']}"
    out = store / chunk_id / capture_id
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    local = enu_to_ecef_matrix(a["lat"], a["lon"], a.get("alt_m", 0.0)) @ calibration_matrix(man.get("calibration_offset", {}))
    children, spz, splats, size = [], [], 0, 0
    for ch in man["chunks"]:
        src = corridor_dir / Path(ch["tileset_url"]).parent
        part = json.loads((src / "tileset.json").read_text(encoding="utf-8"))["root"]
        glb = f"{ch['chunk_id']}.glb"
        shutil.copyfile(src / part["content"]["uri"], out / glb)
        (out / f"{ch['chunk_id']}.spz").write_bytes(spz_from_glb((out / glb).read_bytes()))
        spz.append(f"{ch['chunk_id']}.spz")
        children.append({"boundingVolume": part["boundingVolume"], "geometricError": 0.0, "content": {"uri": glb}})
        splats += int(ch.get("splat_count", 0))
        size += (out / glb).stat().st_size
    # the exported boxes are axis-aligned in ENU: the root's is their union
    boxes = np.array([c["boundingVolume"]["box"] for c in children], float)
    half = boxes[:, [3, 7, 11]]
    lo, hi = (boxes[:, :3] - half).min(axis=0), (boxes[:, :3] + half).max(axis=0)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    tileset = {
        "asset": {"version": "1.1", "generator": "jakarta-3dgs-pipeline publish"},
        "extensionsUsed": ["3DTILES_content_gltf"],
        "extensionsRequired": ["3DTILES_content_gltf"],
        "extensions": {"3DTILES_content_gltf": {
            "extensionsUsed": ["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"],
            "extensionsRequired": ["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"]}},
        "geometricError": 1000.0,
        "root": {
            "transform": local.T.reshape(-1).tolist(),  # column-major, calibration baked in
            "boundingVolume": {"box": [*c.tolist(), h[0], 0, 0, 0, h[1], 0, 0, 0, h[2]]},
            "geometricError": 500.0 if len(children) > 1 else 0.0,
            "refine": "ADD",
            **({"children": children} if len(children) > 1 else {"content": children[0]["content"]}),
        },
    }
    (out / "tileset.json").write_text(json.dumps(tileset, indent=1), encoding="utf-8")

    traj = np.array([p["pos"] for p in man.get("trajectory_enu", [])], float)
    occupancy = None
    if len(traj):
        bits, occupancy = build_occupancy(concat([decode_spz((out / f).read_bytes()) for f in spz]), traj)
        (out / "occupancy.bin").write_bytes(bits)
        occupancy = {"url": f"{capture_id}/occupancy.bin", **occupancy}
    geo = _to_wgs84(local, traj) if len(traj) else np.zeros((0, 3))
    step = max(1, len(geo) // 60)
    line = [[round(g[1], 7), round(g[0], 7), round(g[2], 2)] for g in geo[::step]]
    if len(geo) and line[-1][:2] != [round(geo[-1][1], 7), round(geo[-1][0], 7)]:
        line.append([round(geo[-1][1], 7), round(geo[-1][0], 7), round(geo[-1][2], 2)])
    m = man.get("metrics", {})
    entry = {
        "id": capture_id,
        "name": man.get("display_name", capture_id),
        "captured": captured,
        "published": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": "3dgs",
        "source": {"camera": man.get("camera_type"), "georeference": m.get("gps_source", "unknown")},
        "tileset": f"{capture_id}/tileset.json",
        # the same splats as plain SPZ (local ENU metres, z up), and the local -> ECEF matrix (column-major) that places
        # them: for engines without 3D Tiles
        "spz": [f"{capture_id}/{f}" for f in spz],
        "local_to_ecef": [round(v, 6) for v in local.T.reshape(-1).tolist()],
        "splats": splats,
        "bytes": size,
        "length_m": round(float(m.get("corridor_length_m", 0.0)), 1),
        # road surface, ellipsoidal metres (WGS84): what a consumer without terrain puts its ground at
        "ground_h": round(float(np.median(geo[:, 2])), 2) if len(geo) else None,
        "path": line,
        "coverage": man.get("clipping_polygon_wgs84", []),
        **({"occupancy": occupancy} if occupancy else {}),
        "metrics": {k: m[k] for k in ("colmap_registration_rate", "gps_alignment_rmse_m", "val_psnr_db") if k in m},
        "licence": licence,
    }

    cat_path = store / chunk_id / "catalog.json"
    cat = json.loads(cat_path.read_text(encoding="utf-8")) if cat_path.exists() else {"schema": CATALOG_SCHEMA, "chunk": chunk_id, "box": box, "reconstructions": []}
    cat["reconstructions"] = [r for r in cat["reconstructions"] if r["id"] != capture_id] + [entry]
    cat["reconstructions"].sort(key=lambda r: r["captured"], reverse=True)
    cat_path.write_text(json.dumps(cat, indent=1), encoding="utf-8")

    idx_path = store / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else {"schema": INDEX_SCHEMA, "chunks": {}}
    idx["chunks"][chunk_id] = {"catalog": f"{chunk_id}/catalog.json", "box": box, "reconstructions": len(cat["reconstructions"]),
                               "updated": entry["published"]}
    idx_path.write_text(json.dumps(idx, indent=1), encoding="utf-8")
    return out
