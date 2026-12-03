"""georeference -> train_3dgs -> export_manifest on a synthetic SfM model (no COLMAP/GPU)."""
import json

import jsonschema
import numpy as np

from pipeline import train_3dgs as train_mod
from pipeline.colmap_io import Image, Model, rotmat2qvec, write_model_txt
from pipeline.common import WorkDirs, read_json, write_json
from pipeline.config import load_schema, normalize_config
from pipeline.geo import enu_to_geodetic
from pipeline.run_colmap import georeference
from pipeline.splats import Splats, write_ply

ANCHOR = (-6.2010, 106.8228, 10.0)
LENGTH = 320.0


def _cfg(tmp_path, anchors_file):
    return normalize_config({
        "corridor_id": "synthetic_test",
        "input": {"video_path": "x.mp4", "camera_type": "regular", "gps_source": "manual_anchors",
                  "gps_file": str(anchors_file)},
        "extraction": {}, "masking": {}, "sfm": {"matcher": "sequential"},
        "training": {"backend": "gsplat", "chunk_length_m": 150, "chunk_overlap_m": 25},
        "export": {"output_dir": str(tmp_path / "out" / "synthetic_test"), "format": "3dtiles_spz",
                   "camera_height_m": 1.5, "road_overlay": False, "building_overlay": False},
    })


def _build_world(tmp_path):
    """Cameras driving north along a slight curve; SfM frame = arbitrary similarity of ENU."""
    rng = np.random.default_rng(0)
    n = 80
    s = np.linspace(0, LENGTH, n)
    enu = np.column_stack([5 * np.sin(s / LENGTH * np.pi), s, np.full(n, 1.5)])
    times = 100.0 + s / 10.0  # 10 m/s
    # Anchors every 80 m, picked from the true path
    idx = [0, 20, 40, 60, 79]
    lla = enu_to_geodetic(enu[idx], *ANCHOR)
    anchors = tmp_path / "anchors.json"
    anchors.write_text(json.dumps({"anchors": [
        {"t_sec": float(times[i]), "lat": float(a[0]), "lon": float(a[1]), "alt_m": float(a[2])}
        for i, a in zip(idx, lla)]}))

    # Hidden SfM frame: x_c = (R^T (x_enu - t)) / s
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    from pipeline.colmap_io import qvec2rotmat
    R_true, s_true, t_true = qvec2rotmat(q), 0.2, np.array([4.0, -3.0, 2.0])
    to_c = lambda x: ((x - t_true) / s_true) @ R_true

    wd = WorkDirs(tmp_path / "work")
    images_meta = []
    model = Model("# cameras\n1 PINHOLE 640 480 500 500 320 240\n")
    for i in range(n):
        fwd = np.array([np.cos(s[i] / LENGTH * np.pi) * 5 * np.pi / LENGTH, 1.0, 0.0])
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0])
        down = np.cross(fwd, right)
        R_cw_enu = np.stack([right, down, fwd])          # world(ENU)->cam rows: x=right, y=down, z=fwd
        R_cw = R_cw_enu @ R_true                         # world(SfM)->cam, since x_enu = s R x_c + t
        c = to_c(enu[i])
        name = f"frame_{int(times[i] * 1000):08d}.jpg"
        model.images[i + 1] = Image(i + 1, rotmat2qvec(R_cw), -R_cw @ c, 1, name, "")
        images_meta.append({"name": name, "frame_id": name[:-4], "timestamp_sec": float(times[i]), "cam": 0})
    pts_enu = np.column_stack([rng.uniform(-15, 15, 3000), rng.uniform(0, LENGTH, 3000), rng.uniform(0, 20, 3000)])
    model.points_xyz = to_c(pts_enu)
    model.points_ids = list(range(1, 3001))
    model.points_rest = ["128 128 128 0.5"] * 3000
    write_model_txt(model, wd.colmap / "sparse_txt")
    write_json(wd.images_meta, {"camera": None, "rig": None, "images": images_meta})
    return wd, anchors, enu


def test_georeference_train_export(tmp_path, monkeypatch):
    wd, anchors, enu = _build_world(tmp_path)
    cfg = _cfg(tmp_path, anchors)

    stats = georeference(cfg, wd)
    assert stats["registration_rate"] == 1.0
    assert stats["gps_alignment_rmse_m"] < 0.5
    assert abs(stats["scale"] - 0.2) < 0.01
    traj = np.array([p["pos"] for p in read_json(wd.colmap / "trajectory_enu.json")])
    np.testing.assert_allclose(traj, enu - enu[0], atol=0.5)  # ENU origin = first camera position

    def fake_train(cfg_, data, out_ply):
        from pipeline.colmap_io import read_model_txt
        pts = read_model_txt(data / "sparse" / "0").points_xyz.astype(np.float32)
        k = len(pts)
        write_ply(Splats(pts, np.full((k, 3), -2.0, np.float32), np.tile([1, 0, 0, 0], (k, 1)).astype(np.float32),
                         np.full(k, 2.0, np.float32), np.zeros((k, 3), np.float32), np.zeros((k, 15, 3), np.float32)),
                  out_ply)
        return {"splat_count": k, "val_psnr_db": 25.0}

    monkeypatch.setattr(train_mod, "train_chunk", fake_train)
    # Images/masks dirs referenced by chunk datasets must exist
    wd.images.mkdir(parents=True, exist_ok=True)
    for im in read_json(wd.images_meta)["images"]:
        (wd.images / im["name"]).write_bytes(b"jpg")
    chunks = train_mod.train_3dgs(cfg, wd)
    assert len(chunks) == 3  # 320 m -> 150 m chunks with 25 m overlap
    total_core = sum(c["core_splat_count"] for c in chunks)
    assert 2900 <= total_core <= 3000  # each point owned by exactly one chunk (a few fall outside the margin)

    from pipeline.export_manifest import export_manifest
    man = export_manifest(cfg, wd)
    jsonschema.validate(man, load_schema("corridor_manifest.schema.json"))
    assert len(man["chunks"]) == 3
    # anchor = first camera centre; the road line sits camera_height_m below it
    assert abs(man["trajectory_enu"][0]["pos"][2] + 1.5) < 0.3
    assert abs(man["anchor_wgs84"]["lat"] - ANCHOR[0]) < 1e-6
    out = tmp_path / "out"
    idx = read_json(out / "corridors_index.json")
    assert idx["corridors"][0]["manifest_url"] == "synthetic_test/corridor_manifest.json"
    ts = read_json(out / "synthetic_test" / man["chunks"][0]["tileset_url"])
    assert ts["extensions"]["3DTILES_content_gltf"]["extensionsRequired"] == [
        "KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"]


def test_import_backend_uses_externally_trained_chunks(tmp_path):
    """colab-prep builds chunk datasets; backend 'import' then picks up <chunk_id>.ply from import_dir."""
    wd, anchors, _ = _build_world(tmp_path)
    cfg = _cfg(tmp_path, anchors)
    georeference(cfg, wd)
    wd.images.mkdir(parents=True, exist_ok=True)
    for im in read_json(wd.images_meta)["images"]:
        (wd.images / im["name"]).write_bytes(b"jpg")
    prepared = train_mod.prepare_chunks(cfg, wd)
    assert [p.parent.name for p in prepared] == ["chunk_000", "chunk_001", "chunk_002"]
    assert not (wd.train / "chunks.json").exists()

    imp = tmp_path / "colab_results"
    imp.mkdir()
    from pipeline.colmap_io import read_model_txt
    for data in prepared:
        pts = read_model_txt(data / "sparse" / "0").points_xyz.astype(np.float32)
        k = len(pts)
        write_ply(Splats(pts, np.full((k, 3), -2.0, np.float32), np.tile([1, 0, 0, 0], (k, 1)).astype(np.float32),
                         np.full(k, 2.0, np.float32), np.zeros((k, 3), np.float32), np.zeros((k, 15, 3), np.float32)),
                  imp / f"{data.parent.name}.ply")
    (imp / "chunk_001.json").write_text('{"val_psnr_db": 24.5}')
    cfg["training"]["backend"] = "import"
    cfg["training"]["import_dir"] = str(imp)
    chunks = train_mod.train_3dgs(cfg, wd)
    assert [c["trained_by"] for c in chunks] == ["import"] * 3
    assert chunks[1]["val_psnr_db"] == 24.5
    assert 2900 <= sum(c["core_splat_count"] for c in chunks) <= 3000
