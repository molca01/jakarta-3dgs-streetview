import json
import math
import struct

import cv2
import jsonschema
import numpy as np
import pytest

from pipeline import cli, config
from pipeline.chunking import TrajectoryIndex, core_mask, plan_chunks
from pipeline.extract_frames import detect_letterbox
from pipeline.generate_masks import combine_mask, static_ego_mask
from pipeline.slice_360 import build_equirect_to_pinhole_map, rig_layout, rig_pairs
from pipeline.splats import Splats, decode_spz, encode_spz, prune, read_ply, write_ply
from pipeline.telemetry import load_gpx, load_manual_anchors
from pipeline.tiles import build_glb


def random_splats(n=500, deg=2, seed=0):
    rng = np.random.default_rng(seed)
    k = (deg + 1) ** 2 - 1
    return Splats(rng.uniform(-100, 100, (n, 3)).astype(np.float32), rng.uniform(-5, 1, (n, 3)).astype(np.float32),
                  rng.normal(size=(n, 4)).astype(np.float32), rng.normal(size=n).astype(np.float32),
                  rng.normal(0, 1, (n, 3)).astype(np.float32), rng.uniform(-0.9, 0.9, (n, k, 3)).astype(np.float32))


def test_configs_validate_and_hash_chain():
    for name in ("test_regular.yaml", "test_360.yaml"):
        cfg = config.load_config(config.REPO_ROOT / "config" / name)
        assert cfg["tools"]["colmap_bin"] == "colmap"  # defaults applied
        h1 = config.stage_hashes(cfg)
        cfg["training"]["iterations"] += 1
        h2 = config.stage_hashes(cfg)
        assert h1["georeference"] == h2["georeference"]
        assert h1["train_3dgs"] != h2["train_3dgs"] and h1["export_manifest"] != h2["export_manifest"]


def test_bad_config_rejected():
    with pytest.raises(jsonschema.ValidationError):
        config.normalize_config({"corridor_id": "Bad ID!", "input": {"video_path": "x", "camera_type": "regular"},
                                 "extraction": {}, "masking": {}, "sfm": {}, "training": {}, "export": {}})


def test_equirect_map_centre_and_pitch():
    w, h, size = 2048, 1024, 65
    mx, my = build_equirect_to_pinhole_map(w, h, size, 90, yaw_deg=0, pitch_deg=0)
    c = size // 2
    assert mx[c, c] == pytest.approx(w / 2 - 0.5, abs=0.6)
    assert my[c, c] == pytest.approx(h / 2 - 0.5, abs=0.6)
    # Positive pitch looks up -> centre samples above the horizon (smaller y)
    _, my_up = build_equirect_to_pinhole_map(w, h, size, 90, 0, 30)
    assert my_up[c, c] == pytest.approx(h / 2 - 0.5 - h * 30 / 180, abs=0.6)
    # Yaw 90 looks right -> centre at 3/4 of the width
    mx_r, _ = build_equirect_to_pinhole_map(w, h, size, 90, 90, 0)
    assert mx_r[c, c] == pytest.approx(w * 0.75 - 0.5, abs=0.6)
    # Top row centre of a level view sits at elevation atan(c / f)
    f = 0.5 * size / math.tan(math.radians(45))
    elev = math.degrees(math.atan(c / f))
    assert my[0, c] == pytest.approx((0.5 - elev / 180) * h - 0.5, abs=0.05)


def test_rig_pairs_cover_neighbours():
    views = rig_layout({"num_horizontal_views": 8, "pitch_deg": 5, "include_upward_views": False})
    pairs = set(rig_pairs(["f0", "f1", "f2"], views, 90))
    assert ("f0_cam00.jpg", "f0_cam01.jpg") in pairs
    assert ("f0_cam00.jpg", "f0_cam07.jpg") in pairs        # wraps around
    assert ("f0_cam00.jpg", "f0_cam02.jpg") not in pairs    # 90° apart: no overlap at 90° HFOV
    assert ("f0_cam03.jpg", "f2_cam03.jpg") in pairs         # temporal, same view


def test_letterbox_detection():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[60:1020] = 120
    assert detect_letterbox([img]) == (60, 60, 0, 0)


def test_masks_polarity_and_dilation():
    h, w = 100, 200
    dyn = np.zeros((h, w), np.uint8)
    dyn[40:50, 40:50] = 1
    ego = static_ego_mask(h, w, 0.1, [[[0, 0.5], [0.2, 0.5], [0.2, 1.0], [0, 1.0]]])
    m = combine_mask(h, w, dyn, None, ego, dilation_px=5)
    assert m.dtype == np.uint8 and set(np.unique(m)) <= {0, 255}
    assert m[45, 45] == 0 and m[45, 37] == 0 and m[45, 30] == 255   # dilated by 5 px
    assert m[95, 100] == 0      # bottom strip
    assert m[70, 10] == 0       # handlebar polygon
    assert m[10, 100] == 255


def test_manual_anchors_and_gpx(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"anchors": [{"t_sec": 10, "lat": -6.2, "lon": 106.8},
                                         {"t_sec": 20, "lat": -6.199, "lon": 106.8}]}))
    tr = load_manual_anchors(a, 0.0)
    mid = tr.interpolate(np.array([15.0, 0.0, 99.0]))
    assert mid[0, 0] == pytest.approx(-6.1995, abs=1e-6)
    assert mid[1, 0] == pytest.approx(-6.2) and mid[2, 0] == pytest.approx(-6.199)  # clamped
    g = tmp_path / "t.gpx"
    g.write_text('<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
                 '<trkpt lat="-6.2" lon="106.8"><ele>5</ele><time>2024-01-01T00:00:00Z</time></trkpt>'
                 '<trkpt lat="-6.199" lon="106.8"><ele>6</ele><time>2024-01-01T00:00:10Z</time></trkpt>'
                 '</trkseg></trk></gpx>')
    tr = load_gpx(g, 2.0)
    np.testing.assert_allclose(tr.t, [2.0, 12.0])


def test_placeholder_anchors_raise(tmp_path):
    from pipeline.telemetry import GpsUnavailable
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"anchors": [{"t_sec": 0, "lat": None, "lon": None}, {"t_sec": 5, "lat": None, "lon": None}]}))
    with pytest.raises(GpsUnavailable):
        load_manual_anchors(a, 0.0)


def test_ply_roundtrip_and_prune(tmp_path):
    s = random_splats()
    write_ply(s, tmp_path / "a.ply")
    r = read_ply(tmp_path / "a.ply")
    for f in ("means", "scales", "quats", "opacities", "sh0", "shN"):
        np.testing.assert_allclose(getattr(r, f), getattr(s, f), rtol=1e-6)
    assert r.sh_degree == 2 and r.with_sh_degree(1).shN.shape[1] == 3
    p = prune(s, 0.05, 2.0)
    assert len(p) < len(s)
    assert (np.exp(p.scales).max(1) <= 2.0).all()


def test_spz_roundtrip_precision():
    s = random_splats(2000, deg=3)
    d = decode_spz(encode_spz(s))
    assert len(d) == len(s) and d.sh_degree == 3
    np.testing.assert_allclose(d.means, s.means, atol=1 / 4096 + 1e-6)
    np.testing.assert_allclose(d.scales, np.clip(s.scales, -10, 5.9), atol=1 / 32 + 1e-6)
    sig = lambda x: 1 / (1 + np.exp(-x))
    np.testing.assert_allclose(sig(d.opacities), sig(s.opacities), atol=1 / 255 + 1e-6)
    qs = s.quats / np.linalg.norm(s.quats, axis=1, keepdims=True)
    dots = np.abs((qs * d.quats).sum(1))
    assert dots.min() > 0.99
    np.testing.assert_allclose(d.shN, s.shN, atol=16 / 128 + 1e-6)


def test_spz_rejects_far_positions():
    s = random_splats(10)
    s.means[0] = [5000, 0, 0]
    with pytest.raises(ValueError):
        encode_spz(s)


def test_glb_structure():
    s = random_splats(100, deg=2)
    glb = build_glb(s)
    magic, ver, total = struct.unpack_from("<III", glb)
    assert magic == 0x46546C67 and ver == 2 and total == len(glb)
    jlen, jtype = struct.unpack_from("<II", glb, 12)
    gltf = json.loads(glb[20:20 + jlen])
    prim = gltf["meshes"][0]["primitives"][0]
    assert prim["mode"] == 0
    assert "KHR_gaussian_splatting:SH_DEGREE_2_COEF_4" in prim["attributes"]
    assert gltf["accessors"][0]["count"] == 100 and "bufferView" not in gltf["accessors"][0]
    bv = prim["extensions"]["KHR_gaussian_splatting"]["extensions"]["KHR_gaussian_splatting_compression_spz_2"]["bufferView"]
    blen, btype = struct.unpack_from("<II", glb, 20 + jlen)
    spz = glb[28 + jlen: 28 + jlen + gltf["bufferViews"][bv]["byteLength"]]
    assert len(decode_spz(spz)) == 100
    # node matrix undoes Cesium's Y-up->Z-up: (x,y,z)->(x,-z,y)
    n = np.array(gltf["nodes"][0]["matrix"]).reshape(4, 4).T
    y_to_z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    np.testing.assert_allclose(y_to_z @ n[:3, :3], np.eye(3))


def test_chunk_core_masks_partition():
    traj = np.column_stack([np.zeros(301), np.linspace(0, 300, 301), np.zeros(301)])
    idx = TrajectoryIndex(traj)
    chunks = plan_chunks(idx.length, 150, 25)
    pts = np.column_stack([np.random.default_rng(0).uniform(-10, 10, 5000),
                           np.random.default_rng(1).uniform(-20, 320, 5000), np.zeros(5000)])
    owners = np.sum([core_mask(c, idx, pts) for c in chunks], axis=0)
    assert (owners == 1).all()  # every splat belongs to exactly one chunk


def test_cli_cache_and_rerun(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_dispatch", lambda stage, cfg, wd: calls.append(stage))
    cfg_path = config.REPO_ROOT / "config" / "test_regular.yaml"
    cli.run_pipeline(cfg_path, work_base=tmp_path)
    assert calls == cli.STAGES
    calls.clear()
    cli.run_pipeline(cfg_path, work_base=tmp_path)
    assert calls == []
    cli.run_pipeline(cfg_path, start_from="train_3dgs", work_base=tmp_path)
    assert calls == ["train_3dgs", "export_manifest"]
    calls.clear()
    cli.run_pipeline(cfg_path, force=True, stop_after="slice_360", work_base=tmp_path)
    assert calls == ["extract_frames", "slice_360"]
    calls.clear()
    cli.run_pipeline(cfg_path, work_base=tmp_path)
    assert calls == []  # markers were rewritten with the same keys


def test_below_elevation_mask():
    from pipeline.generate_masks import below_elevation_mask
    m = below_elevation_mask(101, 90, 0, 5, -10)
    c = 50
    assert m[c, c] == 0                 # centre looks +5 deg
    assert m[100, c] == 1               # bottom edge looks ~-40 deg
    assert m[0, c] == 0
    level = below_elevation_mask(101, 90, 0, 0, 0)
    assert level[:c].sum() == 0 and level[c + 1:].all()


def test_elevation_profile_by_yaw():
    from pipeline.generate_masks import elevation_threshold
    prof = [[0, -10], [90, -30], [180, -10], [-90, -20]]
    t = elevation_threshold(np.array([0.0, 45.0, 90.0, 270.0, -45.0, 359.0]), prof)
    np.testing.assert_allclose(t, [-10, -20, -30, -20, -15, -10 - 10 * 1 / 90], atol=1e-9)
    assert elevation_threshold(np.array([12.0]), -7)[0] == -7


def test_ground_seed_grid_and_colours(tmp_path):
    import cv2
    from pipeline.colmap_io import Image, Model, rotmat2qvec
    from pipeline.ground_seed import color_points, road_grid

    centers = np.column_stack([np.zeros(21), np.arange(21.0), np.full(21, 1.5)])  # driving north at 1.5 m
    grid = road_grid(centers, 1.5, half_width=2.0, spacing=0.5)
    assert np.allclose(grid[:, 2], 0.0) and grid[:, 0].min() == pytest.approx(-2.0) and grid[:, 0].max() == pytest.approx(2.0)

    # level camera at the origin looking north (+y), image = uniform red; left half masked out
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # world->cam: x east, y down, z north
    cams = []
    for k, cy in enumerate([0.0, -1.0]):
        c = np.array([0, cy, 1.5])
        cams.append(Image(k + 1, rotmat2qvec(R), -R @ c, 1, f"f{k}.jpg"))
        img = np.zeros((240, 320, 3), np.uint8)
        img[:] = (0, 0, 200)  # BGR red
        cv2.imwrite(str(tmp_path / f"f{k}.jpg"), img)
        mask = np.full((240, 320), 255, np.uint8)
        mask[:, :160] = 0
        cv2.imwrite(str(tmp_path / f"f{k}.jpg.png"), mask)
    m = Model("1 PINHOLE 320 240 200 200 160 120\n", {c.id: c for c in cams})
    pts = np.array([[1.0, 8.0, 0.0], [-1.0, 8.0, 0.0], [0.5, 100.0, 0.0]])  # right (visible), left (masked), too far
    ok, rgb = color_points(m, tmp_path, tmp_path, pts)
    assert ok.tolist() == [True, False, False]
    assert abs(int(rgb[0, 0]) - 200) <= 3 and rgb[0, 1] < 5  # JPEG red, RGB order


def test_surface_extent_stops_at_bridge_edge():
    import numpy as np
    from pipeline.ground_seed import surface_extent
    offs = np.arange(-8, 8.01, 0.25)
    ok = np.zeros((30, len(offs)), bool)
    ok[:, (offs >= -3.0) & (offs <= 4.0)] = True     # deck: 3 m left, 4 m right
    ok[:, (offs >= 6.5)] = True                       # ground far below, colour-consistent by chance
    ok[10, (offs > 0.5) & (offs < 1.25)] = False      # a car: short gap, bridged
    right, left = surface_extent(ok, offs, smooth_rows=3)
    assert np.allclose(right, 4.0) and np.allclose(left, -3.0)


def test_barrier_extent_finds_guardrail():
    import numpy as np
    from pipeline.ground_seed import barrier_extent
    road = np.column_stack([np.zeros(80), -np.arange(80) * 0.25, np.zeros(80)])   # heading south
    side = np.tile([-1.0, 0.0, 0.0], (80, 1))                                     # right of travel = west
    rng = np.random.default_rng(0)
    rail = np.column_stack([np.full(200, -4.2), -rng.uniform(0, 20, 200), rng.uniform(0.4, 1.0, 200)])   # 4.2 m right
    wall = np.column_stack([np.full(200, 3.1), -rng.uniform(0, 20, 200), rng.uniform(0.4, 1.0, 200)])    # 3.1 m left
    asphalt = np.column_stack([rng.uniform(-3, 3, 300), -rng.uniform(0, 20, 300), rng.normal(0, 0.03, 300)])
    right, left = barrier_extent(road, side, np.vstack([rail, wall, asphalt]), 8.0, smooth_rows=3)
    assert np.allclose(right, 4.2, atol=0.05) and np.allclose(left, -3.1, atol=0.05)


def test_write_rgba_alpha_is_keep_mask(tmp_path):
    from pipeline.train_3dgs import write_rgba
    img = np.full((8, 8, 3), 40, np.uint8)
    mask = np.full((8, 8), 255, np.uint8)
    mask[:3] = 0  # sky rows
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    cv2.imwrite(str(tmp_path / "a.jpg.png"), mask)
    write_rgba(tmp_path / "a.jpg", tmp_path / "a.jpg.png", tmp_path / "out" / "a.png")
    out = cv2.imread(str(tmp_path / "out" / "a.png"), cv2.IMREAD_UNCHANGED)
    assert out.shape == (8, 8, 4)
    assert (out[:3, :, 3] == 0).all() and (out[3:, :, 3] == 255).all()
    assert abs(int(out[5, 5, 0]) - 40) <= 2
    assert write_rgba(tmp_path / "a.jpg", tmp_path / "a.jpg.png", tmp_path / "out" / "b.png", 6) == 6


def test_write_rgba_traffic_is_inpainted_and_opaque(tmp_path):
    from pipeline.train_3dgs import write_rgba
    img = np.full((40, 40, 3), 120, np.uint8)
    img[20:30, 15:25] = 0  # a dark car
    mask = np.full((40, 40), 255, np.uint8)
    mask[:5] = 0           # sky
    mask[18:32, 13:27] = 0  # car, also in the combined keep-mask
    traffic = np.zeros((40, 40), np.uint8)
    traffic[18:32, 13:27] = 255
    for n, a in (("a.jpg", img), ("a.jpg.png", mask), ("t.png", traffic)):
        cv2.imwrite(str(tmp_path / n), a)
    write_rgba(tmp_path / "a.jpg", tmp_path / "a.jpg.png", tmp_path / "o.png", None, tmp_path / "t.png")
    out = cv2.imread(str(tmp_path / "o.png"), cv2.IMREAD_UNCHANGED)
    assert (out[:5, :, 3] == 0).all()           # sky stays transparent
    assert (out[18:32, 13:27, 3] == 255).all()  # traffic opaque
    assert out[25, 20, :3].min() > 90           # and filled from the surroundings, not black


def test_extra_views_deduplicated(tmp_path):
    from pipeline.chunking import TrajectoryIndex
    from pipeline.train_3dgs import load_extra_views
    d = tmp_path / "gen"
    d.mkdir()
    ev = {"name": "gen_x.png", "qvec": [1, 0, 0, 0], "tvec": [0, 0, 0], "camera": "PINHOLE 6 6 3 3 3 3"}
    (d / "views.json").write_text(json.dumps([ev, ev]))
    cfg = {"corridor_id": "c", "training": {"extra_views_dir": str(d)}}
    views, _, s = load_extra_views(cfg, TrajectoryIndex(np.array([[0, 0, 0], [10, 0, 0.0]])))
    assert len(views) == 1 and len(s) == 1


def test_chunk_dataset_appends_generated_views(tmp_path):
    from pipeline.colmap_io import Image, Model, read_model_txt
    from pipeline.common import WorkDirs
    from pipeline.train_3dgs import build_chunk_dataset
    wd = WorkDirs(tmp_path / "w")
    wd.images.mkdir(parents=True)
    cv2.imwrite(str(wd.images / "a.jpg"), np.full((8, 8, 3), 50, np.uint8))
    m = Model("1 PINHOLE 8 8 4 4 4 4\n")
    m.images = {5: Image(5, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, "a.jpg")}
    extra_dir = tmp_path / "gen"
    (extra_dir / "images").mkdir(parents=True)
    cv2.imwrite(str(extra_dir / "images" / "gen_x.png"), np.zeros((6, 6, 4), np.uint8))
    ev = {"name": "gen_x.png", "qvec": [1, 0, 0, 0], "tvec": [0, 0, -2], "camera": "PINHOLE 6 6 3 3 3 3"}
    n = build_chunk_dataset(m, np.array([True]), np.zeros(0, bool), wd, tmp_path / "out", alpha_targets=True,
                            extra=[ev], extra_dir=extra_dir)
    assert n == 2
    sub = read_model_txt(tmp_path / "out" / "sparse" / "0")
    gen = [im for im in sub.images.values() if im.name == "gen_x.png"][0]
    assert gen.id != 5 and "PINHOLE 6 6" in sub.cameras_txt
    assert (tmp_path / "out" / "images" / "gen_x.png").exists() and (tmp_path / "out" / "images" / "a.png").exists()


def test_ego_crop_rows_cuts_bottom_band_only():
    from pipeline.train_3dgs import ego_crop_rows
    ego = np.zeros((100, 50), np.uint8)
    assert ego_crop_rows(ego, 5) == 100
    ego[80:, 20:30] = 1  # roof bulge reaching row 80 in the middle
    ego[10, 0] = 1       # stray pixel above an unmasked row: not part of the band
    assert ego_crop_rows(ego, 5) == 75
    ego[:] = 1
    assert ego_crop_rows(ego, 0, max_frac=0.45) == 55
