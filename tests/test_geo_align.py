import math

import numpy as np
import pytest

from pipeline import geo
from pipeline.align import align_gravity_ransac, rmse, rotation_between
from pipeline.colmap_io import Image, Model, apply_similarity, qvec2rotmat, rotmat2qvec

JKT = (-6.1950, 106.8230, 10.0)


def test_enu_roundtrip_and_axes():
    lat0, lon0, alt0 = JKT
    # ~111 m north, ~110 m east
    enu = geo.geodetic_to_enu(lat0 + 0.001, lon0 + 0.001, alt0 + 5, lat0, lon0, alt0)
    assert enu[0] == pytest.approx(110.6, abs=0.5)
    assert enu[1] == pytest.approx(110.6, abs=0.5)
    assert enu[2] == pytest.approx(5.0, abs=0.01)
    back = geo.enu_to_geodetic(enu, lat0, lon0, alt0)
    assert back[0] == pytest.approx(lat0 + 0.001, abs=1e-9)
    assert back[1] == pytest.approx(lon0 + 0.001, abs=1e-9)
    assert back[2] == pytest.approx(alt0 + 5, abs=1e-4)


def test_enu_to_ecef_matrix_matches_function():
    m = geo.enu_to_ecef_matrix(*JKT)
    p = np.array([12.0, -30.0, 4.0, 1.0])
    ecef = (m @ p)[:3]
    lla = geo.ecef_to_geodetic(ecef)
    enu = geo.geodetic_to_enu(lla[0], lla[1], lla[2], *JKT)
    np.testing.assert_allclose(enu, p[:3], atol=1e-6)


def test_buffer_polygon_area_and_closed():
    line = np.column_stack([np.zeros(11), np.linspace(0, 100, 11)])
    ring = geo.buffer_polyline_2d(line, 10.0)
    np.testing.assert_allclose(ring[0], ring[-1])
    x, y = ring[:, 0], ring[:, 1]
    area = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
    expected = 2 * 10 * 100 + math.pi * 100
    assert area > 0  # counter-clockwise
    assert area == pytest.approx(expected, rel=0.03)


@pytest.mark.parametrize("length,expected", [(150, 1), (200, 1), (300, 3), (500, 4)])
def test_partition_chunks(length, expected):
    spans = geo.partition_chunks(length, 150, 25)
    assert len(spans) == expected
    assert spans[0][0] == 0 and spans[-1][1] == pytest.approx(length)
    for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
        assert a1 - b0 == pytest.approx(25)  # overlap


def test_quaternion_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q = q if q[0] >= 0 else -q
        np.testing.assert_allclose(rotmat2qvec(qvec2rotmat(q)), q, atol=1e-9)


def _random_rot(rng):
    q = rng.normal(size=4)
    return qvec2rotmat(q / np.linalg.norm(q))


def test_gravity_alignment_recovers_similarity_on_straight_road():
    """Collinear GPS (straight road) is degenerate for 7-DOF; gravity fixes it."""
    rng = np.random.default_rng(0)
    n = 40
    enu = np.column_stack([np.zeros(n), np.linspace(0, 80, n), np.full(n, 1.5)])
    true_rot, true_s, true_t = _random_rot(rng), 0.25, np.array([3.0, -2.0, 7.0])
    # model = inverse(similarity)(enu)
    model_pts = ((enu - true_t) / true_s) @ true_rot
    # level cameras: world up (+U) expressed in the model frame
    up_model = true_rot.T @ np.array([0, 0, 1.0])
    ups = np.tile(up_model, (n, 1)) + rng.normal(0, 0.01, (n, 3))
    noisy = enu + rng.normal(0, 0.3, enu.shape)
    noisy[5] += [30, 0, 0]  # outlier
    sim, inl = align_gravity_ransac(model_pts, noisy, ups, max_error_m=3.0)
    assert not inl[5] and inl.sum() >= n - 2
    assert sim.scale == pytest.approx(true_s, rel=0.02)
    assert rmse(sim.apply(model_pts), enu) < 0.3
    # a point off the trajectory must land correctly too (tests roll about the road axis)
    off = np.array([[5.0, 40.0, 10.0]])
    off_model = ((off - true_t) / true_s) @ true_rot
    np.testing.assert_allclose(sim.apply(off_model), off, atol=0.6)


def test_pitched_camera_up_vectors_are_levelled():
    """A camera pitched 11 deg up (Track A) must not tilt the aligned road."""
    from pipeline.run_colmap import level_up_vectors
    rng = np.random.default_rng(1)
    n = 30
    enu = np.column_stack([np.zeros(n), np.linspace(0, 150, n), np.zeros(n)])
    true_rot, true_s, true_t = _random_rot(rng), 0.1, np.array([1.0, 2.0, 3.0])
    model_pts = ((enu - true_t) / true_s) @ true_rot
    p = math.radians(11)  # camera up leans back against the travel direction (+N)
    up_pitched = true_rot.T @ np.array([0, -math.sin(p), math.cos(p)])
    ups = np.tile(up_pitched, (n, 1))
    sim, _ = align_gravity_ransac(model_pts, enu, level_up_vectors(ups, model_pts), max_error_m=3.0)
    z = sim.apply(model_pts)[:, 2]
    assert np.ptp(z) < 0.5
    sim_raw, _ = align_gravity_ransac(model_pts, enu, ups, max_error_m=3.0)
    assert np.ptp(sim_raw.apply(model_pts)[:, 2]) > 20  # the bug this guards against


def test_apply_similarity_preserves_projection():
    rng = np.random.default_rng(3)
    R = _random_rot(rng)
    t = rng.normal(size=3)
    im = Image(1, rotmat2qvec(R), t, 1, "a.jpg")
    pts = rng.normal(size=(5, 3)) * 5 + [0, 0, 20]
    m = Model("", {1: im}, pts.copy(), ["0 0 0 0"] * 5, list(range(5)))
    proj = lambda img, X: (X @ img.R.T + img.tvec)
    before = proj(im, pts)
    before = before[:, :2] / before[:, 2:]
    apply_similarity(m, 2.5, _random_rot(rng), np.array([10.0, 3.0, -4.0]))
    after = proj(m.images[1], m.points_xyz)
    after = after[:, :2] / after[:, 2:]
    np.testing.assert_allclose(after, before, atol=1e-8)


def test_rotation_between():
    a, b = np.array([0.3, -0.9, 0.1]), np.array([0, 0, 1.0])
    r = rotation_between(a, b)
    np.testing.assert_allclose(r @ (a / np.linalg.norm(a)), b, atol=1e-12)
    np.testing.assert_allclose(rotation_between(b, -b) @ b, -b, atol=1e-12)


def test_trajectory_drops_outlier_frames():
    from pipeline.run_colmap import trajectory_from_views
    by_name, names, centers, inl = {}, [], [], []
    for f in range(5):
        for cam in range(2):
            n = f"f{f}_c{cam}"
            by_name[n] = {"frame_id": f"f{f}", "timestamp_sec": float(f)}
            names.append(n)
            bad = f == 3  # misregistered frame, far off the road
            centers.append([400.0, -400.0, 40.0] if bad else [0.0, -10.0 * f, 0.0])
            inl.append(not bad)
    traj = trajectory_from_views(names, np.array(centers), np.array(inl), by_name)
    assert [t["frame_id"] for t in traj] == ["f0", "f1", "f2", "f4"]
    assert traj[-1]["pos"] == [0.0, -40.0, 0.0]


def test_trajectory_drops_spikes_that_pass_gps():
    from pipeline.run_colmap import trajectory_from_views
    by_name = {f"f{f}": {"frame_id": f"f{f}", "timestamp_sec": float(f)} for f in range(6)}
    centers = np.array([[0.0, -5.0 * f, 0.0] for f in range(6)])
    centers[2] = [-20.0, -25.0, 0.0]  # glitch, still within the GPS threshold
    traj = trajectory_from_views(list(by_name), centers, np.ones(6, bool), by_name)
    assert [t["frame_id"] for t in traj] == ["f0", "f1", "f3", "f4", "f5"]
