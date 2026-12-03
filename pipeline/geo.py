"""WGS84 / ECEF / local ENU math and trajectory geometry (pure numpy)."""
from __future__ import annotations

import math

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def geodetic_to_ecef(lat_deg, lon_deg, alt_m) -> np.ndarray:
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    alt = np.asarray(alt_m, dtype=np.float64)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    x = (n + alt) * np.cos(lat) * np.cos(lon)
    y = (n + alt) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + alt) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def ecef_to_geodetic(xyz) -> np.ndarray:
    """Bowring's iterative method; returns [..., (lat_deg, lon_deg, alt_m)]."""
    xyz = np.asarray(xyz, dtype=np.float64)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    for _ in range(6):
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
        alt = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + alt)))
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    alt = p / np.cos(lat) - n
    return np.stack([np.degrees(lat), np.degrees(lon), alt], axis=-1)


def enu_rotation(lat0_deg: float, lon0_deg: float) -> np.ndarray:
    """3x3 matrix whose rows are the E, N, U unit vectors expressed in ECEF."""
    lat, lon = math.radians(lat0_deg), math.radians(lon0_deg)
    sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    return np.array([
        [-so, co, 0.0],
        [-sl * co, -sl * so, cl],
        [cl * co, cl * so, sl],
    ])


def geodetic_to_enu(lat, lon, alt, lat0: float, lon0: float, alt0: float) -> np.ndarray:
    ecef = geodetic_to_ecef(lat, lon, alt)
    origin = geodetic_to_ecef(lat0, lon0, alt0)
    return (ecef - origin) @ enu_rotation(lat0, lon0).T


def enu_to_geodetic(enu, lat0: float, lon0: float, alt0: float) -> np.ndarray:
    enu = np.asarray(enu, dtype=np.float64)
    ecef = enu @ enu_rotation(lat0, lon0) + geodetic_to_ecef(lat0, lon0, alt0)
    return ecef_to_geodetic(ecef)


def enu_to_ecef_matrix(lat0: float, lon0: float, alt0: float) -> np.ndarray:
    """4x4 column-vector transform from local ENU meters to ECEF (what the viewer builds)."""
    m = np.eye(4)
    m[:3, :3] = enu_rotation(lat0, lon0).T
    m[:3, 3] = geodetic_to_ecef(lat0, lon0, alt0)
    return m


# --- trajectory helpers -----------------------------------------------------

def cumulative_length(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return np.zeros(0)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def resample_polyline(points: np.ndarray, step_m: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    s = cumulative_length(points)
    if len(points) < 2 or s[-1] <= 0:
        return points.copy()
    n = max(2, int(math.ceil(s[-1] / step_m)) + 1)
    targets = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(targets, s, points[:, k]) for k in range(points.shape[1])], axis=1)


def smooth_polyline(points: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving average that keeps the endpoints fixed; removes GPS zig-zag before buffering."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3 or window < 2:
        return points.copy()
    half = window // 2
    out = points.copy()
    for i in range(1, len(points) - 1):
        lo, hi = max(0, i - half), min(len(points), i + half + 1)
        out[i] = points[lo:hi].mean(axis=0)
    return out


def forward_vectors(points: np.ndarray) -> np.ndarray:
    """Unit tangent per waypoint (central differences)."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return np.tile([0.0, 1.0, 0.0], (len(points), 1))
    d = np.gradient(points, axis=0)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    n[n < 1e-9] = 1.0
    return d / n


def buffer_polyline_2d(points_en: np.ndarray, half_width_m: float, cap_segments: int = 6) -> np.ndarray:
    """
    Closed polygon (counter-clockwise, first == last) around a 2D polyline in EN meters.
    Offsets use averaged vertex normals, with semicircular end caps.
    """
    pts = resample_polyline(smooth_polyline(np.asarray(points_en, dtype=np.float64)[:, :2]), 2.0)
    if len(pts) < 2:
        raise ValueError("need at least two distinct trajectory points to buffer")
    t = forward_vectors(pts)
    normal = np.stack([-t[:, 1], t[:, 0]], axis=1)  # left normal
    left = pts + normal * half_width_m
    right = pts - normal * half_width_m

    def cap(center, start_angle):
        a = start_angle + np.linspace(0, math.pi, cap_segments + 2)[1:-1]
        return center + half_width_m * np.stack([np.cos(a), np.sin(a)], axis=1)

    end_ang = math.atan2(normal[-1, 1], normal[-1, 0])
    start_ang = math.atan2(-normal[0, 1], -normal[0, 0])
    ring = np.concatenate([
        right,
        cap(pts[-1], end_ang - math.pi),
        left[::-1],
        cap(pts[0], start_ang - math.pi),
    ])
    # Caps go from right side to left side around the end point.
    ring = np.concatenate([ring, ring[:1]])
    if _signed_area(ring) < 0:
        ring = ring[::-1]
    return ring


def _signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def partition_chunks(s_total: float, chunk_len: float, overlap: float, single_max: float = 200.0
                     ) -> list[tuple[float, float]]:
    """[(s_start, s_end)] along the corridor; single chunk when short enough."""
    if s_total <= single_max:
        return [(0.0, s_total)]
    step = chunk_len - overlap
    if step <= 0:
        raise ValueError("chunk_overlap_m must be smaller than chunk_length_m")
    out = []
    s = 0.0
    while True:
        end = min(s + chunk_len, s_total)
        out.append((s, end))
        if end >= s_total:
            break
        s += step
    # Fold a tiny trailing chunk into its predecessor.
    if len(out) > 1 and out[-1][1] - out[-1][0] < overlap * 2:
        out[-2] = (out[-2][0], s_total)
        out.pop()
    return out
