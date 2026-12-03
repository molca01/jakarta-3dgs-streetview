"""
Gravity-constrained robust similarity alignment of an SfM model to GPS ENU.

A plain 7-DOF fit is degenerate on straight roads (collinear GPS leaves roll
about the road axis free). We first rotate the model so the mean camera "up"
maps to +U, then fit a 2D similarity (yaw, scale, EN translation) with RANSAC,
and take the vertical offset as the median residual.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Similarity:
    scale: float
    rot: np.ndarray      # 3x3
    trans: np.ndarray    # 3

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(x) @ self.rot.T + self.trans

    def as_matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.scale * self.rot
        m[:3, 3] = self.trans
        return m


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a onto unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -1 + 1e-9:
        axis = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def _fit_sim2d(src: np.ndarray, dst: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Least-squares 2D similarity (Umeyama): dst ~ s * R(theta) src + t."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    var = (a ** 2).sum() / len(a)
    if var < 1e-12:
        return 1.0, 0.0, md - ms
    sxx = (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]).sum()
    sxy = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
    theta = math.atan2(sxy, sxx)
    s = math.hypot(sxx, sxy) / len(a) / var
    r = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    return s, theta, md - s * r @ ms


def align_gravity_ransac(centers: np.ndarray, enu: np.ndarray, up_dirs: np.ndarray,
                         max_error_m: float = 3.0, iters: int = 1000, seed: int = 0
                         ) -> tuple[Similarity, np.ndarray]:
    """Returns (similarity model->ENU, inlier mask)."""
    centers, enu = np.asarray(centers, float), np.asarray(enu, float)
    if len(centers) < 3:
        raise ValueError("need >= 3 registered images with GPS to align")
    up = np.asarray(up_dirs, float).mean(0)
    r_up = rotation_between(up, np.array([0.0, 0.0, 1.0]))
    c = centers @ r_up.T
    rng = np.random.default_rng(seed)
    best_inl, best_count = None, -1
    n = len(c)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        if np.linalg.norm(c[i, :2] - c[j, :2]) < 1e-6:
            continue
        s, th, t = _fit_sim2d(c[[i, j], :2], enu[[i, j], :2])
        r2 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        res = np.linalg.norm(s * c[:, :2] @ r2.T + t - enu[:, :2], axis=1)
        inl = res < max_error_m
        if inl.sum() > best_count:
            best_inl, best_count = inl, int(inl.sum())
    if best_inl is None or best_count < 2:
        best_inl = np.ones(n, bool)
    s, th, t2 = _fit_sim2d(c[best_inl, :2], enu[best_inl, :2])
    r2 = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    rot = r2 @ r_up
    scaled = s * centers @ rot.T
    tz = float(np.median(enu[best_inl, 2] - scaled[best_inl, 2]))
    sim = Similarity(s, rot, np.array([t2[0], t2[1], tz]))
    return sim, best_inl


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((np.asarray(a) - np.asarray(b)) ** 2, axis=1))))
