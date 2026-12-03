"""Minimal COLMAP TXT model IO and similarity transforms."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def qvec2rotmat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def rotmat2qvec(r: np.ndarray) -> np.ndarray:
    k = np.array([
        [r[0, 0] - r[1, 1] - r[2, 2], 0, 0, 0],
        [r[1, 0] + r[0, 1], r[1, 1] - r[0, 0] - r[2, 2], 0, 0],
        [r[2, 0] + r[0, 2], r[2, 1] + r[1, 2], r[2, 2] - r[0, 0] - r[1, 1], 0],
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r[0, 0] + r[1, 1] + r[2, 2]],
    ]) / 3.0
    vals, vecs = np.linalg.eigh(k)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return -q if q[0] < 0 else q


@dataclass
class Image:
    id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    points2d: str = ""

    @property
    def R(self) -> np.ndarray:
        return qvec2rotmat(self.qvec)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.tvec


@dataclass
class Model:
    cameras_txt: str
    images: dict[int, Image] = field(default_factory=dict)
    points_xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    points_rest: list[str] = field(default_factory=list)   # "ID|R G B ERR TRACK..." kept verbatim
    points_ids: list[int] = field(default_factory=list)


def _data_lines(path: Path) -> list[str]:
    return [l.rstrip("\n") for l in path.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]


def read_model_txt(d: Path) -> Model:
    m = Model(cameras_txt=(d / "cameras.txt").read_text(encoding="utf-8"))
    lines = _data_lines(d / "images.txt")
    for i in range(0, len(lines) - 1, 2):
        if not lines[i].strip():
            continue
        p = lines[i].split()
        m.images[int(p[0])] = Image(int(p[0]), np.array(p[1:5], float), np.array(p[5:8], float),
                                    int(p[8]), " ".join(p[9:]), lines[i + 1])
    xyz, rest, ids = [], [], []
    for l in _data_lines(d / "points3D.txt"):
        p = l.split()
        if not p:
            continue
        ids.append(int(p[0]))
        xyz.append([float(v) for v in p[1:4]])
        rest.append(" ".join(p[4:]))
    m.points_xyz = np.array(xyz, float).reshape(-1, 3)
    m.points_rest, m.points_ids = rest, ids
    return m


def write_model_txt(m: Model, d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "cameras.txt").write_text(m.cameras_txt, encoding="utf-8")
    with (d / "images.txt").open("w", encoding="utf-8") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n")
        for im in sorted(m.images.values(), key=lambda x: x.id):
            q, t = im.qvec, im.tvec
            f.write(f"{im.id} {q[0]:.12g} {q[1]:.12g} {q[2]:.12g} {q[3]:.12g} "
                    f"{t[0]:.12g} {t[1]:.12g} {t[2]:.12g} {im.camera_id} {im.name}\n{im.points2d}\n")
    with (d / "points3D.txt").open("w", encoding="utf-8") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for pid, p, rest in zip(m.points_ids, m.points_xyz, m.points_rest):
            f.write(f"{pid} {p[0]:.9g} {p[1]:.9g} {p[2]:.9g} {rest}\n")


def apply_similarity(m: Model, s: float, rot: np.ndarray, trans: np.ndarray) -> None:
    """In-place: world' = s * rot @ world + trans, keeping every projection identical."""
    for im in m.images.values():
        r_new = im.R @ rot.T
        im.tvec = s * im.tvec - r_new @ trans
        im.qvec = rotmat2qvec(r_new)
    if len(m.points_xyz):
        m.points_xyz = s * m.points_xyz @ rot.T + trans
