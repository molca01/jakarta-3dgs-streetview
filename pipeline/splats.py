"""
3DGS splat container: standard Inria PLY IO, pruning, SH reduction, cropping,
and Niantic SPZ (v2) encoding.

Conventions (same as the reference 3DGS PLY): `opacity` is a logit, `scale_*`
are log-scales, `rot_*` is (w, x, y, z), `f_dc_*` is the SH DC term and
`f_rest_*` is channel-major (all R coefficients, then G, then B).
"""
from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def sh_rest_count(degree: int) -> int:
    return (degree + 1) ** 2 - 1


@dataclass
class Splats:
    means: np.ndarray       # [N,3] float32
    scales: np.ndarray      # [N,3] log-scale
    quats: np.ndarray       # [N,4] (w,x,y,z), not necessarily normalized
    opacities: np.ndarray   # [N] logit
    sh0: np.ndarray         # [N,3]
    shN: np.ndarray         # [N,K,3] coefficient-major, K = (deg+1)^2 - 1

    def __len__(self) -> int:
        return len(self.means)

    @property
    def sh_degree(self) -> int:
        k = self.shN.shape[1]
        return int(round(np.sqrt(k + 1))) - 1

    def subset(self, keep: np.ndarray) -> "Splats":
        return Splats(self.means[keep], self.scales[keep], self.quats[keep], self.opacities[keep],
                      self.sh0[keep], self.shN[keep])

    def with_sh_degree(self, degree: int) -> "Splats":
        k = sh_rest_count(min(degree, self.sh_degree))
        return Splats(self.means, self.scales, self.quats, self.opacities, self.sh0, self.shN[:, :k])

    def bbox(self) -> tuple[list[float], list[float]]:
        if len(self) == 0:
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        return self.means.min(0).tolist(), self.means.max(0).tolist()


def concat(parts: list[Splats]) -> Splats:
    deg = min(p.sh_degree for p in parts)
    parts = [p.with_sh_degree(deg) for p in parts]
    return Splats(*(np.concatenate([getattr(p, f) for p in parts]) for f in
                    ("means", "scales", "quats", "opacities", "sh0", "shN")))


def read_ply(path: Path) -> Splats:
    v = PlyData.read(str(path))["vertex"].data
    names = v.dtype.names
    col = lambda n: np.asarray(v[n], np.float32)
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n[7:]))
    n = len(v)
    k = len(rest) // 3
    shN = (np.stack([col(r) for r in rest], 1).reshape(n, 3, k).transpose(0, 2, 1)
           if k else np.zeros((n, 0, 3), np.float32))
    return Splats(
        np.stack([col("x"), col("y"), col("z")], 1),
        np.stack([col(f"scale_{i}") for i in range(3)], 1),
        np.stack([col(f"rot_{i}") for i in range(4)], 1),
        col("opacity"),
        np.stack([col(f"f_dc_{i}") for i in range(3)], 1),
        shN,
    )


def write_ply(s: Splats, path: Path) -> None:
    n, k = len(s), s.shN.shape[1]
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    fields += [f"f_rest_{i}" for i in range(3 * k)]
    fields += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.empty(n, dtype=[(f, "f4") for f in fields])
    cols = np.concatenate([
        s.means, np.zeros((n, 3), np.float32), s.sh0,
        s.shN.transpose(0, 2, 1).reshape(n, 3 * k), s.opacities[:, None], s.scales, s.quats,
    ], axis=1).astype(np.float32)
    for i, f in enumerate(fields):
        arr[f] = cols[:, i]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def prune(s: Splats, min_opacity: float, max_scale_m: float) -> Splats:
    """Drop near-transparent floaters and huge sky/background blobs."""
    keep = (sigmoid(s.opacities) >= min_opacity) & (np.exp(s.scales).max(1) <= max_scale_m)
    keep &= np.isfinite(s.means).all(1)
    return s.subset(keep)


# --- SPZ --------------------------------------------------------------------

SPZ_MAGIC = 0x5053474E  # "NGSP"
SPZ_VERSION = 2
SPZ_FRACTIONAL_BITS = 12
SPZ_COLOR_SCALE = 0.15


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def _quantize_sh(x: np.ndarray, bucket: int) -> np.ndarray:
    q = np.round(x * 128.0 + 128.0)
    q = np.floor((q + bucket / 2) / bucket) * bucket
    return np.clip(q, 0, 255).astype(np.uint8)


def encode_spz(s: Splats, antialiased: bool = False) -> bytes:
    """Gzipped SPZ v2 bytes (positions 24-bit fixed point, everything else 8-bit)."""
    n = len(s)
    header = struct.pack("<IIIBBBB", SPZ_MAGIC, SPZ_VERSION, n, s.sh_degree, SPZ_FRACTIONAL_BITS,
                         1 if antialiased else 0, 0)
    fixed = np.round(s.means.astype(np.float64) * (1 << SPZ_FRACTIONAL_BITS)).astype(np.int64)
    limit = 1 << 23
    if np.abs(fixed).max(initial=0) >= limit:
        raise ValueError("positions exceed SPZ 24-bit range (+-2048 m); keep splats in local ENU chunks")
    fixed &= 0xFFFFFF
    pos = np.stack([(fixed >> (8 * b)) & 0xFF for b in range(3)], -1).astype(np.uint8)  # [N,3,3]
    alphas = _u8(sigmoid(s.opacities) * 255.0)
    colors = _u8(s.sh0 * (SPZ_COLOR_SCALE * 255.0) + 0.5 * 255.0)
    scales = _u8((s.scales + 10.0) * 16.0)
    q = s.quats / np.maximum(np.linalg.norm(s.quats, axis=1, keepdims=True), 1e-12)
    q = np.where(q[:, :1] < 0, -q, q)
    rots = _u8(q[:, 1:] * 127.5 + 127.5)
    k = s.shN.shape[1]
    sh = np.zeros((n, k, 3), np.uint8)
    if k:
        sh[:, :3] = _quantize_sh(s.shN[:, :3], 8)     # degree 1 keeps 5 bits
        sh[:, 3:] = _quantize_sh(s.shN[:, 3:], 16)    # higher degrees keep 4 bits
    body = b"".join(a.tobytes() for a in (pos, alphas, colors, scales, rots, sh))
    return gzip.compress(header + body, compresslevel=9, mtime=0)


def decode_spz(data: bytes) -> Splats:
    """Inverse of encode_spz (lossy); used for round-trip tests and inspection."""
    raw = gzip.decompress(data)
    magic, version, n, deg, frac, _flags, _ = struct.unpack_from("<IIIBBBB", raw)
    if magic != SPZ_MAGIC or version != SPZ_VERSION:
        raise ValueError(f"not an SPZ v2 stream (magic={magic:#x}, version={version})")
    k = sh_rest_count(deg) if deg else 0
    off = 16
    def take(count, shape):
        nonlocal off
        a = np.frombuffer(raw, np.uint8, count, off).reshape(shape)
        off += count
        return a
    pos = take(n * 9, (n, 3, 3)).astype(np.int64)
    fixed = pos[..., 0] | (pos[..., 1] << 8) | (pos[..., 2] << 16)
    fixed = np.where(fixed & 0x800000, fixed - (1 << 24), fixed)
    means = (fixed / (1 << frac)).astype(np.float32)
    alphas = take(n, (n,)).astype(np.float32) / 255.0
    colors = take(n * 3, (n, 3)).astype(np.float32)
    scales = take(n * 3, (n, 3)).astype(np.float32) / 16.0 - 10.0
    xyz = take(n * 3, (n, 3)).astype(np.float32) / 127.5 - 1.0
    w = np.sqrt(np.clip(1.0 - (xyz ** 2).sum(1), 0.0, 1.0))
    shN = (take(n * k * 3, (n, k, 3)).astype(np.float32) - 128.0) / 128.0 if k else np.zeros((n, 0, 3), np.float32)
    a = np.clip(alphas, 1e-6, 1 - 1e-6)
    return Splats(means, scales, np.concatenate([w[:, None], xyz], 1).astype(np.float32),
                  np.log(a / (1 - a)).astype(np.float32),
                  ((colors / 255.0 - 0.5) / SPZ_COLOR_SCALE).astype(np.float32), shN)
