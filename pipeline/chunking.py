"""
Spatial chunking along the driven trajectory.

Corridors <= 200 m train as one chunk; longer drives are split into
`chunk_length_m` pieces overlapping by `chunk_overlap_m`. Each chunk trains on
the cameras inside its [s0, s1] span; after training, splats are cropped to the
chunk's *core* span (overlaps split at their midpoint) so adjacent chunks don't
double up.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .geo import cumulative_length, partition_chunks, resample_polyline

POINT_LATERAL_MARGIN_M = 40.0


@dataclass
class Chunk:
    chunk_id: str
    s0: float          # training span
    s1: float
    core0: float       # span this chunk owns in the final export
    core1: float


class TrajectoryIndex:
    """Maps ENU points to arc-length s (nearest point on a 0.5 m resampled path)."""

    def __init__(self, positions: np.ndarray):
        pos = np.asarray(positions, float)
        self.dense = resample_polyline(pos, 0.5) if len(pos) > 1 else pos
        self.s = cumulative_length(self.dense)
        self.tree = cKDTree(self.dense[:, :2])

    @property
    def length(self) -> float:
        return float(self.s[-1]) if len(self.s) else 0.0

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(s, lateral distance) per point, horizontal plane only."""
        d, i = self.tree.query(np.asarray(pts, float)[:, :2])
        return self.s[i], d


def plan_chunks(length_m: float, chunk_len: float, overlap: float) -> list[Chunk]:
    spans = partition_chunks(length_m, chunk_len, overlap)
    chunks = []
    for k, (s0, s1) in enumerate(spans):
        core0 = 0.0 if k == 0 else 0.5 * (s0 + spans[k - 1][1])
        core1 = length_m if k == len(spans) - 1 else 0.5 * (spans[k + 1][0] + s1)
        chunks.append(Chunk(f"chunk_{k:03d}", s0, s1, core0, core1))
    return chunks


def select_for_chunk(chunk: Chunk, index: TrajectoryIndex, cam_centers: np.ndarray,
                     points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (cameras, points) used to train this chunk."""
    cs, _ = index.project(cam_centers)
    cams = (cs >= chunk.s0) & (cs <= chunk.s1)
    if len(points) == 0:
        return cams, np.zeros(0, bool)
    ps, lat = index.project(points)
    margin = 0.5 * (chunk.s1 - chunk.s0) * 0.25
    pts = (ps >= chunk.s0 - margin) & (ps <= chunk.s1 + margin) & (lat <= POINT_LATERAL_MARGIN_M)
    return cams, pts


def core_mask(chunk: Chunk, index: TrajectoryIndex, means: np.ndarray) -> np.ndarray:
    s, _ = index.project(means)
    lo = -np.inf if chunk.core0 <= 0 else chunk.core0
    hi = np.inf if chunk.core1 >= index.length else chunk.core1
    return (s >= lo) & (s < hi)
