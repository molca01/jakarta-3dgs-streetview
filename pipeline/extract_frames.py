"""
Stage 1: sharpness-filtered, stationary-deduplicated frame extraction.

Decodes the clip at `candidate_fps`, keeps the sharpest candidate per
`target_window_sec` window, drops it if the scene barely moved since the last
kept frame (median optical flow; GPS is applied later in georeference), crops letterbox bars and caps the
long edge. Writes frames_raw/frame_{ms:08d}.jpg plus frames_meta.json.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .common import WorkDirs, log, reset_dir, write_json
from .config import resolve_path

STAGE = "extract_frames"
FLOW_WIDTH = 320


@dataclass
class ExtractedFrame:
    frame_id: str
    timestamp_sec: float
    image: str
    sharpness: float
    median_flow_px: float | None = None


def compute_sharpness_laplacian(gray: np.ndarray) -> float:
    """Laplacian variance on rows 20%..80%, ignoring sky and hood/handlebars."""
    h = gray.shape[0]
    roi = gray[int(h * 0.2):int(h * 0.8), :]
    return float(cv2.Laplacian(roi, cv2.CV_64F).var())


def median_flow(prev_small: np.ndarray, cur_small: np.ndarray) -> float:
    flow = cv2.calcOpticalFlowFarneback(prev_small, cur_small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    h = flow.shape[0]
    mag = np.linalg.norm(flow[int(h * 0.2):int(h * 0.8)], axis=2)
    return float(np.median(mag))


def detect_letterbox(frames: list[np.ndarray], thresh: int = 16) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) bar thickness: rows/cols that stay near-black in every sample."""
    stack = np.max(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]), axis=0)
    rows = np.where(stack.max(axis=1) > thresh)[0]
    cols = np.where(stack.max(axis=0) > thresh)[0]
    if len(rows) == 0 or len(cols) == 0:
        return (0, 0, 0, 0)
    h, w = stack.shape
    return (int(rows[0]), int(h - 1 - rows[-1]), int(cols[0]), int(w - 1 - cols[-1]))


def _resolve_crop(cap: cv2.VideoCapture, setting, start: float, dur: float) -> tuple[int, int, int, int]:
    if isinstance(setting, list):
        return tuple(int(v) for v in setting)  # type: ignore[return-value]
    if setting == "none":
        return (0, 0, 0, 0)
    samples = []
    for k in range(7):
        cap.set(cv2.CAP_PROP_POS_MSEC, (start + dur * (k + 0.5) / 7) * 1000.0)
        ok, f = cap.read()
        if ok:
            samples.append(f)
    return detect_letterbox(samples) if samples else (0, 0, 0, 0)


def _resize_long_edge(img: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_edge / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def iter_candidates(cap: cv2.VideoCapture, start: float, end: float, fps: float):
    """Yield (timestamp_sec, frame) at roughly `fps`, decoding sequentially."""
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    next_t = start
    while True:
        if not cap.grab():
            return
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t > end:
            return
        if t + 1e-4 >= next_t:
            ok, frame = cap.retrieve()
            if ok:
                yield t, frame
            next_t += 1.0 / fps
            while next_t <= t:
                next_t += 1.0 / fps


def extract_frames(cfg: dict, wd: WorkDirs) -> list[ExtractedFrame]:
    inp, ex = cfg["input"], cfg["extraction"]
    video = resolve_path(inp["video_path"])
    if not video.exists():
        raise FileNotFoundError(f"video not found: {video}")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {video}")
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1e-6)
    start = float(inp.get("start_sec", 0.0))
    end = min(total, start + float(inp.get("duration_sec", total - start)))

    crop = _resolve_crop(cap, inp.get("letterbox_crop", "auto"), start, end - start)
    top, bottom, left, right = crop
    if any(crop):
        log(STAGE, f"cropping letterbox top={top} bottom={bottom} left={left} right={right}")

    out_dir = reset_dir(wd.frames_raw)
    window = float(ex["target_window_sec"])
    min_flow = float(ex["min_optical_flow_px"])
    max_edge = int(ex["max_long_edge_px"])
    max_gap = float(ex.get("max_gap_sec") or 0.0)

    kept: list[ExtractedFrame] = []
    last_small: np.ndarray | None = None
    last_t = -1e9
    n_candidates = n_static = 0

    def flush(bucket):
        nonlocal last_small, last_t, n_static
        if not bucket:
            return
        t, frame, gray, score = max(bucket, key=lambda b: b[3])
        small = cv2.resize(gray, (FLOW_WIDTH, round(gray.shape[0] * FLOW_WIDTH / gray.shape[1])))
        flow = median_flow(last_small, small) if last_small is not None else None
        # Low flow means "stationary", unless too much time has passed: distant scenery on
        # open highways barely moves even at speed, and SfM needs the overlap.
        if flow is not None and flow < min_flow and not (max_gap > 0 and t - last_t >= max_gap):
            n_static += 1
            return
        last_small = small
        last_t = t
        ms = int(round(t * 1000))
        name = f"frame_{ms:08d}.jpg"
        cv2.imwrite(str(out_dir / name), _resize_long_edge(frame, max_edge), [cv2.IMWRITE_JPEG_QUALITY, 95])
        kept.append(ExtractedFrame(name[:-4], t, name, score, flow))

    bucket: list = []
    bucket_end = start + window
    for t, frame in iter_candidates(cap, start, end, float(ex["candidate_fps"])):
        n_candidates += 1
        h, w = frame.shape[:2]
        frame = frame[top:h - bottom, left:w - right]
        while t >= bucket_end:
            flush(bucket)
            bucket = []
            bucket_end += window
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bucket.append((t, frame, gray, compute_sharpness_laplacian(gray)))
    flush(bucket)
    cap.release()

    if not kept:
        raise RuntimeError("no frames extracted; check start_sec/duration_sec")
    write_json(wd.frames_meta, {
        "video": str(video),
        "start_sec": start,
        "end_sec": end,
        "letterbox_crop": list(crop),
        "frames": [asdict(f) for f in kept],
    })
    log(STAGE, f"{n_candidates} candidates -> {len(kept)} kept ({n_static} dropped as stationary)")
    return kept
