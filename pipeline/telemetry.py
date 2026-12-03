"""
Stage 0: per-frame GPS from embedded metadata, a GPX/CSV sidecar, or manual geo-anchors.

All sources become a GpsTrack: samples keyed by *video* time in seconds
(video_t = track_t - first_track_t + gps_time_offset_sec).

Manual anchor JSON (for footage without GPS, e.g. downloaded videos):
    {"anchors": [{"t_sec": 120.0, "lat": -6.19, "lon": 106.82, "alt_m": 0.0}, ...]}
`t_sec` is the video timestamp where the camera is at that point (picked by
scrubbing the video and dropping a pin in Google Maps); `alt_m` is optional.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import resolve_path
from .geo import geodetic_to_enu, enu_to_geodetic


class GpsUnavailable(RuntimeError):
    pass


@dataclass
class GpsTrack:
    t: np.ndarray      # video seconds, increasing
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray
    source: str

    def interpolate(self, video_t: np.ndarray) -> np.ndarray:
        """[N, 3] (lat, lon, alt). Interpolates in local ENU; clamps outside the track."""
        video_t = np.asarray(video_t, dtype=np.float64)
        lat0, lon0, alt0 = float(self.lat[0]), float(self.lon[0]), float(self.alt[0])
        enu = geodetic_to_enu(self.lat, self.lon, self.alt, lat0, lon0, alt0)
        tc = np.clip(video_t, self.t[0], self.t[-1])
        out = np.stack([np.interp(tc, self.t, enu[:, k]) for k in range(3)], axis=1)
        return enu_to_geodetic(out, lat0, lon0, alt0)

    def covers(self, t0: float, t1: float) -> bool:
        return self.t[0] <= t0 + 1e-6 and self.t[-1] >= t1 - 1e-6


def _track(t, lat, lon, alt, offset: float, source: str, relative: bool = True) -> GpsTrack:
    t = np.asarray(t, dtype=np.float64)
    order = np.argsort(t, kind="stable")
    t = t[order]
    if relative:
        t = t - t[0]
    t = t + offset
    arr = lambda a: np.asarray(a, dtype=np.float64)[order]
    # Drop duplicate timestamps (np.interp needs strictly increasing x).
    keep = np.concatenate([[True], np.diff(t) > 1e-9])
    tr = GpsTrack(t[keep], arr(lat)[keep], arr(lon)[keep], arr(alt)[keep], source)
    if len(tr.t) < 2:
        raise GpsUnavailable(f"{source}: need at least 2 GPS samples, got {len(tr.t)}")
    return tr


def load_manual_anchors(path: Path, offset: float) -> GpsTrack:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    anchors = data["anchors"] if isinstance(data, dict) else data
    if any(a.get("lat") is None or a.get("lon") is None for a in anchors):
        raise GpsUnavailable(f"{path}: every anchor needs lat and lon (fill in the placeholders)")
    return _track(
        [a["t_sec"] for a in anchors], [a["lat"] for a in anchors], [a["lon"] for a in anchors],
        [a.get("alt_m", 0.0) or 0.0 for a in anchors], offset,
        "manual_anchors_provisional" if isinstance(data, dict) and data.get("provisional") else "manual_anchors",
        relative=False,
    )


def load_gpx(path: Path, offset: float) -> GpsTrack:
    root = ET.parse(path).getroot()
    ns = {"g": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
    q = (lambda tag: f"g:{tag}") if ns else (lambda tag: tag)
    rows = []
    for pt in root.iter(f"{{{ns['g']}}}trkpt" if ns else "trkpt"):
        time_el, ele_el = pt.find(q("time"), ns), pt.find(q("ele"), ns)
        if time_el is None:
            continue
        ts = datetime.fromisoformat(time_el.text.strip().replace("Z", "+00:00")).timestamp()
        rows.append((ts, float(pt.get("lat")), float(pt.get("lon")),
                     float(ele_el.text) if ele_el is not None else 0.0))
    if not rows:
        raise GpsUnavailable(f"{path}: no timed <trkpt> elements")
    t, lat, lon, alt = zip(*rows)
    return _track(t, lat, lon, alt, offset, "gpx")


def load_csv(path: Path, offset: float) -> GpsTrack:
    """CSV with header t_sec,lat,lon[,alt_m]."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return _track([float(r["t_sec"]) for r in rows], [float(r["lat"]) for r in rows],
                  [float(r["lon"]) for r in rows], [float(r.get("alt_m") or 0.0) for r in rows],
                  offset, "csv")


def load_embedded(video: Path, exiftool_bin: str, offset: float) -> GpsTrack:
    exe = os.environ.get("EXIFTOOL_BIN", exiftool_bin)
    if not shutil.which(exe) and not Path(exe).exists():
        raise GpsUnavailable("exiftool not found; install it or switch gps_source to gpx/manual_anchors")
    out = subprocess.run([exe, "-ee", "-n", "-json", "-G3", str(video)],
                         capture_output=True, text=True, check=True).stdout
    doc = json.loads(out)[0]
    samples: dict[str, dict] = {}
    for key, val in doc.items():
        if ":" not in key:
            continue
        grp, name = key.split(":", 1)
        samples.setdefault(grp, {})[name] = val
    rows = []
    for grp, s in samples.items():
        if grp.startswith("Doc") and "GPSLatitude" in s and "GPSLongitude" in s:
            t = s.get("SampleTime")
            if t is None and "GPSDateTime" in s:
                t = datetime.strptime(str(s["GPSDateTime"])[:19], "%Y:%m:%d %H:%M:%S").timestamp()
            if t is not None:
                rows.append((float(t), s["GPSLatitude"], s["GPSLongitude"], s.get("GPSAltitude", 0.0)))
    if not rows:
        raise GpsUnavailable(f"{video.name}: no embedded GPS samples (downloaded videos usually have none)")
    t, lat, lon, alt = zip(*rows)
    return _track(t, lat, lon, alt, offset, "embedded")


def load_gps(cfg: dict) -> GpsTrack:
    inp = cfg["input"]
    src = inp.get("gps_source", "embedded")
    offset = float(inp.get("gps_time_offset_sec", 0.0))
    gps_file = resolve_path(inp["gps_file"]) if inp.get("gps_file") else None
    if src == "embedded":
        return load_embedded(resolve_path(inp["video_path"]), cfg["tools"]["exiftool_bin"], offset)
    if gps_file is None or not gps_file.exists():
        raise GpsUnavailable(f"gps_source={src} needs input.gps_file (missing: {gps_file})")
    if src == "manual_anchors":
        return load_manual_anchors(gps_file, offset)
    if gps_file.suffix.lower() == ".csv":
        return load_csv(gps_file, offset)
    return load_gpx(gps_file, offset)
