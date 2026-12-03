"""
Road-layer overlay: OpenStreetMap roads (with lane counts), traffic signals and
crossings around a corridor, saved as GeoJSON next to corridor_manifest.json and
referenced from manifest["overlays"]["roads"].

    python -m pipeline.cli overlays --corridor-dir viewer/public/corridors/<id>
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from .common import log, read_json, write_json
from .geo import geodetic_to_enu

OVERPASS_URLS = ("https://overpass-api.de/api/interpreter",
                 "https://overpass.kumi.systems/api/interpreter",
                 "https://overpass.private.coffee/api/interpreter")
USER_AGENT = "jakarta-3dgs-streetview/0.1 (overlay export)"
MARGIN_M = 60.0
ROAD_CLASSES = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|"
                "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link")
DEFAULT_LANES = {"motorway": 3, "trunk": 3, "primary": 3, "secondary": 2, "tertiary": 2}


def corridor_bbox(manifest: dict, margin_m: float = MARGIN_M) -> tuple[float, float, float, float]:
    """(south, west, north, east) around the clipping polygon plus a margin."""
    ring = np.array(manifest["clipping_polygon_wgs84"], float)
    lat0 = ring[:, 1].mean()
    dlat = margin_m / 111_320.0
    dlon = margin_m / (111_320.0 * np.cos(np.radians(lat0)))
    return (ring[:, 1].min() - dlat, ring[:, 0].min() - dlon, ring[:, 1].max() + dlat, ring[:, 0].max() + dlon)


def overpass_query(bbox: tuple[float, float, float, float]) -> str:
    s, w, n, e = (f"{v:.7f}" for v in bbox)
    b = f"({s},{w},{n},{e})"
    return (f'[out:json][timeout:60];('
            f'way["highway"~"^({ROAD_CLASSES})$"]{b};'
            f'node["highway"="traffic_signals"]{b};'
            f'node["highway"="crossing"]{b};'
            f'node["crossing"]{b};'
            f');out body geom;')


def fetch_overpass(query: str, urls: tuple[str, ...] = OVERPASS_URLS) -> dict:
    """Public Overpass instances are often overloaded (502/504), so try mirrors in turn."""
    data = urllib.parse.urlencode({"data": query}).encode()
    errors = []
    for url in urls:
        req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8"))
        except (OSError, ValueError) as e:  # ValueError: an HTML error page instead of JSON
            log("overlays", f"{url}: {e}")
            errors.append(f"{url}: {e}")
    raise OSError("all Overpass mirrors failed: " + "; ".join(errors))


def _int(v, default=None):
    try:
        return int(str(v).split(";")[0])
    except (TypeError, ValueError):
        return default


def osm_to_geojson(osm: dict) -> dict:
    """Keep only what the viewer draws: road lines with lane info, signal and crossing points."""
    feats = []
    for el in osm.get("elements", []):
        tags = el.get("tags", {})
        if el["type"] == "way" and "geometry" in el:
            hw = tags.get("highway", "")
            oneway = tags.get("oneway") in ("yes", "1", "true") or hw in ("motorway", "motorway_link")
            lanes = _int(tags.get("lanes"), DEFAULT_LANES.get(hw.replace("_link", ""), 1 if oneway else 2))
            feats.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[p["lon"], p["lat"]] for p in el["geometry"]]},
                "properties": {"kind": "road", "osm_id": el["id"], "highway": hw, "name": tags.get("name"),
                               "lanes": lanes, "lanes_tagged": "lanes" in tags, "oneway": oneway,
                               "width_m": float(tags["width"]) if _int(tags.get("width")) else None,
                               "layer": _int(tags.get("layer"), 0), "bridge": tags.get("bridge") == "yes"},
            })
        elif el["type"] == "node":
            kind = "signal" if tags.get("highway") == "traffic_signals" else "crossing"
            feats.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [el["lon"], el["lat"]]},
                "properties": {"kind": kind, "osm_id": el["id"], "crossing": tags.get("crossing")},
            })
    return {"type": "FeatureCollection", "features": feats,
            "attribution": "© OpenStreetMap contributors (ODbL)"}


def clip_to_corridor(fc: dict, manifest: dict, max_dist_m: float = MARGIN_M) -> dict:
    """Drop features with no vertex within max_dist_m of the drive path (Overpass bboxes are generous)."""
    a = manifest["anchor_wgs84"]
    traj = np.array([p["pos"] for p in manifest["trajectory_enu"]])[:, :2]
    out = []
    for f in fc["features"]:
        coords = np.array(f["geometry"]["coordinates"] if f["geometry"]["type"] == "LineString"
                          else [f["geometry"]["coordinates"]], float)
        enu = geodetic_to_enu(coords[:, 1], coords[:, 0], np.full(len(coords), a["alt_m"]), a["lat"], a["lon"], a["alt_m"])
        d = np.min(np.linalg.norm(enu[:, None, :2] - traj[None], axis=2))
        if d <= max_dist_m:
            out.append(f)
    return {**fc, "features": out}


def write_road_overlay(corridor_dir: Path, osm: dict | None = None) -> dict:
    corridor_dir = Path(corridor_dir)
    man_path = corridor_dir / "corridor_manifest.json"
    manifest = read_json(man_path)
    if osm is None:
        osm = fetch_overpass(overpass_query(corridor_bbox(manifest)))
    fc = clip_to_corridor(osm_to_geojson(osm), manifest)
    (corridor_dir / "overlays").mkdir(exist_ok=True)
    write_json(corridor_dir / "overlays" / "roads.geojson", fc)
    manifest.setdefault("overlays", {})["roads"] = "overlays/roads.geojson"
    write_json(man_path, manifest)
    kinds = [f["properties"]["kind"] for f in fc["features"]]
    log("overlays", f"{corridor_dir.name}: {kinds.count('road')} roads, {kinds.count('signal')} signals, "
                    f"{kinds.count('crossing')} crossings")
    return fc
