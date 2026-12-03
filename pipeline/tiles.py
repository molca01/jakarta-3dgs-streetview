"""
3D Tiles 1.1 + glTF (KHR_gaussian_splatting + KHR_gaussian_splatting_compression_spz_2)
writer for one splat chunk, matching what CesiumJS 1.14x loads:

* The GLB holds no vertex data; accessors carry only counts/types and the SPZ
  stream sits in one bufferView referenced by the compression extension.
* Cesium rotates glTF content Y-up -> Z-up (x, y, z) -> (x, -z, y). Our splats
  are already Z-up ENU, so the node matrix applies the inverse rotation; the two
  cancel and both geometry and SH evaluation stay in ENU.
* root.transform is the ENU->ECEF matrix of the corridor anchor, so the tileset
  is georeferenced on its own; the viewer layers calibration on top.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .geo import enu_to_ecef_matrix
from .splats import Splats, encode_spz

GS = "KHR_gaussian_splatting"
GS_SPZ = "KHR_gaussian_splatting_compression_spz_2"
# Column-major: E -> +X, N -> -Z, U -> +Y (inverse of Cesium's Y_UP_TO_Z_UP).
ENU_TO_GLTF_NODE_MATRIX = [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1]

FLOAT, UBYTE = 5126, 5121


def build_glb(splats: Splats) -> bytes:
    spz = encode_spz(splats)
    n, deg = len(splats), splats.sh_degree
    lo, hi = splats.bbox()
    accessors = [
        {"componentType": FLOAT, "count": n, "type": "VEC3", "min": lo, "max": hi},  # POSITION
        {"componentType": UBYTE, "normalized": True, "count": n, "type": "VEC4"},     # COLOR_0 (+alpha)
        {"componentType": FLOAT, "count": n, "type": "VEC3"},                         # SCALE
        {"componentType": FLOAT, "count": n, "type": "VEC4"},                         # ROTATION
    ]
    attributes = {"POSITION": 0, "COLOR_0": 1, f"{GS}:SCALE": 2, f"{GS}:ROTATION": 3}
    for l in range(1, deg + 1):
        for c in range(2 * l + 1):
            attributes[f"{GS}:SH_DEGREE_{l}_COEF_{c}"] = len(accessors)
            accessors.append({"componentType": FLOAT, "count": n, "type": "VEC3"})

    padded = spz + b"\x00" * (-len(spz) % 4)
    gltf = {
        "asset": {"version": "2.0", "generator": "jakarta-3dgs-pipeline"},
        "extensionsUsed": [GS, GS_SPZ],
        "extensionsRequired": [GS, GS_SPZ],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "matrix": ENU_TO_GLTF_NODE_MATRIX}],
        "meshes": [{"primitives": [{
            "mode": 0,
            "attributes": attributes,
            "extensions": {GS: {"extensions": {GS_SPZ: {"bufferView": 0}}}},
        }]}],
        "accessors": accessors,
        "buffers": [{"byteLength": len(padded)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(spz)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(padded)
    return b"".join([
        struct.pack("<III", 0x46546C67, 2, total),
        struct.pack("<II", len(js), 0x4E4F534A), js,
        struct.pack("<II", len(padded), 0x004E4942), padded,
    ])


def bbox_box(lo, hi, pad: float = 1.0) -> list[float]:
    lo, hi = np.asarray(lo, float) - pad, np.asarray(hi, float) + pad
    c, h = (lo + hi) / 2, (hi - lo) / 2
    return [*c, h[0], 0, 0, 0, h[1], 0, 0, 0, h[2]]


def write_tileset(splats: Splats, out_dir: Path, anchor: dict, content_name: str = "content.glb") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / content_name).write_bytes(build_glb(splats))
    lo, hi = splats.bbox()
    m = enu_to_ecef_matrix(anchor["lat"], anchor["lon"], anchor["alt_m"])
    tileset = {
        "asset": {"version": "1.1", "generator": "jakarta-3dgs-pipeline"},
        "extensionsUsed": ["3DTILES_content_gltf"],
        "extensionsRequired": ["3DTILES_content_gltf"],
        "extensions": {"3DTILES_content_gltf": {"extensionsUsed": [GS, GS_SPZ], "extensionsRequired": [GS, GS_SPZ]}},
        "geometricError": 1000.0,
        "root": {
            "transform": m.T.reshape(-1).tolist(),  # column-major
            "boundingVolume": {"box": bbox_box(lo, hi)},
            "geometricError": 0.0,
            "refine": "ADD",
            "content": {"uri": content_name},
        },
    }
    path = out_dir / "tileset.json"
    path.write_text(json.dumps(tileset, indent=2), encoding="utf-8")
    return path
