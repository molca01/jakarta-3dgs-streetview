"""Config loading, schema defaults/validation and per-stage cache keys."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import jsonschema
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_DIR = REPO_ROOT / "schemas"


def load_schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


def _apply_defaults(schema: dict, node: Any) -> Any:
    """Fill in `default` values declared in the schema for missing object keys."""
    if not isinstance(node, dict) or schema.get("type") != "object":
        return node
    for key, sub in schema.get("properties", {}).items():
        if key not in node:
            if "default" in sub:
                node[key] = copy.deepcopy(sub["default"])
            elif sub.get("type") == "object":
                node[key] = {}
        if key in node:
            _apply_defaults(sub, node[key])
    return node


def load_config(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return normalize_config(raw)


def normalize_config(raw: dict) -> dict:
    schema = load_schema("pipeline_config.schema.json")
    cfg = _apply_defaults(schema, copy.deepcopy(raw))
    jsonschema.validate(cfg, schema)
    return cfg


def resolve_path(p: str | Path) -> Path:
    """Config paths are relative to the repo root, so the CLI works from any cwd."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


# Which config sections each stage depends on. A stage's cache key also folds in
# the keys of all earlier stages, so changing extraction invalidates everything after it.
STAGE_INPUTS: dict[str, list[str]] = {
    "extract_frames": ["input.video_path", "input.camera_type", "input.start_sec", "input.duration_sec",
                       "input.letterbox_crop", "extraction"],
    "slice_360": ["rig_360"],
    "generate_masks": ["masking"],
    "run_colmap": ["sfm.matcher", "sfm.max_features", "sfm.use_glomap", "sfm.vocab_tree_path"],
    "georeference": ["input.gps_source", "input.gps_file", "input.gps_time_offset_sec",
                     "sfm.gps_robust_max_error_m", "@gps_file_content"],
    "train_3dgs": ["training"],
    "export_manifest": ["export", "display_name", "corridor_id"],
}


def _file_digest(cfg: dict) -> str | None:
    p = (cfg.get("input") or {}).get("gps_file")
    if not p or not resolve_path(p).exists():
        return None
    return hashlib.sha256(resolve_path(p).read_bytes()).hexdigest()


def _pick(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    return node


def stage_hashes(cfg: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    h = hashlib.sha256()
    for stage, keys in STAGE_INPUTS.items():
        vals = {k: (_file_digest(cfg) if k == "@gps_file_content" else _pick(cfg, k)) for k in keys}
        h.update(json.dumps(vals, sort_keys=True, default=str).encode())
        out[stage] = h.copy().hexdigest()[:12]
    return out
