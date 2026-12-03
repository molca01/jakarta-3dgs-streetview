"""Shared work-dir layout and small IO helpers."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import REPO_ROOT


@dataclass(frozen=True)
class WorkDirs:
    root: Path

    @property
    def frames_raw(self) -> Path: return self.root / "frames_raw"
    @property
    def frames_meta(self) -> Path: return self.root / "frames_meta.json"
    @property
    def images(self) -> Path: return self.root / "images"
    @property
    def images_meta(self) -> Path: return self.root / "images_meta.json"
    @property
    def masks(self) -> Path: return self.root / "masks"
    @property
    def colmap(self) -> Path: return self.root / "colmap"
    @property
    def train(self) -> Path: return self.root / "train"


def work_dirs(cfg: dict, base: Path | None = None) -> WorkDirs:
    return WorkDirs((base or REPO_ROOT / "work") / cfg["corridor_id"])


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def reset_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def log(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", flush=True)
