"""Difix3D+ step 3: turn Difix-repaired novel views into training views (training.extra_views_dir).

Reads work/<corridor>/difix3d/novel.json and fixed/<id>.jpg (scripts/difix_local.py), segments the sky
with the same SegFormer model as generate_masks (alpha 0 there, like the real photos) and writes
work/<corridor>/difix3d/train/{images/<id>.png, views.json}.

    .venv/Scripts/python.exe scripts/difix3d_collect.py --config config/test_360.yaml [--fov 90]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.common import reset_dir, work_dirs  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.generate_masks import SkySegmenter, _device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fov", type=float, default=90.0, help="field of view the renders were made with")
    ap.add_argument("--tags", default="", help="comma-separated rounds to pool (difix3d/<tag>/), e.g. r1,r2")
    a = ap.parse_args()
    cfg = load_config(a.config)
    d = work_dirs(cfg).root / "difix3d"
    sky = SkySegmenter(cfg["masking"]["sky_model"], _device(cfg["masking"].get("device", "auto")))
    out = reset_dir(d / "train")
    (out / "images").mkdir()
    views = []
    rounds = [(t, v) for t in a.tags.split(",") for v in json.loads((d / t / "novel.json").read_text())]
    for tag, v in rounds:
        src = d / tag / "fixed" / f"{v['id']}.jpg"
        if not src.exists():
            continue
        bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        alpha = np.where(sky(bgr) > 0, 0, 255).astype(np.uint8)
        name = f"gen_{tag + '_' if tag else ''}{v['id']}.png"
        cv2.imwrite(str(out / "images" / name), np.dstack([bgr, alpha]))
        f = 0.5 * w / math.tan(math.radians(a.fov) / 2)
        views.append({"name": name, "qvec": v["qvec"], "tvec": v["tvec"],
                      "camera": f"PINHOLE {w} {h} {f:.4f} {f:.4f} {w / 2:.1f} {h / 2:.1f}"})
    (out / "views.json").write_text(json.dumps(views, indent=1))
    print(f"{len(views)} generated training views -> {out}")


if __name__ == "__main__":
    main()
