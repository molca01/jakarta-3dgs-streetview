"""Difix3D+ step 4: compare the model before/after training on repaired views.

Real poses (difix/views.json *_orig): PSNR against the photo on kept pixels (training keep-mask, own car
cropped). Held-out offset views (stations Difix never saw): side-by-side sheet, no ground truth exists.

    .venv/Scripts/python.exe scripts/difix3d_compare.py --config config/test_360.yaml --before trackB_v2 --after trackB_d3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.common import read_json, work_dirs  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.train_3dgs import ego_rows_fn  # noqa: E402

S = 768


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    wd = work_dirs(cfg)
    d = wd.root / "difix"
    ego_rows = ego_rows_fn(cfg, read_json(wd.images_meta))
    rd = lambda tag, i: cv2.imread(str(d / f"c3_{tag}_{i}.png"))

    rows, report = [], {"real_pose_psnr_db": {}}
    for v in json.loads((d / "views.json").read_text()):
        if not v["id"].endswith("_orig"):
            continue
        photo = cv2.imread(str(wd.images / v["image"]))
        h, w = photo.shape[:2]
        keep = cv2.imread(str(wd.masks / f"{v['image']}.png"), cv2.IMREAD_GRAYSCALE) > 127
        keep[ego_rows(v["image"], h, w):] = False
        photo = cv2.resize(photo, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)
        keep = cv2.resize(keep.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
        out = {}
        for tag in (a.before, a.after):
            mse = float(((rd(tag, v["id"]).astype(np.float32) - photo)[keep] ** 2).mean())
            out[tag] = round(10 * np.log10(255.0 ** 2 / mse), 2)
        report["real_pose_psnr_db"][v["id"]] = out
    for tag in (a.before, a.after):
        report[f"mean_psnr_{tag}"] = round(float(np.mean([r[tag] for r in report["real_pose_psnr_db"].values()])), 2)

    held = json.loads((ROOT / "viewer" / "public" / "bench" / "heldout_b.json").read_text())
    tiles = []
    for i, _ in held:
        pair = [cv2.resize(rd(t, i), (384, 384)) for t in (a.before, a.after)]
        cv2.putText(pair[0], "before", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(pair[1], "after Difix3D+", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 160, 0), 2)
        tiles.append(np.hstack(pair))
    for k in range(0, len(tiles), 2):
        rows.append(np.hstack(tiles[k:k + 2]) if k + 1 < len(tiles) else np.hstack([tiles[k], np.zeros_like(tiles[k])]))
    cv2.imwrite(str(wd.root / "difix3d" / "heldout_compare.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (wd.root / "difix3d" / "compare.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
