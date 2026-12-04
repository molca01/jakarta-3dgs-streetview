"""Pick training views for the generative-repair (Difix) test and write their poses.

For each picked training image, it writes the real pose ("orig", a render here can be checked against
the photo) and a pose the camera never occupied ("novel": shifted sideways and up, same look direction).
viewer/bench.html?view=... renders them, and colab/difix_job.py repairs the novel renders using the
real photo as the reference.

    .venv/Scripts/python.exe scripts/difix_views.py --config config/test_360.yaml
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

from pipeline.colmap_io import read_model_txt  # noqa: E402
from pipeline.common import read_json  # noqa: E402
from pipeline.config import load_config  # noqa: E402

SIZE = 768


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--at", default="45,95,150,205,255,300", help="path distances (m) to pick views at")
    ap.add_argument("--side", type=float, default=3.0, help="novel view: metres to the camera's right")
    ap.add_argument("--up", type=float, default=1.0, help="novel view: metres up")
    a = ap.parse_args()
    cfg = load_config(a.config)
    wd = ROOT / "work" / cfg["corridor_id"]
    model = read_model_txt(wd / "colmap" / "aligned")
    traj = np.array([p["pos"] for p in read_json(wd / "colmap" / "trajectory_enu.json")])
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1))]

    cams = []
    for im in model.images.values():
        c = -im.R.T @ im.tvec
        fwd, up = im.R.T @ np.array([0, 0, 1.0]), -im.R.T @ np.array([0, 1.0, 0])
        k = int(np.argmin(np.linalg.norm(traj[:, :2] - c[:2], axis=1)))
        travel = traj[min(k + 1, len(traj) - 1)] - traj[max(k - 1, 0)]
        travel /= np.linalg.norm(travel[:2]) or 1
        fh = fwd[:2] / (np.linalg.norm(fwd[:2]) or 1)
        # score 0: looking sideways (facades smear there), score 1: looking ahead
        cams.append((seg[k], (abs(travel[0] * fh[1] - travel[1] * fh[0]),float(travel[:2] @ fh)), im.name, c, fwd, up))

    out = wd / "difix"
    out.mkdir(exist_ok=True)
    views = []
    for i, s_at in enumerate(float(v) for v in a.at.split(",")):
        near = [x for x in cams if abs(x[0] - s_at) < 6]
        # alternate side-looking and forward-ish views: side views are where facades smear
        want_side = i % 2 == 0
        s, _, name, c, fwd, up = max(near, key=lambda x: x[1][0] if want_side else x[1][1])
        # never-driven pose: one lane over (toward what a side camera looks at, or right of a forward one), and up
        right = np.cross(fwd, up)
        lane = np.r_[fwd[:2], 0] if want_side else right
        lane /= np.linalg.norm(lane[:2]) or 1
        novel = c + a.side * lane + a.up * np.array([0, 0, 1.0])
        img = cv2.resize(cv2.imread(str(wd / "images" / name)), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"v{i}_photo.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        for kind, pos in (("orig", c), ("novel", novel)):
            views.append({"id": f"v{i}_{kind}", "image": name, "s_m": round(float(s), 1),
                          "view": ",".join(f"{v:.4f}" for v in (*pos, *fwd, *up)), "fov": 90})
        print(f"v{i}: {name} s={s:.0f} m {'side' if want_side else 'forward'}")
    (out / "views.json").write_text(json.dumps(views, indent=1))
    print("->", out / "views.json")


if __name__ == "__main__":
    main()
