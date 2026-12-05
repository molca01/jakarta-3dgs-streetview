"""Difix3D+ step 1: poses the camera never drove, for renders that Difix repairs and training then uses.

Every --step metres along the path, it takes the real frame nearest to that point. For each of its rig
cameras in --cams, it shifts the camera one lane left and one lane right (--lane m, relative to travel)
and --up m higher, keeping the look direction. Output in work/<corridor>/difix3d/:
  novel.json  [{id, ref, view (ENU for bench.html setView), qvec, tvec (COLMAP world->cam)}]
  refs/<id>.jpg  the real photo as Difix's reference, own-car band blacked out (Difix copies it otherwise)

    .venv/Scripts/python.exe scripts/difix3d_views.py --config config/test_360.yaml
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

from pipeline.colmap_io import read_model_txt, rotmat2qvec  # noqa: E402
from pipeline.common import read_json, work_dirs  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.train_3dgs import ego_rows_fn  # noqa: E402

SIZE = 768


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", type=float, default=6.0)
    ap.add_argument("--cams", default="0,2,4,6", help="rig camera indices to use (all for regular footage)")
    ap.add_argument("--lane", type=float, default=2.5)
    ap.add_argument("--up", type=float, default=0.5)
    ap.add_argument("--tag", default="", help="round name: views go to difix3d/<tag>/ (progressive rounds)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    wd = work_dirs(cfg)
    model = read_model_txt(wd.colmap / "aligned")
    traj = read_json(wd.colmap / "trajectory_enu.json")
    pos = np.array([p["pos"] for p in traj])
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1))]
    meta = read_json(wd.images_meta)
    by_frame: dict[int, list[dict]] = {}
    for m in meta["images"]:
        by_frame.setdefault(m["frame_id"], []).append(m)
    want = {int(c) for c in a.cams.split(",")}
    by_name = {im.name: im for im in model.images.values()}
    ego_rows = ego_rows_fn(cfg, meta)
    out = wd.root / "difix3d"
    (out / "refs").mkdir(parents=True, exist_ok=True)
    (out / a.tag).mkdir(parents=True, exist_ok=True)

    views, used = [], set()
    for s_at in np.arange(a.step / 2, seg[-1], a.step):
        k = int(np.argmin(np.abs(seg - s_at)))
        if k in used:  # two stations can share their nearest frame where frames are sparse
            continue
        used.add(k)
        travel = pos[min(k + 1, len(pos) - 1)] - pos[max(k - 1, 0)]
        travel[2] = 0
        travel /= np.linalg.norm(travel) or 1
        left = np.array([-travel[1], travel[0], 0.0])
        for m in by_frame.get(traj[k]["frame_id"], []):
            if meta.get("rig") and m.get("cam") not in want:
                continue
            im = by_name.get(m["name"])
            if im is None:  # view not registered by SfM
                continue
            R = im.R
            c, fwd, up = im.center, R.T @ np.array([0, 0, 1.0]), -R.T @ np.array([0, 1.0, 0])
            photo = cv2.imread(str(wd.images / im.name))
            h, w = photo.shape[:2]
            photo[ego_rows(im.name, h, w):] = 0
            ref = out / "refs" / f"{Path(im.name).stem}.jpg"
            if not ref.exists():
                cv2.imwrite(str(ref), cv2.resize(photo, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
            for side, sign in (("L", 1.0), ("R", -1.0)):
                cn = c + sign * a.lane * left + np.array([0, 0, a.up])
                views.append({"id": f"{Path(im.name).stem}_{side}", "ref": ref.name, "s_m": round(float(seg[k]), 1),
                              "view": ",".join(f"{v:.4f}" for v in (*cn, *fwd, *up)),
                              "qvec": rotmat2qvec(R).tolist(), "tvec": (-R @ cn).tolist()})
    (out / a.tag / "novel.json").write_text(json.dumps(views, indent=1))
    print(f"{len(views)} novel views -> {out / a.tag / 'novel.json'}")


if __name__ == "__main__":
    main()
