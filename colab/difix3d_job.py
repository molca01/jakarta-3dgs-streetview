"""Difix3D+ step 2 on Colab: repair the novel-view renders of scripts/difix3d_views.py.

Local Difix needs more than an 8 GB laptop GPU (it spills into shared memory: ~50 min per image), so the
renders and their reference photos travel to one kept-alive Colab runtime in shards (Hive colab_run
takes scripts up to 500 kB and returns the log, not files):

    .venv/Scripts/python.exe colab/difix3d_job.py --config config/test_360.yaml [--every 2]
    -> work/colab/difix3d_<corridor>_data<N>.py, then work/colab/difix3d_<corridor>_run.py (same runtime)
    .venv/Scripts/python.exe colab/difix3d_fetch.py --config ... --log ~/.hive/colab/logs/<id>.log

--every N keeps every Nth path station (fewer views, fewer shards).
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from difix_job import JOB  # noqa: E402  (same runner: /content/difix_data/*.json -> ==IMG== blocks)
from pipeline.common import work_dirs  # noqa: E402
from pipeline.config import load_config  # noqa: E402

SHARD_B64 = 470_000


def b64(path: Path, size: int) -> str:
    im = cv2.resize(cv2.imread(str(path)), (size, size), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--size", type=int, default=512, help="px sent to Difix (and returned)")
    ap.add_argument("--tag", default="", help="round name: difix3d/<tag>/novel.json, renders difix/<tag>_<id>.png")
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = work_dirs(cfg).root
    views = json.loads((root / "difix3d" / a.tag / "novel.json").read_text())
    stations = sorted({v["s_m"] for v in views})
    keep = set(stations[::a.every])
    views = [v for v in views if v["s_m"] in keep]
    render = lambda v: root / "difix" / f"{a.tag or 'd3r'}_{v['id']}.png"
    views = [v for v in views if render(v).exists()]

    cdir = ROOT / "work" / "colab"
    cdir.mkdir(parents=True, exist_ok=True)
    for old in cdir.glob(f"difix3d_{cfg['corridor_id']}_data*.py"):
        old.unlink()
    shards, cur, size, sent = [], {"photos": {}, "items": []}, 0, set()
    for v in views:
        add = [] if v["ref"] in sent else [("photo", v["ref"], b64(root / "difix3d" / "refs" / v["ref"], a.size))]
        add.append(("item", v["id"], b64(render(v), a.size)))
        n = sum(len(x[2]) for x in add)
        if size + n > SHARD_B64 and size:
            shards.append(cur)
            cur, size = {"photos": {}, "items": []}, 0
        for kind, key, data in add:
            if kind == "photo":
                cur["photos"][key] = data
                sent.add(key)
            else:
                cur["items"].append({"id": key, "photo": v["ref"], "render": data})
        size += n
    shards.append(cur)
    for i, sh in enumerate(shards):
        p = cdir / f"difix3d_{cfg['corridor_id']}_data{i:02d}.py"
        p.write_text(f"import json, os\nos.makedirs(\"/content/difix_data\", exist_ok=True)\n"
                     f"json.dump({json.dumps(sh)}, open(\"/content/difix_data/{i:02d}.json\", \"w\"))\n"
                     f"print(\"shard {i}\", flush=True)\n", encoding="utf-8")
    run = cdir / f"difix3d_{cfg['corridor_id']}_run.py"
    run.write_text(JOB, encoding="utf-8")
    biggest = max(p.stat().st_size for p in cdir.glob(f"difix3d_{cfg['corridor_id']}_data*.py"))
    print(f"{len(views)} views, {len(sent)} reference photos, {len(shards)} shards (max {biggest / 1e3:.0f} kB) -> {cdir}")


if __name__ == "__main__":
    main()
