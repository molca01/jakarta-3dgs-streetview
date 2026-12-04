"""Build viewer/public/bench/<name>.sog for the PlayCanvas benchmark page (viewer/bench.html).

Applies the same prune + SH degree as export_manifest, so PlayCanvas draws exactly the splats Cesium
draws, then merges the chunks with PlayCanvas splat-transform (installed in viewer/node_modules).

    .venv/Scripts/python.exe scripts/bench_sog.py --config config/test_360.yaml --name trackB
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.common import read_json  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.splats import prune, read_ply, write_ply  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ex = cfg["export"]
    train = ROOT / "work" / cfg["corridor_id"] / "train"
    tmp = ROOT / "work" / "bench"
    tmp.mkdir(parents=True, exist_ok=True)
    plys = []
    for ch in read_json(train / "chunks.json")["chunks"]:
        sp = read_ply(train / ch["chunk_id"] / "core.ply")
        sp = prune(sp, float(ex["prune_min_opacity"]), float(ex["prune_max_scale_m"])).with_sh_degree(int(ex["export_sh_degree"]))
        out = tmp / f"{cfg['corridor_id']}_{ch['chunk_id']}.ply"
        write_ply(sp, out)
        plys.append(str(out))
        print(ch["chunk_id"], len(sp))
    dst = ROOT / "viewer" / "public" / "bench" / f"{a.name}.sog"
    dst.parent.mkdir(parents=True, exist_ok=True)
    npx = shutil.which("npx") or "npx"
    subprocess.run([npx, "--prefix", str(ROOT / "viewer"), "splat-transform", "-w", "--no-tty", *plys, str(dst)], check=True)
    print("->", dst)


if __name__ == "__main__":
    main()
