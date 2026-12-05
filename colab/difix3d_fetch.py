"""Difix3D+ step 2b: decode the repaired views from a Colab log (==IMG <id>_difix.jpg== ... ==END== blocks).

    .venv/Scripts/python.exe colab/difix3d_fetch.py --config config/test_360.yaml --log ~/.hive/colab/logs/<id>.log
    -> work/<corridor>/difix3d/fixed/<id>.jpg (then scripts/difix3d_collect.py)
"""
from __future__ import annotations

import argparse
import base64
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.common import work_dirs  # noqa: E402
from pipeline.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--tag", default="", help="round name: difix3d/<tag>/fixed")
    a = ap.parse_args()
    out = work_dirs(load_config(a.config)).root / "difix3d" / a.tag / "fixed"
    out.mkdir(parents=True, exist_ok=True)
    text = Path(a.log).expanduser().read_text(encoding="utf-8", errors="replace")
    n = 0
    for name, body in re.findall(r"==IMG (\S+)_difix\.jpg==\r?\n(.*?)==END==", text, re.S):
        data = "".join(line.strip() for line in body.splitlines() if not line.startswith("["))
        (out / f"{name}.jpg").write_bytes(base64.b64decode(data))
        n += 1
    print(f"{n} repaired views -> {out}")


if __name__ == "__main__":
    main()
