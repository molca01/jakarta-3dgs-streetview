"""Decode the ==IMG name== ... ==END== blocks of a Difix job log into images, then build the comparison sheet.

    .venv/Scripts/python.exe colab/difix_fetch.py --log work/colab/difix_log.txt --dir work/jakarta_360_test/difix

Sheet rows: real photo | splat render at the real pose | Difix on it | render one lane over (never driven) |
Difix on it | where Difix changed the picture (red = pixels it invented or replaced).
"""
from __future__ import annotations

import argparse
import base64
import re
from pathlib import Path

import cv2
import numpy as np

S = 384


def decode(log: str, out: Path) -> list[str]:
    names = []
    for name, body in re.findall(r"==IMG (\S+)==\s*(.*?)==END==", log, re.S):
        data = base64.b64decode("".join(l.strip() for l in body.splitlines() if re.fullmatch(r"[A-Za-z0-9+/=]+", l.strip())))
        (out / name).write_bytes(data)
        names.append(name)
    return names


def change_map(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Red where Difix moved a pixel by more than ~12% (blurred so fine noise is ignored), over a grey copy."""
    d = cv2.GaussianBlur(np.abs(after.astype(np.float32) - before.astype(np.float32)).mean(2), (0, 0), 3)
    m = d > 30
    grey = cv2.cvtColor(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    grey[m] = (0.4 * grey[m] + 0.6 * np.array([40, 40, 230])).astype(np.uint8)
    cv2.putText(grey, f"{m.mean() * 100:.0f}% changed", (8, S - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return grey


def sheet(d: Path) -> Path:
    load = lambda p: cv2.resize(cv2.imread(str(p)), (S, S), interpolation=cv2.INTER_AREA)
    heads = ["real photo", "render, real pose", "Difix", "render, 3 m over + 1 m up", "Difix (GENERATED)", "changed by Difix"]
    rows = []
    for v in sorted({p.name.split("_")[0] for p in d.glob("v*_photo.jpg")}):
        o_r, n_r = load(d / f"{v}_orig_render.png"), load(d / f"{v}_novel_render.png")
        o_f, n_f = load(d / f"{v}_orig_difix.jpg"), load(d / f"{v}_novel_difix.jpg")
        rows.append(np.hstack([load(d / f"{v}_photo.jpg"), o_r, o_f, n_r, n_f, change_map(n_r, n_f)]))
    head = np.full((36, S * len(heads), 3), 255, np.uint8)
    for i, h in enumerate(heads):
        cv2.putText(head, h, (i * S + 8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0) if "GEN" not in h else (0, 0, 200), 2)
    out = d / "difix_sheet.jpg"
    cv2.imwrite(str(out), np.vstack([head, *rows]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    print(len(decode(Path(a.log).read_text(encoding="utf-8", errors="replace"), d)), "images decoded")
    print(sheet(d))


if __name__ == "__main__":
    main()
