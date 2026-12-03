"""
Build a self-contained Colab job (one .py) that trains with gsplat.

    python colab/build_job.py --synthetic                      # GPU self-check, no footage leaves this PC
    python colab/build_job.py --chunk work/<id>/train/chunk_000/data            # embed the dataset (<~60 MB)
    python colab/build_job.py --chunk ... --data-url https://.../chunk.zip      # or download it on Colab

Writes work/colab/<name>.py. Run it in Colab (any GPU runtime) or via Hive's colab_run,
then drop outputs/point_cloud.ply into work/<id>/train/<chunk>/ and run
`python -m pipeline.cli run --config ... --from export_manifest` after crop (see colab/README.md).
"""
from __future__ import annotations

import argparse
import base64
import io
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pipeline_tgz() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted((ROOT / "pipeline").rglob("*.py")):
            tar.add(p, arcname=p.relative_to(ROOT).as_posix())
    return buf.getvalue()


def dataset_zip(data: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:  # JPG/PNG are already compressed
        for p in sorted(data.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(data).as_posix())
    return buf.getvalue()


def build(mode: str, out: Path, iterations: int, max_gaussians: int, chunk: Path | None = None,
          data_url: str = "") -> Path:
    s = (ROOT / "colab" / "job_template.py").read_text(encoding="utf-8")
    ds = base64.b64encode(dataset_zip(chunk)).decode() if (chunk and not data_url) else ""
    for k, v in {"__MODE__": mode, "__ITERATIONS__": str(iterations), "__MAX_GAUSSIANS__": str(max_gaussians),
                 "__DATA_URL__": data_url, "__PIPELINE_TGZ_B64__": base64.b64encode(pipeline_tgz()).decode(),
                 "__DATASET_ZIP_B64__": ds}.items():
        s = s.replace(k, v)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(s, encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic", action="store_true")
    g.add_argument("--chunk", type=Path, help="train/<chunk>/data dir built by the train_3dgs stage")
    ap.add_argument("--data-url", default="", help="download the dataset zip on Colab instead of embedding it")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--max-gaussians", type=int, default=1_500_000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.synthetic:
        build("synthetic", a.out or ROOT / "work/colab/gsplat_synthetic.py", a.iterations or 3000, 300_000)
    else:
        name = f"gsplat_{a.chunk.parent.parent.parent.name}_{a.chunk.parent.name}"
        build("dataset", a.out or ROOT / f"work/colab/{name}.py", a.iterations or 15000, a.max_gaussians,
              a.chunk, a.data_url)


if __name__ == "__main__":
    main()
