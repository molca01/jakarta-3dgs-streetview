# Training on Google Colab (gsplat)

gsplat needs a CUDA toolchain to compile its kernels. This Windows box doesn't have one, so local
training uses Brush (`training.backend: brush`), and the gsplat trainer
(`pipeline/trainers/gsplat_trainer.py`: MCMC densification, masks, per-image appearance) runs on Colab.

The repo has no git remote, so a job is a **single self-contained .py**. It embeds the
`pipeline` package, plus the chunk dataset when one is given.

## 1. GPU self-check (no footage leaves the PC)

Verified 2026-12-03: Colab T4, torch 2.14.1+cu130, gsplat 1.5.3 (from PyPI, JIT build 15 min).
Held-out PSNR was 26.6 dB, and the whole run took 16.7 min.

```bash
python colab/build_job.py --synthetic          # -> work/colab/gsplat_synthetic.py (~0.1 MB)
```

Run it in a Colab GPU runtime: paste it into a cell, or use Hive's `colab_run` (kind=script). It renders a known
street-like scene with gsplat, trains on it, and fails unless held-out PSNR is ≥ 22 dB.

## 2. Real chunks

```bash
# after georeference has run:
python -m pipeline.cli colab-prep --config config/test_regular.yaml
#   -> work/<id>/train/chunk_NNN/data   (images, masks/<stem>.png, sparse/0 TXT in ENU metres)
#   -> work/colab/gsplat_<id>_chunk_NNN.py  (dataset embedded; Track A chunk ≈ 50 MB)
```

For big chunks, upload the zipped `data/` folder somewhere Colab can read, then use
`--data-url https://...` so the job downloads it instead of embedding it.

Each job writes `outputs/point_cloud.ply` and `outputs/result.json` (PSNR, splat count, minutes).

## 3. Bring results back

Getting `outputs/` off Colab: in a notebook, use `from google.colab import files; files.download(...)`
or mount Drive and copy. Hive's `colab_run` (as of 2026-12-03) streams the log but does **not**
return files, so it works for the self-check but not yet for real chunks.

```
work/colab/results/<corridor_id>/chunk_000.ply    <- outputs/point_cloud.ply
work/colab/results/<corridor_id>/chunk_000.json   <- outputs/result.json   (optional, carries PSNR)
```

Then set `training.backend: import` (with `training.import_dir` defaulting to
`work/colab/results/{corridor_id}`) and run:

```bash
python -m pipeline.cli run --config config/test_regular.yaml --from train_3dgs
```

This crops each chunk to its core span, then exports 3D Tiles and the manifest.

Notes:
- If gsplat has no prebuilt wheel for Colab's torch/CUDA, it is installed from PyPI and
  JIT-compiled on first use. That takes about 10–15 min on a T4 and is quicker on L4/A100.
- Training runs in a child process that prints plain ASCII, because gsplat's build progress
  widgets crash some notebook front-ends and CLIs.
