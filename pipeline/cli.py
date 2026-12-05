"""
CLI orchestrator.

    python -m pipeline.cli run --config config/test_regular.yaml [--force] [--from STAGE] [--stop-after STAGE]
    python -m pipeline.cli status --config config/test_regular.yaml
    python -m pipeline.cli demo            # synthetic corridor for viewer development
    python -m pipeline.cli benchmark --configs config/test_regular.yaml config/test_360.yaml

Each stage writes work/<corridor>/.done_<stage> holding its cache key; a stage
re-runs when its key changes (its config section or any earlier stage's changed),
when an earlier stage re-ran, or with --force / --from.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .common import WorkDirs, log, work_dirs
from .config import load_config, stage_hashes

STAGES = ["extract_frames", "slice_360", "generate_masks", "run_colmap", "georeference", "train_3dgs",
          "export_manifest"]


def _dispatch(stage: str, cfg: dict, wd: WorkDirs):
    if stage == "extract_frames":
        from .extract_frames import extract_frames
        return extract_frames(cfg, wd)
    if stage == "slice_360":
        from .slice_360 import prepare_images
        return prepare_images(cfg, wd)
    if stage == "generate_masks":
        from .generate_masks import generate_masks
        return generate_masks(cfg, wd)
    if stage == "run_colmap":
        from .run_colmap import run_sfm
        return run_sfm(cfg, wd)
    if stage == "georeference":
        from .run_colmap import georeference
        return georeference(cfg, wd)
    if stage == "train_3dgs":
        from .train_3dgs import train_3dgs
        return train_3dgs(cfg, wd)
    if stage == "export_manifest":
        from .export_manifest import export_manifest
        return export_manifest(cfg, wd)
    raise ValueError(stage)


def _marker(wd: WorkDirs, stage: str) -> Path:
    return wd.root / f".done_{stage}"


def stage_status(cfg: dict, wd: WorkDirs) -> dict[str, bool]:
    keys = stage_hashes(cfg)
    out, upstream_ok = {}, True
    for s in STAGES:
        m = _marker(wd, s)
        ok = upstream_ok and m.exists() and m.read_text(encoding="utf-8").strip() == keys[s]
        out[s] = ok
        upstream_ok = ok
    return out


def run_pipeline(config_path: Path, force: bool = False, start_from: str | None = None,
                 stop_after: str | None = None, work_base: Path | None = None) -> None:
    cfg = load_config(config_path)
    wd = work_dirs(cfg, work_base)
    wd.root.mkdir(parents=True, exist_ok=True)
    keys = stage_hashes(cfg)
    status = stage_status(cfg, wd)
    log("pipeline", f"corridor={cfg['corridor_id']} work={wd.root}")
    rerun_rest = force
    for stage in STAGES:
        if stage == start_from:
            rerun_rest = True
        if status[stage] and not rerun_rest:
            log("pipeline", f"{stage}: cached")
        else:
            rerun_rest = True  # everything downstream of a re-run stage is stale
            _marker(wd, stage).unlink(missing_ok=True)
            log("pipeline", f"{stage}: running")
            t0 = time.time()
            _dispatch(stage, cfg, wd)
            _marker(wd, stage).write_text(keys[stage], encoding="utf-8")
            log("pipeline", f"{stage}: done in {time.time() - t0:.1f}s")
        if stage == stop_after:
            log("pipeline", f"stopped after {stage}")
            return


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pipeline", description="Jakarta video-to-3DGS street corridor pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--force", action="store_true", help="re-run every stage")
    r.add_argument("--from", dest="start_from", choices=STAGES, help="re-run from this stage on")
    r.add_argument("--stop-after", choices=STAGES)
    s = sub.add_parser("status")
    s.add_argument("--config", type=Path, required=True)
    d = sub.add_parser("demo", help="write a synthetic corridor into viewer/public/corridors")
    d.add_argument("--out", type=Path, default=None)
    o = sub.add_parser("overlays", help="fetch OSM road/signal and building overlays for an exported corridor")
    o.add_argument("--corridor-dir", type=Path, required=True)
    o.add_argument("--only", choices=["roads", "buildings"], default=None)
    c = sub.add_parser("colab-prep", help="build chunk datasets + one Colab gsplat job per chunk")
    c.add_argument("--config", type=Path, required=True)
    c.add_argument("--data-url", default="", help="URL of the chunk zip instead of embedding it (one chunk only)")
    pb = sub.add_parser("publish", help="publish an exported corridor into the tile store (index + per-chunk catalog)")
    pb.add_argument("--corridor-dir", type=Path, required=True)
    pb.add_argument("--store", type=Path, required=True, help="tile store root (a local folder mirrored to the CDN)")
    pb.add_argument("--capture-id", default=None, help="default: <capture date>_<corridor id>")
    pb.add_argument("--captured", default=None, help="capture date YYYY-MM-DD (default: the manifest's)")
    pb.add_argument("--licence", default="internal")
    b = sub.add_parser("benchmark", help="write reports/ab_benchmark.md")
    b.add_argument("--configs", type=Path, nargs="+", required=True)
    b.add_argument("--out", type=Path, default=Path("reports/ab_benchmark.md"))
    args = p.parse_args(argv)

    if args.cmd == "run":
        run_pipeline(args.config, args.force, args.start_from, args.stop_after)
    elif args.cmd == "status":
        cfg = load_config(args.config)
        for stage, ok in stage_status(cfg, work_dirs(cfg)).items():
            print(f"{'done ' if ok else 'stale'}  {stage}")
    elif args.cmd == "demo":
        from .demo import write_demo_corridor
        write_demo_corridor(args.out)
    elif args.cmd == "overlays":
        from .overlays import write_building_overlay, write_road_overlay
        if args.only in (None, "roads"):
            write_road_overlay(args.corridor_dir)
        if args.only in (None, "buildings"):
            write_building_overlay(args.corridor_dir)
    elif args.cmd == "publish":
        from .publish import publish_corridor
        print(publish_corridor(args.corridor_dir, args.store, args.capture_id, args.captured, args.licence))
    elif args.cmd == "colab-prep":
        import importlib.util
        from .config import REPO_ROOT
        from .train_3dgs import prepare_chunks
        cfg = load_config(args.config)
        spec = importlib.util.spec_from_file_location("build_job", REPO_ROOT / "colab" / "build_job.py")
        bj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bj)
        t = cfg["training"]
        for data in prepare_chunks(cfg, work_dirs(cfg)):
            out = REPO_ROOT / "work" / "colab" / f"gsplat_{cfg['corridor_id']}_{data.parent.name}.py"
            bj.build("dataset", out, int(t["iterations"]), int(t["max_gaussians_per_chunk"]), data, args.data_url)
        print(f"Run each job on Colab, save outputs/point_cloud.ply as "
              f"{t['import_dir'].format(corridor_id=cfg['corridor_id'])}/<chunk_id>.ply (and result.json as "
              f"<chunk_id>.json), set training.backend: import, then: pipeline.cli run --config {args.config} --from train_3dgs")
    elif args.cmd == "benchmark":
        from .benchmark import write_report
        write_report(args.configs, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
