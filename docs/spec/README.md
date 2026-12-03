# Jakarta 3D Map-to-StreetView (Video-to-3DGS) Engineering Specification

This package is a complete architectural specification, implementation plan, schema contract, and starter scaffold for building an end-to-end **Video-to-3D Gaussian Splatting (3DGS)** pipeline integrated seamlessly into a **3D Web Map** (Google Photorealistic 3D Tiles).

## Project Goal
Transform standard driving video (regular perspective and 360° equirectangular) captured in Jakarta into georeferenced, explorable 3DGS street corridors that load natively inside a 3D globe/map and transition smoothly from aerial city view to street-level "3D Street View" drive-around.

## Test Strategy (A/B Benchmark)
We have two distinct Jakarta driving videos in different locations:
1. **Track A (`jakarta_regular`)**: Standard perspective driving footage. Used first to validate the end-to-end pipeline rapidly with minimal preprocessing.
2. **Track B (`jakarta_360`)**: 360° equirectangular driving footage. Sliced into a virtual multi-camera rig for full 360° street-level exploration without blind spots.

## Package Contents
```text
jakarta-3dgs-streetview-spec/
├── README.md                              # Project overview & quick navigation
├── AGENT_INSTRUCTIONS.md                  # Execution rules & verification gates for engineering agents
├── docs/
│   ├── 01_SYSTEM_ARCHITECTURE.md          # End-to-end architecture, coordinate math, rendering stack ADR
│   ├── 02_DATA_PIPELINE_SPEC.md           # Ingestion, 360 slicing, AI masking, COLMAP, GPS align, 3DGS training
│   ├── 03_WEB_VIEWER_SPEC.md              # 3D Map + 3DGS viewer, clipping polygons, transition state machine
│   └── 04_IMPLEMENTATION_PLAN.md          # Phased milestones, acceptance criteria, A/B rubric, risk matrix
├── config/
│   ├── test_regular.yaml                  # Ready-to-run config for Track A (regular video)
│   └── test_360.yaml                      # Ready-to-run config for Track B (360 video)
├── schemas/
│   ├── pipeline_config.schema.json        # Validation schema for pipeline YAML configs
│   └── corridor_manifest.schema.json      # Data contract between Python pipeline and Web Viewer
└── scaffold/
    ├── pipeline/
    │   ├── pipeline_cli.py                # CLI orchestrator skeleton
    │   ├── extract_frames.py              # Sharpness-filtered frame extraction interface
    │   ├── slice_360.py                   # Equirectangular-to-perspective rig slicer interface
    │   └── generate_masks.py              # Dynamic object/sky/ego-car masking interface
    └── viewer/
        └── src/
            └── transition_controller.ts   # Altitude/corridor transition & clipping state machine
```

## Quick Start for Engineering Agents
1. Read `AGENT_INSTRUCTIONS.md` first.
2. Review `docs/01_SYSTEM_ARCHITECTURE.md` and `schemas/corridor_manifest.schema.json`.
3. Implement **Phase 1 & Phase 2** against `config/test_regular.yaml` (15–30s test clip) before enabling 360° rig slicing (`config/test_360.yaml`).
