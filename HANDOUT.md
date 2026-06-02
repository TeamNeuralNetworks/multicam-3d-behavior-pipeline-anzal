# Behavior Pipeline Multicam — Session Handout (v4)

**Multicam 3-D animal-behavior tracking pipeline.**  
A modular, OS-agnostic, discovery-driven Python package CLI toolset that takes raw multi-camera AVI recordings through every stage of a 3-D pose-estimation workflow.

All pipeline stages are now driven by dynamic configuration generation and run via the new unified CLI: **`behavior-pipeline`**.

No hardcoded paths anywhere.

---

## Architecture Update (2026-06-02)

The pipeline has been heavily refactored from loose scripts into an installable CLI. 

- **Installation**: Run `pip install -e .[dev]` to install the `behavior-pipeline` tool.
- **Environment Routing**: Run `python setup_envs.py` to map or create isolated DeepLabCut, Lightning Pose, and Anipose environments. This replaces the need to manually `conda activate` for different steps.
- **Fail-Fast Ingestion**: The `behavior-pipeline ingest` command now validates frame counts using `ffprobe` prior to structuring datasets via symlinks.
- **Dynamic Configuration**: `behavior_pipeline/core/config.py` intelligently arbitrates hardware (scaling FFmpeg workers to CPU count, and LP batch sizes to available GPUs).
- **State Management**: `pipeline_state.json` now uses `fasteners.InterProcessLock` for process-safe granular progress tracking.

---

## Current Run — Session State

### Video Sets

| Key | CRF | GOP | Description | Converted |
|---|---|---|---|---|
| `cfr_15_GOP_30` | 15 | 30 | Primary training set | ✅ 16 MP4s (4 cams × 4 trials) |
| `cfr_17_GOP_30` | 17 | 30 | Alt training set (smaller files) | ✅ 16 MP4s |
| `cfr_15_4exp` | 15 | 1 | All-keyframe archive | ✅ 16 MP4s |
| `test_raw` | 0 | 1 | Lossless ingest reference | ✅ 16 MP4s |

All 80 videos verified: **1440×1080 @ 230 fps CFR, no VFR**.

---

### Pipelines Steps

Use the `behavior-pipeline` command to progress through the pipeline:

| Step | CLI Command | Status |
|---|---|---|
| ingest | `behavior-pipeline ingest --dropzone <in> --output <out>` | ✅ Done |
| preflight | (Auto-handled during ingest) | ✅ Done |
| train | `behavior-pipeline train --project LP_SideCam` | ✅ Done |

*(The CLI now interactively prompts you to resume checkpoints or restart from scratch if training is interrupted).*

---

## Scripts Directory Audit

The `scripts/` directory contains evaluation tools and plotting utilities for post-3D analysis.

### Core Evaluation & Plotting
| Script | Purpose | Status |
|---|---|---|
| `evaluate_compression_error.py` | Computes Euclidean pixel error between compression sets and a baseline. | Active |
| `overlay_quality_markers.py` | Overlays visual markers representing pose quality/confidence on videos. | Active |
| `plot_3d_trajectory.py` / `_parallel.py` | 3D trajectory plotting utilities for Anipose outputs. | Active |
| `plot_static_gradient.py` | Generates static diagnostic gradient plots. | Active |

---

## Recent Bug Fixes & Refactoring

1. **Hardware Decoder Bug (NVDEC)**: Fixed an issue where `yuvj420p` encoding crashed the NVDEC decoder by implementing robust standard re-encoding fallback paths.
2. **Lightning Pose Checkpoints**: Integrated safe cross-platform checkpoint resumption prompting directly into the `train` command.
3. **State Corruptions**: Added strict atomic file-locking via `fasteners` to ensure `pipeline_state.json` doesn't corrupt when accessed by multiple workers/processes.
4. **Environment Conflicts**: Built `setup_envs.py` to automatically detect and provision conflict-free Conda and pip environments.
