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
- **Dynamic Configuration & Hostname Switching**: `behavior_pipeline/core/config.py` uses `DynamicConfigManager` to detect the hostname and auto-switch root paths (e.g., between WSL and HPC). It also intelligently arbitrates hardware (scaling FFmpeg workers via CPU count, and LP batch sizes via PyTorch GPU count).
- **State Management**: `pipeline_state.json` now uses `fasteners.InterProcessLock` for process-safe atomic progress tracking.
- **Single & Multiview Scaffolding**: Lightning Pose project generation now builds both single-view (`LP_{cam}`) and unified multiview (`LP_Multiview`) directories with auto-configured PCA and temporal loss parameters.
- **Pytest Automation Suite**: We replaced manual smoke tests with `tests/` leveraging `unittest.mock.patch` to securely test validation (`ffprobe` interceptions), host fallbacks, and state locking locally.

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

## Recent Architectural Fixes & Refactoring (Phase 1-4)

1. **Hardware Decoder Bug (NVDEC)**: Fixed an issue where `yuvj420p` encoding crashed the NVDEC decoder by implementing robust standard re-encoding fallback paths.
2. **Lightning Pose Checkpoints**: Integrated safe cross-platform checkpoint resumption prompting directly into the `train` command.
3. **State Corruptions**: Added strict atomic file-locking via `fasteners` to ensure `pipeline_state.json` doesn't corrupt when accessed by multiple workers/processes.
4. **Environment Conflicts**: Built `setup_envs.py` to automatically detect and provision conflict-free Conda and pip environments.
5. **Auto-Switching Hostnames**: Handled cross-environment path mapping via `socket.gethostname()` in the new `DynamicConfigManager`.
6. **Pytest Integration**: Integrated `pytest` tests mocking `ffprobe` to ensure `validate_trial_sync` handles frame discrepancies perfectly without touching disk data.
7. **Temporal Drift Validation**: Enhanced ingest fail-fast validation by parsing `times.txt` to strictly catch any consecutive frame time drifts exceeding 2.0ms.
8. **Interactive Annotator Prompt**: Added an interactive prompt during the ingest phase to dynamically inject the user's name as the `scorer` in the generated configs.
9. **Subprocess Environment Stripping Fix**: Fixed dynamic linking during GPU training by correctly extracting and prepending Conda `bin/` and `lib/` paths to `os.environ["PATH"]` and `LD_LIBRARY_PATH`.
10. **DLC CLI Isolation**: Added explicit `dlc-setup` and `dlc-label` subcommands to the `behavior-pipeline` CLI with warnings to prevent accidental GUI execution on headless compute nodes.
11. **Repository Modularization**: Migrated the loose pipeline engine into a structured `src/behavior_pipeline/` package. Segregated all utility and test scripts into `archive/`, `tests/`, and `scripts/` based on a full AST-driven codebase audit.
12. **Targeted Clutter Purge**: Systematically purged orphaned configuration backups, random test outputs, and stale logs from the repository root, while explicitly preserving all active datasets and project folders.
