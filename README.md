# Multicam 3D Animal Behavior Tracking Pipeline

A professional, **OS-agnostic**, discovery-driven Python package CLI toolset that takes raw multi-camera recordings through a complete 3D pose-estimation workflow:

> **Batch Ingestion → Preflight Sync → DeepLabCut → Lightning Pose → EKS → Anipose**

No hardcoded paths. The pipeline dynamically generates configurations and arbitrates hardware scaling for you. Switching video quality, adding cameras, or moving to HPC is handled seamlessly by the CLI.

---

## Repository Layout

```
Behavior_Pipeline_Multicam/
├── pyproject.toml          ← Package configuration and dependencies
├── setup_envs.py           ← Interactive Conda/pip environment setup script
├── config_template.yml     ← Template for dynamic configuration generation
├── README.md               ← This file
├── HANDOUT.md              ← Session state and checklist
├── src/
│   └── behavior_pipeline/
│       ├── cli.py          ← Main CLI entrypoint (`behavior-pipeline`)
│       ├── core/
│       │   ├── ingest.py   ← Auto-crawler & ffprobe sync validator
│       │   ├── config.py   ← Dynamic config & hardware (GPU/CPU) arbitration
│       │   ├── state.py    ← Atomic file-locking state management
│       │   └── env_utils.py← Subprocess routing based on mapped environments
│       └── utils/
│           └── log_utils.py
├── tests/                  ← Pytest automated unit tests
├── scripts/                ← Evaluation and plotting utilities
├── projects/               ← DLC + LP project directories
└── pose-3d/                ← Triangulated 3D output
```

---

## Installation & Setup

1. **Install the CLI package:**
   Run this in the repository root to make the `behavior-pipeline` command available system-wide:
   ```bash
   pip install -e .[dev]
   ```

2. **Map Conda Environments:**
   Run the interactive setup script to map your existing Conda environments (DeepLabCut, Lightning Pose, Anipose) or create fresh ones automatically to resolve package conflicts:
   ```bash
   python setup_envs.py
   ```
   *This saves the mapping to `src/behavior_pipeline/utils/env_registry.json`. The CLI uses this to launch isolated subprocesses without you needing to manually run `conda activate`.*

---

## Core CLI Usage

All commands run via the unified CLI `behavior-pipeline`. 

### Phase 1: Ingestion & Validation
Crawl the raw video dropzone and safely symlink the structured folder hierarchy. The `ffprobe` fail-fast validator ensures frame-counts match the timestamps.
```bash
behavior-pipeline ingest --dropzone /path/to/raw --output /path/to/structured
```

### Phase 2: Training & Prediction
Run Lightning Pose training. The CLI will automatically ask if you want to resume from a checkpoint or start fresh.
```bash
behavior-pipeline train --project LP_SideCam
```
*To bypass the interactive prompt and force a fresh restart, pass `--force`.*

---

## Testing & Hardware Arbitration

The pipeline intelligently scales to your hardware:
- **FFmpeg Workers**: Automatically scales to 75% of your available CPU cores.
- **Lightning Pose Batch Size**: Automatically adjusted based on the number of GPUs detected via `nvidia-smi` (safe cross-platform querying).

Run the automated `pytest` suite to verify hardware scaling, fail-fast validation, and state locks:
```bash
pytest tests/
```

---

## Post-Pipeline Evaluation & Plotting

The `scripts/` directory contains tools for analyzing pipeline performance and creating visualizations after the 3D phase is complete:

- **3D Animations**: Use `python scripts/plot_3d_trajectory.py` to animate the triangulated `.csv` outputs.
- **Static 3D Plots**: `python scripts/plot_static_gradient.py` generates diagnostic static gradient plots.
- **Video Overlays**: `python scripts/overlay_quality_markers.py` projects quality sets onto reference videos.
- **Compression Analysis**: `python scripts/evaluate_compression_error.py` evaluates the Euclidean pixel error.
