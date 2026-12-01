# Operational Runbook: Daily Multi-Camera Tracking Routine

This guide outlines the standard operational procedure for processing newly acquired experimental recordings from raw video capture (`.avi`, `.mp4`, `.mkv`, `.mov`) through calibrated 3D kinematic coordinates, covering both the browser control plane (`behavior-pipeline ui`) and command-line execution across local workstations and HPC clusters.

> **Browser Control Plane:** Every workflow below (rig setup, virtual-camera mirror cropping, video ingestion, `sync.mode` verification, synchronized multi-camera labeling, local or Slurm HPC training and quota-aware batch tracking, camera calibration, 3D triangulation, static report inspection, and `avialsync` export) is organized chronologically across the 8-step top navigation bar (`1. Rig` through `8. Export`) plus the `System` environment sheet in `behavior-pipeline ui --config /data/experiment_root/config.yml --open-browser`. Interactive 2D/3D video-trajectory playback is delegated to [`TeamNeuralNetworks/avialsync`](https://github.com/TeamNeuralNetworks/avialsync) via the exported `<analysis_root>/tracking_export/` directory.

---

## 1. Phase 1: Local Data Ingestion and Synchronization Check

At the conclusion of an experimental session, raw `.avi` files and Bonsai/Spinnaker `*-relative times.txt` timestamp logs reside in a date-structured dropzone (`<dropzone>/YYYY-MM-DD/<experiment>/<trial>/`).

Execute ingestion on the local workstation:

```bash
conda activate behavior-pipeline

# Single recording directory:
behavior-pipeline ingest \
  --dropzone /media/lab/Raw_Data_Session \
  --output   /data/experiment_root

# Or consolidate multiple recording directories into one run:
behavior-pipeline ingest \
  --dropzone /media/lab/Raw_Day1 /media/lab/Raw_Day2 \
  --output   /data/experiment_root
```

### Underlying Mechanics
1. Scans every `--dropzone` directory for `YYYY-MM-DD/<experiment>/<trial>/*.avi` files.
2. Creates `/data/experiment_root/run_YYYYMMDD_HHMMSS/` and transcodes each stream to all-keyframe H.264 `.mp4` (`CRF 15`, `GOP 1`, `yuv420p`) while repairing dropped hardware frames via `--smart-sync`.
3. Bootstraps or updates `/data/experiment_root/config.yml`, registers the new folder under `paths.analysis_roots`, sets `paths.active_analysis_root`, writes `.ingest_complete`, and automatically runs `step preflight` to verify `<= 2 ms` inter-camera synchronization.

> **External Pre-Converted MP4s:** If `.mp4` recordings were received pre-converted without running `ingest`, execute `behavior-pipeline step adopt --analysis-root <run_folder>` followed by `behavior-pipeline step preflight`.

### Optional Quality Check (New Rig or Changed CRF Only)
```bash
behavior-pipeline ssim-audit \
  --raw       /media/lab/Raw_Data_Session \
  --converted /data/experiment_root/run_YYYYMMDD_HHMMSS \
  --workers   2
```
Verify that `SSIM >= 0.98` in `run_YYYYMMDD_HHMMSS/outputs/ssim_report.csv`.

---

## 2. Phase 2 & 3: Inference, Smoothing, and 3D Reconstruction

Choose **Option A** (local GPU workstation) or **Option B** (remote HPC cluster with scratch-quota management).

### Option A: Single GPU Workstation Execution

```bash
cd /data/experiment_root

# 1. Predict 2D coordinates across ensemble slots and apply Paninski Lab EKS smoothing
behavior-pipeline step predict --model-tag default --model-dir /data/experiment_root/outputs
behavior-pipeline step eks

# 2. Convert smoothed 2D poses to Anipose HDF5 (applies MirrorSideCam crop/flip math)
behavior-pipeline step eks2anipose

# 3. Triangulate 3D coordinates using existing calibration and render static 3-view plots
behavior-pipeline step triangulate --calibration-dir /data/experiment_root/calibration
behavior-pipeline step visualize-3d --static-only

# Optional: render 2D diagnostic overlay videos or full 3D animated MP4s
behavior-pipeline step label-videos
behavior-pipeline step visualize-3d
```

Note that `--model-tag`, `--model-dir`, and `--calibration-dir` are persisted into `config.yml` on first use and can be omitted on subsequent days.

### Option B: Split Local Workstation + HPC Cluster Execution

When GPU inference runs on an HPC cluster with bounded storage quotas, transfer only untracked trials in manageable chunks:

```bash
# 1. Local WSL: Push untracked trials up to a disk budget (or --per-group N per experiment)
./scripts/sync_new_trials_to_hpc.sh --tag default_sv --budget-gb 150

# 2. HPC Cluster (compute job): Run GPU prediction, EKS smoothing, H5 conversion, and 3D triangulation
cd /path/on/hpc/experiment_root
behavior-pipeline step predict
behavior-pipeline step eks
behavior-pipeline step eks2anipose
behavior-pipeline step triangulate

# 3. Local WSL: Pull predictions, EKS CSVs, pose-2d H5s, and pose-3d CSVs back locally
./scripts/sync_from_hpc.sh

# 4. HPC Cluster: Inspect dry-run list, then delete raw videos ONLY for trials with verified pose-3d CSVs
./scripts/cleanup_hpc_videos.sh --tag default_sv
./scripts/cleanup_hpc_videos.sh --tag default_sv --yes

# 5. Local WSL: Screen 3D trajectories across all newly tracked trials
cd /data/experiment_root
behavior-pipeline step visualize-3d --static-only
```

Repeat steps 1-4 until `sync_new_trials_to_hpc.sh` reports zero untracked trials remaining. To assemble a clean directory containing only ensemble-level 2D/EKS and 3D CSVs for downstream analysis, run `python scripts/export_tracking_csvs.py` (after setting `ANALYSIS_ROOT` in the script).

---

## 3. Active Learning When Tracking Degrades on Novel Subjects

If static 3D plots (`outputs/3D_trajectory/static_plots/`) or diagnostic overlays (`labeled_videos/`) reveal tracking errors on a new subject or lighting condition:

```bash
cd /data/experiment_root

# 1. Extract up to 50 K-Means-diversified low-confidence and kinematic-jump frames
behavior-pipeline step extract-outliers --threshold 0.6 --jump-threshold 50.0 --max-frames 50

# 2. Annotate the newly extracted frames in Napari on the local workstation
behavior-pipeline step dlc-label --force
behavior-pipeline step label-face --force
behavior-pipeline step label-front --force
behavior-pipeline step label-mirrorside --force

# 3. Rebuild LP datasets and retrain ensemble slots
behavior-pipeline step build-lp --singleview --force
behavior-pipeline step train --singleview --force 0,1,2

# 4. Regenerate downstream predictions, EKS, and 3D trajectories
behavior-pipeline step predict --singleview --force
behavior-pipeline step eks --singleview --force
behavior-pipeline step eks2anipose --singleview --force
behavior-pipeline step triangulate --singleview --force
behavior-pipeline step visualize-3d --singleview --static-only --force
```

---

## 4. Ad-Hoc Inference on Standalone Directories

To run inference on an external directory of synchronized `.mp4` files without altering your primary `analysis_roots` workflow, pass `--analysis-root` explicitly:

```bash
behavior-pipeline step adopt --analysis-root /path/to/external_dataset
behavior-pipeline step predict --analysis-root /path/to/external_dataset --model-dir /path/to/outputs
behavior-pipeline step eks --analysis-root /path/to/external_dataset
behavior-pipeline step eks2anipose --analysis-root /path/to/external_dataset
behavior-pipeline step triangulate --analysis-root /path/to/external_dataset --calibration-dir /path/to/calibration
```

Use `behavior-pipeline status --analysis-root /path/to/external_dataset` at any point to inspect step completion states.
