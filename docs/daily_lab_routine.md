# Operational Runbook: Daily Multi-Camera Tracking Routine

This guide outlines the standard operational procedure for processing newly acquired experimental recordings from raw video capture (`.avi`, `.mp4`, `.mkv`, `.mov`) through calibrated 3D kinematic coordinates, covering both the browser control plane (`behavior-pipeline ui`) and command-line execution across local workstations and HPC clusters.

Open the browser with `behavior-pipeline ui --config /data/experiment_root/config.yml --open-browser`. Choose **Track new recordings**, **Train a new model**, or **Convert videos only** from **Start**. The [browser UI guide](07_web_ui_and_hpc_sessions.md) explains every stage, outputs, and recovery steps. Open **What the numbers mean** below each screenshot to look up its controls. Use the exported `tracking_export/` bundle for playback in [avialsync](https://avialsync.readthedocs.io/en/stable/index.html).

> [!IMPORTANT]
> **Windows Workstations:** Run all terminal commands inside **Ubuntu on WSL2** (`user@pc:~$`), never Windows PowerShell or Windows Anaconda Prompt. Windows drives (`C:\...`, `D:\...`) are mounted at `/mnt/c/...` and `/mnt/d/...`, and `http://127.0.0.1:8765` opens directly in your Windows web browser.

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
3. Writes the conversion ledger and runs scoped preflight using the configured sync mode and drift tolerance. Once verification and the required writes succeed, the run is registered in `paths.analysis_roots` and selected through `paths.active_analysis_root`. If activation fails, the output path remains available in the job result.

> **External Pre-Converted MP4s:** If `.mp4` recordings were received pre-converted without running `ingest`, execute `behavior-pipeline step adopt --analysis-root <run_folder>` followed by `behavior-pipeline step preflight`.
>
> **Standalone Conversion Only:** To batch-convert recordings (`.avi`, `.mp4`, `.mkv`, `.mov` at arbitrary folder depths) into H.264 `.mp4` without creating `config.yml` or running `preflight`, pass `--convert-only` (and `--no-smart-sync` if timestamp files are absent): `behavior-pipeline ingest --dropzone /media/lab/Raw_Data_Session --output /data/converted_mp4s --convert-only --no-smart-sync`.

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

When GPU inference runs on an HPC cluster or remote SSH GPU server, choose either the disconnect-safe browser workflow or the standalone shell synchronization utilities:

#### Browser Workflow (Disconnect-Safe `tmux` / Slurm Sessions)
1. Open **Manage Servers...** in `behavior-pipeline ui`, configure the cluster host and Slurm/SSH settings, and click **Connect SSH Session** (if the cluster enforces Duo/2FA, execute the displayed `ssh -MNf -o ControlPersist=12h -S ...` command once in a local terminal so the Web UI reuses the multiplexed socket for 12 hours).
2. In **System** -> **Remote Server / HPC**, click **Scan Remote Environments** and **Save Remote Mapping** once to bind `Lightning Pose + EKS` and `Anipose 3D` in the cluster's `~/.behavior_pipeline_envs.json`.
3. In **Track**, select **Cluster**, then **One Job** or **Process a Backlog**. Preview the first batch before starting a backlog. Slurm and detached tmux jobs can keep running after the browser closes.
4. Open **Cluster Jobs** from Train or Track. Click **Refresh Jobs** or **Logs** to check progress and **Download Results** after completion. Use **Retry Download** if the transfer fails. If SSH expired, reconnect from **Manage Servers** first. For an interrupted backlog, confirm the dataset and model, then choose **Start or Resume Backlog**. [Cluster job controls](07_web_ui_and_hpc_sessions.md#track-and-manage-cluster-jobs)

#### Shell Script Workflow (Bounded Scratch Quotas)
When coordinating manually from the command line, transfer only untracked trials in manageable chunks:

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

Repeat steps 1-4 until `sync_new_trials_to_hpc.sh` reports zero untracked trials remaining. To export the configured tag's current 3D trajectories and manifest, run `python scripts/export_tracking_csvs.py --config config.yml`.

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
