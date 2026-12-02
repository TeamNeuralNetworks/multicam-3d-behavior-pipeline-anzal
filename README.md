# Multi-Camera 3D Animal Behavior Tracking Protocol Pipeline

This repository provides `behavior-pipeline`, a command-line orchestration framework and browser-based control plane (`behavior-pipeline ui`) for synchronized multi-camera 3D animal behavior tracking. It transforms multi-view recordings (`.avi`, `.mp4`, `.mkv`, `.mov`) into calibrated 3D kinematic trajectories by coordinating FFmpeg transcoding, configurable hardware or container timestamp synchronization (`bonsai_tsv`, `generic_table`, `video_only`), declarative N-view virtual/mirror camera geometry, native browser-based or DeepLabCut (DLC) multi-camera keypoint annotation, Lightning Pose (LP) ensemble training and inference, Paninski Lab Ensemble Kalman Smoothing (EKS), local/SSH/Slurm HPC backlog execution, and Anipose 3D triangulation across isolated Conda environments. Interactive 2D/3D synchronized trajectory-video playback is delegated to `avialsync` via the generated `<analysis_root>/tracking_export/` bundle (consult https://avialsync.readthedocs.io/en/stable/index.html if needed).

---

## 1. End-to-End Execution Overview: What Runs When and Where

The pipeline is structured into three sequential phases (`local`, `hpc`, and `3d`), an integrated FastAPI web platform (`behavior-pipeline ui`), and standalone diagnostic and synchronization utilities. Depending on available hardware, all phases can execute on a single GPU-equipped workstation or be partitioned between a local workstation (ingestion, rig setup, and keypoint annotation) and a remote SSH server or institutional HPC cluster (GPU training, batched inference, EKS, and 3D triangulation).

### Master Step and Command Matrix

| Order | Command / Step | Phase | Host Requirement | Conda Environment | Inputs Consumed | Outputs Produced | State Behavior |
|---:|---|---|---|---|---|---|---|
| 0a | `setup-envs` | Setup | Local and/or HPC | `behavior-pipeline` | Existing Conda envs or package specs | `~/.behavior_pipeline_envs.json` | One-time per host |
| 0b | `ui` | Web UI | Local or SSH Tunnel | `behavior-pipeline` | `config.yml`, `~/.behavior_pipeline/` | Browser control plane, `CollectedData_*.csv`, `tracking_export/` | Persistent SQLite (`web_state.db`) |
| 1a | `ingest` | `local` | Local or HPC (CPU) | `behavior-pipeline` | Raw `<dropzone>` videos (`.avi`/`.mp4`/`.mkv`/`.mov`) + optional sync sidecars | `<output>/run_YYYYMMDD_HHMMSS/` MP4s, `config.yml`, `conversion_ledger.csv`, `.ingest_complete` | Sentinel `.ingest_complete`; auto-runs `preflight` |
| 1b | `ingest --calibration-source` | Setup | Local or HPC (CPU) | `behavior-pipeline` | Checkerboard/ChArUco videos (`.avi`/`.mp4`/`.mkv`/`.mov`) | `<output>/calibration/calibration/<Cam>.mp4`, `config.toml` template | Persists `paths.calibration_root` |
| 1c | `step adopt` | `local` | Local or HPC (CPU) | `behavior-pipeline` | Pre-converted trial `.mp4` directories (when `ingest` was skipped) | Synthetic `conversion_ledger.csv`, `.ingest_complete`, `config.yml`, `.preflight_failed` | Skipped in `phase local` if `ingest` completed |
| 1d | `ssim-audit` *(optional)* | Audit | Local or HPC (CPU) | `behavior-pipeline` | Raw `.avi` root + converted `.mp4` root | `<converted>/outputs/ssim_report.csv` | Standalone diagnostic |
| 2 | `step preflight` | `local` | Local or HPC (CPU) | `behavior-pipeline` | Trial `.mp4` headers + sync sidecars (`bonsai_tsv`, `generic_table`, or `video_only`) | `.preflight_ok` or `.preflight_failed` per trial | Tracked in `pipeline_state.json` |
| 3 | `step dlc-setup` | `local` | Local or Headless CPU | `behavior-pipeline` *(native)* or `bp_deeplabcut` | Reference camera `.mp4` files, `bodyparts` in `config.yml` | `projects/<RefCam>_DLC-.../` + extracted `.png` frames (`uniform`, `kmean`, `mixed`) | Tracked in `pipeline_state.json` |
| 3b | `step repath-dlc` *(migration)* | `local` | Local or HPC (CPU) | `behavior-pipeline` | Existing `projects/*_DLC*/config.yaml` after machine copy | Rewritten `project_path` and `video_sets` in DLC YAML files | Repeatable (`REPEATABLE_STEPS`); standalone only |
| 4 | `step dlc-label` *(or Web UI Step 3: `Label`)* | `local` | Browser (`ui`) or Local Display (Napari) | `behavior-pipeline` *(Web UI)* or `bp_deeplabcut` *(CLI)* | Extracted reference/multi-camera frames | Atomic 3-level MultiIndex `CollectedData_<scorer>.csv` | Interactive; CLI step pauses `phase local` |
| 5 | `step build-secondary` | `local` | Local or Headless CPU | `behavior-pipeline` *(native)* or `bp_deeplabcut` | Labeled reference frame indices + secondary/virtual `.mp4` files | `projects/<Cam>_DLC-.../` with timestamp-matched `.png` frames | Tracked in `pipeline_state.json` |
| 6 | `step label-<camera>` *(CLI only)* | `local` | **Local Display Only** | `bp_deeplabcut` | Secondary camera DLC frames | `CollectedData_<scorer>.csv` per secondary camera | Interactive GUI; unnecessary when labeling in Web UI |
| 7 | `step build-lp` | `local` | Local or HPC (CPU) | `behavior-pipeline` | All `CollectedData_*.csv` + trial `.mp4` symlinks | `projects/LP_<Cam>_<tag>/` (and `projects/multiview/LP_Multiview_<tag>/`) | Tag-scoped (`build-lp:<tag>`) |
| 8 | `step train` | `hpc` | **GPU Required** | `bp_lightning-pose-eks` | LP project configs under `projects/` | `outputs/<tag>/{single,multiview}/model_<0..4>/` (`.ckpt`, `train_status.json`, `training_seeds.json`) | Repeatable; skips completed slots unless `--force` |
| 9 | `step predict` | `hpc` | **GPU Required** | `bp_lightning-pose-eks` | Trained `.ckpt` slots + trial `.mp4` videos | `<trial>/predictions/<tag>/model_<slot>/<Cam>.csv` + provenance & `.metadata.json` | Repeatable |
| 9b | `step extract-outliers` *(optional)* | `local` | Local or HPC (CPU) | `behavior-pipeline` | Prediction CSVs + trial `.mp4` videos | `projects/<Cam>_DLC-.../labeled-data/outliers_<ts>/img*.png` | Active learning loop; relabel in Web UI or `dlc-label --force` |
| 10 | `step eks` | `hpc` | Local or HPC (Multi-CPU) | `bp_lightning-pose-eks` | Per-slot `<Cam>.csv` files | `<trial>/predictions/<tag>/<Cam>.csv` (ensemble mean) and `<Cam>_eks.csv` (Kalman smoothed) | Repeatable |
| 11 | `step eks2anipose` | `hpc` | Local or HPC (Multi-CPU) | `behavior-pipeline` | `<trial>/predictions/<tag>/<Cam>_eks.csv` + `virtual_cameras` / `preprocess` config | `<trial>/pose-2d/<tag>/<Cam>.h5` | Tag-scoped (`eks2anipose:<tag>`) |
| 12 | `step label-videos` *(optional)* | `hpc` | Local or HPC (CPU + FFmpeg) | `behavior-pipeline` | Trial `.mp4` + EKS and slot CSVs | `<trial>/labeled_videos/<Cam>_eks_raw_models_labeled_....mp4` | Tag-scoped (`label-videos:<tag>`) |
| 13 | `step calibrate` | `3d` | Local or HPC (CPU) | `bp_anipose` | `<calibration_root>/config.toml` + `calibration/<Cam>.mp4` | `<calibration_root>/calibration.toml` (+ auto-split virtual camera `.mp4` views) | Sentinel `calibration.toml` |
| 14 | `step triangulate` | `3d` | Local or HPC (CPU) | `bp_anipose` | `<calibration_root>/calibration.toml` + `<trial>/pose-2d/<tag>/*.h5` | `<trial>/pose-3d/<tag>/*.csv` + `.metadata.json` | Tag-scoped (`triangulate:<tag>`) |
| 15 | `step visualize-3d` | `3d` | Local or HPC (Multi-CPU) | `behavior-pipeline` | `<trial>/pose-3d/<tag>/*.csv` | `<analysis_root>/outputs/3D_trajectory/{static_plots,videos}/` | Tag-scoped (`visualize-3d:<tag>`) |
| — | `evaluate` / `render` / `status` | Utility | Local or HPC (CPU) | `behavior-pipeline` | Prediction / 3D CSVs / `pipeline_state.json` | `outputs/evaluation/*.png` & `*.csv`, custom overlays, console status table | Standalone commands |

---

## 2. Standard Operational Workflows

### Web Platform Control Plane (`behavior-pipeline ui`)

Labs can configure rigs, extract and annotate multi-camera frames without a local X11/Napari display, launch local or Slurm HPC workloads, inspect static diagnostics, and export tracking bundles from a unified browser interface backed by FastAPI, Uvicorn, WAL-mode SQLite (`~/.behavior_pipeline/web_state.db`), and live WebSocket process streaming (`/ws/events`):

```bash
conda activate behavior-pipeline
behavior-pipeline ui --host 127.0.0.1 --port 8765 --config /path/to/experiment_data/config.yml --open-browser
```

The browser interface requires zero Node.js or Docker dependencies and organizes the entire pipeline into an **8-step chronological top navigation bar** with real-time completion checkmarks, a continuous progress indicator (`X of 8 Complete`), an on-demand slide-up **Console** drawer (`POST /api/pipeline/run` and `POST /api/pipeline/run-sequence`), and dedicated **System** and **Compute Server Profiles** sheets:

1. **`1. Rig` (`step-setup`)**: Configures the workspace directory, camera array, reference camera, canonical `bodyparts`, optional `skeleton` connections, and custom path overrides, paired with a toggleable HTML5 `<canvas>` Virtual Camera & Mirror Crop Drawer (`crop_drawer.js`). Toggling the drawer, selecting a sample recording under **Load Custom Video File** (`/api/fs/browse?include_videos=true`), and rendering cropped/reflected previews (`extract_preview_frame_jpeg`) execute statelessly in memory without saving `config.yml` or importing trial data; `virtual_cameras` bounds are persisted only when **Save Virtual Views** is clicked.
2. **`2. Ingest` (`step-ingest`)**: Imports raw session recordings (`ingest` across `.avi`, `.mp4`, `.mkv`, and `.mov` at flexible directory depths) or adopts pre-converted MP4 trials (`adopt`), configures timestamp synchronization (`sync.mode`: `bonsai_tsv`, `generic_table`, or `video_only`), executes inter-camera `preflight` verification while automatically excluding `.preflight_failed` trials, and persists trial scope subsets (`paths.selected_trials`). Also supports standalone conversion-only mode (`Convert videos only`) directly from a source folder and destination folder without saving Step 1 rig metadata.
3. **`3. Label` (`step-label`)**: Performs DeepLabCut-free multi-camera frame sampling (`uniform`, `kmean`, `mixed`, `add_frames`) via OpenCV and `scikit-learn` (`native_extractor.py`), transitions into a full-width synchronized multi-camera HTML5 `<canvas>` labeling studio (`annotator.js`), persists clicks atomically to 3-level MultiIndex `CollectedData_<scorer>.csv` files (`annotation_store.py`), triggers active-learning outlier extraction (`extract-outliers`), and builds Lightning Pose datasets (`build-lp`).
4. **`4. Train` (`step-train`)**: Launches multi-view or single-view Lightning Pose ensemble training locally (`This Machine`) or submits disconnect-safe jobs (`Submit Detached Training` via `POST /api/compute/sessions/launch`) to remote SSH/HPC profiles via `sbatch` or detached `tmux` that survive closing the browser or stopping `behavior-pipeline ui`, alongside live `metrics.csv` convergence plots and the `Remote HPC Sessions (Reconnect & Logs)` panel.
5. **`5. Track` (`step-track`)**: Displays per-substage completion (`Predict`, `Smooth (EKS)`, `Format 2D`) and offers a 3-way execution selector: local sequential execution (`This Machine`), disconnect-safe single-batch cluster/SSH submission (`Remote Session (tmux / Slurm)`), or the quota-aware `BacklogCoordinator` loop (`Quota-Batched HPC Loop`, `--budget-gb` or `--per-group`) with two-step verified raw video cleanup (`confirm_delete=False` audit prior to `confirm_delete=True`). Returning operators click `Refresh / Reconnect HPC` (`GET /api/compute/sessions?refresh=true`) to rediscover live `squeue` and `tmux` jobs, inspect tailed logs, attach via `tmux`, or pull completed `pose-3d` and prediction outputs.
6. **`6. Calibrate` (`step-calibrate`)**: Generates Anipose checkerboard or ChArUco `calibration/config.toml` files, imports raw calibration recordings (`ingest --calibration-source`), and solves multi-camera intrinsics and extrinsics (`step calibrate` -> `calibration.toml`).
7. **`7. Triangulate` (`step-triangulate`)**: Summarizes verified trial readiness (`pose3d_ready_trials / configured_trials`), executes 3D reconstruction (`step triangulate`), and optionally chains static orthographic 3D plot generation (`step visualize-3d --static-only`).
8. **`8. Export` (`step-export`)**: Exports ensemble-level `pose-3d` CSVs plus `avialsync_manifest.json` into `<analysis_root>/tracking_export/` (`POST /api/reports/export-avialsync`), displays static 3D and evaluation diagnostic figures, and surfaces `conversion_ledger.csv` and `ssim_report.csv` ledgers. Interactive 2D/3D synchronized trajectory-video playback is intentionally delegated to `avialsync` consuming `<analysis_root>/tracking_export/` (consult https://avialsync.readthedocs.io/en/stable/index.html if needed).
- **System & Compute Server Sheets (`System` / `Manage Servers...`)**: `System & Environments` switches between **`This Machine (Local / WSL)`** (inferring Conda installations even when `conda` is absent from `PATH`, mapping local environments, and toggling the WSL2 NVIDIA DALI CPU-reader patch) and **`Remote Server / HPC`** (scanning remote Conda installations over SSH and persisting `Lightning Pose + EKS` and `Anipose 3D` mappings directly to the HPC's `~/.behavior_pipeline_envs.json`). `Manage Servers...` configures `local`, `ssh`, and `hpc` (`slurm`, `sge`, `pbs`, `custom`) profiles, provides `Scan HPC Envs` auto-activation, and manages multiplexed OpenSSH `ControlMaster` sessions (`ControlPersist=12h`) with a ready-to-copy terminal login command for institutional 2FA/Duo authentication.

#### Visual Walkthrough of the Browser Control Plane (100% UI Workflow)

Every pipeline stage can be operated end-to-end inside `behavior-pipeline ui` without manual CLI commands. Refer to [`docs/07_web_ui_and_hpc_sessions.md`](docs/07_web_ui_and_hpc_sessions.md) for the exhaustive pure-UI step-by-step manual covering all 17 interface views, disclosures, keyboard shortcuts, active-learning outlier refinement, and HPC reconnection recipes.

- **Workspace Initialization, Active Tag Popover & Live Process Console**: Open or bootstrap `config.yml` via **Open Workspace**, switch dataset runs and model tags via the **Tag** popover, and monitor or stop background subprocesses in the slide-up **Console** drawer.

![Workspace Project Modal](./docs/images/ui_workspace_modal.png)

![Active Model Popover and Slide-Up Console Drawer](./docs/images/ui_console_drawer.png)

- **Step 1 — Configure Camera Rig, Keypoints & Virtual Mirror Regions (`1. Rig`)**: Define cameras, synchronization reference camera, canonical `bodyparts`, `skeleton` edges, and folder overrides, and toggle **Split a camera into virtual or mirror views** to draw `[x1, y1, x2, y2]` bounding boxes and reflections interactively on full-sensor frames.

![Step 1 — Configure Camera Rig and Keypoints](./docs/images/ui_step1_rig.png)

![Step 1 — Virtual and Mirror Camera Crop Regions](./docs/images/ui_step1_virtual_cameras.png)

- **Step 2 — Import, Synchronize & Scope Trials (`2. Ingest`)**: Transcode raw recordings or adopt existing `.mp4` trees, select `bonsai_tsv`, `generic_table`, or `video_only` synchronization, tune CRF/GOP/worker settings, and filter verified trials in **Imported Trials** (automatically excluding `.preflight_failed` trials).

![Step 2 — Import and Verify Videos](./docs/images/ui_step2_ingest.png)

- **Step 3 — Native Multi-Camera Extraction & Labeling Studio (`3. Label`)**: Sample synchronized frames (`Mixed K-Means + Uniform`, `K-Means Diversity`, or `Uniform Temporal`), annotate all camera views side-by-side in the browser, extract active-learning outlier frames, and click **Prepare Training Dataset**.

![Step 3 — Initial Synchronized Frame Extraction](./docs/images/ui_step3_extract.png)

![Step 3 — Multi-Camera Keypoint Labeling Studio](./docs/images/ui_step3_label.png)

- **Step 4 — Local or Disconnect-Safe HPC Ensemble Training (`4. Train`)**: Train multi-view or single-view ensembles locally or submit detached Slurm/`tmux` jobs while monitoring per-slot `metrics.csv` **Training Convergence** loss curves.

![Step 4 — Train Pose Model and Training Convergence](./docs/images/ui_step4_train_hpc.png)

- **Step 5 — 2D Prediction, EKS Smoothing, Quota-Batched HPC Loops & Remote Logs (`5. Track`)**: Execute `Predict -> Smooth (EKS) -> Format 2D` locally, submit detached `tmux`/Slurm sessions with live log tailing and `tmux attach` commands, or stream large backlogs under **Disk Quota Cap (GiB)** with two-step verified remote video cleanup.

![Step 5 — Detached Remote Tracking and Session Reconnection](./docs/images/ui_step5_track_sessions.png)

![Step 5 — Quota-Batched HPC Loop and Verified Video Cleanup](./docs/images/ui_step5_quota_loop.png)

![Remote Session Logs and tmux Terminal Attachment](./docs/images/ui_remote_logs_modal.png)

- **Steps 6 & 7 — Camera Calibration (`6. Calibrate`) & 3D Reconstruction (`7. Triangulate`)**: Configure checkerboard or ChArUco geometry, import calibration videos, solve multi-camera intrinsics/extrinsics, and reconstruct 3D trajectories paired with static three-view orthographic plots.

![Step 6 — Calibrate Camera Array](./docs/images/ui_step6_calibrate.png)

![Step 7 — Reconstruct 3D Trajectories](./docs/images/ui_step7_triangulate.png)

- **Step 8 — `avialsync` Export, Figures Gallery & Quality Ledgers (`8. Export`)**: Export calibrated 3D CSVs and `avialsync_manifest.json` into `tracking_export/` for playback in `avialsync`, inspect 3D orthographic and raincloud figures, and review `conversion_ledger.csv` and `ssim_report.csv` tables.

![Step 8 — Export for avialsync and Diagnostic Figures](./docs/images/ui_step8_export.png)

- **System & Environments (`Local / WSL` & `Remote HPC`) and Compute Server Profiles (`Manage Servers...`)**: Map local/WSL2 and remote HPC Conda roles (`~/.behavior_pipeline_envs.json`), toggle the WSL2 DALI CPU reader patch, and establish 12-hour multiplexed 2FA/Duo SSH sessions.

![System and Environments — Local and WSL2](./docs/images/ui_system_envs.png)

![System and Environments — Remote Server and HPC](./docs/images/ui_system_remote_envs.png)

![Compute Server Profiles and 2FA Multiplexed SSH Login](./docs/images/ui_hpc_server_modal.png)

### Workflow A: Initial Model Development (End-to-End from Raw Footage)

Use this sequence when establishing tracking for a new experimental rig or animal cohort that requires manual annotation and model training. Frame extraction and multi-view labeling can be completed either in the browser (`behavior-pipeline ui`, Step 3: `Label`, without requiring `bp_deeplabcut`) or via the CLI steps below:

```bash
# --- 1. Local Workstation: Ingest, Validate, and Annotate ---
behavior-pipeline ingest --dropzone /path/to/raw_avis --output /path/to/experiment_data
behavior-pipeline ingest --calibration-source /path/to/raw_calib_videos --output /path/to/experiment_data
# Edit /path/to/experiment_data/calibration/config.toml (or configure via 'behavior-pipeline ui' Step 6: Calibrate)

cd /path/to/experiment_data
# Option 1 (Browser): Launch 'behavior-pipeline ui', extract synchronized frames in Step 3 (Label), annotate all views, and click Prepare Training Dataset.
# Option 2 (CLI): Run frame extraction (uses native OpenCV/K-Means automatically if bp_deeplabcut is absent) and label:
behavior-pipeline step dlc-setup --frame-selection mixed
behavior-pipeline step dlc-label                  # Interactive Napari GUI (requires bp_deeplabcut + local display)
behavior-pipeline step build-secondary
behavior-pipeline step label-face                 # Interactive Napari GUI for each secondary camera
behavior-pipeline step label-front
behavior-pipeline step label-mirrorside
behavior-pipeline step build-lp --singleview      # Or --multiview if all views are labeled

# --- 2. GPU Host or HPC Cluster: Train, Predict, Smooth, and Format ---
# (If using a remote HPC cluster, coordinate via 'behavior-pipeline ui' Steps 4 & 5 or ./scripts/sync_to_hpc.sh)
behavior-pipeline step train --n 3
behavior-pipeline step predict
behavior-pipeline step eks
behavior-pipeline step eks2anipose
behavior-pipeline step label-videos               # Optional diagnostic overlays

# --- 3. Local Workstation or HPC: Calibrate, Triangulate, and Render 3D ---
behavior-pipeline step calibrate
behavior-pipeline step triangulate
behavior-pipeline step visualize-3d --static-only # Omit --static-only to also render 3D MP4 animations
```

> **Phase Runner Alternative:** Instead of invoking individual steps, you can execute `behavior-pipeline phase local` (which runs non-interactive steps automatically and pauses with instructions at each GUI labeling step), followed by `behavior-pipeline phase hpc` and `behavior-pipeline phase 3d`.

### Workflow B: Routine Inference on New Experimental Recordings (Pre-Trained Models)

Once ensemble models and camera calibration (`calibration.toml`) exist, skip annotation and training entirely:

```bash
# 1. Ingest and validate new recordings (automatically updates active_analysis_root and runs preflight)
behavior-pipeline ingest --dropzone /path/to/new_raw_session --output /path/to/experiment_data
cd /path/to/experiment_data

# 2. Run inference, ensemble Kalman smoothing, and Anipose formatting
# (--model-tag and --model-dir are persisted to config.yml on first use)
behavior-pipeline step predict --model-tag default --model-dir /path/to/trained_models
behavior-pipeline step eks
behavior-pipeline step eks2anipose

# 3. Triangulate using existing calibration and generate 3D outputs
behavior-pipeline step triangulate --calibration-dir /path/to/existing_calibration
behavior-pipeline step visualize-3d --static-only
```

### Workflow C: High-Throughput HPC Backlog Processing Under Disk Quotas

When processing hundreds of gigabytes of recordings on an HPC cluster with limited scratch quota, either launch the automated `BacklogCoordinator` in `behavior-pipeline ui` (Step 5: `Track`, Automated HPC Batch Loop) or execute the shell utilities in [`scripts/`](scripts/) (after configuring host/path variables at the top of each script):

```bash
# 1. Local WSL: Push an untracked chunk (either up to a GB budget or N trials per experiment group)
./scripts/sync_new_trials_to_hpc.sh --tag default_sv --budget-gb 150
# Alternative stratified sampling across all days/experiments:
# ./scripts/sync_new_trials_to_hpc.sh --tag default_sv --per-group 5

# 2. On HPC: Predict, smooth, convert, and triangulate the uploaded batch
behavior-pipeline step predict
behavior-pipeline step eks
behavior-pipeline step eks2anipose
behavior-pipeline step triangulate

# 3. Local WSL: Pull predictions, EKS CSVs, pose-2d H5s, and pose-3d CSVs back locally
./scripts/sync_from_hpc.sh

# 4. On HPC: Preview and delete raw trial videos ONLY for trials with verified pose-3d CSVs
./scripts/cleanup_hpc_videos.sh --tag default_sv          # Dry-run preview
./scripts/cleanup_hpc_videos.sh --tag default_sv --yes    # Execute deletion to free HPC space
# Repeat from step 1 until sync_new_trials_to_hpc.sh reports 0 untracked trials remaining.
```

### Workflow D: Standalone Batch Video Conversion (Minimal Input, No Pose Setup)

When only parallel H.264 `.mp4` transcoding (`CRF 15`, `GOP 1`, `yuv420p`) and frame-count auditing (`conversion_ledger.csv`) are required — without configuring cameras, `bodyparts`, calibration, `config.yml`, or GPU Conda sub-environments (`ffmpeg` and `ffprobe` are the sole prerequisites when `--no-smart-sync` is passed):

```bash
# CLI: Convert .avi, .mp4, .mkv, and .mov files across arbitrary folder depths without bootstrapping config.yml or running preflight:
behavior-pipeline ingest \
  --dropzone /path/to/raw_videos \
  --output   /path/to/converted_mp4s \
  --convert-only \
  --no-smart-sync
```

To execute the same standalone conversion in the browser (`behavior-pipeline ui`), navigate directly to **`2. Ingest`** without saving Step 1, select **Raw Recordings Folder** and **Destination Output Folder** (or check **Convert videos only (skip sync check)** under **Encoding & Sync Options** when a workspace is already open), and click **Import & Verify Videos**.

---

## 3. Installation and Environment Setup

### System Prerequisites

FFmpeg (`ffmpeg` and `ffprobe`) must be installed on the host operating system for video transcoding, stream probing, SSIM auditing, and overlay rendering.

```bash
# Ubuntu / WSL2:
sudo apt update && sudo apt install ffmpeg libgl1-mesa-glx libglib2.0-0 -y
```

### Orchestrator Conda Environment

DeepLabCut, Lightning Pose, and Anipose carry conflicting Python, PyTorch, and CUDA dependencies. Install `behavior-pipeline` (which includes FastAPI and Uvicorn for `behavior-pipeline ui`) into a lightweight orchestrator environment (Python 3.10 recommended), then map or provision the isolated sub-environments via `setup-envs` or the Web Platform (`System` sheet):

```bash
conda create -n behavior-pipeline python=3.10 -y
conda activate behavior-pipeline

git clone git@github.com:TeamNeuralNetworks/multicam-3d-behavior-pipeline-anzal.git
cd multicam-3d-behavior-pipeline-anzal
pip install -e ".[dev]"

# Map existing Conda environments or automatically provision bp_lightning-pose-eks, bp_anipose, and (optionally) bp_deeplabcut:
behavior-pipeline setup-envs
```

`setup-envs` writes the resolved Python binary paths to `~/.behavior_pipeline_envs.json`. Whenever a CLI step requires Lightning Pose, Anipose, or DeepLabCut, the orchestrator automatically switches processes via `os.execve` without manual environment activation. Note that `bp_deeplabcut` (`DEEPLABCUT`) is **optional**: when using the browser-based Multi-Camera Keypoint Annotator (`behavior-pipeline ui`) or setting `annotation.backend: native` in `config.yml`, frame extraction and DLC-compatible CSV serialization execute natively inside `behavior-pipeline`. Standard `pip install` package builds install strictly the runtime `behavior_pipeline` package and Web UI assets (excluding `scripts/`, `docs/`, and `tests/`), whereas cloning the Git repository additionally provides the auxiliary maintenance, HPC synchronization, and programmatic UI screenshot scripts under [`scripts/`](scripts/). Refer to [`docs/environments.md`](docs/environments.md) for manual environment specifications.

### WSL2 NVIDIA DALI Configuration (Local GPU Training/Prediction on Windows)

WSL2 does not expose hardware NVDEC video decoding to NVIDIA DALI, causing Lightning Pose context/video readers to fail by default. If running `train` or `predict` on a local WSL2 GPU rather than native Linux/HPC, toggle the WSL2 DALI CPU-decode patch in `behavior-pipeline ui` (`System` sheet) or apply it via CLI inside `bp_lightning-pose-eks`:

```bash
conda activate bp_lightning-pose-eks
python scripts/patch_dali_wsl2.py
python scripts/test_dali_video.py /path/to/sample_trial/SideCam.mp4
```

On native Linux or HPC nodes where hardware NVDEC is supported, do not apply this patch (or revert it via `python scripts/patch_dali_wsl2.py --revert`).

---

## 4. Detailed Phase and Step Specifications

### Phase 1 - Local Ingestion, Synchronization, Virtual Optics, and Annotation

#### Step 1.1: Raw Video Ingestion (`behavior-pipeline ingest`)
- **Environment:** `behavior-pipeline`
- **Underlying Mechanics:** Traverses one or more `--dropzone` directories and re-encodes input video streams into H.264 `.mp4` (`yuv420p`, CRF 15, GOP 1 all-keyframe, preset `slow`). In default legacy mode (`--no-flexible-layout` without `conversion.flexible_layout` in `config.yml`), scans `.avi` files and enforces a top-level `YYYY-MM-DD` date directory whenever path nesting reaches four or more components (`<dropzone>/YYYY-MM-DD/<experiment>/<trial>/*.avi`), while accepting shallower `.avi` hierarchies (`1` to `3` path components) directly. When `--flexible-layout` or `--convert-only` is passed on the CLI, when `conversion.flexible_layout: true` or `conversion.video_extensions` is set in `config.yml`, or when launched via `behavior-pipeline ui`, discovers trials at arbitrary directory nesting depths across `.avi`, `.mp4`, `.mkv`, and `.mov` containers (`discover_flexible_trials`, with optional `conversion.require_date_hierarchy: true/false`).
- **Configuration Persistence vs. Conversion-Only Mode:** Creates `<output>/run_YYYYMMDD_HHMMSS/` and writes `outputs/hardware_analysis/conversion_ledger.csv` plus `.ingest_complete`. In standard pipeline mode, bootstraps `<output>/config.yml` if absent (or updates `--config`), registers the run under `paths.analysis_roots`, updates `paths.active_analysis_root`, and automatically triggers `step preflight`. Passing `--convert-only` halts immediately after conversion and ledger verification without creating/modifying `config.yml` or invoking `preflight`.

```bash
# Single or multi-dropzone ingestion:
behavior-pipeline ingest --dropzone /data/day_1 /data/day_2 --output /data/processed
```

#### Step 1.2: Calibration Video Ingestion (`ingest --calibration-source`)
- **Environment:** `behavior-pipeline`
- **Underlying Mechanics:** Converts camera-named checkerboard or ChArUco recordings (`.avi`, `.mp4`, `.mkv`, `.mov`, `.mts`) into H.264 `yuv420p` under `<output>/calibration/calibration/<Cam>.mp4`, generates a starter `<output>/calibration/config.toml` (`nesting = 0`), and saves `paths.calibration_root` in `config.yml`. Derived virtual cameras (such as `MirrorSideCam` or custom `virtual_cameras` views) do not require separate raw calibration recordings; `step calibrate` splits them automatically from their `source_camera`.

```bash
behavior-pipeline ingest --calibration-source /data/raw_calib --output /data/processed
```

#### Step 1.3: Bootstrapping Pre-Converted MP4s (`step adopt`)
- **When to Run:** **Only** when `.mp4` files were converted externally and `ingest` was never executed.
- **Underlying Mechanics:** Probes all `.mp4` streams via `ffprobe`, flags frame-count mismatches with `.preflight_failed`, and generates a synthetic `conversion_ledger.csv`, `.ingest_complete`, `pipeline_state.json`, and `config.yml`.

```bash
behavior-pipeline step adopt --analysis-root /data/external_mp4_run
```

#### Step 1.4: SSIM Compression Audit (`ssim-audit`, Optional)
- **When to Run:** Once after commissioning a new camera rig or modifying `--crf`.
- **Underlying Mechanics:** Pairs source `.avi` and converted `.mp4` files by relative path, computes grayscale FFmpeg SSIM scores in parallel, and writes `<converted>/outputs/ssim_report.csv`. Scores `>= 0.98` indicate visually transparent compression.

```bash
behavior-pipeline ssim-audit --raw /data/day_1 --converted /data/processed/run_YYYYMMDD_HHMMSS --workers 2
```

#### Step 1.5: Synchronization Preflight (`step preflight`)
- **Environment:** `behavior-pipeline`
- **Underlying Mechanics:** Validates MP4 container headers across active physical cameras (derived virtual cameras where `source_camera != name` are excluded automatically) and verifies temporal alignment according to `sync.mode`:
  - For `bonsai_tsv` and `generic_table`: Joins per-camera timestamp tables in `float64` seconds against `reference_camera` and raises `SyncError` (writing `.preflight_failed`) if inter-camera drift exceeds `sync.tolerance_ms` (default `2.0` ms, `0.002 s`).
  - For `video_only`: Verifies via `ffprobe` that all active camera `.mp4` containers in the trial have readable, matching frame counts.
  All downstream trial discovery (`get_configured_trial_dirs`) automatically excludes `.preflight_failed` trials. Pass `--force` to clear stale `.preflight_failed` sentinels after resolving an underlying issue.

```bash
behavior-pipeline step preflight
behavior-pipeline step preflight --force
```

#### Step 1.6: Declarative Virtual Cameras (`virtual_cameras` and Legacy `preprocess`)
- **Configuration Schema (`core/virtual_cameras.py`):** Multi-mirror and split-sensor optical rigs declare arbitrary N-view camera geometry under `virtual_cameras` in `config.yml` (or interactively in `behavior-pipeline ui` Step 1: `Rig`):
  ```yaml
  virtual_cameras:
    SideCam:
      source_camera: SideCam
      crop: [0, 0, 720, 1080]          # [x1, y1, x2, y2] in source_camera pixels (width = x2 - x1, height = y2 - y1)
      flip_horizontal: false
      flip_vertical: false
    MirrorSideCam:
      source_camera: SideCam
      crop: [720, 0, 1440, 1080]       # [x1, y1, x2, y2] bounding box in uncropped SideCam.mp4
      flip_horizontal: true
      flip_vertical: false
  ```
- **Backward Compatibility:** When `virtual_cameras` is omitted from `config.yml`, legacy `SideCam` / `MirrorSideCam` configurations using `preprocess` (`direct_crop`, `mirror_crop`, `mirror_flip`) are synthesized into `VirtualViewSpec` entries automatically without breaking existing datasets.

#### Step 1.7: Multi-Camera Frame Extraction and Keypoint Annotation (`native_extractor`, `annotation_store`, or DLC CLI)
- **Environment:** `behavior-pipeline` *(native extraction & Web UI annotator)* or `bp_deeplabcut` *(legacy Napari CLI)*
- **Underlying Mechanics:**
  - **Native Frame Extraction (`native_extractor.py`)**: Executes automatically when invoked from `behavior-pipeline ui` (`POST /api/annotator/extract`), when `annotation.backend: native` is set in `config.yml`, or during `step dlc-setup` / `step build-secondary` whenever `bp_deeplabcut` is not installed. Samples synchronized frame indices across configured cameras (with automatic `virtual_cameras` source-video fallback) using OpenCV and `scikit-learn` (`uniform`, `kmean` on `64x64` grayscale embeddings, or `mixed` 50/50 sampling, plus incremental `--add-frames N`).
  - **Atomic Multi-Camera Annotation Store (`annotation_store.py`)**: Persists browser annotations from Step 3 (`Label`) under a reentrant thread lock (`threading.RLock`) and cross-process file lock (`fasteners.InterProcessLock`) via atomic temporary-file replacement, writing exact DeepLabCut-compatible 3-level MultiIndex `(scorer, bodyparts, coords)` tables with 3-tuple row indices `("labeled-data", "<trial>_<Cam>", "imgNNNNN.png")` to `projects/<Cam>_DLC-.../labeled-data/<trial>_<Cam>/CollectedData_<scorer>.csv`.
  - **Legacy DeepLabCut CLI (`dlc-setup`, `dlc-label`, `build-secondary`, `label-<cam>`, `repath-dlc`)**: Fully preserved when `bp_deeplabcut` is registered. `dlc-label` and `label-<camera>` launch Napari (`deeplabcut.label_frames`) one trial folder at a time in an isolated config sandbox; `repath-dlc` rewrites `project_path` and `video_sets` in DLC `config.yaml` files after cross-machine transfers without requiring DeepLabCut.

```bash
behavior-pipeline step dlc-setup --frame-selection mixed
behavior-pipeline step dlc-label
behavior-pipeline step build-secondary
behavior-pipeline step label-face
behavior-pipeline step label-front
behavior-pipeline step label-mirrorside
```

#### Step 1.8: Active Learning Outlier Extraction (`step extract-outliers`, Optional)
- **When to Run:** After an initial `predict` pass reveals tracking jitter or low confidence on novel animals or lighting conditions.
- **Underlying Mechanics:** Scans prediction CSVs across configured trials and flags frames exhibiting (1) keypoint likelihood below `--threshold` (default `0.6`) or (2) single-frame Euclidean displacements exceeding `--jump-threshold` pixels (default `50.0`) at high confidence, then applies `KMeans` coordinate-space clustering to deposit up to `--max-frames` (default `50`) diverse postures into `projects/<Cam>_DLC-.../labeled-data/outliers_<timestamp>/` for relabeling in `behavior-pipeline ui` (Step 3: `Label`) or `dlc-label --force`.

```bash
behavior-pipeline step extract-outliers --threshold 0.6 --jump-threshold 50.0 --max-frames 50
```

#### Step 1.9: Lightning Pose Dataset Generation (`step build-lp`)
- **Environment:** `behavior-pipeline`
- **Underlying Mechanics:** Audits all `CollectedData_*.csv` files (produced either by the Web Platform's `annotation_store` or by DeepLabCut) globally and drops any bodypart with fewer than **3 complete `(x, y)` coordinate pairs** across all cameras (preserving `config.yml` unchanged). Retains frames where all active bodyparts have complete coordinates, normalizes indices, creates collision-safe `<trial>_<Cam>.mp4` symlinks, and builds `projects/LP_<Cam>_<tag>/`. With `--multiview`, additionally scaffolds `projects/multiview/LP_Multiview_<tag>/` using frames labeled across every configured camera (raising an error if any camera lacks an LP project).

```bash
behavior-pipeline step build-lp --singleview
behavior-pipeline step build-lp --multiview
behavior-pipeline step build-lp --singleview --force   # Required after correcting labels
```

---

### Phase 2 - GPU Training, Batched Inference, and Ensemble Smoothing

#### Step 2.1: Ensemble Model Training (`step train`)
- **Environment:** `bp_lightning-pose-eks`
- **Underlying Mechanics:** Trains up to 5 bounded ensemble slots (`model_0` .. `model_4`) under `outputs/<tag>/single/model_<slot>/<Cam>/` (or `outputs/<tag>/multiview/model_<slot>/`) with persistent per-slot seeds stored in `training_seeds.json`. Dynamically selects GPUs via `nvidia-smi` using a VRAM gate of `max(6000 MiB, total_vram // 2)` and waits for CUDA context + model weight allocation to plateau before launching concurrent jobs. On GPUs with `< 6000 MiB` total VRAM, halves the batch size interactively (or automatically in batch jobs). Skips post-training video evaluation via `lp_train_skip_eval`.

```bash
behavior-pipeline step train                                  # Ensure 1 complete slot exists
behavior-pipeline step train --n 3                            # Train incomplete slots until 3 complete slots exist
behavior-pipeline step train --views FaceCam,SideCam          # Restrict training to specific cameras
behavior-pipeline step train --max-epochs 50                  # Override epoch limit for rapid validation
behavior-pipeline step train --training-mode serial-slots     # Complete slot N across all cameras before slot N+1
behavior-pipeline step train --multiview --use-temporal       # Enable pca_multiview + temporal losses
behavior-pipeline step train --force 0,2                      # Force retrain specific model slots
```

#### Step 2.2: Batched Video Inference (`step predict`)
- **Environment:** `bp_lightning-pose-eks`
- **Underlying Mechanics:** Groups all configured trials sharing a `(camera, slot)` checkpoint into a single `lp_predict_video` subprocess (`--output_dirs`) so model weights load once per camera/slot rather than once per trial. Self-calibrates peak inference VRAM across active PIDs (`1.5x` safety margin on single-GPU/WSL, `1.3x` on multi-GPU) up to `lightning_pose.max_concurrent_predictions`. Resolves derived virtual cameras via `resolve_camera_video()` (falling back to `<source_camera>.mp4` when `<VirtualCam>.mp4` is absent), writes `<trial>/predictions/<tag>/model_<slot>/<Cam>.csv`, and records `*_model_provenance.txt` and `.metadata.json` sidecars. If no models exist for the active tag, falls back to `default` models with a warning.

```bash
behavior-pipeline step predict
behavior-pipeline step predict --model-tag v2_model --model-dir /path/to/models
behavior-pipeline step predict --force 0,1                    # Re-predict specific slots only
```

#### Step 2.3: Paninski Lab Ensemble Kalman Smoothing (`step eks`)
- **Environment:** `bp_lightning-pose-eks`
- **Underlying Mechanics:** Parallelizes `(trial, camera)` jobs across CPU cores (`ProcessPoolExecutor`, configurable via `lightning_pose.eks_workers`), invoking `eks.singlecam_smoother.ensemble_kalman_smoother_singlecam` with `confidence_weighted_var` across all discovered model slots (or `--force <slots>`). Writes the ensemble mean (`<Cam>.csv`), smoothed output (`<Cam>_eks.csv`), input slot sidecars (`<Cam>_eks_input.csv`), `*_eks_model_provenance.txt`, and `.metadata.json`.

```bash
behavior-pipeline step eks
behavior-pipeline step eks --force 0,1,2
```

#### Step 2.4: Anipose 2D HDF5 Conversion (`step eks2anipose`)
- **Environment:** `behavior-pipeline`
- **Underlying Mechanics:** Converts `<trial>/predictions/<tag>/<Cam>_eks.csv` into Anipose-compatible MultiIndex HDF5 files under `<trial>/pose-2d/<tag>/<Cam>.h5` across all CPU cores. Applies declarative `virtual_cameras` transformations (`transform_virtual_2d_coords`: crop origin subtraction `(x - x1, y - y1)` followed by `flip_horizontal` and/or `flip_vertical` reflection, with automatic fallback to legacy `preprocess` `direct_crop`/`mirror_crop`/`mirror_flip`) so predictions made on full-sensor source recordings map into each virtual or cropped camera's intrinsic coordinate frame.

```bash
behavior-pipeline step eks2anipose
```

#### Step 2.5: Diagnostic Overlay Rendering (`step label-videos`, Optional)
- **Environment:** `behavior-pipeline`
- **Underlying Mechanics:** Uses a `ThreadPoolExecutor` + OpenCV/FFmpeg pipeline to composite EKS smoothed trajectories alongside individual raw model-slot markers onto `<trial>/labeled_videos/<Cam>_eks_raw_models_labeled_<tag>_<mode>_ens<N>.mp4`.

```bash
behavior-pipeline step label-videos --n-workers 4
```

---

### Phase 3 - Camera Calibration, 3D Triangulation, and Visualization

#### Step 3.1: Camera Array Calibration (`step calibrate`)
- **Environment:** `bp_anipose`
- **Underlying Mechanics:** Runs preflight checks on `<calibration_root>/config.toml` and `calibration/<Cam>.mp4` codecs/resolutions. Invokes `split_virtual_calibration_videos()` (`core/virtual_cameras.py`) to split any combined physical calibration recording into its configured direct-crop and derived virtual-camera `.mp4` streams while preserving the unsplit source recording as `<SourceCam>_combined.mp4` (supporting arbitrary N-view `virtual_cameras` as well as legacy `SideCam`/`MirrorSideCam`). Executes `anipose calibrate` to solve intrinsics, extrinsics, and bundle adjustment into `<calibration_root>/calibration.toml`. Skipped automatically when `calibration.toml` already exists unless `--force` is supplied.

```bash
behavior-pipeline step calibrate --calibration-dir /path/to/calibration
```

#### Step 3.2: 3D Triangulation (`step triangulate`)
- **Environment:** `bp_anipose`
- **Underlying Mechanics:** Accepts a calibration project root, `calibration/` subdirectory, or file path; validates TOML syntax; computes trial directory `nesting` depth dynamically relative to `analysis_root`; synchronizes `config.toml` and `calibration.toml` into `analysis_root`; and runs `anipose triangulate` to write `<trial>/pose-3d/<tag>/*.csv`. Performs a post-triangulation finite-coordinate audit: if all 3D rows are `NaN` (for example, 2D likelihoods below `score_threshold`), raises a diagnostic report summarizing per-camera pose-2d likelihood distributions.

```bash
behavior-pipeline step triangulate --calibration-dir /path/to/calibration
behavior-pipeline step triangulate --score-threshold 0.3 --force
```

#### Step 3.3: 3D Trajectory Rendering (`step visualize-3d`)
- **Environment:** `behavior-pipeline`
- **Underlying Mechanics:** Discovers all per-trial `pose-3d/<tag>/*.csv` files and writes centralized outputs under `<analysis_root>/outputs/3D_trajectory/`:
  - `static_plots/*__static.png`: Three-panel orthographic world-model projections (Top-down XY, Front XZ, Side YZ) with viridis anatomical limb coloring (distal dark to proximal light, headbar black) and automatic Z-orientation handling.
  - `videos/*__trajectory.mp4`: Rotating or multi-chunk parallel 3D skeletal animations with `--trail-len` historical tails (skipped when `--static-only` is passed).

```bash
behavior-pipeline step visualize-3d --static-only
behavior-pipeline step visualize-3d --trail-len 230 --n-workers 8
```

---

## 5. Auxiliary Scripts (`scripts/`, Git Clone Only)

The helper scripts below are included when cloning the Git repository and are intentionally omitted from `pip` wheel/source package distributions (`pyproject.toml` and `MANIFEST.in`):

| Script | Execution Host | Purpose and Usage |
|---|---|---|
| [`scripts/generate_ui_screenshots.py`](scripts/generate_ui_screenshots.py) | Developer Workstation / WSL | Programmatically seeds a synthetic 4-camera workspace, launches `behavior-pipeline ui` on an ephemeral port, renders all 17 Web UI documentation screenshots into `docs/images/` via headless Chromium/CDP, and verifies PNG CRCs (`--verify-only` supported). |
| [`scripts/sync_to_hpc.sh`](scripts/sync_to_hpc.sh) | Local WSL | Initial rsync transfer of DLC-extracted trial videos, `projects/`, pipeline source code, `calibration/`, `config.yml`, and `pipeline_state.json` to HPC over a multiplexed SSH `ControlMaster` socket (`--dry-run` supported). |
| [`scripts/sync_new_trials_to_hpc.sh`](scripts/sync_new_trials_to_hpc.sh) | Local WSL | Incremental upload of trials lacking local `pose-3d/<tag>/*.csv`. Supports `--tag <tag>`, `--dry-run`, `--budget-gb <N>` (sequential disk cap), or `--per-group <N>` (stratified sampling of first `N` trials per experiment folder). |
| [`scripts/cleanup_hpc_videos.sh`](scripts/cleanup_hpc_videos.sh) | HPC Cluster | Frees HPC scratch quota by deleting top-level raw video files ONLY inside trial directories that already possess non-empty `pose-3d/<tag>/*.csv`. Defaults to dry-run preview; pass `--yes` to execute deletion. |
| [`scripts/sync_from_hpc.sh`](scripts/sync_from_hpc.sh) | Local WSL | Pulls trained weights, `outputs/`, per-trial `predictions/`, `pose-2d/`, `pose-3d/`, `calibration.toml`, `pipeline_state.json`, and saves remote config as `config.hpc.yml` without clobbering local paths (`--dry-run` supported). |
| [`scripts/export_tracking_csvs.py`](scripts/export_tracking_csvs.py) | Local WSL / Host | Mirrors ensemble-level `predictions/` and `pose-3d/` CSVs into `<analysis_root>/tracking_export/` while excluding per-slot `model_*` CSVs and hardware sync ledgers. |
| [`scripts/patch_dali_wsl2.py`](scripts/patch_dali_wsl2.py) | Local WSL2 (`bp_lightning-pose-eks`) | Patches Lightning Pose's `dali.py` to use `fn.experimental.readers.video(device="cpu")` + GPU transfer on WSL2 (`--revert` restores NVDEC). |
| [`scripts/test_dali_video.py`](scripts/test_dali_video.py) | Local WSL2 / HPC | Standalone verification of NVIDIA DALI video sequence loading on a sample `.mp4` prior to launching `step train`. |
| [`scripts/inspect_3d_orientation.py`](scripts/inspect_3d_orientation.py) | Local Workstation | Exports interactive 3D Plotly HTML views and multi-angle elevation/azimuth sheets from a `pose-3d` CSV to inspect arena orientation. |

---

## 6. Output Directory Layout Summary

```text
~/.behavior_pipeline/                              # Host-level Web UI and compute state
├── web_state.db                                   # WAL-mode SQLite store (projects, jobs, logs, backlog runs, remote_sessions)
└── compute_profiles.json                          # Saved local, SSH, and HPC compute target profiles

<output_root>/
├── config.yml                                     # Auto-managed project configuration
├── config.hpc.yml                                 # Remote HPC config snapshot (saved safely on pull)
├── projects/                                      # Shared annotation and Lightning Pose datasets
│   ├── dlc_source_videos/                         # Trial-unique MP4 symlinks
│   ├── <Cam>_DLC-<scorer>-YYYY-MM-DD/             # Per-camera annotation projects (native or DLC)
│   ├── LP_<Cam>_<tag>/                            # Single-view LP datasets (<tag> ends in _sv or _mv)
│   └── multiview/LP_Multiview_<tag>/              # Unified multiview LP dataset
├── outputs/                                       # Decoupled trained weights and evaluations
│   ├── <tag>/single/                              # training_seeds.json + model_0..model_4/<Cam>/
│   ├── <tag>/multiview/                           # training_seeds.json + model_0..model_4/
│   └── evaluation/                                # Raincloud, slot, mode, and CSV error reports
└── run_YYYYMMDD_HHMMSS/                           # Active analysis_root per ingest batch
    ├── pipeline_state.json                        # Process-locked atomic state manifest
    ├── config.toml                                # Synchronized Anipose configuration
    ├── calibration/calibration.toml               # Camera intrinsics and extrinsics
    ├── tracking_export/                           # avialsync export bundle (*__pose3d.csv + avialsync_manifest.json)
    ├── outputs/
    │   ├── hardware_analysis/                     # conversion_ledger.csv, .ingest_complete, crop plots
    │   ├── ssim_report.csv                        # Optional SSIM audit output
    │   └── 3D_trajectory/{static_plots,videos}/   # Centralized step visualize-3d renders
    └── <YYYY-MM-DD>/<experiment>/<trial>/         # Discovered trial directory
        ├── <Cam>.mp4 & sync sidecars
        ├── .preflight_ok / .preflight_failed
        ├── predictions/<tag>/                     # model_<slot>/<Cam>.csv, <Cam>.csv, <Cam>_eks.csv
        ├── pose-2d/<tag>/<Cam>.h5                 # Anipose 2D HDF5 inputs
        ├── pose-3d/<tag>/*.csv                    # Triangulated 3D coordinates
        └── labeled_videos/*.mp4                   # Diagnostic 2D overlay videos
```

Refer to [`docs/06_file_layout.md`](docs/06_file_layout.md) for the exhaustive file, sidecar, and sentinel specification.

---

## 7. Methodological Considerations and Relabeling Protocol

### Avoiding Postural Sampling Bias in Training Data
Uniform temporal sampling (`--frame-selection uniform`) over-represents quiescent postures when subjects spend most of a recording inactive, causing large errors during rapid ballistic movements. Prefer `--frame-selection mixed` or `--frame-selection kmean` during frame extraction (`behavior-pipeline ui` Step 3: `Label` or `step dlc-setup`), followed by `step extract-outliers` after a pilot prediction pass to enrich high-velocity postures.

### Minimum Global Label Requirement (`build-lp`)
During `build-lp`, any bodypart with fewer than **3 complete `(x, y)` annotations** globally across all cameras is excluded in memory from generated LP datasets (reported as `Bodyparts dropped` in the step summary) without modifying `config.yml`.

### Propagating Corrected Labels Downstream
`build-lp --force` updates datasets under `projects/` only; it does not overwrite previously trained checkpoints under `outputs/`, existing CSVs in `predictions/`, or videos in `labeled_videos/`. After editing labels in the Web Platform annotator (Step 3: `Label`) or DeepLabCut, regenerate downstream artifacts explicitly:

```bash
behavior-pipeline step build-lp --singleview --force
behavior-pipeline step train --singleview --force 0,1,2
behavior-pipeline step predict --singleview --force
behavior-pipeline step eks --singleview --force
behavior-pipeline step eks2anipose --singleview --force
behavior-pipeline step triangulate --singleview --force
```

For WSL filesystem quirks, calibration boundary distortion, and troubleshooting, consult [`docs/known_issues.md`](docs/known_issues.md).

---

## 8. Complete CLI Reference

### `behavior-pipeline ui`
Launches the FastAPI + Uvicorn browser control plane backed by SQLite WAL state (`~/.behavior_pipeline/web_state.db`) and live WebSocket streaming (`/ws/events`).
- `--host STR`: Bind address for the HTTP server (default: `127.0.0.1`).
- `--port INT`: TCP port for the HTTP server (default: `8765`).
- `--config PATH`: Default project `config.yml` path loaded on startup (default: `config.yml`).
- `--open-browser`: Open the default system web browser automatically after server startup.

### `behavior-pipeline setup-envs`
Interactive mapper and installer for `bp_lightning-pose-eks`, `bp_anipose`, and (optionally) `bp_deeplabcut`. Writes `~/.behavior_pipeline_envs.json`.

### `behavior-pipeline status`
Prints completion states and timestamps from `<analysis_root>/pipeline_state.json` grouped by `LOCAL`, `HPC`, and `3D` phases. Accepts `--config`, `--projects-root`, `--analysis-root`.

### `behavior-pipeline ingest`
- `--dropzone PATH [PATH ...]`: One or more raw recording root directories (required unless `--calibration-source` is used).
- `--output PATH`: Destination directory for `run_YYYYMMDD_HHMMSS/` and `config.yml` (required).
- `--config PATH`: Optional path to `config.yml` (defaults to `<output>/config.yml` when present).
- `--calibration-source DIR`: Convert per-camera calibration videos to H.264 and scaffold `<output>/calibration/` without ingesting trial data.
- `--workers INT`: Concurrent FFmpeg workers (default: `3`).
- `--crf INT`: H.264 Constant Rate Factor (default: `15`).
- `--gop INT`: H.264 keyframe interval (default: `1`).
- `--preset STR`: H.264 encoder preset (default: `slow`).
- `--force`: Re-verify existing outputs (reuses latest `run_*` folder containing data).
- `--flexible-layout` / `--no-flexible-layout`: Enable/disable arbitrary-depth multi-container discovery (`.avi`, `.mp4`, `.mkv`, `.mov`) without `YYYY-MM-DD` date directory requirements (enabled automatically under `--convert-only` or when `conversion.flexible_layout: true` in `config.yml`).
- `--convert-only`: Transcode videos and write `conversion_ledger.csv` / `.ingest_complete` without bootstrapping `config.yml` or running `step preflight`.
- `--smart-sync` / `--no-smart-sync`: Enable/disable timestamp sidecar frame-drop duplication (`bonsai_tsv` / `generic_table`; skipped automatically under `sync.mode: video_only`; default: `--smart-sync`).

### `behavior-pipeline phase {local,hpc,3d}` and `behavior-pipeline step <step_name>`
**Shared Configuration & Model Flags:**
- `--config PATH`: Path to `config.yml` (default: `config.yml`, with Auto-CD discovery).
- `--analysis-root PATH`: Override `paths.analysis_root` for this invocation.
- `--projects-root PATH`: Override `paths.projects_root` for this invocation.
- `--model-dir PATH`: Override and persist `paths.model_dir` in `config.yml`.
- `--model-tag STR`: Override and persist `paths.active_model_tag` (use `""` for `default`; `_sv`/`_mv` appended automatically).
- `--multiview` / `--singleview`: Toggle 3D PCA multiview vs 2D singleview mode and persist `lightning_pose.multiview`.
- `--use-temporal`: Add temporal loss (`["pca_multiview", "temporal"]`) to `multiview_overrides` and persist to `config.yml`.
- `--model-ensemble-size INT`: Override `ensemble_size` for prediction/EKS slot bounds.
- `--calibration-dir PATH`: Override and persist `paths.calibration_root` in `config.yml`.
- `--score-threshold FLOAT`: Override and persist `anipose.triangulation.score_threshold` (`0.0` to `1.0`).
- `--force [SLOTS ...]`: Force re-execution of completed steps; for `train`, `predict`, and `eks`, optionally pass slot indices (e.g., `--force 0,2`).
- `--parallel` / `--no-parallel`: Toggle multiprocessing in `visualize-3d`.
- `--n-workers INT`: Worker count for `visualize-3d` and `label-videos`.
- `--trail-len INT`: Historical frame tail length for 3D trajectory videos (default: `230`).
- `--static-only`: Skip MP4 animation in `visualize-3d` and produce static 3-view PNGs only.

**Step-Specific Flags (`behavior-pipeline step` only):**
- `--n INT`: `[train]` Train incomplete slots until `N` total slots (`1..5`) are complete.
- `--views STR`: `[train]` Comma-separated camera subset to train (e.g., `FaceCam,FrontCam`).
- `--max-epochs INT`: `[train]` Override `training.max_epochs` for the current run.
- `--training-mode {parallel,serial-slots}`: `[train]` Concurrent scheduling (`parallel`, default) vs per-slot barrier (`serial-slots`).
- `--frame-selection {uniform,kmean,mixed}`: `[dlc-setup]` Initial frame sampling strategy.
- `--add-frames INT`: `[dlc-setup]` Append `N` additional frames per trial to an existing DLC project.
- `--threshold FLOAT`: `[extract-outliers]` Likelihood threshold for low-confidence detection (default: `0.6`).
- `--max-frames INT`: `[extract-outliers]` Maximum diverse outlier frames extracted via K-Means (default: `50`).
- `--jump-threshold FLOAT`: `[extract-outliers]` Single-frame pixel displacement threshold for high-confidence jump errors (default: `50.0`).

### `behavior-pipeline ssim-audit`
- `--raw DIR`: Root directory of original `.avi` recordings (required).
- `--converted DIR`: Root directory of converted `.mp4` recordings (required).
- `--output CSV`: Output CSV path (default: `<converted>/outputs/ssim_report.csv`).
- `--workers INT`: Concurrent FFmpeg SSIM workers (default: `2`).

### `behavior-pipeline render`
Accepts shared `--config`, `--projects-root`, `--analysis-root`, `--model-dir`, `--model-tag`, `--multiview`/`--singleview`, `--use-temporal`, plus:
- `--quality STR`: Specific quality tag to render (auto-discovers all tags across trials if omitted).
- `--mode {singleview,multiview}`: Model architecture to render (default: `singleview`).
- `--filter {raw,eks,both}`: Prediction layer filter (default: `both`).
- `--quality-markers`: Composite multi-quality alpha-blended validation markers.
- `--crf INT`: Output H.264 CRF (default: `15`).
- `--gop INT`: Output H.264 GOP (default: `1`).
- `--output-fps INT`: Output video frame rate (default: `30`).
- `--likelihood-threshold FLOAT`: Minimum likelihood to render a keypoint (default: `0.6`).
- `--dry-run`: `[--quality-markers]` List discovered render jobs without encoding.

### `behavior-pipeline evaluate`
Accepts shared `--config`, `--projects-root`, `--analysis-root`, `--model-dir`, `--model-tag`, `--multiview`/`--singleview`, `--use-temporal`, plus:
- `--metric {compression,gradient}`: Euclidean pixel error vs baseline (`compression`, default) or static 3D time-gradient plot (`gradient`).
- `--mode {singleview,multiview}`: Primary model mode (default: `singleview`).
- `--baseline STR`: Reference quality tag for zero-error baseline (default: `test_raw`).
- `--outdir PATH`: Output directory (default: `outputs/evaluation`).
- `--camera-comparison`: Generate cross-camera mean +/- SEM summary plot.
- `--model-comparison`: Generate model/quality comparison summary plot.
- `--slot-comparison`: Generate per-slot vs ensemble-mean raincloud plots per camera.
- `--compare-mode {singleview,multiview}`: Overlay a second tracking paradigm on plots and CSV exports.
- `--export-errors-csv`: Export full per-trial frame error table to `<outdir>/<cam>_<mode>_errors.csv`.
- `--input-csv PATH`: `[--metric gradient]` Input `pose-3d` CSV path (default: `pose-3d/trial_.csv`, resolved across configured trials).

### `behavior-pipeline visualize-3d` (Standalone Single-CSV Renderer)
Accepts shared base, model, and visualization flags (`--parallel`/`--no-parallel`, `--n-workers`, `--trail-len`, `--static-only`), plus:
- `--input PATH`: Input Anipose `pose-3d` CSV path (required).
- `--outdir PATH`: Output directory (default: `outputs/3d_triangulation`).
- `--anipose-viz`: Delegate rendering to `anipose run-viz`.
- `--anipose-dir PATH`: Anipose project root containing `config.toml` (required with `--anipose-viz`).

---

### Local Graphify code graph

Run the graph build from the base Conda environment. It uses Graphify's local code parsers and community clustering, with zero model calls. Graphify 0.9.38 is the tested `graphifyy` release.

```bash
conda run -n base python scripts/graphify_local.py
```

The command writes `graph.json` and `GRAPH_REPORT.md` under `.graphify-local/graphify-out/`. A copy of Graphify's pinned `vis-network.min.js` in that directory enables `graph.html` for offline browsing. The build verifies the library checksum and uses the local copy. The separate output directory keeps the offline graph available when the Git hook rebuilds `graphify-out/`. [Pinned browser library](https://unpkg.com/vis-network@9.1.6/standalone/umd/vis-network.min.js)

## 9. Documentation Index

| Document | Scope |
|---|---|
| [`docs/daily_lab_routine.md`](docs/daily_lab_routine.md) | Operational runbook for Web UI and CLI daily ingestion, HPC backlog automation, inference, active learning, and `avialsync` export |
| [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) | Web Platform architecture, `ComputeProfile` / Slurm `BacklogCoordinator`, display guards, GPU VRAM scheduling, WSL2 DALI, and declarative N-view `virtual_cameras` |
| [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) | Multi-container FFmpeg ingestion, `SyncSpec` (`bonsai_tsv`, `generic_table`, `video_only`), `adopt`, preflight math, native frame extraction, and atomic `CollectedData_*.csv` storage |
| [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) | Checkerboard/ChArUco calibration, virtual-camera video splitting, 3D volume coverage, dynamic-nesting triangulation, 3-view 3D plots, and `avialsync` export |
| [`docs/04_active_learning_and_training.md`](docs/04_active_learning_and_training.md) | Multi-quality training, native browser vs DLC multi-camera annotation, ensemble slot scaling, outlier extraction heuristics, and partial-label rules |
| [`docs/05_analytics_and_plots.md`](docs/05_analytics_and_plots.md) | Interpretation guide for SSIM audits, 3D orthographic/animated plots, raincloud error distributions, CSV error exports, and Web UI static diagnostics |
| [`docs/06_file_layout.md`](docs/06_file_layout.md) | Authoritative directory, `config.yml`, `~/.behavior_pipeline/`, `tracking_export/`, metadata sidecar, `TAG_STEPS`, and sentinel reference |
| [`docs/07_web_ui_and_hpc_sessions.md`](docs/07_web_ui_and_hpc_sessions.md) | Complete screenshot-guided pure-UI operational manual (Steps 1–8), local/WSL & remote HPC Conda mapping, 2FA/SSH `ControlMaster` login, disconnect-safe `tmux`/Slurm reconnection, and programmatic UI screenshot generation |
| [`docs/environments.md`](docs/environments.md) | Conda environment isolation architecture, optional `bp_deeplabcut` behavior, `setup-envs` / Web UI provisioning, and manual package specifications |
| [`docs/known_issues.md`](docs/known_issues.md) | Documented failure modes and resolutions (WSL ghost directories, NTFS write locks, DALI NVDEC, K-Means bounds, calibration warp) |
