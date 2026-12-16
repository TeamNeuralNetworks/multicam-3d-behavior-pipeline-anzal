# Multi-Camera 3D Animal Behavior Tracking Pipeline

`behavior-pipeline` converts synchronized multi-camera animal behavior recordings (`.avi`, `.mp4`, `.mkv`, `.mov`) into 2D pose trajectories and calibrated 3D world coordinates. Stages can be executed through the browser interface (`behavior-pipeline ui`) or the command-line interface, locally or on a remote GPU server / HPC cluster. Exported 3D trajectories and camera manifests open directly in `avialsync` (https://avialsync.readthedocs.io/en/stable/index.html) for synchronized multi-view playback.

---

## Installation

> [!IMPORTANT]
> **Linux and Ubuntu on WSL2 only — native Windows Python is not supported.**
> On a Windows workstation, run all terminal commands inside **Ubuntu (WSL2)**; the web interface opens normally in your Windows browser.

| Windows Workstation Component | Where to Use It |
|---|---|
| **Terminal** | **Ubuntu (WSL2)** (`user@pc:~$`), not PowerShell (`PS C:\>`) or Windows Anaconda Prompt |
| **Windows drives (`C:\`, `D:\`)** | Accessible inside Ubuntu and the UI folder browser at `/mnt/c/...` and `/mnt/d/...` |
| **Web browser** | `http://127.0.0.1:8765` in Windows Chrome, Edge, or Firefox |

### 1. System Prerequisites

#### Windows Workstation (Ubuntu on WSL2)
1. If Ubuntu on WSL2 is not yet installed, open **Windows PowerShell as Administrator** once, run the command below, restart Windows if prompted, and open **Ubuntu** from the Start Menu to finish creating your Linux user account:
   ```powershell
   wsl --install -d Ubuntu
   ```
2. Inside the **Ubuntu (WSL2)** terminal (`user@pc:~$`), install the required Linux packages and Miniforge (skip the Miniforge commands if `which conda` already points to `/home/...`):
   ```bash
   sudo apt update
   sudo apt install -y git curl ffmpeg openssh-client rsync tmux libgl1 libglib2.0-0t64
   # (On Ubuntu 22.04, replace libglib2.0-0t64 with libglib2.0-0)

   curl -fsSL -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
   bash Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
   "$HOME/miniforge3/bin/conda" init bash
   source ~/.bashrc

   which conda python ffprobe
   ```

<details>
<summary>Native Linux Workstation or HPC Cluster (and OS vs. Conda vs. pip packages)</summary>

- **Ubuntu 24.04 / 22.04 workstation (with `sudo`)**:
  ```bash
  sudo apt update && sudo apt install -y git ffmpeg openssh-client rsync tmux libgl1 libglib2.0-0t64
  ```
- **Shared Linux GPU server or HPC cluster (no `sudo`)**: Skip `apt`. Step 2 below installs `ffmpeg` and `ffprobe` directly from `conda-forge`. If `rsync`, `ssh`, or `tmux` are missing on the host, append `rsync openssh tmux` to the `conda create` command in Step 2.

**Why `apt`, `conda`, and `pip` are separate:**
`pip` installs Python libraries inside a single virtual environment; it cannot install Linux graphics libraries (`libgl1`, required by OpenCV) or standalone command-line programs (`ffmpeg`, `ffprobe`, `ssh`, `rsync`, `tmux`). Always install `ffmpeg` via `apt` or `conda install -c conda-forge ffmpeg` (`pip install imageio-ffmpeg` does not include `ffprobe`).

</details>

### 2. Install `behavior-pipeline`

```bash
cd ~
git clone https://github.com/TeamNeuralNetworks/multicam-3d-behavior-pipeline-anzal.git
cd multicam-3d-behavior-pipeline-anzal

conda create -n behavior-pipeline -c conda-forge python=3.10 pip ffmpeg -y
conda activate behavior-pipeline
python -m pip install -e .
```

### 3. Configure Processing Environments (`setup-envs`)

The pipeline coordinates separate scientific packages—**Lightning Pose + EKS** (2D pose training and tracking) and **Anipose** (3D camera calibration and triangulation)—that depend on incompatible Python and GPU library versions if installed together.

`setup-envs` creates or links an isolated Conda environment for each tool once and records their paths in `~/.behavior_pipeline_envs.json`. After this one-time step, remain in `behavior-pipeline`; the pipeline dispatches each stage to its required environment automatically.

| Environment | Required? | Pipeline Steps |
|---|---|---|
| **`behavior-pipeline`** *(installed above)* | **Yes** | Browser UI (`ui`), **1. Rig**, **2. Ingest** (video conversion & sync verification), **3. Label** (browser frame extraction, labeling & `build-lp`), `extract-outliers`, `visualize-3d`, and **8. Export** |
| **`bp_lightning-pose-eks`** | **For 2D training & tracking** *(not required for video conversion or labeling)* | **4. Train** (`step train`) and **5. Track** (`step predict`, `step eks`) |
| **`bp_anipose`** | **For 3D calibration & 3D reconstruction** *(not required for 2D-only or video conversion)* | **5. Track -> Format 2D** (`step eks2anipose`), **6. Calibrate** (`step calibrate`), and **7. Triangulate** (`step triangulate`) |
| **`bp_deeplabcut`** | **Optional** *(not required when labeling in the Browser UI)* | Legacy desktop DeepLabCut / Napari window from the CLI (`step dlc-label`, `step label-<cam>`) |

Provision or map these environments from the CLI (or via the **System** menu in the Browser UI):

```bash
conda activate behavior-pipeline
behavior-pipeline setup-envs
```

*(On WSL2 hosts, `setup-envs`, the **System** menu, and the `train` / `predict` launchers automatically apply the NVIDIA DALI CPU video-reader patch and prioritize `/usr/lib/wsl/lib` CUDA drivers. See [`docs/environments.md`](docs/environments.md) for manual specifications and [`docs/known_issues.md`](docs/known_issues.md) for troubleshooting.)*

---

## Quickstart: Browser Interface

```bash
conda activate behavior-pipeline
behavior-pipeline ui --host 127.0.0.1 --port 8765 --open-browser
```

Open `http://127.0.0.1:8765` in your browser if a tab does not open automatically.

![Behavior Pipeline workflow chooser](docs/images/ui_preview_start.png)

| Workflow | Purpose |
|---|---|
| **Track new recordings** | Import raw recordings or adopt existing MP4s, verify camera synchronization, run 2D tracking with an existing model, and reconstruct 3D coordinates. |
| **Train a new model** | Configure a rig workspace, verify recordings, label synchronized multi-camera frames in the browser, and train a model locally or on a cluster. |
| **Convert videos only** | Batch-convert raw recordings (`.avi`, `.mp4`, `.mkv`, `.mov`) into H.264 `.mp4` files without setting up pose tracking. |

The top navigation bar organizes the full pipeline into eight stages:
1. **Rig** — Select a workspace folder, list camera names and keypoints, and optionally define virtual mirror crop regions ([`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md), [`config_template.yml`](config_template.yml)).
2. **Ingest** — Transcode raw videos (or adopt existing `.mp4` folders) and verify inter-camera synchronization ([`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md)).
3. **Label** — Sample matched frames across cameras, annotate landmarks in the browser, and build the training dataset ([`docs/04_active_learning_and_training.md`](docs/04_active_learning_and_training.md)).
4. **Train** — Train a Lightning Pose ensemble locally or submit a detached cluster job ([`docs/04_active_learning_and_training.md`](docs/04_active_learning_and_training.md), [`docs/07_web_ui_and_hpc_sessions.md`](docs/07_web_ui_and_hpc_sessions.md)).
5. **Track** — Run 2D inference, apply Ensemble Kalman Smoothing (EKS), and format 2D files for Anipose ([`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md), [`docs/07_web_ui_and_hpc_sessions.md`](docs/07_web_ui_and_hpc_sessions.md)).
6. **Calibrate** — Configure checkerboard or ChArUco board parameters and solve 3D camera calibration ([`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md)).
7. **Triangulate** — Reconstruct calibrated 3D coordinates (`x, y, z`) and generate 3-view trajectory plots ([`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md)).
8. **Export** — Export verified 3D CSVs and manifests for `avialsync` playback and inspect evaluation plots ([`docs/05_analytics_and_plots.md`](docs/05_analytics_and_plots.md), [`docs/06_file_layout.md`](docs/06_file_layout.md)).

Configuration forms display live persistence badges (`Unsaved changes` -> `Saving...` -> `Saved`) and viewport-pinned notifications, and starting any background job automatically opens the **Console** drawer with live subprocess milestones and error diagnostics.

![Synchronized multi-camera labeling studio](docs/images/ui_preview_label.png)

See the [Browser UI Guide](docs/07_web_ui_and_hpc_sessions.md) and [Daily Lab Routine](docs/daily_lab_routine.md) for annotated screenshots and step-by-step details.

---

## Command-Line Workflows

All stages can also be executed directly from the terminal or in batch scripts on a server.

<details>
<summary>Standalone Video Conversion (MP4 Only)</summary>

Requires only the base `behavior-pipeline` environment (`ffmpeg` and `ffprobe`):

```bash
conda activate behavior-pipeline
behavior-pipeline ingest \
  --dropzone /path/to/raw_videos \
  --output   /path/to/converted_mp4s \
  --convert-only \
  --no-smart-sync
```

</details>

<details>
<summary>Inference on New Recordings (Pre-Trained Model)</summary>

```bash
conda activate behavior-pipeline

# 1. Convert new recordings and verify camera synchronization
behavior-pipeline ingest --dropzone /path/to/new_raw_session --output /path/to/experiment_data
cd /path/to/experiment_data

# 2. Predict 2D poses, smooth with EKS, and format for Anipose
behavior-pipeline step predict --model-tag default --model-dir /path/to/trained_models
behavior-pipeline step eks
behavior-pipeline step eks2anipose

# 3. Triangulate 3D coordinates using existing calibration and save 3D plots
behavior-pipeline step triangulate --calibration-dir /path/to/existing_calibration
behavior-pipeline step visualize-3d --static-only
```

</details>

<details>
<summary>Initial Model Training from Raw Videos (CLI)</summary>

```bash
conda activate behavior-pipeline

# 1. Convert trial videos and calibration board videos
behavior-pipeline ingest --dropzone /path/to/raw_avis --output /path/to/experiment_data
behavior-pipeline ingest --calibration-source /path/to/raw_calib_videos --output /path/to/experiment_data
cd /path/to/experiment_data

# 2. Extract frames, label landmarks, and build the Lightning Pose dataset
# (Labeling in 'behavior-pipeline ui' Step 3 annotates all cameras simultaneously without bp_deeplabcut)
behavior-pipeline step dlc-setup --frame-selection mixed
behavior-pipeline step dlc-label
behavior-pipeline step build-secondary
behavior-pipeline step label-face
behavior-pipeline step build-lp --singleview      # Or --multiview

# 3. Train, predict, smooth, and format 2D poses (GPU required for train & predict)
behavior-pipeline step train --n 3
behavior-pipeline step predict
behavior-pipeline step eks
behavior-pipeline step eks2anipose

# 4. Solve camera calibration, triangulate 3D coordinates, and render plots
behavior-pipeline step calibrate
behavior-pipeline step triangulate
behavior-pipeline step visualize-3d --static-only
```

*(Grouped phase execution is also supported via `behavior-pipeline phase local`, `behavior-pipeline phase hpc`, and `behavior-pipeline phase 3d`.)*

</details>

<details>
<summary>HPC Backlog Processing Under Disk Quotas</summary>

Use **Step 5 (Track) -> Cluster -> Automated HPC Batch Loop** in the Browser UI, or run the scripts in [`scripts/`](scripts/) after setting the host/path variables at the top of each script:

```bash
# 1. Local WSL: Upload an untracked batch within your cluster disk budget
./scripts/sync_new_trials_to_hpc.sh --tag default_sv --budget-gb 150

# 2. On HPC: Track and triangulate the uploaded batch
behavior-pipeline step predict
behavior-pipeline step eks
behavior-pipeline step eks2anipose
behavior-pipeline step triangulate

# 3. Local WSL: Download 2D/3D results back to local storage
./scripts/sync_from_hpc.sh

# 4. On HPC: Preview and remove raw videos ONLY for trials with verified 3D CSVs
./scripts/cleanup_hpc_videos.sh --tag default_sv
./scripts/cleanup_hpc_videos.sh --tag default_sv --yes
```

</details>

<details>
<summary>Active Learning & Outlier Relabeling</summary>

To refine tracking accuracy on new animals or lighting conditions:
1. Extract diverse low-confidence or high-displacement frames:
   ```bash
   behavior-pipeline step extract-outliers --threshold 0.6 --jump-threshold 50.0 --max-frames 50
   ```
2. Open **Step 3 (Label)** in `behavior-pipeline ui`, set **Session Filter** to **Outlier Sessions Only**, annotate the extracted frames, and save.
3. Rebuild the dataset and re-execute downstream steps with `--force`:
   ```bash
   behavior-pipeline step build-lp --singleview --force
   behavior-pipeline step train --singleview --force 0,1,2
   behavior-pipeline step predict --singleview --force
   behavior-pipeline step eks --singleview --force
   behavior-pipeline step eks2anipose --singleview --force
   behavior-pipeline step triangulate --singleview --force
   ```

*(Note: Any bodypart with fewer than 3 complete `(x, y)` labels across all cameras is skipped during `build-lp` without altering `config.yml`.)*

</details>

---

## Reference

<details>
<summary>Pipeline Steps Overview (Environment, Hardware, Inputs & Outputs)</summary>

| Order | Command / Step | Phase | Hardware | Conda Environment | Inputs | Outputs |
|---:|---|---|---|---|---|---|
| 0a | `setup-envs` | Setup | CPU | `behavior-pipeline` | Conda environments | `~/.behavior_pipeline_envs.json` |
| 0b | `ui` | Web UI | CPU | `behavior-pipeline` | `config.yml` | Browser UI, `CollectedData_*.csv`, `tracking_export/` |
| 1a | `ingest` | `local` | CPU | `behavior-pipeline` | Raw videos + optional timestamp files | `<output>/run_YYYYMMDD_HHMMSS/` MP4s, `conversion_ledger.csv` |
| 1b | `ingest --calibration-source` | Setup | CPU | `behavior-pipeline` | Board videos | `<output>/calibration/calibration/<Cam>.mp4`, `config.toml` |
| 1c | `step adopt` | `local` | CPU | `behavior-pipeline` | Existing `.mp4` trial folders | `conversion_ledger.csv`, `.ingest_complete`, `config.yml` |
| 1d | `ssim-audit` *(optional)* | Audit | CPU | `behavior-pipeline` | Raw `.avi` + converted `.mp4` folders | `<converted>/outputs/ssim_report.csv` |
| 2 | `step preflight` | `local` | CPU | `behavior-pipeline` | Trial `.mp4` files + sync sidecars | `.preflight_ok` or `.preflight_failed` per trial |
| 3 | `step dlc-setup` | `local` | CPU | `behavior-pipeline` *(native)* or `bp_deeplabcut` | Reference `.mp4` videos | `projects/<RefCam>_DLC-.../` + extracted `.png` frames |
| 3b | `step repath-dlc` | `local` | CPU | `behavior-pipeline` | Copied `projects/*_DLC*/config.yaml` | Updated `project_path` and `video_sets` paths |
| 4 | `step dlc-label` *(or UI `Label`)* | `local` | Browser or Desktop Display | `behavior-pipeline` *(UI)* or `bp_deeplabcut` *(CLI)* | Extracted `.png` frames | `CollectedData_<scorer>.csv` & `.h5` |
| 5 | `step build-secondary` | `local` | CPU | `behavior-pipeline` *(native)* or `bp_deeplabcut` | Reference frame numbers + other camera `.mp4`s | `projects/<Cam>_DLC-.../` matched `.png` frames |
| 6 | `step label-<camera>` *(CLI only)* | `local` | Desktop Display | `bp_deeplabcut` | Secondary camera `.png` frames | `CollectedData_<scorer>.csv` per camera |
| 7 | `step build-lp` | `local` | CPU | `behavior-pipeline` | `CollectedData_*.csv` + trial `.mp4` links | `projects/LP_<Cam>_<tag>/` (and `LP_Multiview_<tag>/`) |
| 8 | `step train` | `hpc` | **NVIDIA GPU** | `bp_lightning-pose-eks` | `projects/LP_*` datasets | `outputs/<tag>/{single,multiview}/model_<0..4>/` checkpoints |
| 9 | `step predict` | `hpc` | **NVIDIA GPU** | `bp_lightning-pose-eks` | Trained `.ckpt` weights + trial `.mp4`s | `<trial>/predictions/<tag>/model_<slot>/<Cam>.csv` |
| 9b | `step extract-outliers` *(optional)* | `local` | CPU | `behavior-pipeline` | Prediction CSVs + trial `.mp4`s | `projects/<Cam>_DLC-.../labeled-data/outliers_<ts>/` |
| 10 | `step eks` | `hpc` | Multi-CPU | `bp_lightning-pose-eks` | Per-slot `<Cam>.csv` predictions | `<trial>/predictions/<tag>/<Cam>_eks.csv` |
| 11 | `step eks2anipose` | `hpc` | Multi-CPU | `bp_anipose` | `<Cam>_eks.csv` + crop/flip settings | `<trial>/pose-2d/<tag>/<Cam>.h5` |
| 12 | `step label-videos` *(optional)* | `hpc` | CPU + FFmpeg | `behavior-pipeline` | Trial `.mp4` + prediction CSVs | `<trial>/labeled_videos/*.mp4` overlays |
| 13 | `step calibrate` | `3d` | CPU | `bp_anipose` | `config.toml` + calibration `.mp4`s | `<calibration_root>/calibration.toml` |
| 14 | `step triangulate` | `3d` | CPU | `bp_anipose` | `calibration.toml` + `pose-2d/<tag>/*.h5` | `<trial>/pose-3d/<tag>/*.csv` |
| 15 | `step visualize-3d` | `3d` | Multi-CPU | `behavior-pipeline` | `pose-3d/<tag>/*.csv` | `<analysis_root>/outputs/3D_trajectory/{static_plots,videos}/` |
| — | `evaluate` / `render` / `status` | Utility | CPU | `behavior-pipeline` | Prediction / 3D CSVs / `pipeline_state.json` | `outputs/evaluation/`, custom overlays, status summary |

</details>

<details>
<summary>Output Directory Structure (Workspace, Models & Run Folders)</summary>

```text
~/.behavior_pipeline/                              # Host-level Web UI state and saved server profiles
├── web_state.db
└── compute_profiles.json

<workspace_root>/
├── config.yml                                     # Project settings (cameras, bodyparts, sync, active run/tag)
├── projects/                                      # Extracted frames, labels (CollectedData_*.csv), and LP datasets
│   ├── <Cam>_DLC-<scorer>-YYYY-MM-DD/
│   ├── LP_<Cam>_<tag>/
│   └── multiview/LP_Multiview_<tag>/
├── outputs/                                       # Trained model checkpoints (kept separate from video run folders)
│   ├── <tag>/single/model_0..model_4/<Cam>/
│   ├── <tag>/multiview/model_0..model_4/
│   └── evaluation/
└── run_YYYYMMDD_HHMMSS/                           # One run folder per imported video batch
    ├── pipeline_state.json
    ├── calibration/calibration.toml               # Solved 3D camera calibration
    ├── tracking_export/                           # Verified avialsync export bundle (*__pose3d.csv + avialsync_manifest.json)
    ├── outputs/
    │   ├── hardware_analysis/                     # conversion_ledger.csv & .ingest_complete
    │   ├── ssim_report.csv
    │   └── 3D_trajectory/{static_plots,videos}/
    └── <trial_folder>/
        ├── <Cam>.mp4 & timestamp files
        ├── .preflight_ok / .preflight_failed
        ├── predictions/<tag>/                     # Raw model_<slot>/<Cam>.csv and smoothed <Cam>_eks.csv
        ├── pose-2d/<tag>/<Cam>.h5                 # Anipose 2D HDF5 files
        ├── pose-3d/<tag>/*.csv                    # Calibrated 3D coordinates (x, y, z)
        └── labeled_videos/*.mp4                   # Optional 2D overlay videos
```

See [`docs/06_file_layout.md`](docs/06_file_layout.md) for the complete file and metadata specification.

</details>

<details>
<summary>Virtual / Mirror Cameras & WSL2 GPU Video Patch Details</summary>

### Virtual / Mirror Cameras (`virtual_cameras`)
When a single physical camera captures both a direct view and a mirror view within the same frame, define the crop regions visually in **Step 1 (Rig)** of `behavior-pipeline ui` or under `virtual_cameras` in `config.yml`:

```yaml
virtual_cameras:
  SideCam:
    source_camera: SideCam
    crop: [0, 0, 720, 1080]          # [x1, y1, x2, y2] in pixels
    flip_horizontal: false
    flip_vertical: false
  MirrorSideCam:
    source_camera: SideCam
    crop: [720, 0, 1440, 1080]
    flip_horizontal: true
    flip_vertical: false
```

During calibration and 2D formatting (`eks2anipose`), the pipeline automatically splits and reflects these views into their respective camera coordinate frames.

### Manual WSL2 NVIDIA DALI Patch Check
WSL2 does not expose hardware NVDEC video decoding to NVIDIA DALI. `behavior-pipeline setup-envs`, the **System** menu in `behavior-pipeline ui`, and the `step train` / `step predict` launchers all verify and apply the CPU-decode patch automatically on WSL2 (leaving native Linux and HPC NVDEC untouched). To inspect or test DALI video decoding manually inside a custom `bp_lightning-pose-eks` environment on WSL2:

```bash
conda activate bp_lightning-pose-eks
python scripts/patch_dali_wsl2.py
python scripts/test_dali_video.py /path/to/sample_trial/SideCam.mp4
```

*(Do not apply this patch on native Linux servers or HPC clusters; pass `--revert` to restore default NVDEC decoding.)*

</details>

<details>
<summary>Complete CLI Flag Reference</summary>

### `behavior-pipeline ui`
- `--host STR`: Bind address (default: `127.0.0.1`).
- `--port INT`: TCP port (default: `8765`).
- `--config PATH`: Workspace `config.yml` to load on startup (default: `config.yml`).
- `--open-browser` / `--no-browser`: Open or suppress automatic browser launch.
- `--keep-alive`: Keep the server running after the browser tab closes.

### `behavior-pipeline setup-envs` & `behavior-pipeline status`
- `setup-envs`: Interactive installer/mapper for `bp_lightning-pose-eks`, `bp_anipose`, and optional `bp_deeplabcut`.
- `status`: Prints step completion states from `pipeline_state.json` (`--config`, `--analysis-root`, `--projects-root`).

### `behavior-pipeline ingest`
- `--dropzone PATH [PATH ...]`: One or more raw recording folders.
- `--output PATH`: Destination folder for `run_YYYYMMDD_HHMMSS/` and `config.yml`.
- `--calibration-source DIR`: Convert calibration board videos into `<output>/calibration/`.
- `--workers INT`: Parallel FFmpeg workers (default: `3`).
- `--crf INT`: H.264 quality factor (`0` = lossless, `15` = visually lossless default).
- `--gop INT`: Keyframe interval (default: `1`, every frame is a keyframe).
- `--preset STR`: Encoder preset (default: `slow`).
- `--convert-only`: Convert videos and write `conversion_ledger.csv` without touching `config.yml` or running `preflight`.
- `--flexible-layout` / `--no-flexible-layout`: Discover videos (`.avi`, `.mp4`, `.mkv`, `.mov`) at any folder depth.
- `--smart-sync` / `--no-smart-sync`: Enable/disable timestamp-based dropped-frame repair during conversion.
- `--force`: Re-verify or re-convert existing outputs.

### `behavior-pipeline step <name>` & `behavior-pipeline phase {local,hpc,3d}`
- Shared flags: `--config PATH`, `--analysis-root PATH`, `--projects-root PATH`, `--model-dir PATH`, `--model-tag STR`, `--multiview` / `--singleview`, `--use-temporal`, `--model-ensemble-size INT`, `--calibration-dir PATH`, `--score-threshold FLOAT`, `--force [SLOTS ...]`, `--parallel` / `--no-parallel`, `--n-workers INT`, `--trail-len INT`, `--static-only`.
- Step-only flags:
  - `train`: `--n INT` (target ensemble slots `1..5`), `--views CAM1,CAM2`, `--max-epochs INT`, `--training-mode {parallel,serial-slots}`.
  - `dlc-setup`: `--frame-selection {uniform,kmean,mixed}`, `--add-frames INT`.
  - `extract-outliers`: `--threshold FLOAT` (default `0.6`), `--jump-threshold FLOAT` (default `50.0`), `--max-frames INT` (default `50`).

### `ssim-audit`, `render`, `evaluate`, and `visualize-3d`
- `behavior-pipeline ssim-audit --raw DIR --converted DIR [--output CSV] [--workers 2]`
- `behavior-pipeline render [--mode {singleview,multiview}] [--filter {raw,eks,both}] [--crf 15] [--output-fps 30]`
- `behavior-pipeline evaluate [--metric {compression,gradient}] [--mode {singleview,multiview}] [--camera-comparison] [--slot-comparison] [--export-errors-csv]`
- `behavior-pipeline visualize-3d --input PATH [--outdir PATH] [--static-only]`

</details>

<details>
<summary>Auxiliary Scripts (scripts/, Source Checkout Only)</summary>

*(Included when cloning the Git repository; omitted from standalone `pip` wheel distributions.)*

| Script | Host | Purpose |
|---|---|---|
| [`scripts/sync_to_hpc.sh`](scripts/sync_to_hpc.sh) | Local WSL / Linux | Initial `rsync` upload of extracted projects, calibration, and config to an HPC cluster (`--dry-run` supported). |
| [`scripts/sync_new_trials_to_hpc.sh`](scripts/sync_new_trials_to_hpc.sh) | Local WSL / Linux | Uploads untracked trials up to `--budget-gb <N>` or `--per-group <N>` per experiment folder. |
| [`scripts/sync_from_hpc.sh`](scripts/sync_from_hpc.sh) | Local WSL / Linux | Downloads trained weights, 2D predictions, `pose-2d`, and `pose-3d` outputs back locally. |
| [`scripts/cleanup_hpc_videos.sh`](scripts/cleanup_hpc_videos.sh) | HPC Cluster | Deletes raw videos on HPC **only** for trials that already have verified `pose-3d` CSVs (dry-run by default; pass `--yes` to delete). |
| [`scripts/export_tracking_csvs.py`](scripts/export_tracking_csvs.py) | Local WSL / Linux | Exports verified 3D CSVs and camera manifest into `<analysis_root>/tracking_export/` for `avialsync`. |
| [`scripts/patch_dali_wsl2.py`](scripts/patch_dali_wsl2.py) | Local WSL2 | Applies or reverts (`--revert`) the WSL2 CPU video-reader patch in `bp_lightning-pose-eks`. |
| [`scripts/test_dali_video.py`](scripts/test_dali_video.py) | WSL2 / Linux | Tests NVIDIA DALI video loading on a sample `.mp4` before starting `step train`. |
| [`scripts/inspect_3d_orientation.py`](scripts/inspect_3d_orientation.py) | Local Workstation | Exports interactive 3D HTML plots from a `pose-3d` CSV to inspect arena axes. |
| [`scripts/generate_ui_screenshots.py`](scripts/generate_ui_screenshots.py) | Developer WSL / Linux | Captures documentation screenshots and verifies PNG integrity (`--verify-only`). |
| [`scripts/graphify_local.py`](scripts/graphify_local.py) | Developer WSL / Linux | Builds an offline code graph under `.graphify-local/graphify-out/` (`conda run -n base python scripts/graphify_local.py`, using the [pinned browser library](https://unpkg.com/vis-network@9.1.6/standalone/umd/vis-network.min.js)). |

</details>

---

## Documentation

Detailed technical manuals, synchronization specifications, configuration schemas, and troubleshooting guides are located under [`docs/`](docs/):

| Document | Detailed Technical Scope |
|---|---|
| [`docs/07_web_ui_and_hpc_sessions.md`](docs/07_web_ui_and_hpc_sessions.md) | Complete Browser UI manual with numbered screenshots, API routes, output locations, and SSH/Slurm cluster job recovery |
| [`docs/daily_lab_routine.md`](docs/daily_lab_routine.md) | Day-to-day lab runbook for recording import, HPC batch tracking, active learning relabeling, and `avialsync` export |
| [`docs/environments.md`](docs/environments.md) | Isolated Conda environment architecture (`behavior-pipeline`, `bp_lightning-pose-eks`, `bp_anipose`, optional `bp_deeplabcut`) and manual package specs |
| [`docs/known_issues.md`](docs/known_issues.md) | Known edge cases and fixes (`ffprobe` installation, WSL `/mnt/c` I/O, NVIDIA DALI NVDEC on WSL2, K-Means bounds, calibration lens warp) |
| [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) | System architecture, GPU VRAM scheduling, SSH/Slurm `ComputeProfile` & `BacklogCoordinator`, display guards, and N-view `virtual_cameras` |
| [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) | Multi-container FFmpeg transcoding, timestamp sync math (`aol_tsv`, `bonsai_tsv`, `generic_table`, `video_only`), `adopt`, preflight checks, and `CollectedData_*.csv`/`.h5` storage |
| [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) | Checkerboard/ChArUco board calibration, virtual-camera calibration splitting, 3D reprojection/triangulation validation, 3-view plots, and `avialsync` export |
| [`docs/04_active_learning_and_training.md`](docs/04_active_learning_and_training.md) | Uniform/K-Means/mixed frame sampling, single-view vs multi-view Lightning Pose training, ensemble slots, and outlier extraction heuristics |
| [`docs/05_analytics_and_plots.md`](docs/05_analytics_and_plots.md) | Interpreting SSIM compression audits, 3D orthographic/animated trajectory figures, raincloud error distributions, and evaluation CSV exports |
| [`docs/06_file_layout.md`](docs/06_file_layout.md) | Exhaustive reference of workspace directories, `config.yml` schema, `~/.behavior_pipeline/`, `tracking_export/`, `.metadata.json` sidecars, and state sentinels |
| [`config_template.yml`](config_template.yml) | Annotated starter `config.yml` template showing all supported configuration keys and default values |
| [`CHANGELOG.md`](CHANGELOG.md) | Version history and notable pipeline changes |
