# Browser Control Plane Guide (`behavior-pipeline ui`) and Disconnect-Safe HPC Sessions

This document provides the complete operational manual and architectural reference for executing the entire multi-camera 3D tracking protocol through the browser control plane (`behavior-pipeline ui`) without invoking individual command-line pipeline steps. Every stage — from workspace creation, Conda environment mapping, virtual mirror geometry, hardware-synchronized video ingestion, and multi-camera keypoint labeling through local or Slurm/`tmux` GPU training, quota-bounded inference, camera calibration, 3D triangulation, diagnostic screening, and `avialsync` export — is covered below with programmatic interface screenshots.

---

## 1. Launching the Browser Control Plane and Architectural Overview

Activate the base `behavior-pipeline` Conda environment and start the local FastAPI + Uvicorn server:

```bash
conda activate behavior-pipeline
behavior-pipeline ui --host 127.0.0.1 --port 8765
```

Local launch opens your default browser. In WSL, it opens the Windows default browser. After the last Web UI tab disconnects, the server waits 30 seconds before shutting down. Reopening a tab within that time keeps the server running. Conversion, environment provisioning, and quota-batched HPC coordination can finish before the backend exits. Detached Slurm and tmux jobs continue on the cluster.

To pre-load a workspace configuration, pass `--config /path/to/workspace/config.yml`. Use `--keep-alive` to open the browser and keep the server running even after closing the tabs. For headless Linux or SSH, run `behavior-pipeline ui --no-browser` to keep the server running without opening a browser on the remote host. Forward port `8765` locally (`ssh -L 8765:127.0.0.1:8765 <user>@<workstation>`) and open `http://127.0.0.1:8765` in your browser.

### Underlying Architecture
1. **Zero-Bundler ES-Module Frontend**: Served directly from `src/behavior_pipeline/web/static/` by FastAPI (`src/behavior_pipeline/web/app.py`), requiring neither Node.js nor Docker.
2. **WAL-Mode SQLite Persistence (`~/.behavior_pipeline/web_state.db`)**: Tracks recent workspaces, subprocess jobs, streamed stdout/stderr logs, quota-batched HPC runs, and disconnect-safe `remote_sessions` across browser refreshes and server restarts.
3. **Subprocess `os.execve` Isolation**: Local pipeline steps launched from the UI run inside isolated child processes (`subprocess.Popen([sys.executable, "-m", "behavior_pipeline.cli", ...])` in `web/jobs.py`). When a step switches into `bp_lightning-pose-eks` or `bp_anipose` via `os.execve`, only the child worker transitions while the Uvicorn server remains active.
4. **Lightweight Inspection and `avialsync` Playback**: Single-frame video previews (`/api/video/frame`) and static Matplotlib diagnostics (`/api/reports/image`) render directly in the browser, while interactive frame-synchronized 2D/3D multi-camera video playback is handled by `avialsync` consuming `<analysis_root>/tracking_export/` (consult the `avialsync` documentation at https://avialsync.readthedocs.io/en/stable/index.html if needed).

---

## 2. Global Navigation, Workspaces, Environments, and Server Profiles

Before running pipeline stages for the first time on a machine or cluster, configure your workspace, Conda environments, and (if applicable) remote SSH/HPC server profiles from the top utility bar.

### 2.1 Opening or Creating a Workspace (`Open Workspace`)

1. Click the workspace pill next to **Behavior Pipeline** in the top-left utility bar (`Open Workspace` or the active project name) to open the **Workspace Project** modal.
2. Select an existing project under **Recent Workspaces**, or click **Browse** next to **Workspace Folder or Configuration File** to navigate the host filesystem via the built-in folder picker (`/api/fs/browse`).
3. Supply an optional human-readable **Project Name** and leave **Create a new project configuration automatically if this folder is empty** checked when initializing a new experiment directory.
4. Click **Open Workspace** (`POST /api/projects/open`). If `config.yml` does not yet exist in the target folder, the server scaffolds one automatically from canonical defaults and registers the workspace in `web_state.db`.

![Opening or Creating a Workspace Project](./images/ui_workspace_modal.png)

### 2.2 Active Dataset, Model Tag, and Live Process Console (`Tag` & `Console`)

The top-right utility bar provides three global operational controls visible from every step:

1. **Active Model & Dataset Popover (`Tag: <name> (Multi-View | Single-View)`)**:
   - **Recording Dataset**: Switches `paths.active_analysis_root` when multiple `run_YYYYMMDD_HHMMSS` batches have been ingested into the same workspace.
   - **Model Tag**: Sets `paths.active_model_tag` (the `_mv` or `_sv` suffix is appended automatically based on Tracking Mode) so multiple models can coexist cleanly without overwriting prior predictions or 3D reconstructions.
   - **Tracking Mode**: Toggles `lightning_pose.multiview` between **Multi-View** (`pca_multiview` cross-camera geometry) and **Single-View** (independent per-camera models). Click **Apply** (`POST /api/config/active-run`) to persist changes.
2. **Inline Active Job Banner**: Whenever a local subprocess or HPC coordinator job is active, a live status banner appears above the current step displaying the humanized task name, most recent log line, **View Logs**, and **Stop**.
3. **Slide-Up Process Console (`>_ Console`)**: Clicking **Console** toggles the bottom log drawer streamed over `/ws/events`, allowing operators to switch across historical jobs, toggle **Auto-scroll**, **Clear** output, or click **Stop Job** (`POST /api/jobs/{id}/cancel`).

![Active Model Popover and Slide-Up Process Console](./images/ui_console_drawer.png)

### 2.3 System Health and Local / WSL2 Conda Mapping (`System`)

On Windows, start the UI inside WSL to use its Conda environments and GPU for local jobs. A UI started in native Windows runs local jobs and Conda there, and uses the default WSL distribution for remote SSH and rsync. Install both tools in that distribution. Use a mounted Windows drive for transfers from a native Windows UI, and copy the generated login command to PowerShell to reuse the server's WSL socket.

Click **System** in the top-right utility bar to open the **System & Environments** sheet (`reports_envs.js`). Keep the segmented host selector set to **`This Machine (Local / WSL)`** to configure the local workstation:

1. **System Health Cards**: Verify that **Conda**, **FFmpeg** (`ffmpeg` and `ffprobe`), and **GPU Accelerator** (`nvidia-smi` when training/predicting locally) report `Ready`. Note that `_find_conda_executable()` automatically discovers Conda installations across `CONDA_EXE`, `PATH`, `sys.executable` prefix inference, and standard `~/miniconda3`, `~/miniforge3`, `~/mambaforge`, `~/anaconda3`, and `/opt/conda` roots even if `conda` is not initialized on `PATH`.
2. **Isolated Conda Environments**:
   - Select an existing discovered environment from the dropdown (or enter an explicit Python binary path) for **Lightning Pose + EKS** (`lightning-pose`) and **Anipose 3D** (`anipose`), then click **Save Mapping** (`POST /api/environments/map`) to update `~/.behavior_pipeline_envs.json`.
   - **DeepLabCut (Optional Legacy)** (`DEEPLABCUT`) is strictly optional; leave it unmapped when extracting and labeling frames natively in Step 3 (`Label`).
   - If a sub-environment has not been created yet, click **Provision** (`POST /api/environments/provision`) to build it in the background and stream installation progress to the **Console** drawer.
3. **WSL2 NVIDIA DALI CPU Video Reader Patch**: On Windows Subsystem for Linux (`WSL2` badge), hardware NVDEC decoding is unavailable to NVIDIA DALI. Click **Apply WSL2 CPU Patch** (`POST /api/environments/dali`) to configure `fn.experimental.readers.video(device="cpu")` with GPU tensor transfer inside `bp_lightning-pose-eks`. On native Linux workstations, click **Use Native GPU Reader**.

![System and Environments — Local and WSL2 Configuration](./images/ui_system_envs.png)

### 2.4 Remote Server / HPC Conda Environment Mapping (`System` -> `Remote Server / HPC`)

When GPU training or batched inference will execute on a remote SSH GPU server or institutional Slurm cluster, switch the segmented selector in **System & Environments** to **`Remote Server / HPC`**:

1. Choose the cluster or server profile under **Target Server** (or click **Manage Servers...** to add one first) and click **Scan Remote Environments** (`GET /api/compute/profiles/{id}/environments`).
2. Inspect the four remote readiness cards (**SSH Session**, **Remote Conda**, **tmux**, and **Remote GPUs**). Note that Slurm login nodes typically report `Queue Only` for GPUs because accelerators are allocated inside compute jobs via `sbatch`.
3. Select the remote Conda environments for **Lightning Pose + EKS** and **Anipose 3D**, then click **Save Remote Mapping** (`POST /api/compute/profiles/{id}/environments/map`). This writes `~/.behavior_pipeline_envs.json` atomically on the remote host over SSH without manual terminal editing.

![System and Environments — Remote Server and HPC Role Mapping](./images/ui_system_remote_envs.png)

### 2.5 Compute Server Profiles and Institutional 2FA / Duo SSH Login (`Manage Servers...`)

Click **Manage Servers...** (accessible from **System**, Step 4, or Step 5) to configure remote execution targets stored in `~/.behavior_pipeline/compute_profiles.json`:

1. **Create or Select a Server Profile**:
   - Click **New Server Profile** or select an existing entry in **Saved Server**.
   - Set **Display Name**, **Profile Identifier**, and **Server Type**: `SSH GPU Server` (`ssh`, for standalone Linux multi-GPU machines) or `HPC Cluster (Slurm / SGE / PBS)` (`hpc`, for scheduled clusters).
2. **Connection & Session Persistence**:
   - Populate **Host**, **Username & Port**, optional **SSH Key Path**, and **Session Persistence Mode**:
     - `Auto (Slurm / Detached tmux)`: Uses batch submission (`sbatch`/`qsub`) on `hpc` profiles and detached `tmux` sessions on `ssh` servers.
     - `Slurm Batch (sbatch)`: Submits `#SBATCH` scripts to Slurm compute nodes.
     - `Detached tmux Session`: Runs inside a detached `tmux` session (`bp_<job>_<timestamp>`) on the remote host.
     - `Background nohup`: POSIX fallback when neither Slurm nor `tmux` is available.
3. **Establish a 12-Hour Multiplexed SSH Session (Including Duo / 2FA)**:
   - Click **Connect SSH Session** (`POST /api/compute/profiles/{id}/connect`).
   - If key-based login succeeds without an interactive challenge, an OpenSSH `ControlMaster` socket (`ControlPersist=12h`) opens immediately and displays **Connected (Multiplexed)**.
   - If the cluster requires interactive Duo Push, TOTP, or password authentication, the modal displays a one-line login command (`ssh -MNf -o ControlPersist=12h -S /tmp/bp_ctl_...`). Click **Copy Login Command**, run it once in a local terminal to complete 2FA, and return to the browser; all Web UI environment scans, `rsync` transfers, job launches, log tailing, and result pulls reuse that authenticated socket for 12 hours across browser and server restarts.
4. **Remote Paths, Base Conda Environment, and Cluster Resources**:
   - Enter **Remote Data Folder** (`remote_data_root`) and **Remote Pipeline Folder** (`remote_pipeline_root`).
   - Click **Scan HPC Envs** to populate **Remote Conda Environments**; selecting the base orchestrator environment fills **Environment Activation** (`conda activate behavior-pipeline`) automatically.
   - For `HPC Cluster` profiles, set **Scheduler** (`Slurm`, `SGE`, `PBS`, `Custom`), **Partition**, **Account**, **GPUs & GPU Type**, **CPUs & Memory (GB)**, and **Walltime**.
   - Expand **Preview Generated Batch Script & Module Loads** to add `module load` lines (e.g., `cuda/12.1`) or custom `#SBATCH` directives, click **Update Script Preview** to inspect the exact generated batch script, and click **Save Profile** (optionally clicking **Test SSH & Cluster** to verify connectivity).

![Compute Server Profiles and 2FA Multiplexed SSH Login Modal](./images/ui_hpc_server_modal.png)

---

## 3. Complete Step-by-Step Pure-UI Pipeline Walkthrough (Steps 1 – 8)

The top navigation bar organizes the tracking protocol into eight chronological stages with automatic completion verification (`X of 8 Complete`) and a continuous top progress bar.

| Step | Tab Label | UI Completion Criterion | Underlying Configuration / Artifact Written |
|---:|---|---|---|
| 1 | `1. Rig` | Active `config.yml` with `>= 1` camera and `>= 1` keypoint | `config.yml` (`cameras`, `reference_camera`, `bodyparts`, `skeleton`, `virtual_cameras`) |
| 2 | `2. Ingest` | `preflight` marked `done` or all discovered trials verified | `<run>/` H.264 MP4s, `conversion_ledger.csv`, `.preflight_ok`, `paths.selected_trials` |
| 3 | `3. Label` | `build-lp:<tag>` marked `done` | `projects/<Cam>_DLC-.../CollectedData_<scorer>.csv`, `projects/LP_*` |
| 4 | `4. Train` | `train` marked `done` | `outputs/<tag>/{single,multiview}/model_<0..4>/` (`.ckpt`, `metrics.csv`, `train_status.json`) |
| 5 | `5. Track` | `eks2anipose:<tag>` marked `done` or trial `pose-2d` HDF5 files present | `<trial>/predictions/<tag>/*_eks.csv`, `<trial>/pose-2d/<tag>/*.h5` |
| 6 | `6. Calibrate` | `calibrate` marked `done` or `calibration.toml` present | `<calibration_root>/config.toml`, `<calibration_root>/calibration.toml` |
| 7 | `7. Triangulate` | `triangulate:<tag>` marked `done` or `pose3d_ready_trials > 0` | `<trial>/pose-3d/<tag>/*.csv`, `outputs/3D_trajectory/static_plots/` |
| 8 | `8. Export` | `>= 1` exported CSV in `<analysis_root>/tracking_export/` | `<analysis_root>/tracking_export/*__pose3d.csv`, `avialsync_manifest.json` |

---

### Step 1: Configure Camera Rig & Keypoints (`1. Rig`)

Step 1 establishes the canonical camera and anatomical landmark taxonomy enforced across frame extraction, Lightning Pose PCA covariance matrices, and Anipose 3D triangulation:

1. **Working Folder**: Confirm or browse to the workspace analysis directory (`paths.analysis_root`).
2. **Cameras & Reference Camera**: Type each camera view identifier (for example, `SideCam`, `MirrorSideCam`, `FaceCam`, `FrontCam`) and click **Add** (or press `Enter`). Remove any entry via its `×` chip button. Select the primary synchronization anchor under **Reference Camera** (`reference_camera`).
3. **Keypoints**: Add every anatomical landmark (`snout`, `head_bar`, `left_paw`, `right_paw`, `tail_base`). Case-sensitive string identity is propagated automatically to all downstream camera projects so multi-view PCA constraints never suffer from silent naming mismatches.
4. **Skeleton Connections *(optional disclosure)***. Add at least two keypoints, expand **Skeleton Connections**, and pick a pair from the dropdowns. **Connect Landmarks** adds the pair to the list immediately and keeps both selected landmarks visible. Save the rig to use the connections in the browser annotator and diagnostic overlays.
5. **Custom Folder Overrides *(optional disclosure)***: Expand **Custom Folder Overrides** to customize **Raw Video Source Folder** (`paths.raw_root`), **Training Projects Folder** (`paths.projects_root`), **Calibration Folder** (`paths.calibration_root`), or **Annotator Name** (`annotation.scorer`).
6. Click **Save Rig Configuration** (`PUT /api/config`) to persist the selected folders, keypoints, and connections to `config.yml`. The saved **Raw Video Source Folder** is the default in **Ingest**. You can choose a different source in **Ingest** for the current import.

![Step 1 — Configure Camera Rig, Keypoints, Skeleton, and Folder Overrides](./images/ui_step1_rig.png)

#### Splitting a Single Sensor into Virtual or Mirror Views (`Virtual & Mirror Camera Regions`)

When a single physical camera captures both a direct view and one or more mirror-reflected views inside the same video file (for example, `SideCam.mp4` containing both `SideCam` and `MirrorSideCam`):

1. Enable the **Split a camera into virtual or mirror views** switch. The viewport widens automatically and reveals the **Virtual & Mirror Camera Regions** interactive crop drawer (`crop_drawer.js`) immediately in browser state without requiring **Save Rig Configuration** first. Camera chips added in Step 1 populate **Source Camera** immediately, while **Sample Trial** lists imported workspace trials once `config.yml` is saved and trials exist in `analysis_root`.
2. To preview a sample frame **before** saving `config.yml` or importing data, use **Load Custom Video File** (expanded automatically whenever no workspace trials have been imported yet): click **Browse** (`/api/fs/browse?include_videos=true`) to select any `.mp4`, `.avi`, `.mkv`, or `.mov` video file (or a trial directory containing video files), or select a **Sample Trial** and **Source Camera** in an existing workspace, enter a **Frame** index, and click **Load Frame** (`/api/video/info` and `/api/video/frame`). Frame decoding and crop previews run statelessly in memory without writing files to disk.
3. To add a derived view, type its name (e.g., `MirrorSideCam`) under **Add New View** and click **Add**, or select an existing view under **Virtual View**.
4. Drag a bounding box directly on the `<canvas>` (or type exact pixel coordinates into **Left (`x1`)**, **Top (`y1`)**, **Right (`x2`)**, and **Bottom (`y2`)**), verify **Physical Source Camera** (`SideCam`), and check **Flip Horizontally** (and/or **Flip Vertically**) for mirror-reflected optics so left/right chirality matches direct views.
5. Click **Preview** to verify the cropped and reflected image inside **Cropped View Preview** in memory; nothing is written to `config.yml` until you explicitly click **Save Virtual Views** (`POST /api/virtual-cameras/save`). Downstream extraction, inference, `eks2anipose` coordinate transformation, and `calibrate` video splitting apply these declarative `virtual_cameras` bounds automatically without duplicating raw trial videos.

![Step 1 — Virtual and Mirror Camera Crop Drawer and Split View Preview](./images/ui_step1_virtual_cameras.png)

---

### Step 2: Import & Verify Videos (`2. Ingest`)

Step 2 transcodes raw multi-camera recordings (or adopts pre-converted `.mp4` trees), validates inter-camera temporal synchronization, and scopes which trials participate in downstream steps:

1. **Choose Import Source**:
   - **Import Raw Videos**: Select or **Browse** to **Raw Recordings Folder** (`--dropzone`). Click **Scan** (`GET /api/trials?source_root=...`) to preview how many candidate trial directories and camera video streams (`.avi`, `.mp4`, `.mkv`, `.mov` at flexible directory depths) were detected before transcoding starts (`Scan` works even before a Step 1 workspace has been saved). When no workspace `config.yml` is open yet, Step 2 also displays **Destination Output Folder** so recordings can be batch-converted directly without configuring Step 1 first.
   - **Adopt Existing MP4s**: Switch to **Adopt Existing MP4s** only when `.mp4` trial folders were converted externally without running `ingest`; select **Existing MP4 Trials Folder** to run `step adopt` + `step preflight`.
2. **Select Synchronization Method (`sync.mode`)**:
   - **Bonsai Timestamp File** (`bonsai_tsv`): Uses `<Cam>-relative times.txt` hardware logs to repair dropped frames via causal nearest-neighbor resampling during import and enforce `<= 2.0 ms` inter-camera drift during verification.
   - **Custom CSV / TSV** (`generic_table`): Reveals **Filename Pattern** (e.g., `{camera}_timestamps.csv`), **Column Separator**, **Timestamp Column**, and **Time Unit** (`Seconds`, `Milliseconds`, `Microseconds`, `Nanoseconds`).
   - **Video Frame Count Only** (`video_only`): Aligns cameras by container frame count (`ffprobe` minimum-length tail-crop) when external hardware timestamp files are not recorded.
3. **Encoding & Sync Options *(optional disclosure)***:
   - Adjust **Video Quality (CRF)** (default `15`, visually lossless H.264 `yuv420p`), **Keyframe Interval** (default `1`, all-I-frame GOP for artifact-free random frame seeking), **Parallel Workers** (default `3`), and **Drift Tolerance (ms)** (default `2.0`).
   - Toggle **Repair dropped frames from hardware timestamps** (`--smart-sync`), **Re-import existing videos** (`--force`), **Convert videos only (skip sync check)** (`--convert-only`, skipping `config.yml` updates and `preflight`), or click **Run SSIM Quality Audit** (`ssim-audit`) to quantify grayscale structural similarity against raw `.avi` sources.
4. **Execute Import & Scope Trials**:
   - Click **Import & Verify Videos** (or **Verify Sync** to re-run `step preflight` alone).
   - Once trials exist in the workspace, the **Imported Trials** table lists every trial's folder path, MP4 count, and **Sync Status** (`Verified` vs. `Sync Failed`). Trials failing preflight carry `.preflight_failed` sentinels and are unchecked and disabled automatically so corrupted synchronization never enters training or tracking.
   - Uncheck any verified trials you wish to omit from the current run (or click **Select All**) and click **Save Selection** to persist `paths.selected_trials` in `config.yml`.

![Step 2 — Import and Verify Videos with Encoding Options and Trial Scope Table](./images/ui_step2_ingest.png)

---

### Step 3: Label Synchronized Frames (`3. Label`)

Step 3 performs native OpenCV + `scikit-learn` multi-camera frame extraction and browser-based keypoint annotation without requiring DeepLabCut, Qt, or a local X11/Napari display.

#### 3.1 Initial Frame Sampling (`Extract Synchronized Frames`)

When entering Step 3 before any frames have been extracted, the interface displays the **Extract Synchronized Frames** card:

1. Set **Number of Frames** (for example, `40` total frames distributed across configured trials).
2. Expand **Sampling Options** to choose **Sampling Strategy**:
   - `Mixed K-Means + Uniform` *(recommended default)*: 50% appearance-clustered K-Means frames (`64x64` grayscale embeddings capturing rapid postures) + 50% uniform temporal coverage.
   - `K-Means Diversity`: Pure posture/appearance diversity sampling.
   - `Uniform Temporal`: Evenly spaced frame indices.
   Check **Re-extract existing frames** only if replacing previously sampled frames.
3. Click **Extract Frames** (`POST /api/annotator/extract`). `native_extractor.py` samples reference-camera indices and extracts the exact time-matched frames across all physical and virtual cameras in parallel.

![Step 3 — Initial Synchronized Multi-Camera Frame Extraction](./images/ui_step3_extract.png)

#### 3.2 Synchronized Multi-Camera Labeling Studio, Active Learning, and Dataset Assembly

Once extracted sessions exist, Step 3 expands into the full-width **Multi-Camera Labeling Studio** (`annotator.js`):

1. **Select Session & Frame**: Use the **Session** dropdown in the top studio bar (which displays per-camera label completion counts such as `SideCam 3/3 · MirrorSideCam 3/3`) and step across frames using `<` / `>` (`[` and `]` keys) or the frame selector dropdown.
2. **Place & Occlude Landmarks Across All Views**:
   - Select an anatomical landmark in the left **Keypoints** palette (or press number keys `1` – `9`). Each row reports how many camera views have been labeled on the current frame (`4/4`).
   - **Left-click** inside each camera canvas (`SideCam`, `MirrorSideCam`, `FaceCam`, `FrontCam`) to place `(x, y)` coordinates.
   - **Right-click** on a canvas (or click **Occlude**; hold `Shift` while clicking **Occlude** to clear across all views) when a landmark is physically occluded in that view.
   - **Scroll wheel** zooms smoothly around the cursor (`0.5x` – `8.0x`); **Shift + Drag** (or middle-mouse drag) pans the zoomed canvas.
3. **Image Adjustments *(sidebar disclosure)***: Adjust **Brightness** and **Contrast** sliders for dark exposures without modifying disk PNGs, filter **Session Filter** (`All Sessions` vs. `Outlier Sessions Only`), toggle **Show skeleton lines** or **Auto-advance keypoint** (automatically stepping to the next landmark after each click), or click **Reset Zoom & Pan**.
4. **Active Learning & Incremental Sampling *(sidebar disclosure: `Extract More / Outlier Frames`)***:
   - **Add Frames per Trial**: Append `N` additional synchronized frames to existing trials without overwriting saved labels.
   - **Extract Outlier Frames**: After a pilot prediction pass, set **Confidence <** (default `0.60`) and **Jump (px) >** (default `50`) and click **Extract Outlier Frames** (`POST /api/annotator/extract-outliers`). This runs the 3-stage heuristic (low confidence + high-confidence kinematic jump detection + coordinate K-Means clustering) to deposit `outliers_<timestamp>` sessions ready for relabeling under `Outlier Sessions Only`.
5. **Save & Prepare Training Dataset**:
   - Click **Save** (`Ctrl + S`; also auto-saved automatically whenever advancing frames or switching sessions). Coordinates are serialized atomically via `fasteners.InterProcessLock` into DeepLabCut-compatible 3-level MultiIndex `CollectedData_<scorer>.csv` files.
   - Once at least 3 frames are labeled across your active landmarks, click **Prepare Training Dataset** (`POST /api/annotator/build-lp`) to assemble single-view and/or multi-view Lightning Pose datasets (`projects/LP_*`).

![Step 3 — Multi-Camera Keypoint Labeling Studio and Outlier Refinement Controls](./images/ui_step3_label.png)

---

### Step 4: Train Pose Model (`4. Train`)

Step 4 trains Lightning Pose neural network ensembles (`model_0` .. `model_4`) with persistent per-slot random seeds (`training_seeds.json`) for uncertainty-weighted Kalman smoothing:

1. **Choose Execution Target (`Run On`)**:
   - **`This Machine`**: Trains on local/WSL2 NVIDIA GPUs using dynamic free-VRAM gating (`max(6000 MiB, total_vram // 2)` and post-launch VRAM settle detection).
   - **`Remote GPU / HPC`**: Reveals the remote server strip:
     - Select **Target Server**, verify the **Connected** badge (or click **Connect** / **Manage Servers...**), choose the session persistence override (`Profile Default Mode`, `Slurm Batch (sbatch)`, or `Detached tmux Session`), and leave **Upload local training inputs** checked to stage the configured projects, model weights, and transfer-learning checkpoints. The active workspace config is always staged separately from the input files.
2. **Configure Architecture & Ensemble Size**:
   - Select **Multi-View** (`pca_multiview`) or **Single-View** under **Tracking Mode**, and set **Ensemble Size (Models)** (`1` – `5`, default `3`).
3. **Advanced Training Options *(optional disclosure)***:
   - Customize **Maximum Epochs** (default `300`), **Backbone Network** (default `resnet50_animal_ap10k`), and **Image Size (Height x Width)** (default `256 x 256`).
   - Optionally check specific **Model Slots** (`0` .. `4`), check **Re-train completed models** (`--force`) after relabeling outliers, or click **Rebuild LP Dataset** to refresh `projects/LP_*` before training.
4. **Launch & Monitor Convergence**:
   - Click **Train Pose Model** (local) or **Submit Detached Training** (`POST /api/compute/sessions/launch` for Slurm/`tmux`).
   - Whenever per-slot `metrics.csv` logs exist in `outputs/`, the **Training Convergence** card renders solid training loss and dashed validation loss trajectories across epochs.
   - Detached cluster or `tmux` runs appear in **Remote HPC Sessions (Reconnect & Logs)** with **Refresh / Reconnect HPC**, **Logs**, **Pull Results**, and **Stop** actions.

![Step 4 — Train Pose Model on Local or Remote HPC with Live Training Convergence](./images/ui_step4_train_hpc.png)

---

### Step 5: Predict & Smooth 2D Trajectories (`5. Track`)

Step 5 displays real-time readiness across the three 2D tracking substages (**`1. Predict`** -> **`2. Smooth (EKS)`** -> **`3. Format 2D`**) and provides three execution modes depending on dataset scale and hardware location:

#### Mode A: `This Machine` (Local GPU + Multi-Core CPU)
- Chains batched GPU video inference (`predict`), Paninski Lab single-camera Ensemble Kalman Smoothing (`eks`), and Anipose MultiIndex HDF5 conversion with virtual-camera crop/flip coordinate math (`eks2anipose`) across all selected verified trials when clicking **Run Prediction & Smoothing**.
- Expand **Run Individual Sub-steps & Options** to tune **Kalman Smoothness Parameter** (`smooth_param`, default `10.0`), check **Re-run completed sub-steps** (`--force`), restrict **Model Slots**, or run individual buttons (**Predict**, **Smooth (EKS)**, **Format 2D**, or **Render Labeled Videos** for diagnostic 2D MP4 overlays).

#### Mode B: `Remote Session (tmux / Slurm)` (Disconnect-Safe Single Batch)
- Select **Target Server**, persistence mode (`Profile Default Mode`, `Slurm Batch (sbatch)`, or `Detached tmux Session`), and **Upload local trials and dependencies**. Clear the upload checkbox to copy inputs already present under the server profile's data folder into the session workspace. The server-side copy expects the same trial paths relative to that folder, calibration under `calibration/`, and checkpoints under `outputs/<tag>/`.
- Check the pipeline stages to execute inside the remote job (**Predict**, **Smooth (EKS)**, **Format 2D**, and optionally **Triangulate 3D** when calibration is available in the configured input folder, plus **Force re-run** if overwriting).
- Click **Submit Detached Tracking** (`POST /api/compute/sessions/launch`). After the session card shows a remote ID, you can close the browser or stop the UI while the submitted job runs.

![Step 5 — Detached Remote Session Tracking and HPC Session Reconnection](./images/ui_step5_track_sessions.png)

#### Inspecting Live Remote Logs, Attaching via `tmux`, and Pulling Results
- In **Remote HPC Sessions (Reconnect & Logs)** (available on both Step 4 and Step 5), click **Refresh / Reconnect HPC** (`GET /api/compute/sessions?refresh=true`) to query live `squeue` and `tmux list-sessions` states over SSH and import any `bp_*` jobs started from either the UI or CLI.
- Click **Logs** on any session row to open the **Remote Session Logs** modal, view tailed output (`Refresh Output`), and — for `tmux` sessions — copy the one-line terminal attachment command (`Copy Attach Command`: `ssh -t -p <port> <user>@<host> "tmux attach -t <session>"`).
- Once a session reaches `COMPLETED`, click **Pull Results** to download artifacts from that session's workspace and model tag. The original local dataset, project, calibration, and model locations are recorded at launch. Pulls preserve the local config and pipeline state. Sessions discovered without a recorded destination remain available for status, logs, and Stop.

![Remote Session Logs Modal and Interactive tmux Terminal Attachment](./images/ui_remote_logs_modal.png)

#### Mode C: `Quota-Batched HPC Loop` (High-Throughput Scratch Quota Automation)
When processing large recording backlogs that exceed institutional HPC scratch storage quotas:

1. Select **`Quota-Batched HPC Loop`** and choose **Target Server**.
2. Set **Batch Policy**:
   - `Disk Quota Cap` uses **Maximum Trial Upload per Batch (GiB)** to limit the selected trial files. Before upload, the coordinator budgets space for inputs, staging and results. It reports when only filesystem free space is available. If your cluster provides a separate quota command, set **Quota Command** to an expression that prints the remaining bytes. The optional `{path}` placeholder is the batch directory.
   - `Trials per Experiment`: Stratified sampling of `N` untracked trials per experiment folder across recording days.
   - `All Untracked Trials`: Processes all trials lacking a local `pose-3d/<tag>/*.csv` with finite XYZ coordinates.
3. Optionally enable **Preview the first batch without connecting** or **Remove remote videos automatically after local 3D verification**. Automatic cleanup runs only when each trial in the batch has verified local 3D output and is restricted to that batch's remote videos.
4. Click **Preview Batch** to inspect candidate trial counts and byte totals, then click **Start HPC Batch Loop**. The coordinator stages a workspace for each batch, runs it remotely, and downloads and verifies its results. It reports a blocked batch if no remaining trial fits the cap. After an interruption, start the loop again with the same workspace, server and model tag to resume the saved submission or transfer. A confirmed terminal failure releases that batch for a fresh start. Its scheduler record remains available in **Remote HPC Sessions**.
5. For manual cleanup, click **1. Run Cleanup Audit** and review the listed files before clicking **2. Confirm Delete Verified Videos**. Choose a completed isolated batch in **Cleanup workspace** to restrict the audit to its files. Preview approvals expire after ten minutes. An interrupted deletion keeps its original approval and remote journal. Run the audit again to resume, or use **Discard Approval** to start a new review.

![Step 5 — Quota-Batched HPC Backlog Loop and Two-Step Verified Video Cleanup](./images/ui_step5_quota_loop.png)

---

### Step 6: Calibrate Camera Array (`6. Calibrate`)

Step 6 configures physical calibration target geometry, imports raw calibration recordings if needed, splits combined virtual-camera calibration videos automatically, and solves intrinsic and extrinsic camera matrices via Anipose:

1. **Select Board Type & Geometry**:
   - Choose **Checkerboard** or **ChArUco** under **Board Type**.
   - Enter **Grid Dimensions (Rows x Columns)** (inner corner intersections for checkerboards, e.g., `6 x 9`) and physical **Square Size (mm)** (e.g., `20.0`, which defines the world coordinate units of triangulated 3D outputs).
   - When **ChArUco** is selected, additional inputs appear for **Marker Size (mm)** and **ArUco Bits & Dictionary Size**.
2. **Import Raw Calibration Videos *(optional disclosure)***:
   - If calibration videos are still raw `.avi`/`.mp4`/`.mkv`/`.mov` files, expand **Import Raw Calibration Videos...**, browse to **Calibration Recordings Folder**, and click **Import Videos** (`ingest --calibration-source`). Video replacement preserves the existing board settings. To reset those settings from the CLI, pass `--reset-board-config` explicitly. Note that derived virtual views such as `MirrorSideCam` do not need separate raw calibration files — `step calibrate` splits `<SourceCam>.mp4` into direct and virtual views automatically while preserving `<SourceCam>_combined.mp4`.
3. **Lens & Board File Options *(optional disclosure)***:
   - Toggle **Fisheye lens distortion model** for wide-angle optics, check **Re-calibrate from scratch** (`--force`) when replacing an existing `calibration.toml`, or click **Save Board Config Only** (`POST /api/calibration/config`) to write `<calibration_root>/config.toml` without solving yet.
4. Click **Calibrate Cameras** to run `anipose calibrate` and verify that the header badge updates to **`Calibrated`**.

![Step 6 — Calibrate Camera Array and Board Configuration](./images/ui_step6_calibrate.png)

---

### Step 7: Reconstruct 3D Trajectories (`7. Triangulate`)

Step 7 combines solved camera calibration (`calibration.toml`) with formatted 2D poses (`<trial>/pose-2d/<tag>/*.h5`) to reconstruct 3D world coordinates (`<trial>/pose-3d/<tag>/*.csv`):

1. **Verify Readiness Banner**: Confirm that the status badge reads **`Calibration Ready`** and check how many verified trials already have formatted 2D poses (`X of Y verified trials reconstructed (Z have 2D poses)`).
2. **Static 3D Orthographic Screening**: Leave **Also generate static 3D trajectory plots** checked (default) so `step visualize-3d --static-only` runs immediately after triangulation to produce three-view orthographic world projections (`XY`, `XZ`, `YZ`) for rapid visual quality control in Step 8.
3. **Triangulation Options *(optional disclosure)***:
   - Set **Confidence Threshold** (`anipose.triangulation.score_threshold`, `0.0` – `1.0`, e.g., `0.45`) to filter low-likelihood 2D detections prior to triangulation.
   - Check **Re-run completed trials** (`--force`) after updating calibration or threshold settings, or click **Run Static Plots Only** to regenerate 3D static PNGs without re-triangulating.
4. Click **Reconstruct 3D Trajectories** (`POST /api/pipeline/run-sequence`). Post-triangulation finite-coordinate auditing verifies that valid non-NaN 3D coordinates were reconstructed across trials.

![Step 7 — Reconstruct 3D Trajectories and Orthographic Plot Options](./images/ui_step7_triangulate.png)

---

### Step 8: Export & Diagnostics (`8. Export`)

Step 8 packages calibrated 3D trajectories for synchronized video playback in `avialsync` and surfaces static kinematic plots, ensemble error distributions, and video quality ledgers:

1. **Export for `avialsync`**:
   - Click **Export 3D Trajectories** (`POST /api/reports/export-avialsync`).
   - The exporter copies verified ensemble-level `pose-3d` CSVs (`<trial_slug>__<tag>__pose3d.csv`) and writes `avialsync_manifest.json` (containing `calibration_toml`, `bodyparts`, `cameras`, and resolved per-camera video paths) into `<analysis_root>/tracking_export/`.
   - Open `<analysis_root>/tracking_export/` in `avialsync` for interactive synchronized 2D multi-camera video and 3D skeletal playback (consult https://avialsync.readthedocs.io/en/stable/index.html if needed).
2. **3D & Evaluation Figures Gallery**:
   - Displays all generated 3D orthographic static plots (`outputs/3D_trajectory/static_plots/`), evaluation raincloud/error plots (`outputs/evaluation/`), and hardware frame-drop summaries.
   - Click any figure thumbnail to inspect it at full resolution inside the **Figure Preview** lightbox modal (with its exact disk path), or click **Run Evaluation Plots** to execute `behavior-pipeline evaluate` from the UI.
3. **Sync & Quality Ledgers *(disclosure)***:
   - Expand **Sync & Quality Ledgers** to inspect the **Video Conversion Ledger** (`conversion_ledger.csv` frame counts, mismatches, and CRF settings) and **SSIM Quality Report** (`ssim_report.csv`, with a **Run SSIM Quality Audit** button if not yet generated).

![Step 8 — Export for avialsync, Diagnostic Figures Gallery, and Quality Ledgers](./images/ui_step8_export.png)

---

## 4. End-to-End Pure-UI Quick Recipes

### Recipe A: Commissioning a New Rig & Training First Ensemble (100% in Browser)
1. Launch `behavior-pipeline ui --open-browser`, click **Open Workspace**, select a new folder, and click **Open Workspace**.
2. Open **System**, map `bp_lightning-pose-eks` and `bp_anipose` (and click **Apply WSL2 CPU Patch** if on WSL2).
3. In **`1. Rig`**, add cameras, set **Reference Camera**, add keypoints + skeleton edges, optionally configure **Split a camera into virtual or mirror views**, and click **Save Rig Configuration**.
4. In **`2. Ingest`**, select **Raw Recordings Folder**, choose **Synchronization Method**, and click **Import & Verify Videos**.
5. In **`3. Label`**, click **Extract Frames** (`Mixed K-Means + Uniform`), click landmarks across all camera views, click **Save**, and click **Prepare Training Dataset**.
6. In **`4. Train`**, choose **This Machine** or **Remote GPU / HPC**, set **Ensemble Size** (`3`), and click **Train Pose Model** / **Submit Detached Training**.
7. In **`5. Track`**, run **This Machine** -> **Run Prediction & Smoothing** (or **Submit Detached Tracking** -> **Pull Results**).
8. In **`6. Calibrate`**, import raw calibration videos if needed, set board dimensions/square size, and click **Calibrate Cameras**.
9. In **`7. Triangulate`**, click **Reconstruct 3D Trajectories** (with static 3D plots checked).
10. In **`8. Export`**, screen the 3D static plots in the gallery and click **Export 3D Trajectories** for playback in `avialsync`.

### Recipe B: Routine Inference on New Recording Sessions (Pre-Trained Model & Existing Calibration)
1. Open the existing workspace in `behavior-pipeline ui` (or create a workspace pointing **Custom Folder Overrides -> Calibration Folder** to your existing calibration directory).
2. In **`2. Ingest`**, import the new day's raw folder via **Import & Verify Videos** (which updates the active dataset run automatically).
3. Skip Steps 3, 4, and 6: go directly to **`5. Track`** and run prediction + smoothing locally or via HPC, then **`7. Triangulate`** -> **Reconstruct 3D Trajectories**, and **`8. Export`** -> **Export 3D Trajectories**.

### Recipe C: Active Learning Refinement When Tracking Jitters on Novel Subjects
1. Open **`3. Label`**, expand **Extract More / Outlier Frames** in the left sidebar, and click **Extract Outlier Frames** (`Confidence < 0.60`, `Jump (px) > 50`).
2. Under **Image Adjustments -> Session Filter**, select **`Outlier Sessions Only`**, label the newly extracted failure postures across views, click **Save**, and click **Prepare Training Dataset**.
3. In **`4. Train`**, expand **Advanced Training Options**, check **Re-train completed models**, and re-train; then re-run **`5. Track`** and **`7. Triangulate`** with their respective `Re-run` checkboxes enabled.

### Recipe D: Standalone Batch Video Conversion Without Workspace Setup
1. Launch `behavior-pipeline ui --open-browser` and click **`2. Ingest`** directly (no Step 1 camera, keypoint, or workspace save is required).
2. Browse to **Raw Recordings Folder** (optionally click **Scan** to verify discovered folders) and **Destination Output Folder**.
3. Set **Synchronization Method** to **Video Frame Count Only** when external timestamp logs are absent, then click **Import & Verify Videos** to convert all `.avi`, `.mp4`, `.mkv`, and `.mov` recordings to H.264 `.mp4` (`--convert-only --flexible-layout`).

---

## 5. Disconnect-Safe Remote Session Persistence Mechanics

1. Each web launch stages a portable config and its selected inputs under `<remote_data_root>/.bp_runs/<id>/`. Scripts and logs are stored in that workspace's `slurm_logs/` directory. The scheduler or detached terminal owns the running process after submission.
2. Slurm status uses scheduler accounting. SGE, PBS, tmux, and nohup record the script's exit status. When a job disappears without a status record, the UI shows `UNKNOWN`. Train and Track refresh recorded remote sessions while visible.
3. SQLite retains the remote job ID, execution profile, log path, and local result paths across restarts. A local subprocess or backlog coordinator that was active is marked `interrupted`. The remote job can still be inspected or stopped from its session row.
4. The generic `/api/pipeline/run` and `/api/pipeline/run-sequence` endpoints return a `job` for local execution or a `session` for remote execution. Remote commands preserve the options for each individual pipeline step.

---

## 6. Programmatic UI Screenshot Generation (`scripts/generate_ui_screenshots.py`)

All interface screenshots in `docs/images/` are generated programmatically — never by ad-hoc manual captures or temporary scripts — via [`scripts/generate_ui_screenshots.py`](../scripts/generate_ui_screenshots.py).

- **Git Clone vs. `pip` Distribution Separation**: Contributors cloning the Git repository receive [`scripts/generate_ui_screenshots.py`](../scripts/generate_ui_screenshots.py) alongside `docs/` and `tests/`, whereas `pip install` wheel and source distributions (`pyproject.toml` and `MANIFEST.in`) package strictly the runtime `behavior_pipeline` module and static web UI assets without extra repository scripts.
- **Deterministic Reproduction**: Running the script constructs a temporary synthetic 4-camera dataset in `tempfile.TemporaryDirectory()`, launches `create_app()` on an ephemeral loopback port with sanitized paths (`/data/reaching_cohort_01`), drives headless Chromium/Chrome/Edge over the Chrome DevTools Protocol (`websockets`), captures all 17 PNG views at `2x` scale, and verifies PNG chunk CRCs:

```bash
conda activate behavior-pipeline
python scripts/generate_ui_screenshots.py

# Validate existing PNGs in docs/images/ without regenerating:
python scripts/generate_ui_screenshots.py --verify-only
```

---

## 7. Web API Endpoint Summary

| Method & Endpoint | Backend Adapter / Database Call | Purpose |
|---|---|---|
| `POST /api/projects/open` | `db.register_project(...)` | Open or bootstrap a workspace `config.yml` |
| `GET / PUT /api/config` | `_build_config_snapshot(...)` / `_write_yaml_config(...)` | Read or update `config.yml` rig, sync, and path settings |
| `POST /api/config/active-run` | `_write_yaml_config(...)` | Switch active dataset run, model tag, tracking mode, or `selected_trials` |
| `POST /api/virtual-cameras/save` | `virtual_cameras` config writer | Persist declarative `[x1, y1, x2, y2]` and flip specs |
| `GET /api/video/info` & `/api/video/frame` | `adapters.probe_video_info` / `extract_preview_frame_jpeg` | Decode single-frame JPEG previews and virtual crop splits |
| `POST /api/annotator/extract` | `native_extractor` | DeepLabCut-free synchronized multi-camera frame sampling |
| `GET / POST /api/annotator/frame` | `annotation_store` | Load or atomically save 3-level MultiIndex `CollectedData_*.csv` |
| `POST /api/annotator/extract-outliers` | `jobs.start_cli_job("step", "extract-outliers")` | Active-learning low-confidence + kinematic-jump K-Means extraction |
| `POST /api/annotator/build-lp` | `jobs.start_cli_job("step", "build-lp")` | Build single-view or multi-view Lightning Pose training tables |
| `POST /api/pipeline/run` & `/run-sequence` | `jobs.start_cli_job(...)` | Spawn isolated local subprocesses streamed over `/ws/events` |
| `GET / POST /api/calibration/config` | Anipose `config.toml` reader/writer | Configure checkerboard or ChArUco calibration targets |
| `GET /api/environments` & `POST /map` | `adapters.inspect_environments()` / `map_environment(...)` | Discover and map local/WSL2 Conda environments |
| `GET / POST /api/environments/dali` | `adapters.get_wsl2_dali_status()` / `set_wsl2_dali_patch(...)` | Inspect or toggle WSL2 NVIDIA DALI CPU video reader patch |
| `GET / POST /api/compute/profiles/{id}/environments[/map]` | `adapters.inspect_remote_environments` / `save_remote_environment_mapping` | Scan remote HPC Conda installations and persist `~/.behavior_pipeline_envs.json` |
| `POST /api/compute/profiles/{id}/connect` | `adapters.connect_profile_session(profile)` | Open 12h SSH `ControlMaster` socket or return 2FA login command |
| `GET / POST /api/compute/sessions[/launch]` | `db.list_remote_sessions` / `adapters.launch_detached_remote_session` | Launch, poll, tail logs, cancel, or pull detached Slurm/`tmux` sessions |
| `POST /api/hpc/backlog/start` & `/api/hpc/cleanup` | `BacklogCoordinator` / `cleanup_remote_tracked_videos` | Run quota-bounded HPC batch loops and two-step verified video cleanup |
| `GET /api/reports/summary` & `POST /export-avialsync` | Report scanner & manifest builder | Serve diagnostic plots, CSV ledgers, and export `tracking_export/` for `avialsync` |
