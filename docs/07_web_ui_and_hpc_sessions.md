# Web Platform Visual Reference and Disconnect-Safe HPC Session Architecture

This document specifies the visual layout, operational workflows, and underlying server-cluster coordination mechanics of the browser control plane (`behavior-pipeline ui`). It covers the chronological 8-step pipeline interface, local/WSL2 and remote HPC Conda environment selection, institutional 2FA/SSH `ControlMaster` authentication, and disconnect-safe `tmux` and Slurm session persistence across browser and server restarts.

---

## 1. Architectural Overview of `behavior-pipeline ui`

`behavior-pipeline ui` exposes a zero-bundler ES-module frontend served by FastAPI and Uvicorn (`src/behavior_pipeline/web/app.py`), backed by a Write-Ahead Logging (WAL) SQLite state store (`~/.behavior_pipeline/web_state.db`) and a live WebSocket event stream (`/ws/events`).

```bash
conda activate behavior-pipeline
behavior-pipeline ui --host 127.0.0.1 --port 8765 --config /path/to/experiment_data/config.yml --open-browser
```

### Design Principles and Subprocess Isolation
1. **Chronological Progressive Disclosure**: Rather than exposing raw YAML files or multi-pane terminal grids simultaneously, the interface presents one focused stage at a time across an 8-step top navigation bar (`1. Rig` through `8. Export`) with real-time completion verification (`X of 8 Complete`), an on-demand slide-up process console, and modal configuration sheets (`System & Environments` and `Compute Server Profiles`).
2. **Child-Process `os.execve` Isolation**: Local CLI executions initiated from the browser are spawned via `subprocess.Popen([sys.executable, "-m", "behavior_pipeline.cli", ...])` inside `web/jobs.py`. When a step transitions into `bp_lightning-pose-eks` or `bp_anipose` via `os.execve`, only the child worker process is replaced; the parent FastAPI server remains uninterrupted.
3. **Externalized Video Playback (`avialsync`)**: To keep headless SSH tunnels lightweight, the web control plane serves single-frame JPEG/PNG inspections and static diagnostic plots while delegating synchronized multi-camera 2D/3D video playback to [`TeamNeuralNetworks/avialsync`](https://github.com/TeamNeuralNetworks/avialsync) via `<analysis_root>/tracking_export/`.

---

## 2. Chronological 8-Step Pipeline Walkthrough

The top stepper evaluates project configuration, trial sentinels, `pipeline_state.json`, and output directories continuously to mark completed stages.

| Step | Navigation Label | Completion Criterion | Primary Artifacts |
|---:|---|---|---|
| 1 | `1. Rig` | Active `config.yml` with `>= 1` camera and `>= 1` keypoint | `config.yml` (`cameras`, `bodyparts`, `virtual_cameras`) |
| 2 | `2. Ingest` | `preflight` marked `done` or all discovered trials `.preflight_ok` | `<run>/` MP4s, `conversion_ledger.csv`, `.preflight_ok` |
| 3 | `3. Label` | `build-lp:<tag>` marked `done` | `CollectedData_<scorer>.csv`, `projects/LP_*` |
| 4 | `4. Train` | `train` marked `done` | `outputs/<tag>/{single,multiview}/model_<0..4>/` |
| 5 | `5. Track` | `eks2anipose:<tag>` marked `done` or trial `pose-2d` HDF5 files present | `<trial>/predictions/<tag>/*_eks.csv`, `pose-2d/<tag>/*.h5` |
| 6 | `6. Calibrate` | `calibrate` marked `done` or `calibration.toml` present | `<calibration_root>/config.toml`, `calibration.toml` |
| 7 | `7. Triangulate` | `triangulate:<tag>` marked `done` or `pose3d_ready_trials > 0` | `<trial>/pose-3d/<tag>/*.csv`, `outputs/3D_trajectory/` |
| 8 | `8. Export` | `>= 1` exported CSV in `<analysis_root>/tracking_export/` | `*__pose3d.csv`, `avialsync_manifest.json` |

### Step 1: Rig & Keypoints (`step-setup`)

Configures the camera array, synchronization reference camera, anatomical `bodyparts` taxonomy, skeletal connectivity, and optional directory overrides. For single-sensor split-mirror optics, expanding the Virtual Camera & Mirror Crop Drawer renders full-sensor frames onto an HTML5 `<canvas>` so operators can define `[x1, y1, x2, y2]` bounding boxes and horizontal/vertical reflections declaratively under `virtual_cameras` in `config.yml`.

![Step 1 — Rig and Keypoints](images/ui_step1_rig.png)

### Step 2: Import & Verify Videos (`step-ingest`)

Executes multi-dropzone FFmpeg H.264 transcoding (`ingest`) or adopts pre-converted `.mp4` trial trees (`step adopt`), configures hardware timestamp alignment (`bonsai_tsv`, `generic_table`, or `video_only`), runs inter-camera temporal drift verification (`step preflight`), and scopes active trial subsets (`paths.selected_trials`) while automatically excluding `.preflight_failed` directories.

![Step 2 — Import and Verify Videos](images/ui_step2_ingest.png)

### Step 3: Label Keypoints (`step-label`)

Extracts synchronized multi-camera frames via OpenCV and `scikit-learn` (`uniform`, `kmean`, or `mixed` sampling) without requiring a local X11/Napari display or `bp_deeplabcut`. Entering the labeling studio expands the viewport to render synchronized camera canvases side-by-side, serializing coordinates atomically to 3-level MultiIndex `CollectedData_<scorer>.csv` tables under process-level file locks (`fasteners.InterProcessLock`), supporting K-Means active-learning outlier extraction (`extract-outliers`), and assembling Lightning Pose training datasets (`build-lp`).

![Step 3 — Multi-Camera Keypoint Labeling](images/ui_step3_label.png)

### Step 4: Train Pose Model (`step-train`)

Trains multi-view (`pca_multiview`) or single-view Lightning Pose ensembles (`model_0` through `model_4`) either on the local GPU workstation (`This Machine`) or as a disconnect-safe remote session (`Remote GPU / HPC`). When training metrics (`metrics.csv`) are present on disk, the convergence panel renders per-slot training and validation loss trajectories across epochs.

![Step 4 — Train Pose Model and Remote HPC Target](images/ui_step4_train_hpc.png)

### Step 5: Predict & Smooth 2D Trajectories (`step-track`)

Tracks substage readiness across `1. Predict`, `2. Smooth (EKS)`, and `3. Format 2D`, and provides a three-way execution selector:
1. **`This Machine`**: Chains `predict -> eks -> eks2anipose` sequentially in local child processes.
2. **`Remote Session (tmux / Slurm)`**: Submits a single detached batch or `tmux` session to a configured remote server and lists active/completed runs in the `Remote HPC Sessions (Reconnect & Logs)` panel.
3. **`Quota-Batched HPC Loop`**: Launches `BacklogCoordinator` to iterate over untracked trial chunks bounded by `--budget-gb` or `--per-group`, paired with two-step verified remote video cleanup (`confirm_delete=False` audit prior to `confirm_delete=True` deletion).

![Step 5 — Track 2D Trajectories and Remote HPC Sessions](images/ui_step5_track_sessions.png)

### Steps 6 & 7: Camera Calibration (`step-calibrate`) and 3D Reconstruction (`step-triangulate`)

- **Step 6 (`Calibrate`)**: Writes checkerboard or ChArUco board parameters to `<calibration_root>/config.toml`, transcodes raw calibration recordings (`ingest --calibration-source`), automatically splits combined virtual-camera calibration videos (`split_virtual_calibration_videos`), and solves multi-camera intrinsics and extrinsics (`step calibrate` -> `calibration.toml`).
- **Step 7 (`Triangulate`)**: Displays verified trial reconstruction progress, executes `anipose triangulate` across configured trials (`<trial>/pose-3d/<tag>/*.csv`) with dynamic directory nesting resolution, and optionally generates three-panel orthographic 3D static plots (`step visualize-3d --static-only`).

### Step 8: Export & Diagnostics (`step-export`)

Packages ensemble-level `pose-3d` CSVs alongside `avialsync_manifest.json` into `<analysis_root>/tracking_export/` for synchronized multi-view playback in `avialsync`, renders a lightbox gallery of 3D orthographic and evaluation raincloud plots, and exposes `conversion_ledger.csv` and `ssim_report.csv` quality audit tables.

![Step 8 — Export for avialsync and Static Diagnostics](images/ui_step8_export.png)

---

## 3. Local / WSL2 and Remote HPC Conda Environment Selection

Opening **System** in the top utility bar launches the `System & Environments` sheet (`reports_envs.js`), which features a segmented host selector: **`This Machine (Local / WSL)`** | **`Remote Server / HPC`**.

![System and Environments Sheet](images/ui_system_envs.png)

### Underlying Mechanics: Local and WSL2 Conda Discovery (`compute/env_manager.py`)

When `behavior-pipeline ui` is invoked directly via an absolute interpreter path (for example, `/home/user/miniconda3/envs/behavior-pipeline/bin/behavior-pipeline`) without `conda` initialized on `PATH`, `_find_conda_executable()` locates Conda deterministically in four stages:
1. `CONDA_EXE` environment variable (if executable exists on disk).
2. `shutil.which("conda")` or `shutil.which("mamba")`.
3. Prefix inference from `Path(sys.executable).resolve()`: when running inside `<conda_root>/envs/<name>/bin/python`, probes `<conda_root>/bin/conda`, `<conda_root>/condabin/conda`, and `<conda_root>/Scripts/conda.exe`.
4. Canonical installation roots (`~/miniconda3`, `~/miniforge3`, `~/mambaforge`, `~/anaconda3`, `/opt/conda`), falling back to direct `<conda_root>/envs/*` directory enumeration even if `conda env list --json` cannot execute.

On Windows Subsystem for Linux (`is_wsl2: true`), the sheet displays a `WSL2` host badge and provides one-click controls to apply or revert the NVIDIA DALI CPU video reader patch (`scripts/patch_dali_wsl2.py`) inside the mapped `bp_lightning-pose-eks` environment.

### Remote HPC Conda Inspection and Role Persistence

Switching the segmented control to **`Remote Server / HPC`** allows operators to configure remote environments without manually editing JSON files over SSH:
1. Select a configured cluster or workstation in **Target Server** and click **Scan Remote Environments** (`GET /api/compute/profiles/{profile_id}/environments`).
2. Over the multiplexed SSH connection, `discover_remote_conda_envs()` inspects remote Conda installations (`conda`/`mamba` plus standard user/system `envs/` prefixes), reads the remote `~/.behavior_pipeline_envs.json` registry, checks `tmux` availability, and queries visible `nvidia-smi` accelerators.
3. Select the appropriate discovered remote environment for **Lightning Pose + EKS** (`lightning-pose`) and **Anipose 3D** (`anipose`), then click **Save Remote Mapping** (`POST /api/compute/profiles/{profile_id}/environments/map`). The backend validates the role key and writes `~/.behavior_pipeline_envs.json` atomically on the remote host so all subsequent Slurm or `tmux` pipeline steps transition into the exact remote Python interpreters automatically.

---

## 4. HPC Server Profiles and Institutional 2FA / SSH Session Login

Clicking **Manage Servers...** from Step 4, Step 5, or the `System & Environments` sheet opens the **Compute Server Profiles** modal (`hpc_coordinator.js`), persisted in `~/.behavior_pipeline/compute_profiles.json` and optionally mirrored under `compute.profiles` in `config.yml`.

![Compute Server Profiles and 2FA SSH Session Modal](images/ui_hpc_server_modal.png)

### Step-by-Step Configuration and 2FA Authentication Protocol

1. **Create or Select a Profile**: Choose `SSH GPU Server` (`kind: "ssh"`) for standalone multi-GPU Linux servers or `HPC Cluster (Slurm / SGE / PBS)` (`kind: "hpc"`) for scheduled institutional clusters.
2. **Configure Connection & Session Persistence**:
   - Enter `Host`, `Username`, `Port`, optional `SSH Key Path`, and select a **Session Persistence Mode** (`session_mode`):
     - `Auto (Slurm / Detached tmux)` (`auto`): Uses scheduler batch submission (`sbatch`/`qsub`) on `hpc` profiles and detached `tmux` sessions on `ssh` servers (falling back to `nohup` only if `tmux` is absent).
     - `Slurm Batch (sbatch)` (`slurm`): Submits batch scripts via `sbatch` with `#SBATCH` resource directives.
     - `Detached tmux Session` (`tmux`): Launches jobs inside a detached `tmux` session (`bp_<job>_<timestamp>`) on the target host.
     - `Background nohup` (`nohup`): POSIX background fallback when neither Slurm nor `tmux` is installed.
3. **Establish a Multiplexed SSH Session (Supporting Duo / 2FA)**:
   - Click **Connect SSH Session** (`POST /api/compute/profiles/{profile_id}/connect`).
   - For key-authenticated hosts without interactive second-factor prompts, the backend establishes an OpenSSH `ControlMaster` socket immediately (`ControlPersist=12h`) and updates the status badge to **Connected (Multiplexed)**.
   - For institutional clusters requiring interactive Duo Push, TOTP passcodes, or keyboard-interactive passwords (`BatchMode=yes` returns `auth_required: true`), the modal displays the exact one-line terminal command:
     ```bash
     ssh -MNf -o ControlPersist=12h -S /tmp/bp_ctl_<user>_<hash> -p 22 <user>@<host>
     ```
   - Click **Copy Login Command**, execute it once in any local terminal to complete the 2FA challenge, and return to the browser. All subsequent Web UI environment scans, `rsync` transfers, job submissions, log tailing, and result pulls reuse the authenticated socket non-interactively for 12 hours — even if `behavior-pipeline ui` is restarted.
4. **Select Remote Paths & Base Environment**:
   - Specify `Remote Data Folder` (`remote_data_root`) and `Remote Pipeline Folder` (`remote_pipeline_root`).
   - Click **Scan HPC Envs** to populate the **Remote Conda Environments** dropdown; selecting the orchestrator environment automatically populates `conda activate <env_name>` into **Environment Activation** (`env_activate`).
5. **Configure Cluster Resources (`hpc` Profiles)**:
   - Set `Scheduler` (`Slurm`, `SGE`, `PBS`, `Custom`), `Partition`, `Account`, `GPUs`, `GPU Type`, `CPUs`, `Memory (GB)`, and `Walltime`.
   - Expand **Preview Generated Batch Script & Module Loads** to specify `module load` lines (for example, `cuda/12.1`), `#SBATCH` directives, and inspect the exact generated batch script prior to submission.

---

## 5. Disconnect-Safe `tmux` and Slurm Execution and Reconnection

Long-running neural network training (`step train`) and multi-trial video inference (`step predict`, `step eks`) frequently span hours. Executing remote jobs through a browser-tied HTTP request or local foreground SSH pipe risks job termination if a laptop sleeps, a VPN drops, or `behavior-pipeline ui` is stopped.

### Underlying Persistence Mechanics

1. **Detached Remote Process Execution (`compute/backlog_runner.py`)**:
   - **Slurm Mode (`sbatch`)**: Stages `<remote_data_root>/.bp_jobs/<job_name>.sbatch` and submits via `sbatch`, writing stdout/stderr to `<remote_data_root>/.bp_jobs/<safe_name>_<job_id>.out`. The job executes on compute nodes completely independent of the login node SSH session.
   - **Detached `tmux` Mode**: Stages `<remote_data_root>/.bp_jobs/<tmux_session>.sh` and invokes:
     ```bash
     tmux new-session -d -s bp_train_20261201T180000Z \
       "bash -c 'bash <script_path> > <log_path> 2>&1; echo \$? > <exit_path>'"
     ```
     When the `tmux` session is active, `tmux has-session -t <id>` reports `RUNNING`. Once the inner command finishes, the session exits cleanly and the persisted `<exit_path>` sentinel distinguishes `COMPLETED` (`EXIT:0`) from `FAILED` (`EXIT:<non-zero>`).
2. **SQLite Restart Survival (`web/db.py`)**:
   - Every launched or discovered remote run is recorded in the `remote_sessions` table of `web_state.db` (`session_id`, `profile_id`, `mode`, `remote_job_id`, `tmux_session`, `remote_script_path`, `remote_log_path`, `steps_json`, `status`, `exit_code`).
   - When `WebDatabase._init_schema()` initializes upon restarting `behavior-pipeline ui`, **only** orphaned local subprocess jobs (`profile_id = 'local' AND (remote_job_id IS NULL OR remote_job_id = '')`) are marked `interrupted`. Remote sessions and remote-linked jobs remain `RUNNING` in SQLite so returning operators never lose visibility into active cluster workloads.

### Operational Workflow: Launch, Disconnect, and Reconnect

1. **Submit Detached Workload**:
   - On Step 4 (`Train`), select `Remote GPU / HPC` and click **Submit Detached Training**; or on Step 5 (`Track`), select `Remote Session (tmux / Slurm)` and click **Submit Detached Tracking** (`POST /api/compute/sessions/launch`).
   - If `Sync dataset & config first` / `Sync trials & config first` is enabled, input artifacts synchronize over the multiplexed SSH socket before the detached Slurm or `tmux` job starts.
2. **Safe Disconnection**:
   - Close the browser tab, disconnect from Wi-Fi/VPN, or terminate `behavior-pipeline ui` (`Ctrl+C`) at any time. Neither Slurm compute allocations nor detached `tmux` sessions receive `SIGHUP`.
3. **Reconnect and Discover Sessions**:
   - Later, launch `behavior-pipeline ui` again and navigate to Step 4 or Step 5. Previously launched sessions load immediately from `web_state.db`.
   - Click **Refresh / Reconnect HPC** (`GET /api/compute/sessions?refresh=true`). The backend executes a single SSH probe combining `tmux list-sessions` (filtering `bp_*` sessions) and `squeue -u "$USER"` (filtering `bp_*` Slurm jobs), updating completion states for tracked runs and importing any untracked `bp_*` jobs started directly from the CLI.
4. **Inspect Live Output or Attach via Terminal**:
   - Click **Logs** on any session row (`GET /api/compute/sessions/{session_id}/logs?tail_lines=160`) to inspect tailed remote output in the `Remote Session Logs` modal.
   - For `tmux` sessions, the modal also provides a ready-to-copy terminal attachment command (`ssh -t -p <port> <user>@<host> "tmux attach -t <tmux_session>"`).
5. **Pull Completed Results**:
   - Once a session reaches `COMPLETED`, click **Pull Results** (`POST /api/compute/sessions/{session_id}/pull`). `sync_results_from_remote()` transfers trained checkpoints (`outputs/`), `predictions/`, `pose-2d/`, `pose-3d/`, `calibration.toml`, and `pipeline_state.json` into the local `analysis_root` while storing the remote `config.yml` separately as `config.hpc.yml` so local filesystem paths remain intact.

---

## 6. HPC & Environment Web API Endpoint Summary

| Method & Endpoint | Backend Adapter / Database Call | Purpose |
|---|---|---|
| `GET /api/environments` | `adapters.inspect_environments()` + `get_wsl2_dali_status()` | Inspect local/WSL2 Conda environments, role mappings, FFmpeg, GPUs, and WSL2 DALI status |
| `POST /api/environments/map` | `adapters.map_environment(...)` | Persist local/WSL2 role interpreter path in `~/.behavior_pipeline_envs.json` |
| `GET /api/compute/profiles/{id}/environments` | `adapters.inspect_remote_environments(profile)` | Discover remote HPC Conda environments, `tmux`, GPUs, and remote `~/.behavior_pipeline_envs.json` |
| `POST /api/compute/profiles/{id}/environments/map` | `adapters.save_remote_environment_mapping(profile, role, python_path)` | Atomically update role mapping inside remote `~/.behavior_pipeline_envs.json` |
| `GET /api/compute/profiles/{id}/session-status` | `adapters.check_profile_session_status(profile)` | Check OpenSSH `ControlMaster` multiplex socket health, `tmux`, and scheduler availability |
| `POST /api/compute/profiles/{id}/connect` | `adapters.connect_profile_session(profile)` | Open `ControlPersist=12h` socket or return `auth_required` + 2FA `interactive_login_cmd` |
| `POST /api/compute/profiles/{id}/disconnect` | `adapters.disconnect_profile_session(profile)` | Close active OpenSSH `ControlMaster` socket (`ssh -O exit`) |
| `GET /api/compute/sessions` | `db.list_remote_sessions(...)` + optional `adapters.poll_and_discover_remote_sessions(...)` | List persisted remote sessions and optionally poll/discover live `bp_*` Slurm & `tmux` jobs |
| `POST /api/compute/sessions/launch` | `adapters.launch_detached_remote_session(...)` + `db.upsert_remote_session(...)` | Optionally sync inputs, submit detached Slurm/`tmux`/`nohup` run, and record in SQLite |
| `POST /api/compute/sessions/{id}/poll` | `adapters.poll_and_discover_remote_sessions(...)` + `db.upsert_remote_session(...)` | Refresh status of a single tracked remote session |
| `GET /api/compute/sessions/{id}/logs` | `adapters.read_remote_session_logs(profile, session, tail_lines)` | Tail remote scheduler/`tmux` output log and return `tmux_attach_cmd` |
| `POST /api/compute/sessions/{id}/pull` | `adapters.pull_remote_session_results(profile, analysis_root)` | Pull remote checkpoints, predictions, `pose-2d`, and `pose-3d` artifacts locally |
| `POST /api/compute/sessions/{id}/cancel` | `adapters.cancel_detached_remote_session(profile, session)` | Cancel active Slurm job (`scancel`) or kill detached `tmux` session (`tmux kill-session`) |
| `DELETE /api/compute/sessions/{id}` | `db.delete_remote_session(session_id)` | Remove a finished session entry from local SQLite tracking |
