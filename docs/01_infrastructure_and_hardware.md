# Infrastructure and Hardware Arbitration

This document specifies the computational architecture of the Behavior Pipeline Multicam, detailing how steps partition across local workstations and headless HPC clusters, how graphical display constraints are isolated, and how CPU and GPU resources are scheduled dynamically.

---

## 1. Local vs. HPC Task Partitioning

Each pipeline step and standalone command has explicit display, CPU, and GPU requirements:

| Command / Step | Hardware Requirement | Conda Environment | Execution Host |
|---|---|---|---|
| `behavior-pipeline ui` | CPU, HTTP/WebSocket port (no X11 required) | `behavior-pipeline` | Local or SSH Tunnel |
| `behavior-pipeline ingest` | Multi-core CPU, high disk I/O | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step adopt` | Multi-core CPU (`ffprobe`) | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step preflight` | CPU, lightweight header/sidecar I/O | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step dlc-setup` | CPU (no interactive GUI required) | `behavior-pipeline` *(native)* or `bp_deeplabcut` | Local or Headless |
| `behavior-pipeline step repath-dlc` | CPU (YAML path rewrite only) | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step dlc-label` | Active display server (Napari/Qt; bypassed when labeling in `ui`) | `bp_deeplabcut` | **Local Only** |
| `behavior-pipeline step build-secondary` | Multi-core CPU (OpenCV frame seek) | `behavior-pipeline` *(native)* or `bp_deeplabcut` | Local or Headless |
| `behavior-pipeline step label-<camera>` | Active display server (Napari/Qt; bypassed when labeling in `ui`) | `bp_deeplabcut` | **Local Only** |
| `behavior-pipeline step extract-outliers` | CPU (`scikit-learn` K-Means + OpenCV) | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step build-lp` | CPU (CSV/symlink assembly) | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step train` | NVIDIA GPU (`>= 6000 MiB` VRAM; `< 6000 MiB` halves batch) | `bp_lightning-pose-eks` | Local GPU or **HPC** |
| `behavior-pipeline step predict` | NVIDIA GPU | `bp_lightning-pose-eks` | Local GPU or **HPC** |
| `behavior-pipeline step eks` | Multi-core CPU (`ProcessPoolExecutor`) | `bp_lightning-pose-eks` | Local or **HPC** |
| `behavior-pipeline step eks2anipose` | Multi-core CPU (`ProcessPoolExecutor`) | `behavior-pipeline` | Local or **HPC** |
| `behavior-pipeline step label-videos` | Multi-core CPU + FFmpeg (`ThreadPoolExecutor`) | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step calibrate` | CPU (OpenCV checkerboard/ChArUco + bundle adjustment) | `bp_anipose` | Local or HPC |
| `behavior-pipeline step triangulate` | CPU (`anipose triangulate`) | `bp_anipose` | Local or **HPC** |
| `behavior-pipeline step visualize-3d` | Multi-core CPU (`matplotlib` + FFmpeg) | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline ssim-audit` | Multi-core CPU (FFmpeg `ssim`) | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline render` / `evaluate` | CPU (`matplotlib` / OpenCV / FFmpeg) | `behavior-pipeline` | Local or HPC |

### State Portability, Compute Profiles, and Local-to-HPC Synchronization

Step completion is tracked per analysis root in `<analysis_root>/pipeline_state.json`. Writes to `pipeline_state.json` acquire an inter-process file lock (`fasteners.InterProcessLock`) and serialize through a sibling temporary file (`tempfile.mkstemp` + atomic `Path.replace`) so neither concurrent processes nor unexpected termination can corrupt the manifest. Steps whose outputs live inside tag-namespaced directories (`build-lp`, `eks2anipose`, `label-videos`, `triangulate`, `visualize-3d`) record completion under `<step>:<tag>` (`TAG_STEPS` in `core/config.py`), ensuring tag switches automatically trigger re-execution without requiring `--force`.

Distributed execution and quota-bounded HPC batching are supported both programmatically (`behavior_pipeline.compute` + `behavior-pipeline ui` Steps 4 and 5, `Train` and `Track`, plus the `Manage Servers...` sheet) and via standalone shell scripts (`scripts/`):

#### Programmatic Compute Profiles, Session Persistence, and `BacklogCoordinator` (`behavior_pipeline.compute`)
- **Declarative Compute Profiles (`compute/profiles.py`)**: Stored in `~/.behavior_pipeline/compute_profiles.json` (overridable via `BEHAVIOR_PIPELINE_PROFILES_PATH`) or project `config.yml` (`compute_profiles` / `compute.profiles`). Each `ComputeProfile` declares `kind` (`local`, `ssh`, or `hpc`), SSH connection parameters (`host`, `port`, `user`, `ssh_key_path`, `use_control_master`, `session_mode` in `{"auto", "slurm", "tmux", "nohup"}`, `remote_data_root`, `remote_pipeline_root`, `env_activate`), and HPC batch scheduler directives (`scheduler`: `slurm`, `sge`, `pbs`, or `custom`, along with `partition`, `account`, `qos`, `gpus`, `gpu_type`, `cpus_per_task`, `mem_gb`, `walltime`, `module_loads`, and `extra_directives`).
- **Multiplexed SSH, 2FA Session Login, and Remote Conda Discovery (`compute/ssh_sync.py`)**: Establishes OpenSSH `ControlMaster` sockets (`/tmp/bp_ctl_<user>_<hash>`, `ControlPersist=12h`) so authenticated sessions — including institutional Duo/2FA logins initiated once via `interactive_login_command()` (`ssh -MNf -o ControlPersist=12h -S ...`) — persist for 12 hours across browser refreshes and `behavior-pipeline ui` restarts. `discover_remote_conda_envs()` and `save_remote_conda_role()` inspect remote Conda installations and update `~/.behavior_pipeline_envs.json` atomically over SSH. `select_untracked_trials()` scans `get_configured_trial_dirs()` for trials lacking valid local `pose-3d/<tag>/*.csv` files and subsets them by `budget_gb` or stratified `per_group` count. `sync_results_from_remote()` pulls model checkpoints, `predictions/`, `pose-2d/`, `pose-3d/`, `calibration.toml`, and `pipeline_state.json` while saving the remote `config.yml` as `config.hpc.yml` so local paths are never overwritten.
- **Disconnect-Safe Detached `tmux` & Slurm Execution (`compute/backlog_runner.py` & `web/db.py`)**: Supports launching standalone detached workloads (`POST /api/compute/sessions/launch`) via `sbatch` or detached `tmux` (`tmux new-session -d -s bp_<name>_<ts>` writing exit codes to `.bp_jobs/<session>.exit`). Closing the browser or stopping `behavior-pipeline ui` never terminates remote jobs: `WebDatabase._init_schema()` marks only orphaned local PIDs as `interrupted` while preserving `remote_sessions` and remote-linked jobs in SQLite, and `discover_live_remote_sessions()` reconciles live `tmux list-sessions` and `squeue` states on reconnection. Refer to [`docs/07_web_ui_and_hpc_sessions.md`](07_web_ui_and_hpc_sessions.md) for the complete protocol.
- **Iterative Backlog Coordinator (`compute/backlog_runner.py`)**: Automates the multi-batch quota loop (`select untracked chunk -> rsync to remote -> submit scheduler script via sbatch/qsub or detached tmux -> poll until terminal -> rsync results locally -> optional verified video cleanup`) until zero untracked trials remain, persisting batch and trial counts in `web_state.db`.
- **Two-Step Safe Remote Video Cleanup (`cleanup_remote_tracked_videos`)**: Defaults to `confirm_delete=False` (dry-run preview). Enforces `validate_remote_data_root()` against shallow or system directories, verifies that a non-empty `pose-3d/<tag>/*.csv` exists on the remote filesystem for each candidate trial, and restricts deletion strictly to top-level (`maxdepth 1`) trial video files when `confirm_delete=True`.

#### Standalone Shell Synchronization Scripts (`scripts/`)
1. **`scripts/sync_to_hpc.sh`**: Opens a single SSH `ControlMaster` socket and transfers DLC-selected trial directories, `projects/` (excluding host-specific `dlc_source_videos/` symlinks), repository source code, `calibration/`, `config.yml`, and `pipeline_state.json` to the HPC cluster. After transfer, execute `pip install -e .` and `behavior-pipeline step repath-dlc` on the remote host if DLC YAML paths need updating.
2. **`scripts/sync_new_trials_to_hpc.sh`**: Scans local `run_*` directories for trials that do not yet have local `pose-3d/<tag>/*.csv` outputs and uploads only untracked trials. Supports `--budget-gb N` (sequentially filling up to `N` GB) or `--per-group N` (selecting the first `N` untracked trials per experiment directory for balanced coverage across recording days).
3. **`scripts/sync_from_hpc.sh`**: Pulls trained weights, `outputs/`, per-trial `predictions/`, `pose-2d/`, `pose-3d/`, `calibration.toml`, and `pipeline_state.json` back to the local workstation while saving the remote configuration separately as `config.hpc.yml` so local paths in `config.yml` are preserved.
4. **`scripts/cleanup_hpc_videos.sh`**: Executed on the HPC cluster; inspects `pose-3d/<tag>/*.csv` on disk and deletes top-level raw camera videos only for verified tracked trials when `--yes` is passed (defaults to dry-run preview).

---

## 2. Display Server Isolation, Web Subprocess Architecture, and Headless Guards

### Underlying Problem

Legacy CLI annotation steps (`dlc-label` and `label-<camera>`) launch `napari-deeplabcut` (`deeplabcut.label_frames` + `napari.run()`), which requires an active graphical display server (X11/Wayland/WSLg). In addition, transitive imports of `matplotlib.pyplot` on headless SSH or Slurm compute nodes fail with `_tkinter.TclError` or Qt `xcb` plugin errors if an interactive backend is selected by default.

### Architectural Mitigations

1. **Global Non-Interactive Matplotlib Backend**: `behavior_pipeline/cli.py` sets `os.environ.setdefault("MPLBACKEND", "Agg")` prior to importing any pipeline or third-party scientific modules, guaranteeing headless safety for all plotting and analytics steps.
2. **Browser-Native Annotation and Subprocess Isolation (`behavior_pipeline/web/`)**: `behavior-pipeline ui` eliminates local X11/Qt requirements by serving a pure HTML5 `<canvas>` control plane over HTTP (`FastAPI` + `Uvicorn`). Pipeline jobs launched from the UI are spawned via `subprocess.Popen([sys.executable, "-m", "behavior_pipeline.cli", ...])` inside `web/jobs.py` so downstream `os.execve` Conda environment transitions occur exclusively inside child processes without replacing the Uvicorn server. Job metadata and output lines persist in WAL-mode SQLite (`~/.behavior_pipeline/web_state.db`) and stream over `/ws/events`. Interactive 2D/3D video-trajectory playback is delegated externally to `avialsync` via `<analysis_root>/tracking_export/` (consult https://avialsync.readthedocs.io/en/stable/index.html if needed).
3. **Phase Isolation**: Interactive Napari GUI steps are confined strictly to `phase local` (`INTERACTIVE_STEPS`). When `behavior-pipeline phase local` encounters an uncompleted GUI step, it prints explicit operator instructions and exits cleanly (`exit 0`) rather than attempting headless GUI initialization.
4. **Software OpenGL Fallbacks for WSLg**: During `dlc-label`, the child Napari environment sets `QT_OPENGL=software`, `LIBGL_ALWAYS_SOFTWARE=1`, and `MESA_LOADER_DRIVER_OVERRIDE=llvmpipe` by default so Qt/VisPy rendering remains stable inside WSL2/WSLg and virtualized displays.

---

## 3. Multi-Core CPU Scaling Across Pipeline Stages

| Stage | Concurrency Model | Default Worker Allocation | Rationale |
|---|---|---|---|
| `ingest` (`batch_convert.py`) | `ThreadPoolExecutor` + external `ffmpeg` subprocesses + daemon `LedgerWriter` queue | `--workers 3` (`conversion.workers`) | Each FFmpeg encode is multi-threaded internally; 3 concurrent workers saturate disk and CPU without starving I/O. |
| `build-secondary` (`dlc_builder.py`) | `ThreadPoolExecutor` per trial/camera | Bounded parallel workers | Parallelizes OpenCV frame seeking across trials when replicating reference frame indices. |
| `eks` (`steps/eks.py`) | `ProcessPoolExecutor` (inline fast-path when `n_jobs == 1`) | `min(n_jobs, lightning_pose.eks_workers or os.cpu_count())` | Paninski Lab EKS optimization is CPU-bound in NumPy/SciPy; process-level parallelism scales across all cores. |
| `eks2anipose` (`steps/anipose.py`) | `ProcessPoolExecutor` | `min(total_trials, os.cpu_count())` | Parallelizes Pandas/PyTables HDF5 serialization across trials. |
| `label-videos` (`steps/postprocess.py`) | `ThreadPoolExecutor` + OpenCV/FFmpeg rawvideo pipes | `--n-workers` or `min(4, os.cpu_count())` | FFmpeg H.264 encoding executes in separate OS processes while OpenCV C-extensions release the GIL. |
| `step visualize-3d` (`steps/anipose.py`) | Outer `ProcessPoolExecutor` (inline when 1 CSV) + inner `multiprocessing.Pool` for video chunks | `--static-only`: `min(n_csvs, os.cpu_count())`; Video mode: `min(n_csvs, 4)` outer, `max(1, cpu_count() - 2)` inner | Static 3-view PNG rendering is single-process per CSV and scales across all cores; video mode caps outer workers to prevent nested pool oversubscription. |

---

## 4. Software Decoding of MJPEG Inputs (`yuvj420p` -> `yuv420p`)

Scientific machine-vision cameras typically record MJPEG `.avi` streams using the full-range `yuvj420p` pixel format. Hardware NVDEC decoding (`ffmpeg -hwaccel cuda`) frequently fails on `yuvj420p` MJPEG streams with `mjpeg_decode_dc: bad vlc` errors. During `ingest`, the pipeline therefore decodes on CPU and transcodes explicitly to standard `yuv420p`:

```bash
ffmpeg -y \
  -i "{src}" \
  -c:v libx264 \
  -crf 15 \
  -preset slow \
  -g 1 \
  -pix_fmt yuv420p \
  -fps_mode passthrough \
  -an \
  "{dst}.mp4"
```

This normalizes chroma subsampling and luminance range so downstream OpenCV, NVIDIA DALI, and Anipose readers decode every frame consistently.

---

## 5. Dynamic GPU VRAM Scheduling (Lightning Pose)

Both `step train` and `step predict` query `nvidia-smi`, select the GPU with the greatest free memory, and isolate each launched subprocess via `CUDA_VISIBLE_DEVICES`. If no GPU is visible (`total_vram == 0`), both steps raise a `RuntimeError` immediately rather than falling back silently to CPU execution.

### Training Scheduler (`steps/lp.py:run_train`)

- **Dynamic Free-VRAM Gate**: Requires `free_vram >= max(6000, total_vram // 2)` MiB before launching the next training process (for example, `16384 MiB` required on a 32 GB GPU, `8192 MiB` on a 16 GB GPU, `6000 MiB` floor on a 12 GB GPU). This prevents a second training job from launching on mid-sized GPUs before the first job reaches peak training allocation.
- **Two-Phase VRAM Settle Gate (`_wait_for_vram_settle`)**: PyTorch Lightning / DALI allocates GPU memory in two stages: an initial CUDA context (~3 GB) followed tens of seconds later by backbone weights and batch buffers (~8-12 GB). After spawning a training subprocess, the scheduler polls that specific GPU every 10 s until **both** (a) claimed VRAM increases by `>= 6000 MiB` above pre-launch baseline and (b) consecutive readings differ by `< 1000 MiB` (or exits early if the child process terminates, up to a 600 s timeout).
- **Small-GPU Batch-Size Halving**: On GPUs with `0 < total_vram < 6000` MiB, `train` prompts interactively (or halves automatically in non-interactive batch jobs) to pass `training.train_batch_size=2` and bypasses the 6 GB settle wait.

### Batched Prediction Scheduler (`steps/lp.py:run_predict`)

- **Per-(Camera, Slot) Trial Grouping**: All configured trials sharing a `(camera, slot)` checkpoint are passed to a single `lp_predict_video` subprocess (`--output_dirs`), loading model weights once per camera/slot rather than once per trial.
- **Live Peak-VRAM Self-Calibration**: The scheduler tracks two empirical measurements: post-launch settle rise (`_observed_model_vram`) and live per-PID peak memory polled via `nvidia-smi --query-compute-apps=pid,used_memory` (`_peak_model_vram`). Subsequent concurrent workers require `free_vram >= _peak_model_vram * multiplier` (`1.5x` on single-GPU/WSL hosts where peaks overlap on one device; `1.3x` on multi-GPU nodes), capped by `lightning_pose.max_concurrent_predictions`.

### WSL2 NVIDIA DALI Reader Workaround

WSL2 does not expose hardware NVDEC video decoding to NVIDIA DALI, causing `fn.readers.video(device="gpu")` inside Lightning Pose to fail. On WSL2 GPU workstations, execute `scripts/patch_dali_wsl2.py` inside `bp_lightning-pose-eks` to switch Lightning Pose's reader to `fn.experimental.readers.video(device="cpu")` followed by `.gpu()` tensor transfer, and validate decoding with `scripts/test_dali_video.py`. Revert with `python scripts/patch_dali_wsl2.py --revert` if migrating the environment to native Linux.

### Slurm Job Template (HPC Phase 2 + Triangulation)

```bash
#!/bin/bash
#SBATCH --job-name=behavior_hpc
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=logs/behavior_%j.out

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate behavior-pipeline

cd /path/to/hpc/analysis_root_parent
behavior-pipeline step train --n 3
behavior-pipeline step predict
behavior-pipeline step eks
behavior-pipeline step eks2anipose
behavior-pipeline step triangulate
```

Because `behavior-pipeline` resolves `bp_lightning-pose-eks` and `bp_anipose` from `~/.behavior_pipeline_envs.json`, activating the base `behavior-pipeline` environment is sufficient for all steps in the job script.

---

## 6. Declarative N-View Virtual Cameras and Mirror Optics (`core/virtual_cameras.py`)

Recording rigs that capture multiple perspectives on one or more physical sensors via mirrors (for example, direct and reflected views inside `SideCam.mp4`, or multi-mirror arenas) are configured declaratively without duplicating raw trial videos on disk. Configure `virtual_cameras` in `config.yml` (or draw bounding boxes interactively in `behavior-pipeline ui` Step 1: `Rig`, via `crop_drawer.js`):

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
    flip_horizontal: true            # Reflect cropped region left-to-right
    flip_vertical: false             # Optional top-to-bottom reflection
```

### Backward Compatibility with Legacy `preprocess` Configs

When `virtual_cameras` is omitted from `config.yml`, `get_virtual_cameras()` synthesizes `VirtualViewSpec` definitions automatically from legacy `SideCam` / `MirrorSideCam` and `preprocess` (`direct_crop`, `mirror_crop`, `mirror_flip`) entries:

```yaml
preprocess:
  direct_crop: [0, 0, 720, 1080]      # [x_start, y_start, x_end, y_end]
  mirror_crop: [720, 0, 1440, 1080]   # [x_start, y_start, x_end, y_end]
  mirror_flip: true                   # Horizontally reflect mirror x-coordinates
```

### Downstream Virtual Camera Pipeline Behavior

1. **Annotation Fallback (`native_extractor`, `dlc-setup`, `build-secondary`)**: When `<VirtualCam>.mp4` is absent from a trial directory, `resolve_camera_video()` reads frames directly from `<source_camera>.mp4`.
2. **Inference Fallback (`predict` / `label-videos`)**: Prediction executes on `<source_camera>.mp4` and stores full-sensor coordinates under `<trial>/predictions/<tag>/model_<slot>/<VirtualCam>.csv`.
3. **Coordinate Transformation (`eks2anipose`)**: `transform_virtual_2d_coords()` subtracts the crop origin `(x - x1, y - y1)` and applies `flip_horizontal` (`width - x_shifted`) and/or `flip_vertical` (`height - y_shifted`) when writing `<trial>/pose-2d/<tag>/<Cam>.h5`.
4. **Calibration Video Splitting (`calibrate`)**: Anipose requires physically distinct checkerboard videos per view to solve separate intrinsic matrices. During `step calibrate`, `split_virtual_calibration_videos()` splits each combined `<SourceCam>.mp4` into its direct-cropped `<SourceCam>.mp4` and derived `<VirtualCam>.mp4` streams while preserving the unsplit source recording as `<SourceCam>_combined.mp4`.
