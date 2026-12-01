# Infrastructure and Hardware Arbitration

This document specifies the computational architecture of the Behavior Pipeline Multicam, detailing how steps partition across local workstations and headless HPC clusters, how graphical display constraints are isolated, and how CPU and GPU resources are scheduled dynamically.

---

## 1. Local vs. HPC Task Partitioning

Each pipeline step and standalone command has explicit display, CPU, and GPU requirements:

| Command / Step | Hardware Requirement | Conda Environment | Execution Host |
|---|---|---|---|
| `behavior-pipeline ingest` | Multi-core CPU, high disk I/O | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step adopt` | Multi-core CPU (`ffprobe`) | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step preflight` | CPU, lightweight header/TSV I/O | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step dlc-setup` | CPU (no interactive GUI required) | `bp_deeplabcut` | Local (recommended) |
| `behavior-pipeline step repath-dlc` | CPU (YAML path rewrite only) | `behavior-pipeline` | Local or HPC |
| `behavior-pipeline step dlc-label` | Active display server (Napari/Qt) | `bp_deeplabcut` | **Local Only** |
| `behavior-pipeline step build-secondary` | Multi-core CPU (OpenCV frame seek) | `bp_deeplabcut` | Local |
| `behavior-pipeline step label-<camera>` | Active display server (Napari/Qt) | `bp_deeplabcut` | **Local Only** |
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

### State Portability and Local-to-HPC Synchronization

Step completion is tracked per analysis root in `<analysis_root>/pipeline_state.json`. Writes to `pipeline_state.json` acquire an inter-process file lock (`fasteners.InterProcessLock`) and serialize through a sibling temporary file (`tempfile.mkstemp` + atomic `Path.replace`) so neither concurrent processes nor unexpected termination can corrupt the manifest. Steps whose outputs live inside tag-namespaced directories (`build-lp`, `eks2anipose`, `label-videos`, `triangulate`, `visualize-3d`) record completion under `<step>:<tag>` (`TAG_STEPS` in `core/config.py`), ensuring tag switches automatically trigger re-execution without requiring `--force`.

Rather than constructing ad-hoc `rsync` commands manually, the repository provides four coordinated scripts in [`scripts/`](../scripts/):

1. **`scripts/sync_to_hpc.sh`**: Opens a single SSH `ControlMaster` socket and transfers DLC-selected trial directories, `projects/` (excluding host-specific `dlc_source_videos/` symlinks), repository source code, `calibration/`, `config.yml`, and `pipeline_state.json` to the HPC cluster. After transfer, execute `pip install -e .` and `behavior-pipeline step repath-dlc` on the remote host if DLC YAML paths need updating.
2. **`scripts/sync_new_trials_to_hpc.sh`**: Scans local `run_*` directories for trials that do not yet have local `pose-3d/<tag>/*.csv` outputs and uploads only untracked trials. Supports `--budget-gb N` (sequentially filling up to `N` GB) or `--per-group N` (selecting the first `N` untracked trials per experiment directory for balanced coverage across recording days).
3. **`scripts/sync_from_hpc.sh`**: Pulls trained weights, `outputs/`, per-trial `predictions/`, `pose-2d/`, `pose-3d/`, `calibration.toml`, and `pipeline_state.json` back to the local workstation while saving the remote configuration separately as `config.hpc.yml` so local paths in `config.yml` are preserved.
4. **`scripts/cleanup_hpc_videos.sh`**: Executed on the HPC cluster; inspects `pose-3d/<tag>/*.csv` on disk and deletes top-level raw camera videos only for verified tracked trials when `--yes` is passed (defaults to dry-run preview).

---

## 2. Display Server Isolation and Headless Guards

### Underlying Problem

Interactive annotation steps (`dlc-label` and `label-<camera>`) launch `napari-deeplabcut` (`deeplabcut.label_frames` + `napari.run()`), which requires an active graphical display server (X11/Wayland/WSLg). In addition, transitive imports of `matplotlib.pyplot` on headless SSH or Slurm compute nodes fail with `_tkinter.TclError` or Qt `xcb` plugin errors if an interactive backend is selected by default.

### Architectural Mitigations

1. **Global Non-Interactive Matplotlib Backend**: `behavior_pipeline/cli.py` sets `os.environ.setdefault("MPLBACKEND", "Agg")` prior to importing any pipeline or third-party scientific modules, guaranteeing headless safety for all plotting and analytics steps.
2. **Phase Isolation**: Interactive GUI steps are confined strictly to `phase local` (`INTERACTIVE_STEPS`). When `behavior-pipeline phase local` encounters an uncompleted GUI step, it prints explicit operator instructions and exits cleanly (`exit 0`) rather than attempting headless GUI initialization.
3. **Software OpenGL Fallbacks for WSLg**: During `dlc-label`, the child Napari environment sets `QT_OPENGL=software`, `LIBGL_ALWAYS_SOFTWARE=1`, and `MESA_LOADER_DRIVER_OVERRIDE=llvmpipe` by default so Qt/VisPy rendering remains stable inside WSL2/WSLg and virtualized displays.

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

## 6. Single-Sensor Dual-View Mirror Optics

Recording rigs that capture two perspectives on a single sensor via an angled mirror (for example, `SideCam` + `MirrorSideCam` inside `SideCam.mp4`) are handled without duplicating raw trial videos on disk. Configure bounding boxes in `config.yml`:

```yaml
preprocess:
  direct_crop: [0, 0, 720, 1080]      # [x_start, y_start, x_end, y_end]
  mirror_crop: [720, 0, 1440, 1080]   # [x_start, y_start, x_end, y_end]
  mirror_flip: true                   # Horizontally reflect mirror x-coordinates
```

1. **Annotation Fallback (`dlc-setup` / `build-secondary`)**: When `MirrorSideCam.mp4` is absent, frame extraction reads from `SideCam.mp4`.
2. **Inference Fallback (`predict` / `label-videos`)**: Prediction runs on `SideCam.mp4` and stores full-sensor coordinates under `<trial>/predictions/<tag>/model_<slot>/MirrorSideCam.csv`.
3. **Coordinate Transformation (`eks2anipose`)**: `format_utils.py` subtracts the crop origin and applies horizontal reflection (`mirror_flip: true`) when writing `<trial>/pose-2d/<tag>/MirrorSideCam.h5` and `SideCam.h5`.
4. **Calibration Video Splitting (`calibrate`)**: Anipose requires physically distinct checkerboard videos to estimate separate intrinsic matrices. During `step calibrate`, if `MirrorSideCam.mp4` is missing in the calibration directory, `preprocess.crop_mirror()` splits `SideCam.mp4` into cropped `SideCam.mp4` and `MirrorSideCam.mp4` while preserving the original recording as `SideCam_combined.mp4`.
