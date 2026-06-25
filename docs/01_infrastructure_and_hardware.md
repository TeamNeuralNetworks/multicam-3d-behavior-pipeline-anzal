# Infrastructure and Hardware Arbitration

This document details the computational architecture of the Behavior Pipeline Multicam, explaining exactly how tasks are split across local workstations and HPC clusters, how X11 constraints are enforced, and how the pipeline dynamically allocates CPU and GPU resources.

---

## 1. Local vs. HPC Split

The pipeline enforces a strict bifurcation of tasks based on hardware requirements:

| Task | Required Hardware | Where to Run |
|---|---|---|
| `behavior-pipeline ingest` | Multi-core CPU, disk I/O | Local or HPC |
| `behavior-pipeline step dlc-setup` | X11 Display, wxPython GUI | **Local only** |
| `behavior-pipeline step dlc-label` | X11 Display, wxPython GUI | **Local only** |
| `behavior-pipeline step train` | GPU ≥ 8 GB VRAM | Local (if available) or **HPC** |
| `behavior-pipeline step predict` | GPU ≥ 8 GB VRAM | Local or **HPC** |
| `behavior-pipeline render` | CPU (OpenCV), ffmpeg | Local or HPC |
| `behavior-pipeline evaluate` | CPU, matplotlib | Local or HPC |
| `behavior-pipeline visualize-3d` | CPU, matplotlib | Local or HPC |
| `behavior-pipeline step calibrate` | CPU | Local or HPC |
| `behavior-pipeline step triangulate` | CPU | Local or HPC |

### State Portability Between Local and HPC

The pipeline uses `pipeline_state.json` as an atomic, JSON-serialized ledger of all project states. File-level locking is implemented via `fasteners.InterProcessLock` to prevent race conditions under parallel access. This enables seamless transfer:

```bash
# Sync all project data to HPC
rsync -avz --progress \
  structured_data/ lp_project/ pipeline_state.json config.yml \
  user@hpc.institution.edu:/scratch/user/multicam_experiment/

# On HPC: resume training (reads existing pipeline_state.json)
behavior-pipeline step train
```

The `--force` flag clears the checkpoint state if you need a clean restart.

---

## 2. Headless DeepLabCut — X11 Constraints

### The Problem

DeepLabCut's Python environment imports `wxPython` and `matplotlib` backends that require an active X11 display server at import time. Running `dlc-setup` or `dlc-label` on an HPC login node (which is headless) produces the following fatal error immediately at import:

```
wx.App.OnInit: Assertion failed: Cannot init console on headless environment
Fatal Python error: Py_Initialize: Unable to get the locale encoding
Traceback (most recent call last):
  ...
  import wx
ModuleNotFoundError: No module named '_tkinter'
```

Or, if `$DISPLAY` is unset but the import does not hard-fail:

```
_tkinter.TclError: no display name and no $DISPLAY environment variable
```

### The Solution

The pipeline isolates all GUI-dependent commands under `dlc-setup` and `dlc-label`. These are the **only** two commands that call into the `bp_deeplabcut` conda environment. All other LP/Anipose interactions work entirely headlessly via direct config file manipulation and `subprocess.Popen` calls.

### X11 Forwarding on HPC (When You Must Run DLC Remotely)

If you must run DLC on a remote machine with X11 forwarding:

```bash
# Connect with X11 forwarding enabled
ssh -X user@hpc.institution.edu

# Verify your DISPLAY variable is set
echo $DISPLAY   # should output something like: localhost:10.0

# Then run DLC commands as normal
behavior-pipeline step dlc-setup
```

> **Note:** X11 forwarding is slow for interactive labeling. A local workstation with direct display access is always preferred.

---

## 3. CPU Scaling — Ingestion and Parallel Rendering

### FFmpeg Batch Conversion (`batch_convert.py`)

During `behavior-pipeline ingest`, `.avi` to `.mp4` transcoding uses a `ThreadPoolExecutor`. The thread count is dynamically set:

```python
import os
max_workers = min(os.cpu_count(), len(video_files))
```

On a 32-core workstation with 8 camera files, this launches 8 parallel ffmpeg processes. Each ffmpeg process is pinned to software decoding for MJPEG inputs (see NVDEC section below) to avoid GPU saturation.

### Parallel 3D Rendering (Default for `visualize-3d`)

The `plot_3d_trajectory` parallel path (which is the default mode) uses `multiprocessing.Pool` with:

```python
n_workers = n_workers or max(1, cpu_count() - 2)   # reserve 2 cores for OS
chunk_size = ceil(num_frames / n_workers)
```

Each worker renders an independent block of frames to `frames/frame_{idx:05d}.png`, then ffmpeg stitches them at the end. Workers share a read-only `coords` dict passed via `multiprocessing.Manager` or serialized with pickle.

**Memory budget per worker:** ~300 MB (matplotlib figure + 3D axis state for a 10×8 figure at dpi=100).

### Quality-Marker Overlay (`render --quality-markers`)

Parallel execution via `multiprocessing.Pool.map`:

```python
n_workers = min(cpu_count(), len(jobs))
```

Each job is one complete video render (one camera × one background type × one trial). OpenCV + ffmpeg rawvideo pipe is used per job; no inter-worker communication is needed.

---

## 4. NVDEC Fallbacks — MJPEG Hardware Decoder

### The Problem

MJPEG streams with the pixel format `yuvj420p` (the format used by most scientific camera firmware) do not map cleanly to NVDEC's internal YUV 420P surface format. Attempting hardware decoding:

```bash
ffmpeg -hwaccel cuda -i FaceCam.avi ...
```

Results in:

```
[mjpeg @ 0x...] mjpeg_decode_dc: bad vlc: 0x0000 length:0
[mjpeg @ 0x...] error dc
[mjpeg @ 0x...] decode_slice_component error at 0, 0
Conversion failed!
```

### The Solution

The pipeline circumvents this by relying purely on CPU/software decoding during the initial ingest phase, and explicitly forcing the output into the standard `yuv420p` format. 

```bash
ffmpeg -y \
  -i  "{src}" \
  -c:v libx264 \
  -crf 15 \
  -preset slow \
  -g 1 \
  -pix_fmt yuv420p \
  -fps_mode passthrough \
  -an \
  "{dst}.mp4"
```

Because software decoding inherently supports `yuvj420p`, the stream is cleanly read and flawlessly transcoded. The `pix_fmt yuv420p` flag (without the `j` suffix) ensures full-range color is correctly mapped so that downstream GPU processes (like Lightning Pose) will not crash.

---

## 5. GPU VRAM Allocation — Lightning Pose

### Current Scheduler Behavior

Training and prediction both query `nvidia-smi` and pick the GPU with the most free VRAM. The selected GPU is isolated for the child Lightning Pose process with `CUDA_VISIBLE_DEVICES`.

The current thresholds are deliberately conservative:

| Step | Required free VRAM | Behavior below threshold |
|---|---:|---|
| `train` | 6000 MiB | Waits and retries every 15 seconds |
| `predict` | 3000 MiB | Waits and retries every 15 seconds |

If no GPU is detected, training and prediction fail with a clear error. They do not silently fall back to CPU.

### Small-GPU Batch Squeezing

If a GPU exists but its total VRAM is below 6000 MiB, `train` can halve the configured training batch size. In an interactive terminal, the pipeline asks before squeezing. In a non-interactive terminal, it applies the reduction automatically.

The base batch sizes still come from the generated LP config and your `lightning_pose.singleview_overrides` / `lightning_pose.multiview_overrides` block. The scheduler does not use a continuous formula to rewrite batch size from total VRAM.

### Practical VRAM Notes

| Situation | Recommended action |
|---|---|
| One modest GPU | Use `--training-mode serial-slots` to avoid stacking multiple slots at once |
| Multiview OOM | Lower `lightning_pose.multiview_overrides.train_batch_size` |
| Prediction queue stalls | Lower `lightning_pose.max_concurrent_predictions` or wait for GPU memory to free |
| Reproducible retraining | Retrain the same slot; its seed pair is reused from `training_seeds.json` |

### Slurm / SGE Job Templates

**Slurm (single-GPU training):**
```bash
#!/bin/bash
#SBATCH --job-name=multicam_train
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.out

source activate lp
cd /scratch/$USER/multicam_experiment
behavior-pipeline step train
```

**SGE:**
```bash
#!/bin/bash
#$ -N multicam_train
#$ -l gpu=1
#$ -l h_vmem=32G
#$ -pe smp 8
#$ -l h_rt=24:00:00
#$ -cwd

source activate lp
behavior-pipeline step train
```

---

## 6. Single-Sensor Mirror Configurations

### The Problem
Some recording setups use a physical mirror angled in front of the lens to capture two distinct perspectives (e.g. `SideCam` and `MirrorSideCam`) on a single hardware sensor. Traditional pipelines require physically splitting this video externally before running any analysis, which creates massive storage overhead and synchronization risks.

### The Automated Solution
The Behavior Pipeline natively supports these configurations without requiring external pre-processing. By defining a `preprocess` block in your `config.yml`, the pipeline mathematically and physically abstracts the mirror:

```yaml
preprocess:
  direct_crop: [0, 0, 720, 1080]      # [x_start, y_start, x_end, y_end]
  mirror_crop: [720, 0, 1440, 1080]   # [x_start, y_start, x_end, y_end]
  mirror_flip: true                   # Re-orient the reflection
```

**How the Pipeline Handles This:**
1. **Labeling Fallback (`dlc-setup`)**: If the pipeline is asked to initialize `MirrorSideCam` but only finds the combined `SideCam.mp4`, it automatically uses the combined video for frame extraction. You label the mirror portion directly on the full frame.
2. **Prediction Fallback (`predict`)**: Inference runs exactly once on the combined `SideCam.mp4`. The model predicts all coordinates relative to the full 1920x1080 sensor space.
3. **Mathematical Alignment (`eks2anipose`)**: During the Anipose formatting step, `format_utils.py` reads your crop coordinates and dynamically shifts and flips the predicted coordinates into the correct virtual camera space. The `(0,0)` origin is mathematically moved to the corner of the crop bounding box.
4. **Physical Splitting for Calibration (`calibrate`)**: Anipose requires separate videos for camera calibration (to calculate intrinsic matrices). The orchestrator intercepts the `calibrate` step, detects if `MirrorSideCam.mp4` is missing, and automatically uses OpenCV to physically split the checkerboard video into two properly cropped files exactly matching your mathematical shift. Anipose then processes them as if they were two physically distinct cameras.
