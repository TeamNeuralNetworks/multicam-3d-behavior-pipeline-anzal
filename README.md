# Multi-Camera 3D Animal Behavior Tracking Protocol

This repository provides the Behavior Pipeline Multicam: a comprehensive command-line interface (CLI) pipeline designed for 3-D animal behavior tracking. It processes raw `.avi` MJPEG recordings from a multi-camera array through an automated pose-estimation and triangulation workflow.

> **Beginner Walkthrough:** The following sections provide a step-by-step execution guide. Each step includes a brief technical rationale explaining the underlying mechanics. For a deeper dive into the scientific methodology (such as Conda environment isolation or video compression analysis), refer to the detailed guides in the `docs/` folder linked in the Reference section.

Execute the following sequence of `behavior-pipeline` commands to complete a full experimental analysis.

For deep technical detail on the mechanics, hardware routing, and data formats, see the [`docs/`](docs/) folder.

---

## Installation

### System Prerequisites
The pipeline relies heavily on the `ffmpeg` system binary for fast multi-threaded video transcoding and rendering. You must install it globally on your host OS before proceeding.
**On Ubuntu / WSL:**
```bash
sudo apt update && sudo apt install ffmpeg -y
```

### Local Workstation *(Phases 1, 2, and 4)*
Your local machine must have a display (required for GUI annotation). Run this once per machine:

```bash
git clone <repository_url>
cd multicam_tracking
pip install -e .[dev]
behavior-pipeline setup-envs   # maps conda envs for DLC / Lightning Pose / Anipose
```

> `behavior-pipeline setup-envs` is interactive. It will ask you to confirm the names of your `deeplabcut`, `bp_lightning-pose-eks`, and `anipose` conda environments, and it will save the absolute python paths into `env_registry.json` so you never have to manually activate environments again.

### HPC Cluster *(Phase 3 — Training only)*
Run this on your HPC **login node** (no GPU or display required for setup):

```bash
git clone <repository_url>
cd multicam_tracking
pip install -e .[dev]
behavior-pipeline setup-envs
```

> Note: Do **not** execute `behavior-pipeline step dlc-setup` or `dlc-label` on HPC nodes. These processes require an active X11 display server and will crash on headless login nodes.
> See [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) for X11 constraints and Slurm job templates.

---

## Phase 1 — Ingestion and Setup *(Strictly Local)*

*This phase requires a local workstation with an active display. Do not run on HPC.*

### Step 1 · Ingest Raw Data

**Under the Hood:** Converts raw MJPEG `.avi` files into H.264 `.mp4` format using an all-keyframe encoding scheme (GOP 1). Validates frame-by-frame temporal synchronization across all connected cameras and automatically crops tail frames to ensure identical length.

```bash
behavior-pipeline ingest --dropzone <path/to/raw/data> --output <path/to/output>
cd <path/to/output>
```
*(You can append `--force` to aggressively re-encode existing `.mp4`s)*

> **Important**: The `ingest` command creates your `config.yml` in your `<path/to/output>` directory. You must `cd` into that directory (or pass `--config`) before running any subsequent `step` commands!
>
> **Smart Auto-Tracking**: Every time you run `ingest`, it automatically updates your `config.yml` to save the newly created folder as the `active_analysis_root`. All downstream steps (`preflight`, `dlc-setup`, `predict`) will automatically process this latest folder. You never need to manually pass `--analysis-root` unless you want to explicitly process a historical dataset!

### Step 2 · Preflight Sync Check

**Under the Hood:** Reads the actual hardware timestamp files (`times.txt`) and proves mathematically that temporal drift between cameras never exceeds 2 ms.

```bash
behavior-pipeline step preflight
```

### Step 3 · Scaffold and Label DeepLabCut (DLC)

**Under the Hood:** Scaffolds the master DLC project for the reference camera, allows you to label frames, builds the secondary camera projects using temporally synchronized frames, and lets you label them.

```bash
behavior-pipeline step dlc-setup
behavior-pipeline step dlc-label         # Interactive GUI
behavior-pipeline step build-secondary
behavior-pipeline step label-face        # Interactive GUI
behavior-pipeline step label-front       # Interactive GUI
behavior-pipeline step label-mirrorside  # Interactive GUI
```

### Step 3.5 · Active Learning (Outlier Extraction)

**Under the Hood:** Scans initial predictions (if any exist) for physically impossible jumps or low confidence. Uses K-Means clustering to extract the most diverse failure frames and drops them into DLC for relabeling.

```bash
behavior-pipeline step extract-outliers --threshold 0.6 --max-frames 50
```

### Step 4 · Build Lightning Pose Projects

**Under the Hood:** Parses the DLC HDF5 annotations and reformats them into standard CSV-based Lightning Pose datasets, configuring the required multi-view PCA losses.

```bash
behavior-pipeline step build-lp
```

*(Alternatively, run all of Phase 1 sequentially with `behavior-pipeline phase local`)*

---

## Phase 2 — HPC (Train & Inference)

*This phase runs without a display. Safe for Slurm/SGE job submission.*

### Step 1 · Train Lightning Pose

**Under the Hood:** Initiates the PyTorch Lightning trainer for all cameras, dynamically allocating GPUs.

```bash
behavior-pipeline step train
```
Each call fills the next available bounded model slot (`model_0` … `model_N`) under `outputs/LP_<camera>_<tag>/`. The default ensemble size is 5, but this can be customized via the `ensemble_size` key in your `config.yml` or by passing `--model-ensemble-size N` to the CLI. 

If your GPU has `<6000 MiB` VRAM, the pipeline will detect this and pause, allowing you to optionally halve the `train_batch_size` to squeeze the model into memory rather than blindly crashing or falling back to CPU.

Use `--n` to train until a target number of complete model slots exists; for example, if one slot is already complete, `--n 3` trains only the two remaining slots needed to reach three models. Once all slots are complete, use `--force <slot-list>` to retrain specific slots:

```bash
behavior-pipeline step train --n 3
behavior-pipeline step train --force 0
behavior-pipeline step train --force [1, 2, 4]
behavior-pipeline phase hpc --model-ensemble-size 3
```
*(Tip: Use `--model-tag ""` to train a master generic model.)*

### Step 2 · Run Inference & Smooth (EKS)

**Under the Hood:** Executes a forward pass over the full `.mp4` recordings to produce raw 2D pixel coordinates, then applies ensemble-aware Kalman smoothing. When several model slots are available, their predictions are kept separate through smoothing so model-to-model disagreement can be used as frame-wise uncertainty.
*Data Provenance:* Predictions are securely namespaced by model slot under `your_trial_dir/predictions/<model_tag>/model_<slot>/`. By default, `predict` runs every completed slot and `eks` ensembles all available slot predictions into `your_trial_dir/predictions/<model_tag>/{cam}.csv` and `{cam}_eks.csv`. The `{cam}.csv` file is the ensemble mean kept for compatibility; `{cam}_eks.csv` is smoothed using the selected models' disagreement as uncertainty. Use `--force` with slot IDs to restrict either step:

```bash
behavior-pipeline step predict
behavior-pipeline step eks
behavior-pipeline step predict --force 0
behavior-pipeline step eks --force 0,2
```

### Step 3 · Render Overlay Videos

**Under the Hood:** Draws the tracking dots onto the MP4s for visual diagnosis.

```bash
behavior-pipeline step label-videos
```

*(Alternatively, run all of Phase 2 sequentially with `behavior-pipeline phase hpc`)*

### Handling Single-Sensor Mirrors
If your rig captures two views on a single physical sensor (e.g. `SideCam` and `MirrorSideCam`), simply add the `preprocess` block to your `config.yml`. The orchestrator will automatically run prediction on the combined video and dynamically crop/shift the coordinates into the virtual mirror camera space during formatting!

---

## Phase 3 — 3D Kinematics *(Local or HPC)*

Transform 2D predictions into 3D world coordinates.

### Step 1 · Format for Anipose

**Under the Hood:** Converts the smoothed EKS CSV files into HDF5 format required by Anipose.

```bash
behavior-pipeline step eks2anipose
```

### Step 2 · Calibrate & Triangulate

**Under the Hood:** Resolves intrinsic and extrinsic camera matrices via checkerboard videos, then triangulates the smoothed 2D coordinates into 3D (x,y,z) space.

*(Note: If your rig is already calibrated from a previous experiment, you can skip the `calibrate` step and just pass `--calibration-dir` to `triangulate` to automatically reuse the old calibration!)*

```bash
behavior-pipeline step calibrate
behavior-pipeline step triangulate --calibration-dir /path/to/existing/calibration  # (Optional: if reusing)
```

### Step 3 · Visualize 3D Trajectories

**Under the Hood:** Automatically generates animated 3D scatter plots and trajectory videos.

```bash
behavior-pipeline step visualize-3d
```

*(Alternatively, run all of Phase 3 sequentially with `behavior-pipeline phase 3d`)*

## Fast Track: Inference-Only Workflow

If you already have a trained model and simply want to run a new batch of videos through prediction and 3D reconstruction, you can skip Phase 1 and the `train` step entirely.

> **Model Selection & Fallbacks**: If your models were trained on a different video set, you can force the pipeline to use them by passing the `--model-tag` flag (e.g. `--model-tag v2_model`). To use a generic master model (e.g. `LP_SideCam`), use `--model-tag ""` to strip all suffixes. See [Predicting on Novel Runs](docs/04_active_learning_and_training.md#smart-tagging-with---model-tag) for exact folder naming and selection instructions.
>
> **Inference-Only Auto-CD**: You do not need to pass rigorous `--analysis-root` paths! Simply `cd` into your trial folder (e.g. `run_20260609`) or your master `Exp1/` folder. The pipeline will intelligently Auto-Discover your `.mp4` videos and `config.yml`. Furthermore, for pure inference machines, you only need to copy your models! You can point the pipeline to them using the `--model-dir` flag (e.g. `--model-dir /path/to/my_inference_models`). The pipeline will automatically save this path in your `config.yml` so you don't need to specify it again!
>
> **Calibration Reuse**: You do not need to recalibrate! When triangulating, simply point the pipeline to your pre-existing calibration data using the `--calibration-dir` flag. The pipeline will auto-save this path to your config and use it seamlessly. (Note: for inference, this folder only needs to contain your final `calibration.toml`!).

Run the following commands sequentially:

```bash
# 1. Prepare and synchronize the new data
behavior-pipeline ingest --dropzone <path/to/raw/data> --output <path/to/output>
cd <path/to/output> # (Auto-CD will detect your location from here!)
behavior-pipeline step preflight

# 2. Predict and smooth (skips training)
# (Pass --model-dir to point to pre-trained models. Auto-saved for future steps!)
behavior-pipeline step predict --model-tag <tag> --model-dir /path/to/inference/models

# Smart Auto-Tagging: The pipeline dynamically saves your active model tag and model dir to config.yml! 
# You DO NOT need to pass `--model-tag` or `--model-dir` again for any downstream analysis steps:
behavior-pipeline step eks
behavior-pipeline step label-videos  # Optional: generate diagnostic overlays

# 3. Evaluate Predictions (Raincloud Plots)
behavior-pipeline evaluate --metric compression --outdir comparisons/

# 4. 3D Triangulation
# (Make sure to pass --calibration-dir if you want to link a pre-existing calibration)
behavior-pipeline step eks2anipose
behavior-pipeline step triangulate --calibration-dir /path/to/your/calibration_folder
behavior-pipeline step visualize-3d
```

*Note: You can also just run `behavior-pipeline phase hpc` and `behavior-pipeline phase 3d`. If the orchestrator detects your models are already fully trained, it will safely skip the `train` step and immediately begin prediction!*

---

## Output Directory Structure

```
outputs/
├── evaluation/
│   ├── {cam}_{mode}_error_plot.png        # per-camera raincloud
│   ├── summary_{mode}_error_plot.png      # camera-comparison summary
│   ├── model_comparison_{mode}_error_plot.png
│   ├── cfr17g30/                          # quality-marker overlays
│   └── cfr15g1/
└── 3d_triangulation/
    ├── 3d_trajectory_static.png
    └── 3d_trajectory.mp4

pose-3d/
└── trial_.csv                             # Anipose triangulated output

outputs/
├── LP_{cam}_{quality}/
│   ├── tb_logs/                           # TensorBoard training logs and .ckpt weights
│   ├── video_preds/{cam}.csv              # raw predictions
│   └── labeled_videos_custom/             # overlay renders
└── LP_Multiview_{quality}/

model_weights/
└── projects/
    ├── LP_{cam}_{quality}/                # ONLY training configs, images, and labeled CSVs
    └── multiview/
        └── LP_Multiview_{quality}/
```

---

## Limitations & Known Failure Modes

> These are not theoretical edge cases. Each failure mode below has been observed in practice during rigorous experimental setups. Review them **before** collecting data.

### The "Sleeping Subject" Training Trap

Uniform temporal frame sampling (e.g. "every 100th frame") will systematically over-sample inactive periods if the animal spends the majority of a session resting. A network trained on predominantly static postures will learn to predict a narrow distribution of low-variance body configurations. It will **fail catastrophically during rapid, ballistic movements** — the precise behavioral events (e.g. a lever press, a reach, a startle response) that are time-locked to electrophysiology or optogenetics stimulation.

**Consequence:** Predicted keypoints snap to the nearest learned resting pose, producing large tracking errors exactly during the behaviorally relevant epochs. Trial-locked neural data becomes uninterpretable.

**Mitigation:** Manually curate extracted frames to ensure they span the full kinematic envelope of your protocol. Use the DLC GUI's "extract outlier frames" feature during active behavior segments. The `dlc-setup` command will now emit an explicit terminal warning if you attempt to proceed without acknowledging this requirement.

---

### Physical Calibration Spatial Coverage — Arena Boundary Distortion

Anipose's triangulation algorithm applies the calibration matrix fit to the spatial distribution of ChArUco/checkerboard detections. If the calibration video only covers the **center** of the enclosure, the algorithm has no constraints from the boundary regions and will extrapolate the distortion model beyond its valid domain.

**Consequence:** 3D coordinates in the corners and edges of the arena — and especially along the extreme vertical Z-axis (e.g. when the animal rears up on its hind legs) — will be **systematically warped**. The distortion is nonlinear and poses will appear plausible frame-to-frame while being absolutely wrong in world coordinates.

**Mitigation:** Move the calibration board through the **entire physical 3D volume** of the recording arena, including all four corners, the floor, and the maximum vertical height the animal can reach. Devote specific segments of the calibration video to extreme Z positions. Verify by checking the Z-axis continuity in `behavior-pipeline visualize-3d` — Z-snapping during rearing is the primary symptom of insufficient vertical calibration coverage. See [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) for calibration quality thresholds and diagnostic procedures.

---

## Reference

| Resource | Description |
|---|---|
| [`docs/daily_lab_routine.md`](docs/daily_lab_routine.md) | Step-by-step daily workflow from raw ingestion to 3D triangulation |
| [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) | Local/HPC split, X11 constraints, GPU VRAM allocation, CPU scaling |
| [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) | FFmpeg flags, DLC→LP mapping, frame sync algorithm |
| [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) | Calibration steps, output directories, plotting methodology |
| [`docs/04_active_learning_and_training.md`](docs/04_active_learning_and_training.md) | Workflows for active learning, outlier extraction, and transfer learning |
| [`docs/environments.md`](docs/environments.md) | Details on Python/CUDA Conda environment isolations |
