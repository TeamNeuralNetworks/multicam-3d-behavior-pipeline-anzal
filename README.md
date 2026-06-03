# Multi-Camera 3D Animal Behavior Tracking Protocol

Welcome to the **Behavior Pipeline Multicam** — a fully CLI-driven pipeline that takes raw `.avi` MJPEG recordings from a 4-camera rig all the way to 3D kinematics.

Everything you need to complete a full experiment run is a `behavior-pipeline` command. **Copy-paste the commands below in order.**

For deep technical detail on the mechanics, hardware routing, and data formats, see the [`docs/`](docs/) folder.

---

## Installation

### Local Workstation *(Phases 1, 2, and 4)*
Your local machine must have a display (required for GUI annotation). Run this once per machine:

```bash
git clone <repository_url>
cd multicam_tracking
pip install -e .[dev]
python setup_envs.py   # maps conda envs for DLC / Lightning Pose / Anipose
```

> `setup_envs.py` is interactive. It will ask you to confirm the names of your `deeplabcut`, `lp`, and `anipose` conda environments.

### HPC Cluster *(Phase 3 — Training only)*
Run this on your HPC **login node** (no GPU or display required for setup):

```bash
git clone <repository_url>
cd multicam_tracking
pip install -e .[dev]
python setup_envs.py
```

> ⚠️ Do **not** run `dlc-setup` or `dlc-label` on HPC nodes. These commands require X11 and will crash on headless login nodes.
> See [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) for X11 constraints and Slurm job templates.

---

## Phase 1 — Ingestion and Setup *(Strictly Local)*

*This phase requires a local workstation with an active display. Do not run on HPC.*

### Step 1 · Ingest Raw Data
Converts your raw `.avi` MJPEG files to H.264 `.mp4` while verifying temporal synchronization across cameras.

```bash
behavior-pipeline ingest \
  --dropzone /path/to/raw_dropzone \
  --output   /path/to/structured_data
```

Default encoding: **CRF 15, GOP 1** (all-keyframe, near-lossless, ~50% smaller than MJPEG).
See [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) for FFmpeg flag details.

### Step 2 · Create DLC Project for Reference Camera
Set up the DeepLabCut configuration for your reference camera (e.g. `SideCam`):

```bash
behavior-pipeline dlc-setup --project SideCam_DLC
```

### Step 3 · Label Frames via GUI
Extract frames and open the DLC labeling GUI. Label your ground-truth keypoints here:

```bash
behavior-pipeline dlc-label --project SideCam_DLC
```

> Label at minimum ~200 frames per camera view. The GUI will open automatically.

### Step 4 · Replicate to Multi-Camera Views
Once the reference camera is labeled, auto-replicate the project to all secondary cameras. This extracts *exactly the same frame numbers* from every synchronized camera:

```bash
python -m behavior_pipeline.pipeline.dlc_builder \
  --config    config.yml \
  --ref-camera SideCam
```

See [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) for the frame-synchronization algorithm.

---

## Phase 2 — The Handoff *(Local or HPC)*

Convert completed DLC projects into Lightning Pose (LP) format:

```bash
python -m behavior_pipeline.pipeline.lp_builder \
  --dlc-config projects/SideCam_DLC/config.yaml \
  --output     lp_project/
```

> **🔀 Decision Point:** You must now decide where to run Phase 3.
>
> | Option | When to use |
> |---|---|
> | **Stay local** | You have a dedicated GPU with ≥ 8 GB VRAM and can leave it running overnight |
> | **Move to HPC** | Preferred for speed. Transfer your data with `rsync -avz structured/ lp_project/ user@hpc:/path/` |
>
> The pipeline uses `pipeline_state.json` with file-locking to ensure state is safely resumable after transfer.

---

## Phase 3 — Train & Predict *(Headless, Local or HPC)*

*This phase runs without a display. Safe for Slurm/SGE job submission.*

### Step 1 · Train Lightning Pose
Start (or resume) the neural network training:

```bash
behavior-pipeline train --project lp_project
```

To force a clean restart (clears checkpoints):
```bash
behavior-pipeline train --project lp_project --force
```

### Step 2 · Run Inference
Once training is complete, run predictions on unlabeled videos:

```bash
litpose predict lp_project --videos /path/to/structured_data/videos
```

Predictions are written to `lp_project/outputs/video_preds/{cam}.csv`.

### Step 3 · Render Overlay Videos *(optional sanity check)*
Preview your predictions before 3D reconstruction:

```bash
# Auto-discovers quality sets; renders raw + EKS-smoothed overlays (default: both)
behavior-pipeline render --mode single

# Render only EKS-smoothed for a specific quality set
behavior-pipeline render --mode single --quality cfr_15_GOP_30 --filter eks

# Multiview model overlays
behavior-pipeline render --mode multiview

# Multi-quality marker overlay (composites all quality sets with alpha blending)
behavior-pipeline render --quality-markers --config config.yml
```

All output videos use **CRF 15, GOP 1** by default. Override with `--crf` and `--gop`.

---

## Phase 4 — 3D Kinematics *(Local or HPC)*

Transform 2D predictions into 3D world coordinates.

### Step 1 · Anipose Calibration
Calibrate the multi-camera array using your checkerboard or ChArUco videos.
Run from inside your Anipose project directory:

```bash
cd AniposeProject/
anipose calibrate
```

Outputs:
- `calibration/calibration.toml` — intrinsic + extrinsic camera matrices
- Per-camera reprojection error logs

See [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) for calibration quality thresholds.

### Step 2 · Triangulate 3D Coordinates

```bash
anipose triangulate
```

Output: `pose-3d/trial_.csv` — one row per frame, columns `{bp}_x`, `{bp}_y`, `{bp}_z`.

### Step 3 · Evaluate Tracking Quality

```bash
# Compression error evaluation (raincloud + camera + model comparison plots)
behavior-pipeline evaluate \
  --metric compression \
  --config  config.yml \
  --outdir  outputs/evaluation

# Camera-comparison summary only
behavior-pipeline evaluate --metric compression --camera-comparison

# Model-comparison plot
behavior-pipeline evaluate --metric compression --model-comparison

# Static 3D time-gradient scatter (from pose-3d CSV)
behavior-pipeline evaluate \
  --metric   gradient \
  --input-csv pose-3d/trial_.csv
```

> The `compression` metric computes Euclidean **pixel error** between tracks from different encoding settings vs. the baseline (`test_raw`). It is **not** SSIM. See [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md).

### Step 4 · Visualize 3D Trajectories

```bash
# Serial render (default — small recordings, interactive inspection)
behavior-pipeline visualize-3d --input pose-3d/trial_.csv

# Parallel render (large recordings, uses all CPU cores)
behavior-pipeline visualize-3d --input pose-3d/trial_.csv --parallel

# Parallel render with custom worker count
behavior-pipeline visualize-3d --input pose-3d/trial_.csv --parallel --n-workers 8

# Anipose-native visualization (fastest for multi-view; uses calibrated camera context)
behavior-pipeline visualize-3d \
  --anipose-viz \
  --anipose-dir AniposeProject/
```

All output videos use **CRF 15, GOP 1** encoding.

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

projects/
├── LP_{cam}_{quality}/
│   ├── outputs/video_preds/{cam}.csv      # raw predictions
│   └── labeled_videos_custom/             # overlay renders
└── multiview/
    └── LP_Multiview_{quality}/
        └── labeled_videos_custom/
```

---

## Limitations & Known Failure Modes

> These are not theoretical edge cases. Each failure mode below has been observed in practice during rigorous experimental setups. Review them **before** collecting data.

### ⚠ The "Sleeping Subject" Training Trap

Uniform temporal frame sampling (e.g. "every 100th frame") will systematically over-sample inactive periods if the animal spends the majority of a session resting. A network trained on predominantly static postures will learn to predict a narrow distribution of low-variance body configurations. It will **fail catastrophically during rapid, ballistic movements** — the precise behavioral events (e.g. a lever press, a reach, a startle response) that are time-locked to electrophysiology or optogenetics stimulation.

**Consequence:** Predicted keypoints snap to the nearest learned resting pose, producing large tracking errors exactly during the behaviorally relevant epochs. Trial-locked neural data becomes uninterpretable.

**Mitigation:** Manually curate extracted frames to ensure they span the full kinematic envelope of your protocol. Use the DLC GUI's "extract outlier frames" feature during active behavior segments. The `dlc-setup` command will now emit an explicit terminal warning if you attempt to proceed without acknowledging this requirement.

---

### ⚠ Physical Calibration Spatial Coverage — Arena Boundary Distortion

Anipose's triangulation algorithm applies the calibration matrix fit to the spatial distribution of ChArUco/checkerboard detections. If the calibration video only covers the **center** of the enclosure, the algorithm has no constraints from the boundary regions and will extrapolate the distortion model beyond its valid domain.

**Consequence:** 3D coordinates in the corners and edges of the arena — and especially along the extreme vertical Z-axis (e.g. when the animal rears up on its hind legs) — will be **systematically warped**. The distortion is nonlinear and poses will appear plausible frame-to-frame while being absolutely wrong in world coordinates.

**Mitigation:** Move the calibration board through the **entire physical 3D volume** of the recording arena, including all four corners, the floor, and the maximum vertical height the animal can reach. Devote specific segments of the calibration video to extreme Z positions. Verify by checking the Z-axis continuity in `behavior-pipeline visualize-3d` — Z-snapping during rearing is the primary symptom of insufficient vertical calibration coverage. See [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) for calibration quality thresholds and diagnostic procedures.

---

## Reference

| Resource | Description |
|---|---|
| [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) | Local/HPC split, X11 constraints, GPU VRAM allocation, CPU scaling |
| [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) | FFmpeg flags, DLC→LP mapping, frame sync algorithm |
| [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) | Calibration steps, output directories, plotting methodology |
