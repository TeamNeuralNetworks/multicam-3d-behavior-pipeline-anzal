# Multi-Camera 3D Animal Behavior Tracking Protocol

This repository provides the Behavior Pipeline Multicam: a comprehensive command-line interface (CLI) pipeline designed for 3-D animal behavior tracking. It processes raw `.avi` MJPEG recordings from a multi-camera array through an automated pose-estimation and triangulation workflow.

> **Beginner Walkthrough:** The following sections provide a step-by-step execution guide. Each step includes a brief technical rationale explaining the underlying mechanics. For a deeper dive into the scientific methodology (such as Conda environment isolation or video compression analysis), refer to the detailed guides in the `docs/` folder linked in the Reference section.

Execute the following sequence of `behavior-pipeline` commands to complete a full experimental analysis.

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

> Note: Do **not** execute `dlc-setup` or `dlc-label` on HPC nodes. These processes require an active X11 display server and will crash on headless login nodes.
> See [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) for X11 constraints and Slurm job templates.

---

## Phase 1 — Ingestion and Setup *(Strictly Local)*

*This phase requires a local workstation with an active display. Do not run on HPC.*

### Step 1 · Ingest Raw Data

**Under the Hood:** This step validates frame-by-frame temporal synchronization across all connected cameras. It converts raw MJPEG `.avi` files into H.264 `.mp4` format using an all-keyframe encoding scheme (GOP 1). This is scientifically critical to prevent B-frame temporal smearing, ensuring causal independence for precise kinematic analysis.

```bash
behavior-pipeline ingest \
  --dropzone /path/to/raw_dropzone \
  --output   /path/to/structured_data
```

Default encoding: **CRF 15, GOP 1** (all-keyframe, near-lossless, ~50% smaller than MJPEG).
See [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) for detailed algorithm mechanics.

### Step 2 · Create DLC Project for Reference Camera

**Under the Hood:** DeepLabCut (DLC) requires an initialized project structure. This command generates the required `config.yaml` file and folder hierarchy for your chosen reference camera.

```bash
behavior-pipeline dlc-setup --project SideCam_DLC
```

### Step 3 · Label Frames via GUI

**Under the Hood:** Frame extraction uses a K-means clustering algorithm over the temporal axis to isolate diverse behavioral postures. Accurate ground-truth keypoint annotation here dictates the ultimate quality of the neural network. 

```bash
behavior-pipeline dlc-label --project SideCam_DLC
```

> Note: Annotate a minimum of 200 frames per camera view. The graphical interface will launch automatically.

### Step 4 · Replicate to Multi-Camera Views

**Under the Hood:** To ensure multi-view consistency for 3D triangulation, the training frames must be temporally identical across all cameras. This script queries the reference camera's labeled frames and extracts the exact corresponding synchronized timestamps from all secondary cameras.

```bash
python -m behavior_pipeline.pipeline.dlc_builder \
  --config    config.yml \
  --ref-camera SideCam
```

See [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) for the mathematical frame-synchronization algorithm.

---

## Phase 2 — The Handoff *(Local or HPC)*

**Under the Hood:** This stage bridges the annotation interface with the training framework. The pipeline parses the DeepLabCut HDF5 annotations and reformats them into standard CSV-based Lightning Pose datasets. It also scaffolds both single-view and multi-view configuration YAMLs, injecting necessary PCA and temporal loss parameters.

```bash
python -m behavior_pipeline.pipeline.lp_builder \
  --dlc-config projects/SideCam_DLC/config.yaml \
  --output     lp_project/
```

> **Deployment Node Decision Point:**
>
> | Compute Environment | Application Scenario |
> |---|---|
> | **Local Execution** | A dedicated local workstation with ≥ 8 GB VRAM is available. |
> | **HPC Cluster** | Compute-heavy training is preferred. Transfer data utilizing: `rsync -avz structured/ lp_project/ user@hpc:/path/` |
>
> The pipeline architecture utilizes `pipeline_state.json` with atomic inter-process file locking to guarantee a safe, resumable execution state across cluster nodes.

---

## Phase 3 — Train & Predict *(Headless, Local or HPC)*

*This phase runs without a display. Safe for Slurm/SGE job submission.*

### Step 1 · Train Lightning Pose

**Under the Hood:** The command initiates the PyTorch Lightning trainer utilizing the parameters generated in Phase 2. The network iteratively optimizes for pose estimation, outputting checkpoint files during training convergence.

```bash
behavior-pipeline train --project lp_project
```

To enforce a deterministic restart (purging prior checkpoints):
```bash
behavior-pipeline train --project lp_project --force
```

### Step 2 · Run Inference

**Under the Hood:** Post-training, the network executes a forward pass over the full unlabeled `.mp4` recordings, producing raw 2D pixel coordinates and confidence scores for each tracked keypoint across every frame.

```bash
litpose predict lp_project --videos /path/to/structured_data/videos
```

Predictions are serialized to `lp_project/outputs/video_preds/{cam}.csv`.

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

**Under the Hood:** Anipose uses OpenCV sub-pixel detection on calibration videos (checkerboard/ChArUco) to perform a bundle adjustment. This resolves the intrinsic parameters (lens distortion) and extrinsic parameters (translation/rotation matrices relative to the origin) for all cameras, creating a unified 3D coordinate space.

Execute this from within your Anipose project directory:

```bash
cd AniposeProject/
anipose calibrate
```

Outputs:
- `calibration/calibration.toml` — Resolves intrinsic and extrinsic camera matrices.
- Per-camera reprojection error logs.

See [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) for calibration quality thresholds and lens distortion physics.

### Step 2 · Triangulate 3D Coordinates

**Under the Hood:** The 2D tracking predictions generated by Lightning Pose are passed through the calibration matrices via DLT (Direct Linear Transform). This triangulates intersecting rays from multiple cameras into precise 3D (x, y, z) spatial coordinates.

```bash
anipose triangulate
```

Output: `pose-3d/trial_.csv` — One vector per frame, encoding `{bp}_x`, `{bp}_y`, `{bp}_z`.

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
| [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) | Local/HPC split, X11 constraints, GPU VRAM allocation, CPU scaling |
| [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) | FFmpeg flags, DLC→LP mapping, frame sync algorithm |
| [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) | Calibration steps, output directories, plotting methodology |
| [`docs/batch_conversion_guide.md`](docs/batch_conversion_guide.md) | Deep dive into the `ingest` parallel batch conversion |
| [`docs/video_conversion_guide.md`](docs/video_conversion_guide.md) | Workflows for comparing tracking quality across video compressions |
| [`docs/environments.md`](docs/environments.md) | Details on Python/CUDA Conda environment isolations |
