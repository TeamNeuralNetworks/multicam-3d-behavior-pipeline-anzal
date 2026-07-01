# Multi-Camera 3D Animal Behavior Tracking Protocol

This repository provides the Behavior Pipeline Multicam: a comprehensive command-line interface (CLI) pipeline designed for 3-D animal behavior tracking. It processes raw `.avi` MJPEG recordings from a multi-camera array through an automated pose-estimation and triangulation workflow.

> **Beginner Walkthrough:** The following sections provide a step-by-step execution guide. Each step includes a brief technical rationale explaining the underlying mechanics. For a deeper dive into the scientific methodology (such as Conda environment isolation or video compression analysis), refer to the detailed guides in the `docs/` folder linked in the Reference section.

---

## Installation

### System Prerequisites
The pipeline relies heavily on the `ffmpeg` system binary for fast multi-threaded video transcoding and rendering. You must install it globally on your host OS before proceeding.
**On Ubuntu / WSL:**
```bash
sudo apt update && sudo apt install ffmpeg libgl1-mesa-glx libglib2.0-0 -y
```

### Base Conda Environment (Required)
The pipeline acts as a master "Orchestrator." It must be installed in a clean, isolated Conda environment to prevent its dependencies from colliding with the heavy, highly-specific requirements of DeepLabCut, Lightning Pose, and Anipose (which all get their own sub-environments later).

We strongly recommend Python 3.10, as it is the most stable version for modern machine learning libraries.

```bash
conda create -n behavior-pipeline python=3.10 -y
conda activate behavior-pipeline
```

### Installation Configuration Options

You can install the entire pipeline on a single local workstation (if it has a strong GPU), or split the installation between a Local Workstation (for GUI tasks) and an HPC Cluster (for heavy GPU training).

#### Option A: Single Local Workstation *(All Phases)*
If your local machine has a dedicated NVIDIA GPU and a display, you can run the entire pipeline from start to finish on it. Run this once:

```bash
git clone <repository_url>
cd <repository_folder>
pip install -e .[dev]
behavior-pipeline setup-envs   # maps conda envs for DLC / Lightning Pose / Anipose
```
> `behavior-pipeline setup-envs` is an interactive script. If you haven't built your sub-environments yet, simply type `n` when prompted and it will automatically create and install isolated Conda environments for DeepLabCut, Lightning Pose, and Anipose. It then maps their python paths into an internal registry so the pipeline can switch between them automatically behind the scenes. For detailed specifications, see [`docs/environments.md`](docs/environments.md).

#### Option B: Split Local / HPC Workflow
If you don't have a strong local GPU, you can split the workflow across two systems.

**1. Local Workstation *(Phase 1 and Phase 3)*:**
Your local machine must have a display (required for GUI annotation). Install the pipeline as shown in Option A.

**2. HPC Cluster *(Phase 2 — Train & Inference)*:**
Run this on your HPC **login node** (no GPU or display required for setup):

```bash
git clone <repository_url>
cd <repository_folder>
# (Make sure your behavior-pipeline conda environment is activated!)
pip install -e .[dev]
behavior-pipeline setup-envs
```

> Note: Do **not** execute `behavior-pipeline step dlc-setup` or `dlc-label` on HPC nodes. These processes require an active X11 display server and will crash on headless login nodes. See [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) for X11 constraints and Slurm job templates.

---

## Fast Track: Inference-Only Workflow

If you already have a trained model and simply want to run a new batch of videos through prediction and 3D reconstruction, you can skip Phase 1 and the `train` step entirely.

> **What is a "Run"?** A "Run" (or Analysis Root) is simply a dedicated folder containing the synchronized outputs of a single `ingest` batch (e.g. `run_20260609`). The pipeline isolates configurations, predictions, and state logic within each run so different experiments never cross-contaminate.

> **Model Selection & Fallbacks**: If your models were trained on a different video set, you can force the pipeline to use them by passing the `--model-tag` flag (e.g. `--model-tag v2_model`). The CLI automatically appends `_sv` or `_mv` according to `--singleview` / `--multiview`, so `v2_model` becomes `v2_model_sv` in single-view mode. To train or use generic master models, pass `--model-tag ""`; the resulting folders use the `default_sv` or `default_mv` tags. See [Predicting on Novel Runs](docs/04_active_learning_and_training.md#predicting-on-novel-runs-generic-base-models) for exact folder naming and selection instructions.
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

# Optional: verify compression quality (run once after a new rig or CRF change)
behavior-pipeline ssim-audit --raw <path/to/raw/data> --converted <path/to/output>/run_...  --workers 2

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

*Note: You can also run `behavior-pipeline phase hpc` and `behavior-pipeline phase 3d`. If the requested model slots are already complete, `train` skips them and prediction begins.*

---

## Phase 1 — Ingestion and Setup *(Strictly Local)*

*This phase requires a local workstation with an active display. Do not run on HPC.*

### Step 1 · Ingest Raw Data

- **Time:** Computationally heavy task
- **Environment:** Base Python Environment
- **Under the Hood:** Converts raw MJPEG `.avi` files into H.264 `.mp4` format using an all-keyframe encoding scheme (GOP 1). Validates frame-by-frame temporal synchronization across all connected cameras and automatically crops tail frames to ensure identical length. On re-run, existing MP4s are validated by frame count — only corrupt or mismatched files are re-encoded; good files are preserved even with `--force`. Source directories whose date-level folder does not match `YYYY-MM-DD` are skipped with a warning. Smart sync applies per-camera: if one camera's TSV is missing, that camera falls back to tail-crop while the others are hardware-synced. (See [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md)).

```bash
behavior-pipeline ingest --dropzone <path/to/raw/data> --output <path/to/output>
cd <path/to/output>
```

**Path Flags:**
- `--dropzone`: One or more folders containing raw uncompressed `.avi` videos. Expected to contain experiment/trial subfolders.
- `--output`: The destination path where the compressed `.mp4` files and your `config.yml` will be saved.

To gather videos from several raw folders into the same timestamped training/prediction run, list all folders after `--dropzone`:

```bash
behavior-pipeline ingest --dropzone /data/day_1 /data/day_2 /data/day_3 --output <path/to/output>
```

When multiple dropzones are supplied, each source folder is mirrored under the new `run_...` folder using its dropzone folder name, so same-named trials from different folders do not overwrite each other.

> **Important**: The `ingest` command creates your `config.yml` in your `<path/to/output>` directory. You must `cd` into that directory (or pass `--config`) before running any subsequent `step` commands!
>
> **Smart Auto-Tracking**: Every time you run `ingest`, it automatically updates your `config.yml` to save the newly created folder as the `active_analysis_root`. All downstream steps (`preflight`, `dlc-setup`, `predict`) will automatically process this latest folder. You never need to manually pass `--analysis-root` unless you want to explicitly process a historical dataset!

### Step 1b · SSIM Quality Audit *(Optional)*

- **Time:** Long (CPU-bound FFmpeg pass per file) — run overnight or on a subset
- **Environment:** Base Python Environment
- **Under the Hood:** Pairs every source `.avi` with its converted `.mp4` by relative path, runs FFmpeg's built-in SSIM filter on each pair in parallel, and writes a CSV report. Not run during ingest — conversion is kept fast deliberately.
- **When to use:** Run once after setting up a new camera rig, after changing the CRF value, or whenever you want to confirm that your H.264 conversion is visually transparent. You do not need to run this every session — CRF 15 (the default) consistently scores ≥ 0.99 on MJPEG sources. See [`docs/05_analytics_and_plots.md`](docs/05_analytics_and_plots.md) for score interpretation.

```bash
behavior-pipeline ssim-audit \
    --raw       <path/to/raw/data> \
    --converted <path/to/output>/run_YYYYMMDD_HHMMSS \
    --workers   2
```

Output defaults to `<converted>/outputs/ssim_report.csv`.

### Step 1c · Adopt Pre-Converted MP4s *(Only if you skipped ingest)*

> **You do not need this step if you ran `ingest` normally.** Skip to Step 2.

If your MP4 files already exist (converted externally, received from a collaborator, or copied from another machine) and you never ran `ingest`, the pipeline is missing its side-files (`config.yml`, ledger, sentinels). `step adopt` creates all of them in one pass so every downstream step works normally.

```bash
behavior-pipeline step adopt --analysis-root <path/to/run/folder>
```

- Probes every MP4 with ffprobe and checks cross-camera frame counts.
- Trials with mismatched frame counts or corrupt files get a `.preflight_failed` sentinel and are excluded from DLC automatically.
- Writes a synthetic `conversion_ledger.csv`, `.ingest_complete`, and a bootstrapped `config.yml`.
- After this, run `step preflight` as usual — trials with hardware TSV files get full sync validation; trials without TSVs are skipped gracefully.

### Step 2 · Preflight Sync Check

- **Time:** Not computationally heavy
- **Environment:** Base Python Environment
- **Under the Hood:** Reads the hardware timestamp files (`times.txt`) and handles all cases of synchronization mismatch. It checks for unequal frame counts across cameras and mathematical temporal drift. If the drift between cameras exceeds 2 ms, or frame counts don't align, it throws a warning. Derived cameras (e.g. `MirrorSideCam`, which is produced by the `calibrate` step rather than ingested directly) are automatically skipped — they have no source timestamp file and do not need to pass preflight.
- **Troubleshooting:** If preflight fails, you can consult [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) for hardware trigger fixes. However, you can still choose to proceed with off-sync data through the pipeline if you deem the error acceptable.
- **Recovering from stale failures:** If a previous run wrote `.preflight_failed` sentinels (e.g. due to a permission error that is now fixed), pass `--force` to clear all sentinels and re-validate every trial from scratch:

```bash
behavior-pipeline step preflight --force
```

```bash
behavior-pipeline step preflight
```

### Step 3 · Scaffold and Label DeepLabCut (DLC)

- **Time:** User interactive task
- **Environment:** Activates `bp_deeplabcut`
- **Under the Hood:** Scaffolds the master DLC project for the reference camera, builds the secondary camera projects using temporally synchronized frames, and opens the DeepLabCut graphical interface for you to manually click and place body parts on the animal.

```bash
behavior-pipeline step dlc-setup
behavior-pipeline step dlc-label
behavior-pipeline step build-secondary
behavior-pipeline step label-face
behavior-pipeline step label-front
behavior-pipeline step label-mirrorside
```

The secondary camera label commands are generated from your configured camera names. The legacy aliases above work for the template cameras, but a custom camera such as `TopViewCam` also gets aliases such as `label-topviewcam` and `label-top-view`.

**Detailed Step Breakdown:**
- `dlc-setup`: Creates the primary reference camera DeepLabCut project structure.
- `dlc-label`: Opens the DeepLabCut GUI. For multi-trial projects, the pipeline opens one trial folder at a time and restores the full DLC config after the GUI closes. After each session, the terminal prints a per-trial progress line — `(3/12) 16-05-22_SideCam — 8 frame(s) total in CSV, 5 added this session` — so you can track labeling progress without opening the files. If a single GUI session crashes (e.g. a Qt rendering error), that trial is skipped and the remaining trials continue opening normally. The end-of-step summary shows `Trials labeled`, `Frames labeled`, and `GUI failures`.
- `build-secondary`: Maps the exact frame numbers you just labeled from the primary camera to the other secondary cameras. It creates DLC project folders for every other camera, extracts the temporally corresponding frames, and copies over your body part lists. This is critical to ensure multi-view synchronization in Lightning Pose later.
- `label-*`: Opens the DLC GUI for each secondary camera. The frames are already extracted to precisely match the timestamps of your primary camera; you just need to click the body parts to complete the 3D ground truth.

Frame extraction defaults to DLC uniform sampling. To change the initial reference-camera frame selection, pass `--frame-selection uniform`, `--frame-selection kmean`, or `--frame-selection mixed`:

```bash
behavior-pipeline step dlc-setup --frame-selection mixed
```

`mixed` uses a 50/50 split between temporal uniform sampling and DLC kmeans diversity sampling. Secondary camera projects still reuse the selected reference frame numbers so views stay synchronized.

> **Incremental Frame Extraction:** If you have already labeled your initial frames and want to append *more* frames to your dataset (e.g. adding 10 more K-Means frames after a pilot run), use the `--add-frames N` flag. It safely appends new frames to your existing DeepLabCut projects without overwriting anything:
> ```bash
> behavior-pipeline step dlc-setup --add-frames 10 --frame-selection kmean
> behavior-pipeline step build-secondary --add-frames 10
> ```

### Step 3.5 · Active Learning (Outlier Extraction)

- **Time:** Computationally heavy task
- **Environment:** Activates `bp_deeplabcut`
- **Under the Hood:** Scans initial predictions (if any exist) for physically impossible jumps or low confidence. Uses K-Means clustering to extract the most diverse failure frames and drops them into DLC for relabeling. (See [`docs/04_active_learning_and_training.md`](docs/04_active_learning_and_training.md)).

```bash
behavior-pipeline step extract-outliers --threshold 0.6 --max-frames 50
```

### Step 4 · Build Lightning Pose Projects

- **Time:** Not computationally heavy
- **Environment:** Activates `bp_lightning-pose-eks`
- **Under the Hood:** Parses the DLC `CollectedData_*.csv` annotations and reformats them into Lightning Pose datasets. Before building, it audits all labeled CSVs across every camera and auto-drops any bodypart that has fewer than 2 complete (x+y) label pairs globally. A frame is then kept only when every **retained** bodypart has complete x/y coordinates for that frame. The end-of-step summary box reports dropped bodyparts, skipped cameras, and labeled trial counts per camera so you know exactly what went into training. See [Handling Partial Data](docs/04_active_learning_and_training.md#handling-partial-data) for the full decision flow.

```bash
behavior-pipeline step build-lp --singleview
```

Use `--multiview` when you also want to refresh the unified multiview Lightning Pose project. Note: multiview requires **all** configured cameras to have labeled data. If any camera is missing its LP project, `build-lp` raises an error immediately — it does not silently skip the scaffold. The error message lists the missing cameras and tells you whether to label them or switch to `--singleview`:

```bash
behavior-pipeline step build-lp --multiview
```

If you correct labels after an earlier build, force the rebuild:

```bash
behavior-pipeline step build-lp --singleview --force
behavior-pipeline step build-lp --multiview --force
```

`build-lp` updates the LP project under `projects/`. It does not update old model-output copies under `outputs/`, old predictions, EKS files, or labeled videos. Regenerate those downstream artifacts explicitly if you need them to reflect new labels.

---

## Phase 2 — HPC (Train & Inference)

*This phase runs without a display. Safe for Slurm/SGE job submission.*

### Step 1 · Train Lightning Pose

- **Time:** Computationally heavy task (GPU needed)
- **Environment:** Activates `bp_lightning-pose-eks`
- **Under the Hood:** Initiates the PyTorch Lightning trainer for all cameras, dynamically allocating GPUs. Writes model checkpoints directly to your model directory.

```bash
behavior-pipeline step train
```

By default, `train` ensures one complete model slot exists. Use `--n` to train until a target number of complete model slots exists; for example, if one slot is already complete, `--n 3` trains only the two remaining slots needed to reach three models. Slots are bounded as `model_0` … `model_4` under `outputs/<tag>/single/model_<slot>/<camera>/` for single-view and `outputs/<tag>/multiview/model_<slot>/` for multiview. Use `--force <slot-list>` to retrain specific slots:

```bash
behavior-pipeline step train --n 3
behavior-pipeline step train --force 0
behavior-pipeline step train --force 1,2,4
behavior-pipeline step train --training-mode serial-slots
```
*(Tip: Use `--model-tag ""` to train a master generic model.)*

**Training Flags:**
- `--training-mode`: Controls ensemble scheduling. `parallel` (default) aggressively queues all models for all cameras concurrently across available VRAM. `serial-slots` enforces a hard barrier, guaranteeing `model_0` completely finishes for all cameras before starting `model_1` (useful for debugging early epochs without exhausting VRAM across ensemble layers).
- `--use-temporal`: Enables Lightning Pose temporal loss for multiview training by adding the temporal loss to the multiview loss list.

**Path Flags:**
- `--model-ensemble-size N`: Dynamically override the training ensemble slot count.
- `--projects-root <path>`: Override the location where DLC and Lightning Pose project files are stored for the current run.

Training seeds are random per model slot and are persisted so they can be reused. The manifest is written under `outputs/<tag>/<mode>/training_seeds.json`.

### Step 2 · Run Inference & Smooth (EKS)

- **Time:** Computationally heavy task (GPU needed for predict, CPU for eks)
- **Environment:** Activates `bp_lightning-pose-eks`
- **Under the Hood:** Executes a forward pass over the full `.mp4` recordings to produce raw 2D pixel coordinates, then applies the official Paninski Lab `ensemble-kalman-smoother`. When several model slots are available, their predictions are kept separate through smoothing so model-to-model disagreement can be used as frame-wise uncertainty.
*Data Provenance:* Predictions are securely namespaced by model slot under `your_trial_dir/predictions/<model_tag>/model_<slot>/`. By default, `predict` runs every completed slot and `eks` ensembles all available slot predictions into `your_trial_dir/predictions/<model_tag>/{cam}.csv` and `{cam}_eks.csv`. The pipeline automatically dumps a `.metadata.json` sidecar next to every generated CSV (including EKS and 3D outputs) to permanently record its `model_tag`, `mode` (`multiview`/`singleview`), `pipeline_step`, and `ensemble_slots` so data origin is never lost. Use `--force` with slot IDs to restrict either step:

```bash
behavior-pipeline step predict --model-tag <tag> --model-dir <path>
behavior-pipeline step eks
behavior-pipeline step predict --force 0
behavior-pipeline step eks --force 0,2
```

**Path Flags:**
- `--model-dir`: The path pointing to your pre-trained model directory. The pipeline expects to find `LP_<cam>` subfolders here containing weights. The pipeline will automatically save this path to your `config.yml` so it persists for future steps.
- `--analysis-root`: Overrides the folder of `.mp4` videos you want to predict on for this command. Expected to be a run folder or a trial folder discoverable by the pipeline.
- `--model-tag`: Allows you to use a historical model (e.g. `v2_model`) or a master model (e.g. `""`). The active tag is saved to config for downstream steps.

### Step 3 · Render Overlay Videos

- **Time:** Computationally heavy task
- **Environment:** Activates `bp_lightning-pose-eks`
- **Under the Hood:** Draws the tracking dots onto the MP4s for visual diagnosis.

```bash
behavior-pipeline step label-videos
```

The rendered diagnostic video is saved inside each trial's `labeled_videos/` folder and includes the model tag, tracking mode, and ensemble size in the filename.

---

## Phase 3 — 3D Kinematics *(Local or HPC)*

### Step 1 · Format for Anipose

- **Time:** Not computationally heavy
- **Environment:** Activates `bp_anipose`
- **Under the Hood:** Converts the smoothed EKS CSV files into HDF5 format required by Anipose.

```bash
behavior-pipeline step eks2anipose
```

### Step 2 · Calibrate & Triangulate

- **Time:** Not computationally heavy
- **Environment:** Activates `bp_anipose`
- **Under the Hood:** Resolves intrinsic and extrinsic camera matrices via checkerboard videos, then triangulates the smoothed 2D coordinates into 3D (x,y,z) space.

```bash
behavior-pipeline step calibrate
behavior-pipeline step triangulate --calibration-dir /path/to/existing/calibration
```

**Path Flags:**
- `--calibration-dir`: Path to a folder containing an existing calibration. This is expected to hold a valid `calibration.toml` file. It skips recalibrating and instead auto-saves this path to your config, applying it to your current triangulate step seamlessly.

### Step 3 · Visualize 3D Trajectories

- **Time:** Not computationally heavy
- **Environment:** Activates `bp_anipose`
- **Under the Hood:** Automatically generates animated 3D scatter plots and trajectory videos. (See [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md)).

```bash
behavior-pipeline step visualize-3d
```

---

## Output Directory Structure

```
projects/
├── <Cam>_DLC-.../                         # Source DLC projects and labels
│   └── labeled-data/<trial>_<Cam>/
│       └── CollectedData_<scorer>.csv
├── LP_<Cam>_<tag>/                        # Single-view LP training datasets
│   ├── CollectedData_<Cam>.csv
│   ├── labeled-data/<trial>_<Cam>/        # Symlinks/copies to retained frames
│   └── videos/<trial>_<Cam>.mp4           # Collision-safe trial video names
└── multiview/
    └── LP_Multiview_<tag>/                # Unified multiview LP project

outputs/
├── <tag>/                                 # e.g. default_sv or default_mv
│   ├── single/
│   │   ├── training_seeds.json            # Persistent per-slot training seeds
│   │   ├── model_0/                       # Ensemble slot 0
│   │   │   ├── FaceCam/
│   │   │   │   ├── tb_logs/               # TensorBoard training logs and .ckpt weights
│   │   │   │   ├── metrics.csv            # Training state tracking
│   │   │   │   └── config.yaml
│   │   │   └── SideCam/
│   │   └── model_1/
│   └── multiview/
│       ├── training_seeds.json
│       └── model_0/
├── evaluation/
│   ├── {cam}_{mode}_error_plot.png        # per-camera raincloud
│   ├── summary_{mode}_error_plot.png      # camera-comparison summary
│   └── model_comparison_{mode}_error_plot.png
└── 3D_trajectory/                         # step visualize-3d outputs
    ├── static_plots/
    │   └── date-...__trial-...__tag-...__static.png
    └── videos/
        └── date-...__trial-...__tag-...__trajectory.mp4

<trial>/predictions/<tag>/
├── model_0/                               # Ensemble slot 0
│   ├── <Cam>.csv                          # Per-slot raw LP predictions
│   └── <Cam>.metadata.json
├── model_1/
│   └── <Cam>.csv
├── <Cam>.csv                              # Ensemble mean (averaged across slots, EKS input)
├── <Cam>_eks.csv                          # Kalman-smoothed EKS output (use this downstream)
├── <Cam>_eks_model_provenance.txt         # Audit: which slots and weights contributed
└── <Cam>_eks.metadata.json               # Provenance sidecar

<trial>/pose-2d/<tag>/
└── *.h5                                   # Anipose-format 2D poses (eks2anipose output)

<trial>/pose-3d/<tag>/
└── *.csv                                  # Anipose triangulated 3D coordinates

<trial>/labeled_videos/
└── <Cam>_labeled_<tag>.mp4
```

> For the complete authoritative file layout including calibration, analytics, state sentinels, and reserved directory names, see [`docs/06_file_layout.md`](docs/06_file_layout.md).

---

## Limitations & Known Failure Modes

> These are not theoretical edge cases. Each failure mode below has been observed in practice during rigorous experimental setups. Review them **before** collecting data.

### The "Sleeping Subject" Training Trap

Uniform temporal frame sampling (e.g. "every 100th frame") will systematically over-sample inactive periods if the animal spends the majority of a session resting. A network trained on predominantly static postures will learn to predict a narrow distribution of low-variance body configurations. It will **fail catastrophically during rapid, ballistic movements** — the precise behavioral events (e.g. a lever press, a reach, a startle response) that are time-locked to electrophysiology or optogenetics stimulation.

**Consequence:** Predicted keypoints snap to the nearest learned resting pose, producing large tracking errors exactly during the behaviorally relevant epochs. Trial-locked neural data becomes uninterpretable.

**Mitigation:** Manually curate extracted frames to ensure they span the full kinematic envelope of your protocol. Use the DLC GUI's "extract outlier frames" feature during active behavior segments. The `dlc-setup` command will now emit an explicit terminal warning if you attempt to proceed without acknowledging this requirement.

## Auto-Cleanup of Unannotated Bodyparts

If you leave certain bodyparts completely unlabelled (fewer than 2 complete x+y label pairs across all cameras and all trials), the pipeline will automatically detect this during the Lightning Pose build phase and drop them from the LP project. This ensures your models do not train on empty data or output random predictions for those missing keypoints. Because this runs entirely in-memory, it will not erase your original `config.yml` settings. The dropped bodypart names are now shown in the `build-lp` summary box as `Bodyparts dropped: 2 (ear, nose)` so you are not left wondering why downstream predictions are missing a keypoint.

## Relabeling Existing Projects

When you fix labels after a first training attempt, run the steps in this order:

```bash
behavior-pipeline step dlc-label --force
behavior-pipeline step build-lp --singleview --force
behavior-pipeline step train --singleview --force 0,1,2,3
behavior-pipeline step predict --singleview --force
behavior-pipeline step eks --singleview --force
behavior-pipeline step label-videos --singleview --force
```

If you use multiview, rebuild and retrain the multiview project too:

```bash
behavior-pipeline step build-lp --multiview --force
behavior-pipeline step train --multiview --force 0,1,2,3
```

Checking labels immediately after `build-lp` should be done in `projects/LP_<Cam>_<tag>/CollectedData_<Cam>.csv` or `projects/multiview/LP_Multiview_<tag>/CollectedData_<Cam>.csv`. Old files under `outputs/` are previous training artifacts and are not refreshed by `build-lp`.

---

## Known Issues

For a comprehensive list of known edge cases, hardware quirks, and mathematical limitations (e.g. K-Means clustering constraints, WSL ghost directories), please refer to the dedicated **[Known Issues Documentation](docs/known_issues.md)**.

> **⚠️ Quick Warning for WSL Users:** 
> If you encounter a `FileNotFoundError` immediately upon executing a command, your WSL terminal is stuck in a "ghost directory". **You must completely close and restart your terminal** to clear the cache.

---

## CLI Reference Guide

Below is a complete glossary of all flags available in the `behavior-pipeline` tool.

### Global / Orchestrator Flags (`behavior-pipeline step` and `behavior-pipeline phase`)
- `--config`: Path to the project configuration file (default: `config.yml`).
- `--force`: Force re-run a completed step. For training and inference, you can specify slot numbers (e.g. `--force 0,2` or `--force [0, 2]`) to strictly target specific models.
- `--analysis-root`: Overrides the folder containing `.mp4` videos the pipeline should analyze for the current command. Expected to be a run folder or trial folder.
- `--projects-root`: Overrides the directory where DLC and Lightning Pose project datasets/configs are stored for the current command.
- `--model-tag`: Overrides the model suffix. Use `""` to specify generic master models. Saving behavior: Saves tag permanently to config.
- `--model-ensemble-size`: Dynamically changes the target number of models in an ensemble.
- `--model-dir`: Overrides the directory where Lightning Pose reads/writes heavy model weights. Expected to contain model folders. Saving behavior: Saves path permanently to config.
- `--calibration-dir`: Overrides the directory where calibration outputs are stored/read from. Expected to contain `calibration.toml`. Saving behavior: Saves path permanently to config.
- `--multiview` / `--singleview`: Forces the model training and subsequent tracking mode to use 3D PCA constraints (`multiview`) or purely independent 2D geometry (`singleview`). Automatically appends `_mv` or `_sv` to your `model-tag` to ensure physical model isolation. Saving behavior: Saves state permanently to config.
- `--use-temporal`: Enables Lightning Pose temporal loss for multiview training.
- `--n`: For `step train` only. Trains until this many model slots exist (up to 5), then stops.
- `--training-mode`: For `step train` only. `parallel` (default) aggressively trains all queued models concurrently. `serial-slots` trains sequentially by slot, waiting for all cameras in `model_0` to finish before queuing `model_1`.
- `--parallel` / `--no-parallel`: For `phase 3d` and `step visualize-3d` only. Enables/disables parallel rendering.
- `--n-workers`: For `phase 3d` and `step visualize-3d` only. Sets the number of multiprocessing workers.
- `--trail-len`: For `phase 3d` and `step visualize-3d` only. Sets the paw trajectory tail length.

### Ingest Flags (`behavior-pipeline ingest`)
- `--dropzone`: **Required.** One or more root folders containing raw `.avi` recordings. Expected to contain raw data ready for transcoding.
- `--output`: **Required.** Destination folder where processed `.mp4` videos and generated `config.yml` will be saved.
- `--workers`: Number of concurrent FFmpeg video processors (default: 3).
- `--crf`: The Constant Rate Factor for H.264 compression (default: 15).
- `--gop`: The keyframe interval length (default: 1).
- `--preset`: The FFmpeg CPU preset (default: `slow`).
- `--force`: Force overwrite existing `.mp4` files.
- `--smart-sync` / `--no-smart-sync`: Enable or disable hardware timestamp based frame repair. Smart sync is enabled by default.

### Outlier Extraction Flags (`behavior-pipeline step extract-outliers`)
- `--threshold`: The minimum confidence required. Predictions below this are flagged as errors (default: 0.6).
- `--max-frames`: The number of diverse error frames to extract for re-labeling via K-Means (default: 50).
- `--jump-threshold`: The pixel distance a keypoint must jump in a single frame to be physically flagged as a high-confidence error (default: 50.0).

### Render Flags (`behavior-pipeline render`)
- `--quality`: Target quality set to render.
- `--mode`: `singleview` or `multiview` model predictions to render.
- `--filter`: Render `raw`, `eks` smoothed predictions, or `both` (default).
- `--quality-markers`: Flag to composite multi-quality validation markers instead of dots.
- `--config`: Path to project config.yml (required for --quality-markers).
- `--projects-root`: Override projects root directory.
- `--model-dir`: Override and auto-save model_dir (for pre-trained models) in config.yml.
- `--model-tag`: Override model suffix (e.g., 'default', or '' for generic).
- `--crf`: H.264 CRF for output video encoding. Default: 15.
- `--gop`: GOP for output video encoding. Default: 1.
- `--output-fps`: Output framerate of the rendered video (default: 30).
- `--likelihood-threshold`: Below this confidence, the dot is not drawn on the video (default: 0.6).
- `--dry-run`: [For --quality-markers] Discover and print jobs without rendering.

### Evaluation Flags (`behavior-pipeline evaluate`)
- `--metric`: The metric to plot. Options: `compression` or `gradient`.
- `--baseline`: The raw baseline quality string to compare against (default: `test_raw`).
- `--mode`: Model type to evaluate. `singleview` or `multiview` (default: `singleview`).
- `--config`: Path to project config.yml.
- `--model-dir`: Override and auto-save model_dir (for pre-trained models) in config.yml.
- `--model-tag`: Override model suffix (e.g., 'default', or '' for generic).
- `--input-csv`: [For --metric gradient] Pose-3D CSV path.
- `--outdir`: The folder to save output plots (default: `outputs/evaluation`).
- `--camera-comparison`: Generates a camera-colored summary plot.
- `--model-comparison`: Generates a model-colored comparison plot.
- `--slot-comparison`: Generates a per-slot vs ensemble-mean error raincloud for each camera. Identifies which model slots diverge from the ensemble consensus. Requires per-slot subdirectories under `predictions/<tag>/model_N/`.
- `--compare-mode`: Overlay predictions from a second model architecture (`singleview` or `multiview`) on all plots. Cross-mode labels are prefixed with a two-letter abbreviation (e.g. `(mu)` for multiview). Compatible with `--camera-comparison` and `--model-comparison`.
- `--export-errors-csv`: Save the full per-trial error table to `<outdir>/<cam>_<mode>_errors.csv`. Each row contains `Quality`, `BodyPart`, `Error`, `Trial`, and `Smoothing` columns. Use for statistical testing (mixed-effects models, Kruskal-Wallis) not available in the built-in plots.

### 3D Visualization Flags (`behavior-pipeline visualize-3d`)
- `--input`: **Required.** The input pose-3d CSV file.
- `--model-dir`: Override and auto-save model_dir (for pre-trained models) in config.yml.
- `--model-tag`: Override model suffix (e.g., 'default', or '' for generic).
- `--outdir`: The destination for the output videos.
- `--parallel`: Engages multi-core multiprocessing for faster rendering (default behavior).
- `--no-parallel`: Disables parallel rendering, using the serial fallback.
- `--n-workers`: How many cores to allocate if using parallel rendering.
- `--trail-len`: How many historical frames to draw as a line tail behind the dots (default: 230).
- `--anipose-viz`: Delegates the rendering directly to Anipose's native renderer.
- `--anipose-dir`: Specifies the path to the Anipose project to use context from.

---

## Reference

| Resource | Description |
|---|---|
| [`docs/daily_lab_routine.md`](docs/daily_lab_routine.md) | Step-by-step daily workflow from raw ingestion to 3D triangulation |
| [`docs/01_infrastructure_and_hardware.md`](docs/01_infrastructure_and_hardware.md) | Local/HPC split, X11 constraints, GPU VRAM allocation, CPU scaling |
| [`docs/02_data_conversions_and_mapping.md`](docs/02_data_conversions_and_mapping.md) | FFmpeg flags, DLC→LP mapping, frame sync algorithm |
| [`docs/03_anipose_and_3d_rendering.md`](docs/03_anipose_and_3d_rendering.md) | Calibration steps, output directories, plotting methodology |
| [`docs/04_active_learning_and_training.md`](docs/04_active_learning_and_training.md) | Workflows for active learning, outlier extraction, and transfer learning |
| [`docs/05_analytics_and_plots.md`](docs/05_analytics_and_plots.md) | Guide on generating and interpreting diagnostic plots and 3D kinematics |
| [`docs/environments.md`](docs/environments.md) | Details on Python/CUDA Conda environment isolations |
