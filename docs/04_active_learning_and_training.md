# Active Learning and Model Training Guide

This guide specifies how to generate multi-quality video datasets, sample diverse annotation frames, configure and scale Lightning Pose ensemble training (`singleview` and `multiview`), execute active-learning outlier refinement, and interpret partial-annotation rules during dataset generation.

---

## 1. Multi-Quality Dataset Preparation (`ingest`)

The pipeline supports generating and evaluating multiple H.264 video sets at distinct FFmpeg compression settings from an identical raw `.avi` dropzone:

| Dataset Profile | CRF | GOP | Approximate Size | Purpose |
|---|---:|---:|---|---|
| `run_cfr_10_gop_1` | 10 | 1 (all-keyframe) | ~320 MB/camera | Near-uncompressed baseline reference |
| `run_cfr_15_gop_1` *(default)* | 15 | 1 (all-keyframe) | ~260 MB/camera | Standard production archive and training |
| `run_cfr_15_gop_30` | 15 | 30 | ~180 MB/camera | Inter-frame compression benchmark |
| `run_cfr_17_gop_30` | 17 | 30 | ~120 MB/camera | High-compression benchmark |

```bash
# Default production set (CRF 15, GOP 1, preset slow):
behavior-pipeline ingest --dropzone /media/lab/Raw_Data --output /data/experiment

# Optional compressed comparison set:
behavior-pipeline ingest --dropzone /media/lab/Raw_Data --output /data/experiment_crf17 --crf 17 --gop 30
```

Each invocation creates a timestamped `run_YYYYMMDD_HHMMSS/` directory, registers it under `paths.analysis_roots` in `config.yml`, updates `paths.active_analysis_root`, and executes `step preflight`.

---

## 2. Initial Frame Sampling and Multi-View Synchronization (`behavior-pipeline ui` or DLC CLI)

Multi-camera frame extraction and keypoint labeling can be performed either natively in the browser (`behavior-pipeline ui` Step 3: `Label`, without installing `bp_deeplabcut`) or via the legacy DeepLabCut/Napari CLI steps:

### Option A: Native Browser Extraction and Multi-Camera Labeling (`native_extractor` + `annotation_store`)

```bash
behavior-pipeline ui --config /data/experiment/config.yml --open-browser
```

1. In **Step 3 (`Label`)**, extract synchronized frames (choosing `mixed`, `kmean`, or `uniform` under Sampling Options, or pass `annotation.backend: native` in `config.yml` when running `step dlc-setup` / `step build-secondary`).
2. `native_extractor.py` samples reference frames via OpenCV and `scikit-learn` (`64x64` grayscale appearance `KMeans`), replicates identical frame indices across all secondary and virtual cameras in parallel (`resolve_camera_video_path()`), and writes DLC-schema `projects/<Cam>_DLC-.../` directories without importing `deeplabcut`.
3. Annotate all camera views simultaneously on synchronized HTML5 canvases; `annotation_store.py` saves coordinates atomically under `threading.RLock` + `fasteners.InterProcessLock` to 3-level MultiIndex `CollectedData_<scorer>.csv` files (`("labeled-data", "<trial>_<Cam>", "imgNNNNN.png")`) directly compatible with `step build-lp`.

### Option B: DeepLabCut / Napari CLI Scaffolding (`dlc-setup`, `build-secondary`)

```bash
# Extract initial reference-camera frames using a 50/50 uniform + K-Means split:
behavior-pipeline step dlc-setup --frame-selection mixed

# Label reference camera frames in Napari (isolated per-trial loop; requires bp_deeplabcut):
behavior-pipeline step dlc-label

# Replicate exact labeled frame indices across all secondary cameras:
behavior-pipeline step build-secondary

# Label each secondary camera view:
behavior-pipeline step label-face
behavior-pipeline step label-front
behavior-pipeline step label-mirrorside
```

*(Note: If `bp_deeplabcut` is not registered in `~/.behavior_pipeline_envs.json`, `step dlc-setup` and `step build-secondary` automatically fall back to `native_extractor.py`.)*

### Frame Sampling Modes (`--frame-selection`)
- `uniform` *(default)*: Evenly spaced temporal sampling across each trial video.
- `kmean`: Appearance-based K-Means clustering across downsampled video frames (requires `>= 2` target frames per trial video).
- `mixed`: 50% uniform temporal coverage combined with 50% K-Means diversity sampling to capture both baseline and rapid movement epochs.

### Incremental Frame Addition (`--add-frames`)
To append additional frames per trial to an existing DLC project without overwriting previously saved annotations:

```bash
behavior-pipeline step dlc-setup --add-frames 10 --frame-selection kmean
behavior-pipeline step build-secondary
```

---

## 3. Building and Training Lightning Pose Ensembles (`build-lp`, `train`)

### Dataset Construction (`step build-lp`)

```bash
behavior-pipeline step build-lp --singleview
# Or, when all configured cameras have labeled data:
behavior-pipeline step build-lp --multiview
```

`build-lp` generates collision-safe `<trial>_<Cam>.mp4` video symlinks, filters active bodyparts, writes `projects/LP_<Cam>_<tag>/`, and reports per-camera and per-bodypart complete frame counts in the step summary box.

To train independent models across alternative video compression sets without editing `config.yml`, supply `--analysis-root` and `--projects-root` overrides:

```bash
behavior-pipeline step build-lp \
  --analysis-root /data/experiment_crf17/run_YYYYMMDD_HHMMSS \
  --projects-root /data/projects_crf17
behavior-pipeline step train \
  --analysis-root /data/experiment_crf17/run_YYYYMMDD_HHMMSS \
  --projects-root /data/projects_crf17
```

### Ensemble Slot Scaling and Scheduling (`step train`)

The pipeline bounds ensembles to five slots (`model_0` through `model_4`):

```bash
behavior-pipeline step train                              # Ensure 1 complete model slot exists
behavior-pipeline step train --n 3                        # Train incomplete slots until 3 slots are complete
behavior-pipeline step train --training-mode serial-slots # Finish slot N across all cameras before starting slot N+1
behavior-pipeline step train --views FaceCam,SideCam      # Train only selected camera views
behavior-pipeline step train --max-epochs 50              # Override epoch ceiling for rapid pipeline testing
behavior-pipeline step train --force 0,2                  # Force retrain slots 0 and 2 (bare --force targets slot 0)
```

### Training Customizations and Hardware Controls
- **Early Stopping**: Enabled by default in `config_template.yml` (`early_stopping: true`, `early_stop_patience: 3` under `singleview_overrides` and `multiview_overrides`).
- **Temporal Loss (`--use-temporal`)**: Appending `--use-temporal` writes `losses_to_use: ["pca_multiview", "temporal"]` into `lightning_pose.multiview_overrides` in `config.yml`.
- **Persistent Random Seeds**: Each slot receives a unique pair of `(rng_seed_data_pt, rng_seed_model_pt)` persisted in `outputs/<tag>/<mode>/training_seeds.json`, guaranteeing distinct initializations across ensemble members while keeping forced slot reruns reproducible.
- **Dynamic GPU VRAM Gate & Per-GPU Serialization**: `train` enforces 1 active training subprocess per GPU on `< 20 GiB` devices (`< 24 GiB` on WSL2) while scaling across multiple GPUs when available, waits for `free_vram >= max(6000 MiB, total_vram // 2)` before packing larger server GPUs, and halves `train_batch_size` automatically on `< 6000 MiB` GPUs.
- **Smoke-Test Epoch, Short-Clip DALI, & PCA Dimensionality Guards**: Passing `--max-epochs N` automatically clamps `training.min_epochs` and `training.check_val_every_n_epoch` to `<= N` so validation checkpointing always executes. At runtime, `lp_train_skip_eval` clamps DALI `sequence_length` when unlabeled clips are shorter than 32 frames and automatically disables `pca_singleview` or `pca_multiview` (falling back to supervised training with an explicit log notice) whenever the training split has fewer labeled samples than `2 * num_keypoints` PCA dimensions.

---

## 4. Cross-Machine and Local-to-HPC Deployment

When annotation is performed locally and GPU training or inference runs on an HPC cluster, the Web UI can stage the active workspace and its dependencies in a dedicated remote directory. For training, it transfers the configured Lightning Pose projects and any referenced transfer-learning checkpoints. Follow the [Web UI remote training and tracking guide](07_web_ui_and_hpc_sessions.md) to submit and pull results.

For the shell-based workflow, use the following steps.

1. **Initial Transfer to HPC**: Run `./scripts/sync_to_hpc.sh` from WSL to synchronize DLC-extracted trial videos, `projects/`, pipeline source code, `calibration/`, `config.yml`, and `pipeline_state.json`.
2. **Path Repair (`repath-dlc`)**: If you subsequently open or inspect DLC projects on another machine, execute `behavior-pipeline step repath-dlc` to rewrite `project_path` and `video_sets` in every DLC `config.yaml` without requiring DeepLabCut to be installed.
3. **Pulling Results Locally**: After `train`, `predict`, `eks`, `eks2anipose`, and `triangulate` complete on HPC, run `./scripts/sync_from_hpc.sh` to pull checkpoints and per-trial tracking files back locally (`config.yml` from HPC is saved safely to `config.hpc.yml`).

### Predicting on Novel Runs and Generic Master Models

Model tags automatically append `_sv` (singleview) or `_mv` (multiview) at runtime:
- **Train or apply generic master models (`default_sv` / `default_mv`)**:
  ```bash
  behavior-pipeline step build-lp --model-tag ""
  behavior-pipeline step train --model-tag "" --n 3
  ```
- **Apply a specific trained model directory or tag to a new run**:
  ```bash
  behavior-pipeline step predict --model-tag v2_model --model-dir /path/to/outputs
  ```
  If no models exist under the requested tag, `predict` logs a warning and falls back to `outputs/default/{single,multiview}/`.

---

### Trial-level holdout evaluation

Set `lightning_pose.holdout_trials` to a list of trial paths relative to the analysis root before running `build-lp`. Choose a proper subset of the selected trials with labels for every configured view. The build excludes their videos from training and the training launcher partitions their labeled frames before fitting. The launcher evaluates the completed checkpoint on those frames and saves the predictions and error metrics within the model slot's `image_preds/` directory. Frame-level validation during training measures performance within the training trial set.

## 5. Active Learning and Iterative Refinement (`extract-outliers`)

When predictions exhibit jitter or low confidence on novel subjects or arena conditions, extract targeted failure frames rather than sampling randomly:

```bash
behavior-pipeline step extract-outliers \
  --threshold 0.6 \
  --jump-threshold 50.0 \
  --max-frames 50
```

### Three-Stage Outlier Selection Heuristic (`active_learning.py`)
1. **Low-Confidence Detection**: Flags frames where any bodypart likelihood falls below `--threshold` (`0.6`).
2. **High-Confidence Kinematic Jump Detection**: Computes frame-to-frame Euclidean displacement `sqrt(dx^2 + dy^2)` and flags physically implausible jumps exceeding `--jump-threshold` (`50.0 px`) even when model confidence is `>= threshold`.
3. **K-Means Postural Diversity**: Clusters flagged reference-camera coordinate vectors via `sklearn.cluster.KMeans` to extract up to `--max-frames` (`50`) distinct poses into `projects/<Cam>_DLC-.../labeled-data/outliers_<trial>_<timestamp>/img*.png`.

### Regenerating Downstream Artifacts After Relabeling

`build-lp` updates `projects/` only; it preserves historical artifacts under `outputs/`, `predictions/`, `pose-2d/`, `pose-3d/`, and `labeled_videos/` for provenance isolation. After annotating extracted outliers, execute:

```bash
behavior-pipeline step dlc-label --force
behavior-pipeline step label-face --force
behavior-pipeline step build-lp --singleview --force
behavior-pipeline step train --singleview --force 0,1,2
behavior-pipeline step predict --singleview --force
behavior-pipeline step eks --singleview --force
behavior-pipeline step eks2anipose --singleview --force
behavior-pipeline step triangulate --singleview --force
```

(Repeat `build-lp` and downstream steps with `--multiview --force` when using multiview models.)

---

## 6. Handling Partial Annotations During `build-lp`

At `build-lp` time, the builder audits every `CollectedData_*.csv` across all cameras before writing LP datasets:

| Scenario | Pipeline Behavior | Diagnostic Output |
|---|---|---|
| Bodypart has `>= 3` complete `(x, y)` pairs globally | Retained in LP dataset; individual frames missing this bodypart are omitted | Listed under `Bodyparts active` and `Labeled frames per bodypart` |
| Bodypart has `< 3` complete `(x, y)` pairs globally | Dropped in memory from LP datasets (`config.yml` untouched) | Listed under `Bodyparts dropped` |
| Zero bodyparts reach `>= 3` global pairs | Raises `ValueError`; aborts build | Reports per-bodypart label counts |
| Trial folder has extracted PNGs but no `CollectedData_*.csv` | Contributes 0 frames without error (`_prune_unlabeled_frames` cleans orphan PNGs prior to `build-secondary`) | `Labeled trials per cam` shows `<labeled>/<total>` |
| Camera lacks DLC project or has 0 labeled CSVs (`singleview`) | Skips that camera; builds remaining cameras | Listed under `Cameras skipped` |
| Zero cameras have labeled data | Raises `RuntimeError` | Instructs operator to run `dlc-label` |
| Any configured camera lacks an LP project (`multiview`) | Preserves singleview LP projects and raises `RuntimeError` | Lists missing cameras and options to label or switch to `--singleview` |
| Derived `MirrorSideCam` has no standalone DLC project | Expected when derived from `SideCam`; downstream steps apply `SideCam.mp4` fallback | Logged at `WARNING` level |
