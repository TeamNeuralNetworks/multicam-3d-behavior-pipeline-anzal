# Active Learning & Model Training Guide

## Overview

The pipeline supports generating and analyzing multiple pre-converted video sets to compare tracking quality across different FFmpeg encoding parameters (e.g., comparing a near-lossless archive against a highly-compressed training set).

| Set | CRF | GOP | File Size | Quality | Use Case |
|-----|-----|-----|-----------|---------|----------|
| `run_cfr_10_gop_1` | 10 | 1 (all-keyframe) | ~320 MB/camera | Archive-quality | Reference / baseline |
| `run_cfr_15_gop_30` | 15 | 30 | ~300 MB/camera | High quality | Training set 1 |
| `run_cfr_17_gop_30` | 17 | 30 | ~150 MB/camera | Good quality | Training set 2 |

## Workflow

### Step 1: Create Converted Sets (Ingest)

You can generate multiple video conversions directly from your raw data dropzone. The `ingest` command allows you to specify custom `--crf` and `--gop` values, and it will automatically append a timestamp to your output directory so they don't mix.

```bash
# Generate the High-Quality Set (CRF 15, GOP 30)
behavior-pipeline ingest \
  --dropzone /media/lab/Raw_Data \
  --output /home/user/data/cfr_15_gop_30 \
  --crf 15 --gop 30

# Generate the Compressed Set (CRF 17, GOP 30)
behavior-pipeline ingest \
  --dropzone /media/lab/Raw_Data \
  --output /home/user/data/cfr_17_gop_30 \
  --crf 17 --gop 30
```

*(Note: Every time you run `ingest`, it registers the new `run_...` folder under `paths.analysis_roots` and updates `paths.active_analysis_root` in `config.yml`.)*

### Step 2: Extract and Label Frames

Always perform your initial DeepLabCut frame extraction and labeling on your highest-quality or baseline conversion (the one currently set in your `config.yml` after ingest).

```bash
# Setup DLC projects and label frames
behavior-pipeline step dlc-setup
behavior-pipeline step dlc-label
behavior-pipeline step build-secondary
```

### Step 3: Switch Video Sets and Train (Zero Config Edits)

You can now train independent Lightning Pose models on your different video compressions without ever editing your `config.yml`. You simply use the `--analysis-root` CLI override!

```bash
# 1. Build LP configs and train on the CRF 15 set
behavior-pipeline step build-lp --analysis-root /home/user/data/cfr_15_gop_30/run_YYYYMMDD
behavior-pipeline step train --analysis-root /home/user/data/cfr_15_gop_30/run_YYYYMMDD

# 2. Build LP configs and train on the CRF 17 set
# (You may want to override --projects-root as well so it saves to a separate models folder)
behavior-pipeline step build-lp \
  --analysis-root /home/user/data/cfr_17_gop_30/run_YYYYMMDD \
  --projects-root /home/user/projects_crf17
  
behavior-pipeline step train \
  --analysis-root /home/user/data/cfr_17_gop_30/run_YYYYMMDD \
  --projects-root /home/user/projects_crf17
```

### Step 3.5: Managing Hardware and Ensemble Sizes

**Ensemble Scaling**: The pipeline supports up to five bounded model slots, `model_0` through `model_4`. A plain `behavior-pipeline step train` ensures one complete slot exists. Use `--n` when you want a larger ensemble:

```bash
behavior-pipeline step train --n 3
```

If one slot is already complete, `--n 3` trains only the additional incomplete slots needed to reach three complete models. You can also change the maximum ensemble size used by predict/EKS:

```bash
behavior-pipeline phase hpc --model-ensemble-size 3
```

**Force Retraining Specific Slots**: Once slots exist, use `--force` with slot IDs to retrain exact slots:

```bash
behavior-pipeline step train --force 0
behavior-pipeline step train --force 0,1,2,3
```

A bare `--force` on `train` targets slot `0`. Be explicit when you intend to retrain several models.

**GPU VRAM Squeezing**: Training waits for a GPU with at least 6000 MiB free VRAM. If the GPU's total VRAM is below that threshold, the command can halve the training batch size. In non-interactive terminals this halving happens automatically; in an interactive terminal you are prompted. If no GPU is detected, training fails rather than silently falling back to CPU.

### Step 3.6: Training Accelerations and Optimizations

**Early Stopping**: The pipeline's `config_template.yml` natively defaults to `early_stopping: true` and `early_stop_patience: 3`. This means Lightning Pose will monitor validation loss and dynamically halt training early if the model has reached a learning plateau, significantly reducing wasted GPU hours. You can adjust this threshold directly in your `config.yml` under `singleview_overrides` and `multiview_overrides`.

**Enabling Temporal Loss**:
By default, the template uses static-frame singleview PCA for single-view and multiview PCA for multiview. To explicitly add Lightning Pose's temporal loss during multiview training, append `--use-temporal`:

```bash
behavior-pipeline step train --multiview --use-temporal
```

This writes `["pca_multiview", "temporal"]` into `lightning_pose.multiview_overrides.losses_to_use` in `config.yml`.

**Persistent Training Seeds**:
Each model slot receives a random but persisted pair of Lightning Pose seeds:

```text
outputs/<tag>/<mode>/training_seeds.json
```

The manifest stores `rng_seed_data_pt` and `rng_seed_model_pt` per slot. Retraining the same slot reuses its stored seeds, which keeps a forced rerun reproducible. New slots receive distinct seed values so ensemble members do not all share the same data/model initialization.

### Step 4: Compare Trajectories

After training on both sets, you can evaluate the spatial differences in their predictions:

```bash
behavior-pipeline evaluate \
  --metric compression \
  --config config.yml \
  --outdir comparisons/
```

## Cross-Platform Deployment

### Windows → HPC (Linux)

Because all paths are dynamically resolved, you can easily shift workloads to the HPC:

1. **On Windows**: Run ingestion, `dlc-setup`, and labeling.
2. **Copy to HPC**:
   ```bash
   scp -r projects/ user@hpc:/work/user/projects/
   scp config.yml user@hpc:/work/user/
   ```
3. **On HPC**: Use the CLI overrides to tell the pipeline where the data lives on the Linux scratch drive!
    ```bash
    behavior-pipeline step train \
      --analysis-root /scratch/user/converted_videos/run_YYYYMMDD \
      --projects-root /work/user/projects
    ```

### Multi-OS Sync

All path handling is automatic:
- **Windows** uses `C:/...` or `\\server\...` paths
- **Linux** uses `/home/...` or `/scratch/...` paths
- **macOS** uses `/Users/...` paths
- **Python's pathlib** normalizes separators and case sensitivity per OS natively.

You never need to edit your code; just pass the paths via `--analysis-root` or update them in `config.yml`.

---

## Predicting on Novel Runs (Generic Base Models)

By default, when you train a model on a specific run (e.g. `run_YYYYMMDD`), the pipeline resolves an active model tag and appends the tracking mode suffix. In single-view mode, `default` becomes `default_sv`; in multiview mode, it becomes `default_mv`.

Heavy checkpoints are saved under:

```text
outputs/<tag>_sv/single/model_<slot>/<Cam>/
outputs/<tag>_mv/multiview/model_<slot>/
```

When you want to run predictions on a **new, unseen run**, the pipeline will:
1. Search for a model specifically trained on that active tag and tracking mode.
2. If it does not find one, it will log: `Falling back to default generic models.`
3. It will then search for models inside `outputs/default_sv/single/` or `outputs/default_mv/multiview/`.

### Smart Tagging with `--model-tag`
Instead of manually renaming folders to set defaults, you can use the `--model-tag` CLI override to forcibly set or strip the model suffix during any pipeline step.

**To train a master generic model directly:**
```bash
behavior-pipeline step build-lp --model-tag ""
behavior-pipeline step train --model-tag ""
```
*(Passing an empty string uses the `default` base tag; the CLI still appends `_sv` or `_mv` according to the tracking mode.)*

**To predict using a specific historical model or decoupled model folder:**
If you already have a model tag such as `v2_model_sv`, you can force the prediction step to use it. If you pass `--model-tag v2_model` in single-view mode, the CLI resolves it to `v2_model_sv`. Furthermore, if you want to pull models from a completely different directory (e.g. a centralized model server or separate outputs drive), you can use the `--model-dir` flag:

```bash
behavior-pipeline step predict --model-tag v2_model --model-dir /path/to/my/models
```

---

## Step 5: Active Learning & Refinement

If you evaluate your models and notice that the predictions are jittery on a novel mouse strain or new camera angle, do not throw the model away! You should trigger the active learning engine to extract failure cases from your videos and add them to your training set.

```bash
# Automatically hunt for errors across the entire analysis-root
behavior-pipeline step extract-outliers \
  --threshold 0.6 \
  --jump-threshold 50.0 \
  --max-frames 50
```

### How the Outlier Extraction Works
When you run this command, the pipeline performs a 3-part heuristic check:
1. **Low Confidence Check:** It flags any frame where the model's likelihood drops below `--threshold`.
2. **High-Confidence Error Check:** It calculates the pixel distance each body part traveled since the previous frame. If a paw jumps 60 pixels in a single frame (violating physics) but the model still reports high confidence, it is flagged via `--jump-threshold`.
3. **K-Means Diversity:** It passes all flagged frames into a physical K-Means coordinate clustering algorithm to pick out exactly `--max-frames` (50) diverse postures.

### Transfer Learning & Decoupled Outputs
After extracting the outliers, open DeepLabCut, fix the bad labels, rebuild LP, and then regenerate only the downstream artifacts you need:

```bash
behavior-pipeline step dlc-label --force
behavior-pipeline step build-lp --singleview --force
behavior-pipeline step train --singleview --force 0,1,2,3
behavior-pipeline step predict --singleview --force
behavior-pipeline step eks --singleview --force
behavior-pipeline step label-videos --singleview --force
```

For multiview, rebuild and retrain the multiview project as well:

```bash
behavior-pipeline step build-lp --multiview --force
behavior-pipeline step train --multiview --force 0,1,2,3
```

`build-lp` updates the LP projects under `projects/`; it does not update old training output copies, prediction CSVs, EKS CSVs, or labeled videos. This is deliberate provenance isolation.

**Data Decoupling**: Lightning Pose requires two different directories. The orchestrator cleanly separates them:
- `projects/LP_SideCam_default_sv`: Contains training images, collision-safe video symlinks, `CollectedData_SideCam.csv`, and the LP config.
- `outputs/default_sv/single/model_0/SideCam`: Contains heavy `.ckpt` weights, copied training config/data for that training run, logs, `train_status.json`, and metrics tracking.

If you are checking whether relabeling propagated, inspect the LP project under `projects/`, not an old `outputs/.../model_<slot>/...` copy.
