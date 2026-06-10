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

*(Note: Every time you run `ingest`, it automatically updates your `config.yml`'s `data_root` to point to the newest folder).*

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
  --projects-root model_weights/projects_crf17
  
behavior-pipeline step train \
  --analysis-root /home/user/data/cfr_17_gop_30/run_YYYYMMDD \
  --projects-root model_weights/projects_crf17
```

### Step 3.5: Managing Hardware and Ensemble Sizes

**Ensemble Scaling**: By default, the `train` step generates a 5-model ensemble for smoothing. You can control this count dynamically on the HPC without mutating your configs:
```bash
behavior-pipeline phase hpc --model-ensemble-size 3
```

**GPU VRAM Squeezing**: If you run on a GPU with `<6000 MiB` VRAM, `train` will safely pause and offer to halve your training batch size to squeeze the model into memory. If declined or impossible, it will run on CPU.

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
   scp -r model_weights/projects/ user@hpc:/work/user/model_weights/projects/
   scp config.yml user@hpc:/work/user/
   ```
3. **On HPC**: Use the CLI overrides to tell the pipeline where the data lives on the Linux scratch drive!
    ```bash
    behavior-pipeline step train \
      --analysis-root /scratch/user/converted_videos/run_YYYYMMDD \
      --projects-root /work/user/model_weights/projects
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

By default, when you train a model on a specific run (e.g. `run_YYYYMMDD`), the pipeline strictly tags the project folder with that run ID (e.g., `LP_SideCam_run_YYYYMMDD`). 

When you want to run predictions on a **new, unseen run**, the pipeline will:
1. Search for a model specifically trained on that run (e.g., `LP_SideCam_run_NEW`).
2. If it does not find one, it will log: `Falling back to generic base models.`
3. It will then search for a folder named exactly **`LP_SideCam`** (with no `_run_` suffix).

### How to use your old models on new videos
If you have trained a high-quality model on an old run and want to apply it globally to all future videos, you must explicitly declare it as a "generic base model" by renaming its folder:
1. Navigate to your `--projects-root` directory (e.g. `model_weights/projects/`).
2. Rename `LP_SideCam_run_OLD` to just `LP_SideCam`.
3. Do the exact same renaming in your `model_weights/outputs/` directory.

Now, whenever you run `behavior-pipeline step predict --projects-root model_weights/projects`, the pipeline will safely fallback to your master generic model.

### Smart Tagging with `--model-tag`
Instead of manually renaming folders, you can use the `--model-tag` CLI override to forcibly set or strip the model suffix during any pipeline step.

**To train a master generic model directly:**
```bash
behavior-pipeline step build-lp --model-tag ""
behavior-pipeline step train --model-tag ""
```
*(Passing an empty string ensures the folders are created purely as `LP_FaceCam` with no run suffixes).*

**To predict using a specific historical model or decoupled model folder:**
If you already have a model named `LP_FaceCam_v2_model`, you can force the prediction step to find and use it natively. Furthermore, if you want to pull models from a completely different directory (e.g. a centralized model server or separate outputs drive), you can use the `--model-dir` flag:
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
After extracting the outliers, simply open DeepLabCut (`behavior-pipeline step dlc-label`), fix the bad labels, and re-run your training pipeline:
```bash
behavior-pipeline step build-lp
behavior-pipeline step train
```

*Note: The `build-lp` step will automatically scan your `outputs/` directory for the latest `.ckpt` file and configure PyTorch Lightning to resume training from those weights instead of starting from scratch!*

**Data Decoupling**: All Lightning Pose model weights, tensorboard logs (`tb_logs`), and predicted CSVs are entirely separated from your training dataset configurations. The pipeline automatically splits them into two sibling directories to keep your repository clean:
- `model_weights/projects/LP_SideCam`: Contains ONLY the raw training images, `CollectedData.csv`, and your configuration files.
- `model_weights/outputs/LP_SideCam`: Contains your heavy `.ckpt` weights, training logs, and inference outputs. You never have to manually move or sort these.
