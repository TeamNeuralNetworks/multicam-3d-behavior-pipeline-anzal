# Multicam 3D Animal Behavior Tracking Pipeline

A modular, command-line toolset that bridges **DeepLabCut (DLC)**,
**Lightning Pose (LP)**, **Ensemble Kalman Smoother (EKS)**, and **Anipose**
into a coherent 3-D animal-behavior tracking workflow.

---

## Repository Layout

```
Behavior_Pipeline/
├── run_pipeline.py          ← Master CLI entry point
├── modules/
│   ├── __init__.py
│   ├── preprocess.py        ← Video standardisation, concatenation, crop-mirror
│   ├── format_utils.py      ← DLC→LP CSV,  EKS→Anipose H5 conversion
│   └── postprocess.py       ← EKS smoothing plots, label-overlay videos
├── docs/
│   ├── README.md            ← This file
│   └── environments.md      ← Conda environment setup instructions
├── 01_Raw_Data/             ← Drop raw camera videos here
├── 02_Preprocessed/         ← Standardised / concatenated / cropped videos
├── 03_DLC/                  ← DLC output CSVs and labelled frames
├── 04_LightningPose/        ← Lightning Pose predictions per camera
├── 05_EKS/                  ← EKS smoothed predictions
└── 06_Anipose/              ← 3-D triangulation results
```

---

## Prerequisites

1. **Install conda** (Miniconda or Anaconda).
2. **Create the four isolated conda environments** as described in
   [`docs/environments.md`](environments.md).
3. **Install `ffmpeg`** in whichever environment you run `preprocess`:
   ```bash
   conda activate dlc   # or any env you choose as the base
   conda install -c conda-forge ffmpeg
   pip install opencv-python ffmpeg-python pandas numpy tables matplotlib
   ```
4. Ensure `run_pipeline.py` is executable:
   ```bash
   chmod +x Behavior_Pipeline/run_pipeline.py
   ```

---

## Full Workflow

The pipeline proceeds in the following stages.  Automated stages are run via
`run_pipeline.py`.  Manual stages require you to activate the relevant conda
environment and follow that tool's own documentation.

---

### Stage 1 — Preprocessing  *(automated)*

**Goal:** Convert raw multi-camera footage into standardised, aligned MP4s.

#### 1a. Standardise resolution and codec

```bash
python run_pipeline.py preprocess \
    --mode standardize \
    --input  01_Raw_Data/session01_cam0_raw.avi \
    --output 02_Preprocessed/session01_cam0.mp4 \
    --width 720 --height 540
```

#### 1b. Concatenate multi-file recordings into a single clip

```bash
python run_pipeline.py preprocess \
    --mode concatenate \
    --inputs 01_Raw_Data/part1.mp4 01_Raw_Data/part2.mp4 01_Raw_Data/part3.mp4 \
    --output 02_Preprocessed/session01_cam0_full.mp4
```

#### 1c. Split a combined direct+mirror frame into two streams

> **Before running:** open `modules/preprocess.py` and edit the four
> module-level globals at the top of the file:
> ```python
> DIRECT_CROP_COORDS  = (0,   0, 640, 480)   # (x1, y1, x2, y2) for direct view
> MIRROR_CROP_COORDS  = (640, 0, 1280, 480)  # (x1, y1, x2, y2) for mirror view
> MIRROR_FLIP_HORIZONTAL = True               # flip mirror horizontally?
> ```
> These defaults are placeholders.  Set them once for your rig and they apply
> to all subsequent runs.

```bash
python run_pipeline.py preprocess \
    --mode crop-mirror \
    --input  02_Preprocessed/session01_combined.mp4 \
    --output-direct 02_Preprocessed/session01_direct.mp4 \
    --output-mirror 02_Preprocessed/session01_mirror.mp4
```

You can also override crop boxes per-run without editing the file:

```bash
python run_pipeline.py preprocess \
    --mode crop-mirror \
    --input  02_Preprocessed/session01_combined.mp4 \
    --output-direct 02_Preprocessed/session01_direct.mp4 \
    --output-mirror 02_Preprocessed/session01_mirror.mp4 \
    --direct-coords 0 0 640 480 \
    --mirror-coords 640 0 1280 480 \
    --flip-mirror
```

---

### Stage 2 — DeepLabCut Inference  *(manual)*

> Activate the `dlc` environment and follow the
> [DLC documentation](https://deeplabcut.github.io/DeepLabCut/).

```bash
conda activate dlc

# Analyse videos with a trained DLC project:
python -c "
import deeplabcut
deeplabcut.analyze_videos(
    'path/to/dlc_project/config.yaml',
    ['02_Preprocessed/session01_direct.mp4',
     '02_Preprocessed/session01_mirror.mp4'],
    save_as_csv=True,
    destfolder='03_DLC/'
)
"
```

**Output:** Per-camera CSVs with a 3-row header in `03_DLC/`.

---

### Stage 3 — Convert DLC → Lightning Pose  *(automated)*

```bash
python run_pipeline.py convert \
    --mode dlc2lp \
    --input  03_DLC/session01_direct_DLC_resnet_snapshot-1000.csv \
    --output 04_LightningPose/session01_direct_lp_input.csv \
    --frame-dir-id "videos_frames/session01_direct"
```

Repeat for each camera view.

---

### Stage 4 — Lightning Pose Training & Inference  *(manual)*

> Activate `lightning_pose_env`.  Extensive config-file tuning is required
> before running.  See the
> [Lightning Pose docs](https://lightning-pose.readthedocs.io/).

```bash
conda activate lightning_pose_env

# Train a model (adjust config path to your experiment):
litpose train --config path/to/lp_config.yaml

# Run inference on new videos:
litpose predict \
    --config path/to/lp_config.yaml \
    --video-dir 02_Preprocessed/ \
    --output-dir 04_LightningPose/
```

**Output:** Per-camera LP prediction CSVs in `04_LightningPose/`.

---

### Stage 5 — EKS Smoothing  *(manual)*

> Activate `eks`.  EKS requires a calibration config specifying camera
> intrinsics and extrinsics.

```bash
conda activate eks

# Run the multicam EKS smoothing script:
python multicam_example.py \
    --config eks_config.yaml \
    --input-dir 04_LightningPose/ \
    --output-dir 05_EKS/
```

**Output:** Smoothed per-camera CSVs in `05_EKS/`.

---

### Stage 6 — Convert EKS → Anipose  *(automated)*

```bash
python run_pipeline.py convert \
    --mode eks2anipose \
    --input  05_EKS/session01_smoothed.csv \
    --output 06_Anipose/session01_smoothed.h5 \
    --scorer EKS
```

Repeat for each camera.

---

### Stage 7 — Anipose 3-D Triangulation  *(manual)*

> Activate `anipose`.  You must first run `anipose calibrate` to generate
> the camera calibration file from a calibration board recording.

```bash
conda activate anipose

# Step 7a: Calibrate cameras (run once per rig setup change)
anipose calibrate

# Step 7b: Triangulate 2-D keypoints into 3-D coordinates
anipose triangulate

# Step 7c: Compute 3-D angles and distances (optional)
anipose compute-angles
```

**Output:** 3-D pose files (`.csv` / `.h5`) in `06_Anipose/`.

---

### Stage 8 — Visualisation  *(automated)*

#### 8a. Diagnostic plot: raw vs. EKS-smoothed trajectories

```bash
python run_pipeline.py visualize \
    --mode eks-plot \
    --eks-csv  05_EKS/session01_smoothed.csv \
    --raw-csv  04_LightningPose/session01_direct_lp_input.csv \
    --output   05_EKS/session01_eks_diagnostic.png \
    --bodyparts nose leftpaw rightpaw \
    --coords x y
```

#### 8b. Annotated overlay video

```bash
python run_pipeline.py visualize \
    --mode overlay \
    --video  02_Preprocessed/session01_direct.mp4 \
    --csv    05_EKS/session01_smoothed.csv \
    --output 05_EKS/session01_annotated.mp4 \
    --likelihood-threshold 0.6 \
    --dot-radius 6
```

---

## CLI Quick Reference

```
run_pipeline.py preprocess  --mode {standardize|concatenate|crop-mirror}  [options]
run_pipeline.py convert     --mode {dlc2lp|eks2anipose}                   [options]
run_pipeline.py visualize   --mode {eks-plot|overlay}                     [options]

# Global flags (before subcommand):
run_pipeline.py --log-level DEBUG preprocess ...
```

Run `python run_pipeline.py <subcommand> --help` for full flag documentation.

---

## Manual Execution Phase Summary

The following stages **cannot** be automated because they require experiment-
specific config file tuning, GPU cluster job submission, and interactive GUI
sessions:

| Stage | Tool | Environment | Key commands |
|---|---|---|---|
| 2 | DeepLabCut | `dlc` | `deeplabcut.analyze_videos(...)` |
| 4 | Lightning Pose | `lightning_pose_env` | `litpose train`, `litpose predict` |
| 5 | EKS | `eks` | `python multicam_example.py` |
| 7 | Anipose | `anipose` | `anipose calibrate`, `anipose triangulate` |

Refer to each tool's official documentation for config schema details and
recommended hyperparameters.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | Wrong conda env active | `pip install opencv-python` in the active env |
| `ffmpeg not found` | ffmpeg not on PATH | `conda install -c conda-forge ffmpeg` |
| `ValueError: Expected 3-level MultiIndex` | CSV is not a standard DLC output | Check that the CSV has exactly 3 header rows |
| `RuntimeError: crop region exceeds frame size` | Crop coords wrong for this video | Edit `DIRECT_CROP_COORDS` / `MIRROR_CROP_COORDS` in `modules/preprocess.py` |
| Anipose H5 read error | `tables` library missing | `pip install tables` |

---

## Contributing / Extending

- Add new preprocessing steps in `modules/preprocess.py` and expose them as
  a new `--mode` option in the `preprocess` subparser in `run_pipeline.py`.
- Add new format converters in `modules/format_utils.py`.
- Add new visualisation functions in `modules/postprocess.py`.
- Keep each module focused; do not add heavy training logic here — that
  belongs in the respective tool's own config/scripts.
