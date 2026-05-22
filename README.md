# Multicam 3D Animal Behavior Tracking Pipeline

A modular, **100% configuration-driven** CLI toolset that bridges raw
multi-camera recordings through:

> **Batch Ingestion → Preflight Sync Check → DeepLabCut → Lightning Pose → EKS → Anipose**

All paths are injected at runtime via CLI arguments — no paths are hardcoded
anywhere in the codebase.

---

## Repository Layout

```
Behavior_Pipeline_Multicam/
├── .gitignore
└── Behavior_Pipeline/
    ├── run_pipeline.py          ← Master CLI entry point
    ├── modules/
    │   ├── __init__.py
    │   ├── preprocess.py        ← Video standardisation, concatenation, crop-mirror
    │   ├── format_utils.py      ← DLC→LP CSV,  EKS→Anipose H5 conversion
    │   ├── postprocess.py       ← EKS smoothing plots, label-overlay videos
    │   ├── batch_convert.py     ← Two-stage AVI→MKV/MP4 pipeline (split-root routing)
    │   ├── preflight.py         ← Camera sync validator (system_time TSV drift check)
    │   ├── dlc_builder.py       ← DLC project auto-builder for secondary cameras
    │   └── lp_builder.py        ← Lightning Pose project scaffolder
    └── docs/
        ├── README.md            ← This file
        ├── environments.md      ← Conda environment setup instructions
        └── batch_conversion_guide.md
```

---

## Data Directory Conventions

The pipeline operates on two separate destination trees written by `batch-ingest`:

```
Archive/                          ← --archive-root
└── YYYY-MM-DD/
    └── Experiment_Name/
        └── Trial_Name/
            ├── CamName.mkv       ← Lossless FFV1 archival master
            ├── *.mat / *.txt     ← Auxiliary files (timestamps, metadata)
            └── conversion_ledger.csv

Analysis/                         ← --analysis-root
└── YYYY-MM-DD/
    └── Experiment_Name/
        └── Trial_Name/
            ├── CamName.mp4       ← H.264 working derivative
            └── *.mat / *.txt     ← Auxiliary files (timestamps, metadata)
```

The raw source data follows:

```
RawData/                          ← --src-root
└── YYYY-MM-DD/
    └── Experiment_Name/
        └── Trial_Name/
            ├── FaceCam.avi
            ├── FrontCam.avi
            ├── SideCam.avi
            ├── FaceCam-relative times.txt
            ├── FrontCam-relative times.txt
            └── SideCam-relative times.txt
```

> **Naming rule:** Date-level directories must match `YYYY-MM-DD`.
> Folders that violate this format are skipped with a `WARNING` log entry.

---

## `config.yml` — Pipeline Configuration

Every automated stage reads a single `config.yml` file.  Create one for your
experiment and pass it to each subcommand via `--config`.

```yaml
# config.yml  —  pipeline configuration

cameras:
  - FaceCam
  - FrontCam
  - SideCam

reference_camera: SideCam    # DLC project must already exist for this camera
```

---

## Timestamp TSV Format

Each camera produces a **headerless** whitespace-delimited text file:

```
{CameraName}-relative times.txt
```

with exactly three columns (no header row):

| Column | Type | Description |
|---|---|---|
| `frame_index` | int | 0-based frame counter |
| `relative_time` | float | Time relative to trial start (seconds) |
| `system_time` | float | Absolute wall-clock timestamp (seconds, Unix epoch) |

Example (`SideCam-relative times.txt`):

```
0   0.000000   1710000000.000
1   0.004348   1710000000.004
2   0.008696   1710000000.009
```

The `preflight` subcommand uses `system_time` to assert cross-camera temporal
drift ≤ 2 ms at every frame.

---

## Prerequisites

1. **Install conda** (Miniconda or Anaconda).
2. **Create the isolated conda environments** as described in
   [`docs/environments.md`](environments.md).
3. **Install core dependencies** in whichever environment you run the base pipeline:
   ```bash
   conda activate dlc   # or your base env
   conda install -c conda-forge ffmpeg
   pip install opencv-python ffmpeg-python pandas numpy tables matplotlib pyyaml
   ```
4. Make `run_pipeline.py` executable:
   ```bash
   chmod +x Behavior_Pipeline/run_pipeline.py
   ```

---

## Full Pipeline — Step-by-Step CLI Guide

Run all commands from the `Behavior_Pipeline/` directory:

```bash
cd /path/to/Behavior_Pipeline_Multicam/Behavior_Pipeline
```

---

### Step 1 — Batch Ingest  *(automated)*

Convert raw `.avi` recordings to a lossless archive and a working analysis copy.

```bash
python run_pipeline.py batch-ingest \
    --src-root     /data/RawData \
    --archive-root /data/Archive \
    --analysis-root /data/Analysis \
    --workers 3 \
    --crf 15 \
    --gop 30
```

**Outputs:**
- `/data/Archive/YYYY-MM-DD/.../CamName.mkv` — lossless FFV1 archival master
- `/data/Analysis/YYYY-MM-DD/.../CamName.mp4` — H.264 working derivative
- `/data/Archive/conversion_ledger.csv` — per-file conversion audit log

---

### Step 2 — Preflight Sync Check  *(automated)*

Mathematically verify camera synchronisation for each Trial before any pose
estimation work begins.

```bash
python run_pipeline.py preflight \
    --trial-dir /data/Archive/2024-01-15/ExpName/Trial_01 \
    --config    /path/to/config.yml
```

**Validation checks:**
1. All cameras have the same maximum `frame_index`
2. `system_time` drift between reference (`SideCam`) and all other cameras
   never exceeds **2 ms** at any frame

Exits with code `0` on success, code `1` with a detailed `SyncError` message
on failure.

> Run preflight on every trial before proceeding.

---

### Step 3 — DeepLabCut Labelling  *(manual — reference camera only)*

> Activate the `dlc` environment and follow the
> [DLC documentation](https://deeplabcut.github.io/DeepLabCut/).

```bash
conda activate dlc

# Create a project for the reference camera (SideCam) and label frames:
python -c "
import deeplabcut
deeplabcut.create_new_project(
    'SideCam_dlc', 'experimenter',
    videos=['/data/Analysis/2024-01-15/ExpName/Trial_01/SideCam.mp4'],
    copy_videos=False,
)
# Then label frames in the DLC GUI...
"
```

---

### Step 4 — Build DLC Projects for Secondary Cameras  *(automated)*

Once the reference camera's DLC project exists with labelled frames:

```bash
conda activate dlc

python run_pipeline.py build-dlc \
    --analysis-root /data/Analysis \
    --config        /path/to/config.yml \
    --ref-camera    SideCam
```

This will:
1. Locate the existing `SideCam` DLC project inside `analysis-root`
2. Create new DLC projects for `FaceCam` and `FrontCam` (`copy_videos=False`)
3. Synchronise frames: only frames present in **all** camera views are kept

---

### Step 5 — DeepLabCut Inference  *(manual)*

```bash
conda activate dlc

python -c "
import deeplabcut
# Run inference for each camera's project
deeplabcut.analyze_videos(
    '/data/Analysis/FaceCam_dlc-experimenter-YYYY-MM-DD/config.yaml',
    ['/data/Analysis/2024-01-15/ExpName/Trial_01/FaceCam.mp4'],
    save_as_csv=True,
    destfolder='/data/Analysis/2024-01-15/ExpName/Trial_01/',
)
"
```

Repeat for each camera.

---

### Step 6 — Convert DLC → Lightning Pose  *(automated)*

```bash
# Trial-based conversion (processes all CSVs, writes to pose-2d/):
python run_pipeline.py convert \
    --mode      dlc2lp \
    --trial-dir /data/Analysis/2024-01-15/ExpName/Trial_01 \
    --input     /data/Analysis/.../FaceCam_DLC_resnet50.csv \
    --output    /data/Analysis/.../Trial_01/pose-2d/FaceCam_lp.csv \
    --frame-dir-id "videos_frames/trial01_FaceCam"
```

Repeat per camera.  All output CSVs go into `Trial_Name/pose-2d/`.

---

### Step 7 — Build Lightning Pose Project  *(automated)*

```bash
python run_pipeline.py build-lp \
    --exp-dir    /data/Analysis/2024-01-15/ExpName \
    --config     /path/to/config.yml \
    --output-dir /data/LP_Projects/ExpName_lp
```

**Outputs:**
```
/data/LP_Projects/ExpName_lp/
├── video/                  ← all MP4s copied here
├── labeled_data/           ← all pose-2d/ CSVs copied here
└── config.yaml             ← auto-generated LP config
```

> Edit `config.yaml` to fill in `num_keypoints` and `keypoint_names` before training.

---

### Step 8 — Lightning Pose Training & Inference  *(manual)*

```bash
conda activate lightning_pose_env

litpose train --config /data/LP_Projects/ExpName_lp/config.yaml

litpose predict \
    --config     /data/LP_Projects/ExpName_lp/config.yaml \
    --video-dir  /data/LP_Projects/ExpName_lp/video/ \
    --output-dir /data/Analysis/LP_predictions/
```

---

### Step 9 — EKS Smoothing  *(manual)*

```bash
conda activate eks

python multicam_example.py \
    --config     eks_config.yaml \
    --input-dir  /data/Analysis/LP_predictions/ \
    --output-dir /data/Analysis/EKS_smoothed/
```

---

### Step 10 — Convert EKS → Anipose  *(automated)*

```bash
# Trial-based batch conversion (writes to pose-2d/):
python run_pipeline.py convert \
    --mode      eks2anipose \
    --trial-dir /data/Analysis/2024-01-15/ExpName/Trial_01 \
    --scorer    EKS
```

---

### Step 11 — Anipose 3D Triangulation  *(manual)*

```bash
conda activate anipose

anipose calibrate       # run once per rig setup change
anipose triangulate
anipose compute-angles  # optional
```

---

### Step 12 — Visualisation  *(automated)*

#### EKS diagnostic plot

```bash
python run_pipeline.py visualize \
    --mode    eks-plot \
    --eks-csv /data/Analysis/EKS_smoothed/Trial_01_SideCam_smoothed.csv \
    --raw-csv /data/Analysis/LP_predictions/Trial_01_SideCam.csv \
    --output  /data/Analysis/EKS_smoothed/Trial_01_eks_diagnostic.png \
    --bodyparts nose leftpaw rightpaw \
    --coords x y
```

#### Annotated overlay video

```bash
python run_pipeline.py visualize \
    --mode                overlay \
    --trial-dir           /data/Analysis/2024-01-15/ExpName/Trial_01 \
    --likelihood-threshold 0.6 \
    --dot-radius           6
```

---

## CLI Quick Reference

```
python run_pipeline.py batch-ingest  --src-root PATH --archive-root PATH --analysis-root PATH [--workers N] [--crf N] [--gop N]
python run_pipeline.py preflight     --trial-dir PATH --config PATH
python run_pipeline.py build-dlc     --analysis-root PATH --config PATH --ref-camera NAME
python run_pipeline.py build-lp      --exp-dir PATH --config PATH --output-dir PATH
python run_pipeline.py convert       --mode {dlc2lp|eks2anipose} [--trial-dir PATH | --input PATH --output PATH]
python run_pipeline.py visualize     --mode {eks-plot|overlay}   [--trial-dir PATH | --video PATH --csv PATH]

# Global flags (before subcommand):
python run_pipeline.py --log-level DEBUG batch-ingest ...
```

Run `python run_pipeline.py <subcommand> --help` for full flag documentation.

---

## Pipeline Stage Summary

| Step | Stage | Subcommand / Tool | Environment | Mode |
|---|---|---|---|---|
| 1 | Batch Ingest | `batch-ingest` | any | automated |
| 2 | Preflight Sync | `preflight` | any | automated |
| 3 | DLC Labelling (ref cam) | DLC GUI | `dlc` | **manual** |
| 4 | DLC Build (secondary cams) | `build-dlc` | `dlc` | automated |
| 5 | DLC Inference | `deeplabcut.analyze_videos` | `dlc` | **manual** |
| 6 | DLC → LP Conversion | `convert --mode dlc2lp` | any | automated |
| 7 | Build LP Project | `build-lp` | any | automated |
| 8 | LP Training & Inference | `litpose train/predict` | `lightning_pose_env` | **manual** |
| 9 | EKS Smoothing | `multicam_example.py` | `eks` | **manual** |
| 10 | EKS → Anipose Conversion | `convert --mode eks2anipose` | any | automated |
| 11 | Anipose Triangulation | `anipose triangulate` | `anipose` | **manual** |
| 12 | Visualisation | `visualize` | any | automated |

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | Wrong conda env | `pip install opencv-python` |
| `ffmpeg not found` | FFmpeg not on PATH | `conda install -c conda-forge ffmpeg` |
| `SyncError: temporal drift exceeds 2 ms` | Camera HW sync issue | Check camera trigger cable; inspect TSV timestamps |
| `SyncError: frame count mismatch` | Camera dropped frames | Verify camera acquisition software settings |
| `FileNotFoundError: config.yml not found` | Wrong --config path | Pass absolute path: `--config /abs/path/to/config.yml` |
| `FileNotFoundError: No DLC config.yaml for ref camera` | Ref project not created | Run DLC GUI to create + label the reference camera project first |
| `ValueError: No LP CSVs found in pose-2d/` | Conversion step skipped | Run `convert --mode dlc2lp` or `convert --mode eks2anipose` first |
| `ValueError: Expected 3-level MultiIndex` | Not a standard DLC CSV | Check the CSV has exactly 3 header rows |
| `RuntimeError: crop region exceeds frame size` | Crop coords wrong | Edit `DIRECT_CROP_COORDS` / `MIRROR_CROP_COORDS` in `modules/preprocess.py` |
| `tables` / PyTables read error | Missing HDF5 library | `pip install tables` |
