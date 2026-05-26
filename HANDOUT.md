# Behavior Pipeline Multicam — Model Handout

**Multicam 3-D animal-behavior tracking pipeline.**  
A modular, configuration-driven CLI toolset that takes raw multi-camera AVI
recordings and carries them through every stage of a 3-D pose-estimation
workflow.

---

## Current Run — Session State (2026-05-26, Linux machine)

> **Previous session** was on macOS; DLC projects were at `/Users/anzalks/Documents/…`.  
> **This session** starts fresh on Linux (`hpc-glogin`). All DLC/LP projects now live
> inside the repo root at `projects/` (git-ignored via `.gitignore`).

### Machine & Environment

| Item | Value |
|---|---|
| Host | `hpc-glogin` (Linux) |
| Repo root | `/home2020/home/inci/akannamk/multicam_tracking/` |
| DLC env | `DEEPLABCUT` (DLC 3.0.0rc13) |
| LP env | `lp` (Lightning Pose 2.1.1) |
| GitHub remote | `https://github.com/anzalks/Behavior_Pipeline_Multicam` |

### Actual Data Paths

| Role | Path |
|---|---|
| Raw AVIs | `conversion comparison/Test_Raw_Data_4Exp/2026-05-08/` |
| Converted MP4s (analysis root) | `conversion comparison/cfr_15_4exp_converted/2026-05-08/` |
| Conversion ledger | `conversion comparison/cfr_15_4exp_converted/conversion_ledger.csv` |
| SideCam DLC project | `projects/SideCam_DLC/` ← **to be created this session** |
| FaceCam DLC project | `projects/FaceCam_DLC/` ← auto-built by `build-dlc` |
| FrontCam DLC project | `projects/FrontCam_DLC/` ← auto-built by `build-dlc` |
| LP project | `projects/LP_project/` ← scaffolded by `build-lp` |

### Step Checklist

| # | Step | Command / Action | Status |
|---|---|---|---|
| 1 | Batch ingest (AVI → MP4) | `batch-ingest` | ✅ Done — 12 files, SSIM 0.987–0.993, 0 frame mismatches |
| 2 | Preflight sync check | `preflight` | ✅ Done — all 4 trials PASS (≤ 2 ms, 3 cameras each) |
| 3 | Create SideCam DLC project | `deeplabcut.create_new_project` (see commands below) | ⬜ **Start here** |
| 4 | Label SideCam frames | `deeplabcut.label_frames` | ⬜ Pending |
| 5 | Build secondary DLC projects | `python run_pipeline.py build-dlc …` | ⬜ Pending |
| 6 | Label FaceCam + FrontCam | `deeplabcut.label_frames` | ⬜ Pending |
| 7 | Convert DLC labels → LP format | `python run_pipeline.py convert --mode dlc2lp …` | ⬜ Pending |
| 8 | Build LP project | `python run_pipeline.py build-lp …` | ⬜ Pending |
| 9 | LP training + inference | `lp` env — `litpose train` | ⬜ Pending |

### Bodyparts (3-point quick test)

```
left_paw
right_paw
head_bar
```

### Corrected Workflow (DLC = annotation only)

> **Important:** DLC is used **only for frame annotation** in this run.  
> There is **no** DLC `train_network` or `analyze_videos` step.  
> Lightning Pose trains directly from the 3-camera labeled frames.

```
Create SideCam DLC project  →  projects/SideCam_DLC/
         ↓
Label SideCam (10 frames, 3 bodyparts: left_paw, right_paw, head_bar)
         ↓
build-dlc → auto-scaffold projects/FaceCam_DLC/ + projects/FrontCam_DLC/
             (same 10 time-point frames extracted via cv2)
         ↓
Label FaceCam + FrontCam using DLC GUI
         ↓
convert --mode dlc2lp  (one CSV per camera)
         ↓
build-lp  →  projects/LP_project/
         ↓
LP trains on labeled frames + full videos → LP inference
```

### Step 3 — Create SideCam DLC project (run in `DEEPLABCUT` env)

```python
# conda activate DEEPLABCUT
# python  (or ipython)

import deeplabcut, os

REPO = "/home2020/home/inci/akannamk/multicam_tracking"
VIDEO = f"{REPO}/conversion comparison/cfr_15_4exp_converted/2026-05-08/experiment_1/09-35-24/SideCam.mp4"
PROJECT_DIR = f"{REPO}/projects"

config_path = deeplabcut.create_new_project(
    project   = "SideCam_DLC",
    experimenter = "anzalks",
    videos    = [VIDEO],
    working_directory = PROJECT_DIR,
    copy_videos = False,
)
print("Config:", config_path)
```

Then edit `projects/SideCam_DLC-anzalks-<DATE>/config.yaml`:
- Set `bodyparts` to `[left_paw, right_paw, head_bar]`
- Set `skeleton` as desired (or leave empty for quick test)
- Set `numframes2pick: 10`

```python
# Extract frames
deeplabcut.extract_frames(config_path, mode='automatic', algo='uniform', userfeedback=False)

# Open labeling GUI (napari-based in DLC 3.x)
deeplabcut.label_frames(config_path)
```

### Step 5 — Build secondary DLC projects

```bash
conda activate DEEPLABCUT
python run_pipeline.py build-dlc \
    --input   "conversion comparison/cfr_15_4exp_converted" \
    --config  config.yml \
    --ref-dlc projects/SideCam_DLC-anzalks-<DATE>/config.yaml
```

### Step 7 — Convert DLC labels → LP format

```bash
# Run once per camera after labeling is complete
python run_pipeline.py convert --mode dlc2lp \
    --input  "projects/SideCam_DLC-anzalks-<DATE>/labeled-data/CollectedData_anzalks.csv" \
    --output "projects/LP_project/pose-2d/SideCam_lp.csv" \
    --frame-dir-id "SideCam"

python run_pipeline.py convert --mode dlc2lp \
    --input  "projects/FaceCam_DLC-anzalks-<DATE>/labeled-data/CollectedData_anzalks.csv" \
    --output "projects/LP_project/pose-2d/FaceCam_lp.csv" \
    --frame-dir-id "FaceCam"

python run_pipeline.py convert --mode dlc2lp \
    --input  "projects/FrontCam_DLC-anzalks-<DATE>/labeled-data/CollectedData_anzalks.csv" \
    --output "projects/LP_project/pose-2d/FrontCam_lp.csv" \
    --frame-dir-id "FrontCam"
```

### Step 8 — Build LP project

```bash
python run_pipeline.py build-lp \
    --input  "conversion comparison/cfr_15_4exp_converted/2026-05-08/experiment_1" \
    --output "projects/LP_project" \
    --config  config.yml
```

### Bugs Fixed (previous session, still applies)

| File | Bug | Fix |
|---|---|---|
| `pipeline/preflight.py` | `system_time` column is `DD-MM-YYYY;HH:MM:SS.SSSS` string — pandas cast to float64 failed | Added `_dt_to_epoch()` converter; `_parse_tsv` auto-detects string vs float |
| `pipeline/dlc_builder.py` | Collected all 4 `FaceCam.mp4` files (same filename); DLC aborted on 2nd symlink clash | Reads ref DLC config.yaml → resolves video symlink → uses only the secondary cam video in the same trial dir |
| `pipeline/dlc_builder.py` | Frame-sync matched by trial name = `"SideCam"` → never matched secondary MP4 path | Replaced with cv2 direct frame extraction at exact frame numbers from ref `labeled-data/img*.png` filenames |
| `pipeline/dlc_builder.py` | Secondary DLC projects had default `bodypart1/2/3/objectA` bodyparts | Auto-patches secondary `config.yaml` with bodyparts + skeleton from ref project |

### Known Issues

| Issue | Detail | Workaround |
|---|---|---|
| napari crash on macOS | DLC 3.0.0rc13 + napari 0.6.6 + PySide6 6.11.1 crash on macOS | **Not an issue on Linux** — test with `deeplabcut.label_frames` directly |
| `DEEPLABCUT` env name | Actual env is named `DEEPLABCUT` (uppercase), not `dlc` | Use `conda activate DEEPLABCUT`; `run_in_env("DEEPLABCUT", …)` in scripts |
| `lp` env name | Actual LP env is named `lp`, not `lightning_pose_env` | Use `conda activate lp` |

---

## Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [Repository Layout](#repository-layout)
3. [Pipeline Stages & Data Flow](#pipeline-stages--data-flow)
4. [Module Reference](#module-reference)
5. [Configuration (`config.yml`)](#configuration-configyml)
6. [Data Conventions](#data-conventions)
7. [CLI Quick Reference](#cli-quick-reference)
8. [Conda Environments](#conda-environments)
9. [Key Design Decisions](#key-design-decisions)

---

## Pipeline Overview

```
Raw AVIs
  │
  ▼  batch-ingest
H.264 MP4 (analysis copy)  +  conversion_ledger.csv  +  quality_analysis_plot.png
  │
  ▼  preflight
Camera sync validated (≤ 2 ms drift, equal frame counts)
  │
  ▼  [DLC GUI — deeplabcut env]  ← annotation only, no DLC training
Label reference camera (SideCam) — 3 bodyparts, ~10 frames
  │
  ▼  build-dlc
DLC projects auto-scaffolded for secondary cameras (FaceCam, FrontCam)
Same frame numbers extracted from each secondary video via cv2
  │
  ▼  [DLC GUI — deeplabcut env]
Label secondary cameras using same time-point frames
  │
  ▼  convert (dlc2lp)  ← converts DLC annotation CSVs, NOT inference output
Lightning Pose–format CSVs (one per camera)  →  pose-2d/
  │
  ▼  build-lp
Lightning Pose project directory scaffolded
  │
  ▼  [LP training & inference — lightningpose env]
Per-camera LP predictions
  │
  ▼  [EKS smoothing — eks env]  (optional)
Temporally smoothed per-camera CSVs
  │
  ▼  convert (eks2anipose)  (optional)
Anipose-compatible HDF5 files  →  pose-2d/
  │
  ▼  [Anipose 3-D triangulation — anipose env]  (optional)
3-D joint coordinates
  │
  ▼  visualize
EKS diagnostic plots + labeled overlay videos
```

---

## Repository Layout

```
Behavior_Pipeline_Multicam/
├── config.yml              ← Pipeline config (cameras, tolerances) — git-tracked
├── README.md               ← Full usage guide with copy-pasteable CLI examples
├── HANDOUT.md              ← This file
├── run_pipeline.py         ← Single CLI entry point (all subcommands)
├── pipeline/               ← Python package (all processing modules)
│   ├── __init__.py         ← Exports all 7 modules
│   ├── batch_convert.py    ← AVI → MKV (archive) + MP4 (analysis)
│   ├── preflight.py        ← Camera sync validator (≤ 2 ms drift)
│   ├── dlc_builder.py      ← DLC project auto-builder (secondary cams)
│   ├── lp_builder.py       ← Lightning Pose project scaffolder
│   ├── preprocess.py       ← Video standardize / concatenate / crop-mirror
│   ├── format_utils.py     ← DLC→LP CSV, EKS→Anipose H5
│   └── postprocess.py      ← EKS plots, label-overlay videos
└── docs/
    ├── environments.md          ← Conda environment setup guide
    └── batch_conversion_guide.md
```

**All data lives outside the repository.**  
Every path is supplied as a CLI argument at runtime — nothing is hardcoded.

---

## Pipeline Stages & Data Flow

### Stage 1 — Batch Ingest (`batch-ingest`)

| Input | Output |
|---|---|
| `<input_root>/YYYY-MM-DD/Exp/Trial/*.avi` | `<output_root>/archive/…/*.mkv` (FFV1 lossless) |
| | `<output_root>/analysis/…/*.mp4` (H.264 CRF 15) |
| | `<output_root>/archive/conversion_ledger.csv` |

- Parallel conversion using a `ThreadPoolExecutor` (configurable workers).
- Each AVI goes through **two FFmpeg stages**: MJPEG → FFV1 MKV, then FFV1 → H.264 MP4.
- Auxiliary `.txt` / `.mat` files are copied verbatim into both trees.
- Frame counts, SSIM scores, and file sizes are logged to a crash-safe CSV ledger.
- Date folders not matching `YYYY-MM-DD` are skipped with a warning.

---

### Stage 2 — Preflight Sync (`preflight`)

| Input | Output |
|---|---|
| A single Trial directory with `{Camera}-relative times.txt` files | Pass/fail log; raises `SyncError` on failure |

- Reads `config.yml` for camera names and reference camera.
- Asserts **equal frame counts** across all cameras.
- Asserts **temporal drift ≤ 2 ms** (configurable in `config.yml`) at every frame by comparing each camera's `system_time` column to the reference camera.

---

### Stage 3 — Build DLC (`build-dlc`)

| Input | Output |
|---|---|
| Any root containing the ref-cam DLC project + secondary camera MP4s | New DLC project directories for every secondary camera |

- Reads `config.yml` for camera list and reference camera.
- Locates the existing reference-camera DLC `config.yaml` by scanning for `config.yaml` files whose parent directory name contains the reference camera name.
- Reads the ref DLC project's `config.yaml` → resolves the video symlink → finds the **exact trial directory** on disk.
- Finds each secondary camera's `.mp4` in **that same trial directory** (no filename collisions).
- Calls `deeplabcut.create_new_project(copy_videos=False)` with exactly one video per secondary camera.
- Extracts frames from the secondary video at the **exact frame numbers** matching `labeled-data/img*.png` filenames in the reference project, using `cv2.VideoCapture` seeking.
- Auto-patches the new project's `config.yaml` with the same `bodyparts` and `skeleton` as the reference project.
- DLC is imported lazily — the module can be imported without DLC installed.

---

### Stage 4 — Convert DLC → LP (`convert --mode dlc2lp`)

| Input | Output |
|---|---|
| DLC output CSV (3-row MultiIndex header) | LP-format CSV with flat `<bodypart>_<coord>` columns + `image_id` column |

- Reshapes the `(scorer, bodyparts, coords)` MultiIndex into LP-expected `nose_x`, `nose_y`, `nose_likelihood` column names.
- Constructs `image_id` paths as `{frame_dir_id}/img{n:05d}.png`.
- Raises `DataIntegrityError` if the 3-row header has been corrupted (e.g. by Excel round-tripping).

---

### Stage 5 — Build LP (`build-lp`)

| Input | Output |
|---|---|
| `experiment_dir/` with MP4s and `pose-2d/*.csv` files | A standalone LP project: `video/`, `labeled_data/`, `config.yaml` |

- Collects all camera-matching MP4s and LP CSVs from the experiment tree.
- Generates a `config.yaml` with per-camera video/labeled-data paths, training splits, backbone (`resnet50`), and image dimensions (256 × 256).
- Fields `num_keypoints` and `keypoint_names` are left as placeholders for the user to fill after inspecting the DLC label config.

---

### Stage 6 — Convert EKS → Anipose (`convert --mode eks2anipose`)

| Input | Output |
|---|---|
| EKS output CSV (flat `<bodypart>_<coord>` columns) | Anipose-compatible HDF5 at `pose-2d/*.h5` |

- Reconstructs a `(scorer, bodyparts, coords)` MultiIndex column structure.
- Writes with `df.to_hdf(..., key="df_with_missing")` — the same HDF5 key DLC uses so Anipose reads it without modification.
- Trial-dir batch mode: `process_trial_eks2anipose` aligns all EKS CSVs to a common row count first (`align_csv_dimensions`) to prevent frame-count mismatches from crashing Anipose.

---

### Stage 7 — Visualize (`visualize`)

Two modes:

**`eks-plot`** — diagnostic figure comparing raw model coordinates vs. EKS-smoothed trajectories.  
- One subplot per body-part × coordinate combination.  
- Raw traces overlaid as semi-transparent lines; smoothed traces as solid lines.  
- Saved to PNG/PDF/SVG.

**`overlay`** — renders body-part dot overlays onto video frames.  
- Pure OpenCV frame loop — no full-clip memory loading (safe for 200+ FPS recordings).  
- Applies a likelihood threshold to hide low-confidence keypoints.  
- Trial-dir mode writes labeled videos to `videos-labeled/` subdirectory.

---

## Module Reference

| Module | Public API | Key Dependency |
|---|---|---|
| `batch_convert` | `run_batch_ingestion(source_root, archive_root, analysis_root, max_workers, crf, gop)` | `ffmpeg`, `ffprobe` (subprocess) |
| `preflight` | `verify_trial_sync(trial_dir, config_path)` → raises `SyncError` | `pandas`, `pyyaml` |
| `dlc_builder` | `auto_build_dlc(analysis_root, config_path, ref_camera)` | `deeplabcut` (lazy import) |
| `lp_builder` | `auto_build_lp(experiment_dir, config_path, output_lp_dir)` | `pyyaml`, `shutil` |
| `preprocess` | `standardize_video()`, `concatenate_videos()`, `crop_mirror()` | `ffmpeg-python`, `opencv-python` |
| `format_utils` | `dlc_to_lp_csv()`, `eks_to_anipose_h5()`, `process_trial_eks2anipose()`, `align_csv_dimensions()` | `pandas`, `numpy`, `tables` |
| `postprocess` | `plot_eks_smoothing()`, `overlay_labels()`, `process_trial_overlays()` | `matplotlib`, `opencv-python`, `pandas` |

### Notable Design Patterns

- **Lazy heavy imports**: `cv2`, `ffmpeg`, `deeplabcut`, `matplotlib` are imported
  inside functions, not at module level. The package can be imported in any conda
  environment without those libraries installed.
- **Path safety**: every `--input` / `--output` CLI argument is resolved with
  `pathlib.Path.resolve()` immediately — no relative-path ambiguity.
- **No hardcoded data paths**: all paths are CLI-injected; `config.yml` contains
  only structural config (camera names, tolerances, codec settings).

---

## Configuration (`config.yml`)

```yaml
cameras:
  - FaceCam
  - FrontCam
  - SideCam

reference_camera: SideCam     # DLC project labelled manually for this camera first

sync:
  tolerance_seconds: 0.002    # 2 ms max temporal drift — raise only if hardware jitter exceeds this

conversion:
  crf: 15                     # H.264 quality (0 = lossless, 51 = worst; 15 = visually lossless)
  gop: 30                     # Keyframe interval in frames — enables exact seeking in DLC
  workers: 3                  # Parallel FFmpeg threads

lightning_pose:
  image_height: 256
  image_width:  256
  backbone:     resnet50
  max_epochs:   750
```

Edit only `config.yml`; all other config is injected at runtime via CLI flags.

---

## Data Conventions

### Source directory layout

```
<input_root>/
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

Date folders **must** match `YYYY-MM-DD`; others are skipped with a warning.

### Timestamp TSV format (`{CameraName}-relative times.txt`)

Headerless, whitespace-delimited, three columns:

| Column | Type | Description |
|---|---|---|
| `frame_index` | int | 1-based frame counter |
| `relative_time` | float | Milliseconds since trial start |
| `system_time` | string **or** float | Wall-clock timestamp — either `DD-MM-YYYY;HH:MM:SS.SSSS` string **or** Unix epoch float. `preflight.py` auto-detects both formats. |

**Example (actual format observed in this dataset):**
```
1    0.000   08-05-2026;09:35:26.3120
2    4.346   08-05-2026;09:35:26.3160
```

### Output directory layout (after `batch-ingest`)

```
<output_root>/
├── archive/
│   ├── YYYY-MM-DD/Exp/Trial/
│   │   ├── FaceCam.mkv          ← FFV1 lossless master
│   │   ├── *.mat / *.txt        ← copied verbatim
│   └── conversion_ledger.csv    ← per-file audit log
└── analysis/
    └── YYYY-MM-DD/Exp/Trial/
        ├── FaceCam.mp4          ← H.264 working copy
        └── *.mat / *.txt
```

### Conversion ledger columns

`Source_AVI`, `Archive_MKV`, `Analysis_MP4`, `Camera_Name`, `AVI_Frames`,
`MKV_Frames`, `MP4_Frames`, `Post_Conversion_Mismatch`, `Trial_Cam_Mismatch`,
`SSIM_Score_AVI_vs_MP4`, `AVI_Size_MB`, `MKV_Size_MB`, `MP4_Size_MB`,
`Total_Process_Time_Seconds`, `CRF_Used`

---

## CLI Quick Reference

All commands run from the repo root (`where run_pipeline.py` lives).

```bash
# 1. Batch ingest: raw AVIs → archive MKVs + analysis MP4s
python run_pipeline.py batch-ingest \
    --input  /data/RawRecordings \
    --output /data/Processed

# 2. Preflight sync check on a single trial directory
python run_pipeline.py preflight \
    --input  /data/Processed/archive/2024-01-15/ExpName/Trial_01 \
    --config config.yml

# 3. Auto-build DLC projects for secondary cameras
python run_pipeline.py build-dlc \
    --input      /data/Processed/analysis \
    --config     config.yml \
    --ref-camera SideCam

# 4a. Convert a single DLC CSV to LP format
python run_pipeline.py convert --mode dlc2lp \
    --input         pose_SideCam.csv \
    --output        pose-2d/SideCam_lp.csv \
    --frame-dir-id  videos_frames/session01_SideCam

# 4b. Convert all EKS CSVs in a trial directory to Anipose H5
python run_pipeline.py convert --mode eks2anipose \
    --input  /data/Processed/analysis/2024-01-15/ExpName/Trial_01 \
    --scorer EKS

# 5. Scaffold a Lightning Pose project
python run_pipeline.py build-lp \
    --input  /data/Processed/analysis/2024-01-15/ExpName \
    --output /data/LP_Projects/ExpName_LP \
    --config config.yml

# 6a. Preprocess — standardize resolution
python run_pipeline.py preprocess --mode standardize \
    --input /data/raw.mp4 --output /data/std.mp4 \
    --width 720 --height 540

# 6b. Preprocess — concatenate videos
python run_pipeline.py preprocess --mode concatenate \
    --inputs clip1.mp4 clip2.mp4 --output merged.mp4

# 6c. Preprocess — split direct + mirror views
python run_pipeline.py preprocess --mode crop-mirror \
    --input combined.mp4 \
    --output-direct direct.mp4 --output-mirror mirror.mp4 \
    --flip-mirror

# 7a. Visualize — EKS diagnostic plot
python run_pipeline.py visualize --mode eks-plot \
    --input  eks_output.csv \
    --output smoothing_plot.png \
    --raw-csv raw_predictions.csv \
    --bodyparts nose left_ear --coords x y

# 7b. Visualize — label overlay video (trial-dir batch)
python run_pipeline.py visualize --mode overlay \
    --input /data/Processed/analysis/2024-01-15/ExpName/Trial_01
```

Global flag: `--log-level DEBUG|INFO|WARNING|ERROR` (default: `INFO`).

---

## Conda Environments

Four isolated environments are required due to conflicting CUDA / PyTorch / NumPy dependencies:

| Env name | Tool | Used for |
|---|---|---|
| `dlc` | DeepLabCut | Frame labelling, DLC training, DLC inference |
| `lightning_pose_env` | Lightning Pose | LP training, LP inference |
| `eks` | Ensemble Kalman Smoother | Temporal smoothing / fusion of per-camera predictions |
| `anipose` | Anipose | Camera calibration, 3-D triangulation |

`run_pipeline.py` itself runs in any of these environments (heavy libraries are imported lazily).  
Use `run_in_env("dlc", "python ...")` in scripts, or `conda activate <env>` interactively.

See [docs/environments.md](docs/environments.md) for full installation commands.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Two-stage AVI → MKV → MP4 | FFV1 MKV is the archival master (bit-perfect); H.264 MP4 is the working copy optimised for DLC frame seeking (GOP = 30). |
| 2 ms sync tolerance | Matches sub-millisecond hardware trigger jitter; configurable upward if hardware has known higher jitter. |
| `copy_videos=False` in DLC project creation | Videos stay in `analysis/`; DLC projects only hold config and label data, keeping disk usage predictable. |
| `align_csv_dimensions` before EKS → H5 | Dropped frames or encoding glitches can cause per-camera CSVs to differ by a few rows; trimming to the minimum row count prevents Anipose from crashing. |
| `DataIntegrityError` on corrupted DLC CSVs | Excel flattens the 3-row MultiIndex into one row; the explicit exception and message direct the user to re-export from DLC rather than silently producing wrong data. |
| No moviepy in overlay generation | moviepy loads entire clips into memory; the OpenCV frame loop is safe for high-FPS (200+) recordings of arbitrary length. |
| `imageio-ffmpeg` fallback in FFmpeg discovery | Many DLC / Anipose conda environments ship a bundled FFmpeg via `imageio-ffmpeg`; the fallback means the pipeline works even without a system-level FFmpeg install. |
