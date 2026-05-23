# Behavior Pipeline Multicam — Model Handout

**Multicam 3-D animal-behavior tracking pipeline.**  
A modular, configuration-driven CLI toolset that takes raw multi-camera AVI
recordings and carries them through every stage of a 3-D pose-estimation
workflow.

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
FFV1 MKV (archive) + H.264 MP4 (analysis)
  │
  ▼  preflight
Camera sync validated (≤ 2 ms drift)
  │
  ▼  build-dlc
DLC projects auto-scaffolded for secondary cameras
  │  (reference camera labelled manually in DLC GUI)
  ▼  [DLC inference — run manually in dlc env]
Per-camera 3-row-header pose CSVs
  │
  ▼  convert (dlc2lp)
Lightning Pose–format CSVs  →  pose-2d/
  │
  ▼  build-lp
Lightning Pose project directory scaffolded
  │  (LP training & inference — run in lightning_pose_env)
  ▼  [EKS smoothing — run manually in eks env]
Smoothed per-camera CSVs
  │
  ▼  convert (eks2anipose)
Anipose-compatible HDF5 files  →  pose-2d/
  │
  ▼  [Anipose 3-D triangulation — run manually in anipose env]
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
| `analysis_root/` containing MP4s and an existing ref-cam DLC project | New DLC project directories for every secondary camera |

- Reads `config.yml` for camera list and reference camera.
- Locates the existing reference-camera DLC `config.yaml` by scanning for `config.yaml` files whose parent directory name contains the reference camera name.
- Calls `deeplabcut.create_new_project(copy_videos=False)` for each secondary camera.
- Copies only **synchronized frames** (frames present in all views simultaneously) into each new project's `labeled-data/` tree.
- DLC is imported lazily — the module can be imported without DLC installed; the error is raised only when the function is called.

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
| `frame_index` | int | 0-based frame counter |
| `relative_time` | float | Seconds since trial start |
| `system_time` | float | Absolute wall-clock timestamp (Unix epoch, seconds) |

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
