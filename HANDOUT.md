# Behavior Pipeline Multicam — Model Handout

**Multicam 3-D animal-behavior tracking pipeline.**  
A modular, configuration-driven CLI toolset that takes raw multi-camera AVI
recordings and carries them through every stage of a 3-D pose-estimation
workflow.

---

## Current Run — Session State (2026-05-26)

### Actual Data Paths

| Role | Path |
|---|---|
| Raw AVIs | `conversion comparison/Test_Raw_Data_4Exp/2026-05-08/` |
| Converted MP4s (analysis root) | `conversion comparison/cfr_15_4exp_converted/2026-05-08/` |
| Conversion ledger + QC plot | `conversion comparison/cfr_15_4exp_converted/conversion_ledger.csv` |
| SideCam DLC project | `projects/SideCam_DLC-anzalks-2026-05-26/` |
| FaceCam DLC project | `projects/FaceCam_dlc-auto_builder-2026-05-26/` |
| FrontCam DLC project | `projects/FrontCam_dlc-auto_builder-2026-05-26/` |
| LP SideCam project | `projects/LP_SideCam/` |
| LP FaceCam project | `projects/LP_FaceCam/` |
| LP FrontCam project | `projects/LP_FrontCam/` |

### Step Checklist

| # | Step | Command / Action | Status |
|---|---|---|---|
| 1 | Batch ingest (AVI → MP4) | `batch-ingest` | ✅ Done — 12 files, SSIM 0.987–0.993, 0 frame mismatches |
| 2 | Preflight sync check | `preflight` | ✅ Done — all 4 trials PASS (≤ 2 ms, 3 cameras each) |
| 3 | Label SideCam in DLC GUI | `deeplabcut.label_frames` | ✅ Done — 10 frames, bodyparts: `left_paw`, `right_paw`, `head_bar` |
| 4 | Build secondary DLC projects | `build-dlc` | ✅ Done — FaceCam + FrontCam projects created, 10 synced frames each |
| 5 | Label FaceCam + FrontCam | `--step label-face` / `--step label-front` | ✅ Done — FaceCam + FrontCam labeled, 10 frames each |
| 6 | Build LP projects (all 3 cams) | `--step build-lp` | ✅ Done — LP_SideCam, LP_FaceCam, LP_FrontCam in `projects/` |
| 7 | Sync LP projects to HPC | `scp` (see [HPC LP Training](#hpc-lp-training)) | ✅ Done — LP project configs already carry HPC paths (`/home2020/home/inci/akannamk/multicam_tracking/…`); no scp needed |
| 8 | LP training + inference | `litpose train` on HPC | 🔄 In Progress — SideCam training initiated (status: TRAINING, epoch 0/50); FaceCam + FrontCam pending |

### Corrected Workflow (DLC = annotation only)

> **Important:** DLC is used **only for frame annotation** in this run.  
> There is **no** DLC `train_network` or `analyze_videos` step.  
> Lightning Pose trains directly from the 3-camera labeled frames.

```
SideCam labeled (10 frames, 3 bodyparts)  ✅ done
FaceCam labeled (same 10 time-points)     ✅ done
FrontCam labeled (same 10 time-points)    ✅ done
         ↓
Convert DLC label CSVs → LP format        ✅ done (handled by --step build-lp)
         ↓
Build LP projects  (--step build-lp)      ✅ done → projects/LP_{SideCam,FaceCam,FrontCam}/
         ↓
Sync to HPC + update paths (see HPC LP Training section)
         ↓
LP trains on labeled frames + full videos → LP inference
```

### Session Notes (2026-05-26 — HPC)

| Item | Detail |
|---|---|
| Platform | Now running on HPC Linux (`/home2020/home/inci/akannamk/multicam_tracking/`) — all LP project configs carry the correct HPC paths |
| LP backbone | Actual LP `config.yaml` files use `backbone: resnet50_animal_ap10k` (not plain `resnet50`); `config.yml` scaffold default remains `resnet50` |
| LP `max_epochs` | Current LP project configs: `max_epochs: 50` (quick-test run); `config.yml` scaffold default: `750` (production run) |
| LP SideCam training | `train_status.json` → `status: TRAINING`, `completed: 0 / 1`; `tb_logs/test/version_0/` created |
| LP FaceCam / FrontCam | Training not yet started; `outputs/` directory absent |
| `config.yml` CRF change | Default changed from CRF 15 → CRF 10 after conversion QC; the existing converted MP4s (`cfr_15_4exp_converted/`) were encoded at CRF 15 and remain valid |

### Bugs Fixed During This Session

| File | Bug | Fix |
|---|---|---|
| `pipeline/preflight.py` | `system_time` column in timestamp files is `DD-MM-YYYY;HH:MM:SS.SSSS` (not Unix epoch float) — pandas cast to float64 failed | Added `_dt_to_epoch()` converter; `_parse_tsv` now auto-detects string vs float system_time |
| `pipeline/dlc_builder.py` — `auto_build_dlc` | Collected **all 4** `FaceCam.mp4` files (same filename); DLC's `create_new_project` aborted on the 2nd symlink clash | Reads ref DLC `config.yaml` → resolves video symlink → uses only the secondary camera video **in the same trial directory** |
| `pipeline/dlc_builder.py` — `auto_build_dlc` | Frame-sync matched by trial name = `"SideCam"` → never matched any secondary camera MP4 path → no frames copied | Replaced sync logic: extract frames directly from secondary video using `cv2` at **exact frame numbers** matching the reference `labeled-data/img*.png` filenames |
| `pipeline/dlc_builder.py` — `auto_build_dlc` | Secondary DLC projects had default `bodypart1/2/3/objectA` bodyparts | Auto-patched secondary project `config.yaml` with bodyparts + skeleton from the reference DLC project |

### Known Issues & Fixes

| Issue | Detail | Status |
|---|---|---|
| napari GUI exits immediately (macOS) | `deeplabcut.label_frames` creates `napari.Viewer` but does **not** call `napari.run()`, so the window vanishes before the event loop starts | **Fixed** — `scripts/run_e2e_test.py` calls `napari.run()` after `label_frames()`; always use the script |
| PySide6 / Qt SIGABRT on exit (macOS) | After napari closes, Python’s atexit triggers Qt cleanup which crashes with `QThread::~QThread()` still running | **Fixed** — `os._exit(0)` called after `napari.run()` returns, bypassing atexit; labeled data is already saved before the window closes |
| DLC `video_sets` `?`-key YAML format | DLC 3.0 writes `video_sets` using YAML explicit-key (`?`) syntax; PyYAML reads the crop value as a plain string, causing `label_frames` to crash | **Fixed** — `dlc_builder.py` normalises `video_sets` values from string to dict after loading config |
| DLC CSV 3-level row index | `CollectedData_*.csv` has a 3-column row MultiIndex (`labeled-data`, `SideCam`, `img.png`); reading with `index_col=0` gives `labeled-data` for every row, so the `.endswith(”.png”)` filter matched nothing | **Fixed** — `format_utils._read_dlc_csv` now uses `index_col=[0,1,2]`; index flattened to path string for LP |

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
  archive_crf:     10   # H.264 quality (0=lossless, 51=worst; 10=high quality, ~45% smaller than MJPEG)
  archive_gop:      1   # All-keyframe — every frame independently seekable (required for DLC)
  archive_pix_fmt: gray # 8-bit grayscale; matches B&W MJPEG source
  workers: 3            # Parallel FFmpeg threads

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

---

## HPC LP Training

> **Current status (2026-05-26):** The pipeline is now running **directly on HPC** (`/home2020/home/inci/akannamk/multicam_tracking/`).  
> The LP project `config.yaml` files already carry the correct HPC-absolute paths.  
> **Steps 1 and 2 below are complete.** Proceed to [Step 3 — Train](#3--train-on-hpc).

The LP projects in `projects/LP_*/` were built on your Mac and contain **absolute macOS paths**.
Before training on HPC you need to: (1) copy the project directories, (2) copy or locate the videos, and (3) rewrite the paths in the LP config files.

---

### 1 — scp LP Projects to HPC ✅ Done

Run from the **repo root on your Mac**. Fill in your actual HPC values:

```bash
# ── Set once ──────────────────────────────────────────────────────────
HPC_USER=anzalks
HPC_HOST=your-hpc.domain.edu          # e.g. hpc.uni.edu
HPC_REPO=/path/to/Behavior_Pipeline_Multicam   # repo root on HPC

# ── Sync the three LP project trees (configs + labeled frames + CSVs) ──
scp -r projects/LP_SideCam/  "$HPC_USER@$HPC_HOST:$HPC_REPO/projects/LP_SideCam/"
scp -r projects/LP_FaceCam/  "$HPC_USER@$HPC_HOST:$HPC_REPO/projects/LP_FaceCam/"
scp -r projects/LP_FrontCam/ "$HPC_USER@$HPC_HOST:$HPC_REPO/projects/LP_FrontCam/"
```

> **Videos**: the `projects/LP_*/videos/` folders contain **symlinks** to the MP4s.
> The symlinks will not work on HPC.  Copy the actual videos:

```bash
VID_DIR="conversion comparison/cfr_15_4exp_converted/2026-05-08/experiment_1/09-35-24"

scp "$VID_DIR/SideCam.mp4"  "$HPC_USER@$HPC_HOST:$HPC_REPO/projects/LP_SideCam/videos/SideCam.mp4"
scp "$VID_DIR/FaceCam.mp4"  "$HPC_USER@$HPC_HOST:$HPC_REPO/projects/LP_FaceCam/videos/FaceCam.mp4"
scp "$VID_DIR/FrontCam.mp4" "$HPC_USER@$HPC_HOST:$HPC_REPO/projects/LP_FrontCam/videos/FrontCam.mp4"
```

> **If the MP4s are already on HPC** (e.g. on a shared filesystem), skip the video scp.
> Instead, after logging into HPC, create symlinks:
> ```bash
> ln -sf /hpc/path/to/SideCam.mp4  $HPC_REPO/projects/LP_SideCam/videos/SideCam.mp4
> ln -sf /hpc/path/to/FaceCam.mp4  $HPC_REPO/projects/LP_FaceCam/videos/FaceCam.mp4
> ln -sf /hpc/path/to/FrontCam.mp4 $HPC_REPO/projects/LP_FrontCam/videos/FrontCam.mp4
> ```

---

### 2 — Fix Absolute Paths in LP Configs on HPC ✅ Done

> All three `config.yaml` files already contain the correct HPC path  
> (`/home2020/home/inci/akannamk/multicam_tracking/…`). No action needed.

~~The three `config.yaml` files contain `data_dir` / `video_dir` / `test_videos_directory`
set to the macOS path `/Users/anzalks/Documents/Behavior_Pipeline_Multicam/...`.~~

```bash
ssh "$HPC_USER@$HPC_HOST"
cd "$HPC_REPO"

LOCAL="/Users/anzalks/Documents/Behavior_Pipeline_Multicam"
HPC="$HPC_REPO"    # must be the absolute path on HPC, e.g. /home/anzalks/Behavior_Pipeline_Multicam

for cfg in projects/LP_SideCam/config.yaml \
           projects/LP_FaceCam/config.yaml \
           projects/LP_FrontCam/config.yaml; do
    sed -i "s|$LOCAL|$HPC|g" "$cfg"
    echo "Updated $cfg"
done
```

Verify one config looks correct:

```bash
grep -E 'data_dir|video_dir' projects/LP_SideCam/config.yaml
```

Expected output (all paths should start with your HPC root):
```
data_dir: /home/anzalks/Behavior_Pipeline_Multicam/projects/LP_SideCam
video_dir: /home/anzalks/Behavior_Pipeline_Multicam/projects/LP_SideCam/videos
```

---

### 3 — Train on HPC

```bash
conda activate lp

litpose train projects/LP_SideCam/config.yaml
litpose train projects/LP_FaceCam/config.yaml
litpose train projects/LP_FrontCam/config.yaml
```

Checkpoints and training logs land in `projects/LP_*/outputs/` (Lightning Pose default).
Training time per camera: ~20–40 min on a single GPU with 10 labeled frames and
`max_epochs: 50` (current config). Increase `max_epochs` to 500–750 for a real run.

---

### 4 — Predict on Full Videos (after training)

```bash
# litpose predict reads the checkpoint path from the outputs/ directory automatically
litpose eval-model \
    --config    projects/LP_SideCam/config.yaml \
    --video-dir projects/LP_SideCam/videos/

litpose eval-model \
    --config    projects/LP_FaceCam/config.yaml \
    --video-dir projects/LP_FaceCam/videos/

litpose eval-model \
    --config    projects/LP_FrontCam/config.yaml \
    --video-dir projects/LP_FrontCam/videos/
```

Prediction CSVs land in `projects/LP_*/videos/` alongside the input MP4s.
