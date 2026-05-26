# Behavior Pipeline Multicam — Model Handout

**Multicam 3-D animal-behavior tracking pipeline.**
A modular, configuration-driven CLI toolset that takes raw multi-camera AVI
recordings and carries them through every stage of a 3-D pose-estimation workflow.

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
| Calibration AVIs | `Calibration/calibration/<HH-MM-SS>/` (4 sessions) |

---

### Step Checklist

| # | Step | Command / Action | Status |
|---|---|---|---|
| 1 | Batch ingest (AVI → MP4) | `batch-ingest` | ✅ Done — 12 files, SSIM 0.987–0.993, 0 frame mismatches |
| 2 | Preflight sync check | `preflight` | ✅ Done — all 4 trials PASS (≤ 2 ms, 3 cameras each) |
| 3 | Label SideCam in DLC GUI | `deeplabcut.label_frames` | ✅ Done — 10 frames, bodyparts: `left_paw`, `right_paw`, `head_bar` |
| 4 | Build secondary DLC projects | `build-dlc` | ✅ Done — FaceCam + FrontCam projects created, 10 synced frames each |
| 5 | Label FaceCam + FrontCam | `--step label-face` / `--step label-front` | ✅ Done — FaceCam + FrontCam labeled, 10 frames each |
| 6 | Build LP projects (all 3 cams) | `--step build-lp` | ✅ Done — LP_SideCam, LP_FaceCam, LP_FrontCam in `projects/` |
| 7 | Sync LP projects to HPC | n/a — already on HPC | ✅ Done — configs carry correct HPC paths |
| 8 | LP training (all 3 cams) | `litpose train` | ✅ Done — all 3 COMPLETED 50/50 epochs |
| 9 | LP inference (full video) | `litpose eval-model` / `--step predict` | ✅ Done — `video_preds/<Cam>.csv` written for all 3 cams |
| 10 | LP marker overlay videos | `--step overlay` | ✅ Done — `<Cam>_labeled.mp4` for all 3 cams |
| 11 | EKS smoothing | `--step eks` (native, lp env) | ✅ Done — `<Cam>_eks.csv` for all 3 cams |
| 12 | EKS diagnostic plots | `--step eks-plot` | ✅ Done — `<Cam>_eks_plot.png` for all 3 cams (open in VS Code) |
| 13 | EKS overlay videos | `--step eks-overlay` | ✅ Done — `<Cam>_eks_labeled.mp4` for all 3 cams |
| 14 | EKS → Anipose HDF5 | `--step eks2anipose` | ❌ Pending |
| 15 | Anipose camera calibration | `--step calibrate` | ❌ Pending — needs `config.toml` in `Calibration/calibration/` |
| 16 | Anipose 3D triangulation | `--step triangulate` | ❌ Pending (depends on 14 + 15) |

**13 of 16 steps complete — 81%.**

---

### Corrected Workflow (DLC = annotation only)

> **Important:** DLC is used **only for frame annotation** in this run.
> There is **no** DLC `train_network` or `analyze_videos` step.
> Lightning Pose trains directly from the 3-camera labeled frames.

```
SideCam labeled (10 frames, 3 bodyparts)   ✅
FaceCam labeled (same 10 time-points)      ✅
FrontCam labeled (same 10 time-points)     ✅
         ↓
Convert DLC label CSVs → LP format         ✅  (--step build-lp)
         ↓
Build LP projects                           ✅  → projects/LP_{SideCam,FaceCam,FrontCam}/
         ↓
LP training (50 epochs, smoke test)        ✅  → outputs/train_status.json: COMPLETED
         ↓
LP inference → video_preds/<Cam>.csv       ✅
         ↓
Overlay LP markers → <Cam>_labeled.mp4    ✅
         ↓
EKS smoothing → <Cam>_eks.csv             ✅  (native RTS Kalman, lp env only)
         ↓
EKS plots → <Cam>_eks_plot.png            ✅
EKS overlay → <Cam>_eks_labeled.mp4       ✅
         ↓
EKS → Anipose H5 (--step eks2anipose)     ❌ next
         ↓
Anipose calibration (needs config.toml)   ❌
         ↓
Anipose 3D triangulation                  ❌
         ↓
3D pose visualization                     ❌
```

---

### Output Files Per Camera (current state)

| File | Location | Description |
|---|---|---|
| `<Cam>.csv` | `outputs/video_preds/` | Raw LP predictions — full video (MultiIndex header) |
| `<Cam>_temporal_norm.csv` | `outputs/video_preds/` | LP's own temporal normalization |
| `<Cam>_labeled.mp4` | `outputs/video_preds/` | Overlay video — raw LP markers |
| `<Cam>_eks.csv` | `outputs/video_preds/` | RTS Kalman-smoothed predictions |
| `<Cam>_eks_plot.png` | `outputs/video_preds/` | Diagnostic plot — raw vs smoothed ← **open in VS Code** |
| `<Cam>_eks_labeled.mp4` | `outputs/video_preds/` | Overlay video — smoothed markers |
| `<Cam>_eks.h5` | `outputs/video_preds/` | Anipose HDF5 ← **not yet generated** |

---

### Session Notes (2026-05-26 — HPC)

| Item | Detail |
|---|---|
| Platform | HPC Linux (`/home2020/home/inci/akannamk/multicam_tracking/`) |
| LP backbone | `resnet50_animal_ap10k` (set in each LP `config.yaml`) |
| LP `max_epochs` | 50 (smoke test) — increase to 500–750 for production |
| LP training | All 3 cams COMPLETED 50/50 epochs |
| EKS env | No separate `eks` env — uses built-in `pipeline/eks_smoother.py` (pure NumPy RTS Kalman) |
| CSV format | All LP output CSVs use 3-row MultiIndex header (scorer/bodyparts/coords) — `overlay_labels()` and `plot_eks_smoothing()` both auto-detect and flatten |
| Calibration | Raw AVIs in `Calibration/calibration/18-*/` — no `calibration.toml` yet |

---

### Bugs Fixed During This Session

| File | Bug | Fix |
|---|---|---|
| `pipeline/preflight.py` | `system_time` column is `DD-MM-YYYY;HH:MM:SS.SSSS` — pandas cast to float64 failed | Added `_dt_to_epoch()` converter; `_parse_tsv` now auto-detects string vs float |
| `pipeline/dlc_builder.py` — `auto_build_dlc` | Collected all 4 `FaceCam.mp4` files (same filename); DLC aborted on 2nd symlink clash | Reads ref DLC `config.yaml` → resolves video symlink → uses only secondary cam video in the same trial dir |
| `pipeline/dlc_builder.py` — `auto_build_dlc` | Frame-sync matched by trial name = `"SideCam"` → never matched secondary MP4 → no frames copied | Replaced sync logic: extract frames from secondary video using `cv2` at exact frame numbers matching `labeled-data/img*.png` |
| `pipeline/dlc_builder.py` — `auto_build_dlc` | Secondary DLC projects had default `bodypart1/2/3/objectA` bodyparts | Auto-patched secondary project `config.yaml` with bodyparts + skeleton from reference |
| `pipeline/postprocess.py` — `overlay_labels` | LP `eval-model` CSVs use 3-row MultiIndex header — `_x/_y` discovery found nothing | Added `_load_pose_csv()` that auto-detects MultiIndex and flattens to flat columns |
| `pipeline/postprocess.py` — `plot_eks_smoothing` | Same MultiIndex issue — `col.rsplit("_", 1)` matched `heatmap_tracker.N`, not bodyparts | Added `_load_flat()` with same auto-detect logic |
| `scripts/run_e2e_test.py` — `step_eks` | Required non-existent `eks` conda env | Replaced with `pipeline.eks_smoother.smooth_pose_csv()` — pure NumPy, runs in `lp` env |

---

### Known Issues & Fixes

| Issue | Detail | Status |
|---|---|---|
| napari GUI exits immediately (macOS) | `deeplabcut.label_frames` creates `napari.Viewer` but does not call `napari.run()` | **Fixed** — `scripts/run_e2e_test.py` calls `napari.run()` after `label_frames()` |
| PySide6 / Qt SIGABRT on exit (macOS) | Qt cleanup crashes after napari closes | **Fixed** — `os._exit(0)` called after `napari.run()` |
| DLC `video_sets` `?`-key YAML format | PyYAML reads crop value as plain string | **Fixed** — `dlc_builder.py` normalises `video_sets` values |
| DLC CSV 3-level row index | `index_col=0` gives `labeled-data` for every row — `.endswith(".png")` filter matched nothing | **Fixed** — `format_utils._read_dlc_csv` uses `index_col=[0,1,2]` |
| No `eks` conda environment | `eks` env not installed on HPC | **Fixed** — native `pipeline/eks_smoother.py` RTS Kalman smoother (pure NumPy, `lp` env) |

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
  ▼  [DLC GUI — DEEPLABCUT env]  ← annotation only, no DLC training
Label reference camera (SideCam) — 3 bodyparts, 10 frames
  │
  ▼  build-dlc
DLC projects auto-scaffolded for secondary cameras (FaceCam, FrontCam)
Same frame numbers extracted from each secondary video via cv2
  │
  ▼  [DLC GUI — DEEPLABCUT env]
Label secondary cameras using same time-point frames
  │
  ▼  build-lp  (converts DLC annotation CSVs → LP format, scaffolds projects)
Lightning Pose project directories created (one per camera)
  │
  ▼  [LP training — lp env]
Per-camera LP models trained (resnet50_animal_ap10k backbone)
  │
  ▼  [LP inference — lp env]
Per-camera LP prediction CSVs  →  outputs/video_preds/<Cam>.csv
  │
  ▼  overlay  (lp env)
Labeled overlay videos  →  <Cam>_labeled.mp4
  │
  ▼  eks  (lp env — native RTS Kalman smoother, no separate eks env needed)
Smoothed per-camera CSVs  →  <Cam>_eks.csv
  │
  ▼  eks-overlay + eks-plot  (lp env)
Smoothed overlay videos  +  diagnostic PNG plots
  │
  ▼  eks2anipose  (lp env)
Anipose-compatible HDF5 files  →  <Cam>_eks.h5
  │
  ▼  calibrate  (anipose env)  ← requires anipose config.toml + calibration AVIs
calibration.toml
  │
  ▼  triangulate  (anipose env)
3D joint coordinates  →  pose-3d/
  │
  ▼  anipose label-3d-videos / combine-videos
3D visualization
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
│   ├── __init__.py         ← Exports all 8 modules
│   ├── batch_convert.py    ← AVI → MP4 (H.264 CRF 15)
│   ├── preflight.py        ← Camera sync validator (≤ 2 ms drift)
│   ├── dlc_builder.py      ← DLC project auto-builder (secondary cams)
│   ├── lp_builder.py       ← Lightning Pose project scaffolder
│   ├── preprocess.py       ← Video standardize / concatenate / crop-mirror
│   ├── format_utils.py     ← DLC→LP CSV, EKS→Anipose H5
│   ├── postprocess.py      ← EKS plots, label-overlay videos
│   └── eks_smoother.py     ← Native RTS Kalman smoother (pure NumPy)
├── scripts/
│   └── run_e2e_test.py     ← 14-step end-to-end pipeline script
└── docs/
    ├── environments.md
    └── batch_conversion_guide.md
```

**All data lives outside the repository.**
Every path is supplied as a CLI argument at runtime — nothing is hardcoded.

---

## Pipeline Stages & Data Flow

### Stage 1 — Batch Ingest (`batch-ingest`)

| Input | Output |
|---|---|
| `<input_root>/YYYY-MM-DD/Exp/Trial/*.avi` | `<output_root>/YYYY-MM-DD/Exp/Trial/*.mp4` (H.264 CRF 15) |
| | `<output_root>/conversion_ledger.csv` |

---

### Stage 2 — Preflight Sync (`preflight`)

| Input | Output |
|---|---|
| Trial directory with `{Camera}-relative times.txt` files | Pass/fail log; raises `SyncError` on failure |

---

### Stage 3 — Build DLC (`build-dlc`)

| Input | Output |
|---|---|
| Analysis root + ref-cam DLC project + secondary camera MP4s | New DLC project directories for every secondary camera |

---

### Stage 4 — Build LP (`build-lp` / `build-lp-from-dlc`)

| Input | Output |
|---|---|
| DLC project(s) with labeled frames | LP project: `video/`, `labeled_data/`, `config.yaml` |

---

### Stage 5 — LP Training + Inference (`lp env`)

| Input | Output |
|---|---|
| LP `config.yaml` | `outputs/` with checkpoints; `video_preds/<Cam>.csv` |

LP prediction CSVs use the same **3-row MultiIndex header** (scorer/bodyparts/coords)
as DLC. All downstream pipeline tools auto-detect and flatten this format.

---

### Stage 6 — EKS Smoothing (`eks` step, `lp env`)

| Input | Output |
|---|---|
| `video_preds/<Cam>.csv` (raw LP predictions) | `video_preds/<Cam>_eks.csv` (smoothed) |

Uses `pipeline/eks_smoother.py` — a **Rauch-Tung-Striebel (RTS) Kalman smoother**
implemented in pure NumPy. No external `eks` package or separate conda env needed.

Algorithm:
1. Forward Kalman filter — measurement noise scaled by `1 / likelihood²`
2. Backward RTS pass — propagates future information back, removing forward-pass lag

Tuning: `smooth_param` (default `1e-2`) controls process noise. Higher = less smoothing.

---

### Stage 7 — Visualization (`visualize`)

**`overlay`** — renders body-part dot overlays onto video frames.
- Auto-detects MultiIndex or flat-column CSV — no manual format conversion needed.
- Solid dots for likelihood ≥ threshold; hollow grey circles below threshold.
- Pure OpenCV frame loop — no full-clip memory loading (safe for 200+ FPS recordings).

**`eks-plot`** — diagnostic figure comparing raw LP vs EKS-smoothed trajectories.
- One subplot per body-part × coordinate combination.
- Raw traces overlaid as semi-transparent lines; smoothed traces as solid lines.
- Saved as PNG — open directly in VS Code.

---

### Stage 8 — EKS → Anipose (`convert --mode eks2anipose`)

| Input | Output |
|---|---|
| EKS smoothed CSV (flat or MultiIndex) | Anipose-compatible HDF5 at `<Cam>_eks.h5` |

---

### Stage 9 — Anipose 3D (`calibrate` + `triangulate`)

| Input | Output |
|---|---|
| Calibration AVIs + `config.toml` | `calibration.toml` |
| `calibration.toml` + `<Cam>_eks.h5` (all 3 cams) | `pose-3d/` 3D joint coordinates |

**Calibration prerequisite:** Create an Anipose `config.toml` in
`Calibration/calibration/` before running `--step calibrate`.

---

## Module Reference

| Module | Public API | Key Dependency |
|---|---|---|
| `batch_convert` | `run_batch_ingestion(source_root, analysis_root, max_workers, crf, gop)` | `ffmpeg`, `ffprobe` (subprocess) |
| `preflight` | `verify_trial_sync(trial_dir, config_path)` → raises `SyncError` | `pandas`, `pyyaml` |
| `dlc_builder` | `auto_build_dlc(analysis_root, config_path, ref_camera)` | `deeplabcut` (lazy import) |
| `lp_builder` | `auto_build_lp()`, `build_lp_from_dlc()` | `pyyaml`, `shutil` |
| `preprocess` | `standardize_video()`, `concatenate_videos()`, `crop_mirror()` | `ffmpeg-python`, `opencv-python` |
| `format_utils` | `dlc_to_lp_csv()`, `eks_to_anipose_h5()`, `process_trial_eks2anipose()` | `pandas`, `numpy`, `tables` |
| `postprocess` | `plot_eks_smoothing()`, `overlay_labels()`, `process_trial_overlays()` | `matplotlib`, `opencv-python`, `pandas` |
| `eks_smoother` | `smooth_pose_csv()`, `kalman_smooth_1d()` | `numpy`, `pandas` |

### Notable Design Patterns

- **Lazy heavy imports**: `cv2`, `ffmpeg`, `deeplabcut`, `matplotlib` are imported
  inside functions — the package can be imported in any conda environment.
- **Path safety**: every `--input` / `--output` CLI argument is resolved with
  `pathlib.Path.resolve()` immediately.
- **No hardcoded data paths**: all paths are CLI-injected; `config.yml` contains
  only structural config.
- **MultiIndex CSV auto-detection**: `overlay_labels()` and `plot_eks_smoothing()`
  both peek at the first 3 rows to detect the DLC/LP 3-row MultiIndex header and
  flatten it automatically — no manual format conversion needed before visualization.
- **Native EKS**: `eks_smoother.smooth_pose_csv()` implements RTS Kalman smoothing
  in pure NumPy — same algorithm as the `eks` package, zero extra dependencies.

---

## Configuration (`config.yml`)

```yaml
cameras:
  - FaceCam
  - FrontCam
  - SideCam

reference_camera: SideCam     # DLC project labelled manually for this camera first

sync:
  tolerance_seconds: 0.002    # 2 ms max temporal drift

conversion:
  archive_crf:     15   # H.264 quality (0=lossless; 15=high quality)
  archive_gop:      1   # All-keyframe — every frame independently seekable
  archive_pix_fmt: gray # 8-bit grayscale
  workers: 3            # Parallel FFmpeg threads

lightning_pose:
  image_height: 256
  image_width:  256
  backbone:     resnet50_animal_ap10k
  max_epochs:   750
```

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

### Timestamp TSV format

| Column | Type | Description |
|---|---|---|
| `frame_index` | int | 1-based frame counter |
| `relative_time` | float | Milliseconds since trial start |
| `system_time` | string **or** float | `DD-MM-YYYY;HH:MM:SS.SSSS` string **or** Unix epoch float |

### LP prediction CSV format

LP `eval-model` writes a **3-row MultiIndex header**:

```
scorer,    heatmap_tracker, heatmap_tracker, heatmap_tracker, ...
bodyparts, left_paw,        left_paw,        right_paw,       ...
coords,    x,               y,               likelihood,      ...
0,         868.97,          452.96,          0.9992,          ...
```

All pipeline visualization tools (`overlay_labels`, `plot_eks_smoothing`) and
`eks_smoother.smooth_pose_csv()` auto-detect this format and flatten it
to `bodypart_coord` column names internally.

---

## CLI Quick Reference

```bash
# 1. Batch ingest
python run_pipeline.py batch-ingest \
    --src-root      "conversion comparison/Test_Raw_Data_4Exp" \
    --analysis-root "conversion comparison/cfr_15_4exp_converted"

# 2. Preflight
python run_pipeline.py preflight \
    --input  "conversion comparison/cfr_15_4exp_converted/2026-05-08/experiment_1/09-35-24" \
    --config config.yml

# 3. Build secondary DLC projects
python run_pipeline.py build-dlc \
    --input      projects/ \
    --config     config.yml \
    --ref-camera SideCam

# 4. Build LP project from DLC project (per camera)
python run_pipeline.py build-lp-from-dlc \
    --dlc-config projects/SideCam_DLC-anzalks-2026-05-26/config.yaml \
    --output     projects/LP_SideCam \
    --video-dir  "conversion comparison/cfr_15_4exp_converted/2026-05-08/experiment_1/09-35-24"

# 5. Overlay LP predictions (handles MultiIndex CSV automatically)
python run_pipeline.py visualize --mode overlay \
    --input  projects/LP_SideCam/videos/SideCam.mp4 \
    --csv    projects/LP_SideCam/outputs/video_preds/SideCam.csv \
    --output projects/LP_SideCam/outputs/video_preds/SideCam_labeled.mp4

# 6. EKS diagnostic plot
python run_pipeline.py visualize --mode eks-plot \
    --input   projects/LP_SideCam/outputs/video_preds/SideCam_eks.csv \
    --raw-csv projects/LP_SideCam/outputs/video_preds/SideCam.csv \
    --output  projects/LP_SideCam/outputs/video_preds/SideCam_eks_plot.png \
    --bodyparts left_paw right_paw head_bar --coords x y

# 7. Convert EKS → Anipose H5
python run_pipeline.py convert --mode eks2anipose \
    --input  projects/LP_SideCam/outputs/video_preds/SideCam_eks.csv \
    --output projects/LP_SideCam/outputs/video_preds/SideCam_eks.h5

# Full e2e via step script (run each in the correct env):
python scripts/run_e2e_test.py --step overlay       # lp env
python scripts/run_e2e_test.py --step eks           # lp env
python scripts/run_e2e_test.py --step eks-plot      # lp env
python scripts/run_e2e_test.py --step eks-overlay   # lp env
python scripts/run_e2e_test.py --step eks2anipose   # lp env
python scripts/run_e2e_test.py --step calibrate     # anipose env
python scripts/run_e2e_test.py --step triangulate   # anipose env
```

---

## Conda Environments

| Env name | Tool | Used for |
|---|---|---|
| `DEEPLABCUT` | DeepLabCut | Frame labelling only (steps 1–5) |
| `lp` | Lightning Pose | LP build, train, inference, overlay, EKS smoothing, plots, H5 convert (steps 6–14) |
| `anipose` | Anipose | Camera calibration, 3D triangulation (steps 15–16) |

> **No `eks` environment needed.** EKS smoothing runs natively in the `lp` env
> via `pipeline/eks_smoother.py`.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| DLC annotation-only | DLC is used only to label frames; LP trains and infers. Avoids maintaining a second trained model. |
| Native RTS Kalman smoother | No `eks` conda env required; pure NumPy implementation matches the RTS Kalman algorithm used by the `eks` package. |
| MultiIndex CSV auto-detection | LP and DLC write the same 3-row MultiIndex header. All visualization tools auto-detect and flatten it — no manual `convert --mode dlc2lp` needed before visualization. |
| 2 ms sync tolerance | Matches sub-millisecond hardware trigger jitter; configurable upward. |
| `copy_videos=False` in DLC project creation | Videos stay in `analysis/`; DLC projects only hold config and label data. |
| `align_csv_dimensions` before EKS → H5 | Dropped frames can cause per-camera CSVs to differ by a few rows; trimming prevents Anipose from crashing. |
| No moviepy in overlay generation | moviepy loads entire clips into memory; the OpenCV frame loop is safe for high-FPS (200+) recordings. |

---

## HPC LP Training

> **Current status (2026-05-26):** All 3 LP models trained and inference complete.
> The pipeline is running directly on HPC.
> LP project `config.yaml` files already carry the correct HPC-absolute paths.

### Training status

| Camera | Status | Epochs |
|---|---|---|
| SideCam | ✅ COMPLETED | 50 / 50 |
| FaceCam | ✅ COMPLETED | 50 / 50 |
| FrontCam | ✅ COMPLETED | 50 / 50 |

### Retrain for production

The current run used 50 epochs (smoke test). For publication-quality results:

1. Edit each LP `config.yaml`: change `max_epochs: 50` → `max_epochs: 750`
2. Optionally add more labeled frames (currently 10 per camera — more = better)
3. Re-run:

```bash
conda activate lp
python scripts/run_e2e_test.py --step train
```

### Predict on full videos (already done)

```bash
conda activate lp
python scripts/run_e2e_test.py --step predict
# Writes: projects/LP_<Cam>/outputs/video_preds/<Cam>.csv
```

---

## Next Steps to 3D

```bash
# Step 14 — Convert EKS to Anipose HDF5 (lp env, ~5 seconds)
conda activate lp
python scripts/run_e2e_test.py --step eks2anipose

# Step 15 — Camera calibration (anipose env)
# FIRST: create Calibration/calibration/config.toml with your board spec
conda activate anipose
python scripts/run_e2e_test.py --step calibrate

# Step 16 — 3D triangulation (anipose env)
conda activate anipose
python scripts/run_e2e_test.py --step triangulate

# 3D visualization
anipose label-3d-videos
anipose combine-videos
```
