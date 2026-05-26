# Multicam 3D Animal Behavior Tracking Pipeline

A modular, **100% configuration-driven** CLI toolset bridging raw
multi-camera recordings through a complete 3D pose-estimation workflow:

> **Batch Ingestion → Preflight Sync → DeepLabCut → Lightning Pose → EKS → Anipose**

---

## Repository Layout

```
Behavior_Pipeline_Multicam/
├── config.yml              ← Pipeline config (cameras, tolerances) — git-tracked
├── README.md               ← This file
├── HANDOUT.md              ← Session state, step checklist, known issues
├── run_pipeline.py         ← Single CLI entry point (all subcommands)
├── pipeline/               ← Python package (all processing modules)
│   ├── __init__.py
│   ├── batch_convert.py    ← AVI → MP4 (H.264 CRF 15 / preset slow / GOP 1)
│   ├── preflight.py        ← Camera sync validator (≤ 2 ms drift)
│   ├── dlc_builder.py      ← DLC project auto-builder (secondary cams)
│   ├── lp_builder.py       ← Lightning Pose project scaffolder
│   ├── preprocess.py       ← Video standardise / concatenate / crop-mirror
│   ├── format_utils.py     ← DLC→LP CSV,  EKS→Anipose H5
│   ├── postprocess.py      ← EKS plots, label-overlay videos
│   └── eks_smoother.py     ← Native RTS Kalman smoother (pure NumPy, lp env)
├── scripts/
│   └── run_e2e_test.py     ← Full 14-step end-to-end pipeline script
├── projects/               ← DLC + LP project directories (one per camera)
│   ├── SideCam_DLC-*/      ← Reference-camera DLC project (manually labeled)
│   ├── FaceCam_dlc-*/      ← Auto-built secondary DLC project
│   ├── FrontCam_dlc-*/     ← Auto-built secondary DLC project
│   ├── LP_SideCam/         ← Lightning Pose project — SideCam
│   ├── LP_FaceCam/         ← Lightning Pose project — FaceCam
│   └── LP_FrontCam/        ← Lightning Pose project — FrontCam
├── Calibration/
│   └── calibration/        ← Raw calibration AVIs (4 sessions)
└── docs/
    ├── environments.md          ← Conda environment setup guide
    └── batch_conversion_guide.md
```

**All data lives outside the repository.**
Every path is passed as a CLI argument at runtime.

---

## `config.yml` — Pipeline Configuration

The only file you may need to edit. Lives at the repo root and is version-controlled.

```yaml
cameras:
  - FaceCam
  - FrontCam
  - SideCam
reference_camera: SideCam    # DLC project labelled manually for this camera first

sync:
  tolerance_seconds: 0.002   # 2 ms max temporal drift between cameras

conversion:
  archive_crf:     15   # H.264 quality (0=lossless, 51=worst; 15=high quality)
  archive_preset: slow  # Encoder speed preset; 'slow' maximises compression ratio
  archive_gop:      1   # Keyframe interval — 1 = all-keyframe for DLC seeking
  archive_pix_fmt: gray # 8-bit grayscale; matches B&W MJPEG source
  workers: 3            # Parallel FFmpeg threads

lightning_pose:
  image_height: 256
  image_width:  256
  backbone:     resnet50_animal_ap10k
  max_epochs:   750
```

---

## Conda Environments

| Env | Tool | Steps |
|---|---|---|
| `DEEPLABCUT` | DeepLabCut | Steps 1–5 (annotation only — no DLC training) |
| `lp` | Lightning Pose | Steps 6–13 (build, train, predict, overlay, EKS, plots, H5 convert) |
| `anipose` | Anipose | Steps 14–15 (calibration + 3D triangulation) |

> **No separate `eks` env is needed.** EKS smoothing runs inside the `lp` env
> via the built-in `pipeline/eks_smoother.py` (pure NumPy RTS Kalman smoother).

---

## Source Data Layout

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

> Date folders **must** match `YYYY-MM-DD`. Others are skipped with a warning.

### Timestamp TSV format

Each `{CameraName}-relative times.txt` is a **headerless** whitespace-delimited
file with three columns:

| Column | Type | Description |
|---|---|---|
| `frame_index` | int | 1-based frame counter |
| `relative_time` | float | Milliseconds since trial start |
| `system_time` | string or float | Wall-clock — either `DD-MM-YYYY;HH:MM:SS.SSSS` or Unix epoch float. `preflight.py` auto-detects both. |

---

## Output Layout

### After `batch-ingest`

```
<analysis-root>/
├── conversion_ledger.csv          ← per-file audit log (SSIM, frame counts, sizes)
└── YYYY-MM-DD/Exp/Trial/
    ├── FaceCam.mp4
    ├── FrontCam.mp4
    ├── SideCam.mp4
    └── *.mat / *.txt              ← mirrored verbatim from source
```

### After LP training + inference + EKS

```
projects/LP_<Cam>/
├── config.yaml
├── labeled-data/
├── videos/<Cam>.mp4
└── outputs/
    ├── train_status.json
    ├── predictions.csv            ← labeled-frame predictions
    └── video_preds/
        ├── <Cam>.csv              ← raw LP predictions (full video)
        ├── <Cam>_temporal_norm.csv
        ├── <Cam>_labeled.mp4      ← overlay video — raw LP markers
        ├── <Cam>_eks.csv          ← RTS Kalman-smoothed predictions
        ├── <Cam>_eks_plot.png     ← diagnostic plot (raw vs smoothed)
        ├── <Cam>_eks_labeled.mp4  ← overlay video — smoothed markers
        └── <Cam>_eks.h5           ← Anipose-compatible HDF5 (after eks2anipose)
```

---

## Step-by-Step Guide

All commands run from the **repo root** (`where run_pipeline.py` lives).

The `scripts/run_e2e_test.py` script handles steps 1–14. Steps 15–16 use
Anipose directly.

### Steps 1–5 — Annotation (DEEPLABCUT env)

```bash
conda activate DEEPLABCUT

# Step 1: Create SideCam DLC project + extract 10 frames
python scripts/run_e2e_test.py --step setup

# Step 2: Label SideCam frames in napari GUI (save + close when done)
python scripts/run_e2e_test.py --step label-side

# Step 3: Auto-build DLC projects for FaceCam + FrontCam
python scripts/run_e2e_test.py --step build-secondary

# Steps 4a/4b: Label secondary cameras (run in separate terminals)
python scripts/run_e2e_test.py --step label-face
python scripts/run_e2e_test.py --step label-front
```

> **DLC is annotation-only.** There is no `train_network` or `analyze_videos` step.
> Lightning Pose trains directly from the labeled frames.

---

### Steps 6–7 — LP Projects + Training (lp env)

```bash
conda activate lp

# Step 6: Convert DLC labels to LP format + scaffold LP projects
python scripts/run_e2e_test.py --step build-lp

# Step 7: Train all 3 LP models (use max_epochs=50 for a smoke test)
python scripts/run_e2e_test.py --step train

# Or invoke litpose directly:
litpose train projects/LP_SideCam/config.yaml
litpose train projects/LP_FaceCam/config.yaml
litpose train projects/LP_FrontCam/config.yaml
```

---

### Steps 8–9 — Inference + Overlay (lp env)

```bash
conda activate lp

# Step 8: Run LP inference on the full videos
python scripts/run_e2e_test.py --step predict

# Step 9: Render LP prediction markers onto each video
python scripts/run_e2e_test.py --step overlay
# Output: projects/LP_<Cam>/outputs/video_preds/<Cam>_labeled.mp4
```

The overlay code auto-detects the 3-row MultiIndex CSV header written by
`litpose eval-model` — no manual format conversion needed.

---

### Steps 10–12 — EKS Smoothing + Visualization (lp env)

> **No separate `eks` conda environment is required.**
> Smoothing runs via `pipeline/eks_smoother.py` — pure NumPy, zero extra deps.

```bash
conda activate lp

# Step 10: Apply RTS Kalman smoothing to all LP prediction CSVs
python scripts/run_e2e_test.py --step eks
# Output: projects/LP_<Cam>/outputs/video_preds/<Cam>_eks.csv

# Step 11: Render EKS-smoothed markers onto each video
python scripts/run_e2e_test.py --step eks-overlay
# Output: projects/LP_<Cam>/outputs/video_preds/<Cam>_eks_labeled.mp4

# Step 12: Generate diagnostic tracking plots (raw vs smoothed)
python scripts/run_e2e_test.py --step eks-plot
# Output: projects/LP_<Cam>/outputs/video_preds/<Cam>_eks_plot.png
# → Open directly in VS Code to inspect tracking quality
```

---

### Step 13 — EKS → Anipose HDF5 (lp env)

```bash
conda activate lp
python scripts/run_e2e_test.py --step eks2anipose
# Output: projects/LP_<Cam>/outputs/video_preds/<Cam>_eks.h5
```

---

### Step 14 — Camera Calibration (anipose env)

```bash
conda activate anipose

# Calibration AVIs are in Calibration/calibration/<session>/
# An anipose config.toml must exist in that directory first.
python scripts/run_e2e_test.py --step calibrate
# Output: Calibration/calibration/calibration.toml
```

> **Prerequisite:** Create an Anipose `config.toml` in `Calibration/calibration/`
> specifying your board type (checkerboard dimensions, ArUco dictionary, etc.)
> before running this step.

---

### Step 15 — 3D Triangulation (anipose env)

```bash
conda activate anipose
python scripts/run_e2e_test.py --step triangulate
# Output: pose-3d/  (3D joint coordinates)

# Visualize 3D poses:
anipose label-3d-videos
anipose combine-videos    # side-by-side 2D + 3D
```

---

## `run_pipeline.py` CLI Quick Reference

All subcommands also accessible individually (not just via the e2e script):

```bash
# Batch convert
python run_pipeline.py batch-ingest  --src-root PATH --analysis-root PATH [--workers N] [--crf N]

# Sync check
python run_pipeline.py preflight     --input TRIAL_DIR --config config.yml

# Build DLC secondary projects
python run_pipeline.py build-dlc     --input projects/ --config config.yml --ref-camera SideCam

# Build LP project from experiment directory
python run_pipeline.py build-lp      --input EXPERIMENT_DIR --output LP_PROJECT_DIR --config config.yml

# Build LP project directly from a single DLC project
python run_pipeline.py build-lp-from-dlc \
    --dlc-config projects/SideCam_DLC-*/config.yaml \
    --output     projects/LP_SideCam \
    --video-dir  "conversion comparison/cfr_15_4exp_converted/2026-05-08/experiment_1/09-35-24"

# Format conversion
python run_pipeline.py convert --mode dlc2lp      --input file.csv --output out.csv
python run_pipeline.py convert --mode eks2anipose --input TRIAL_DIR --scorer EKS

# Visualization
python run_pipeline.py visualize --mode overlay   --input VIDEO.mp4 --csv PREDS.csv --output LABELED.mp4
python run_pipeline.py visualize --mode overlay   --input TRIAL_DIR          # batch mode
python run_pipeline.py visualize --mode eks-plot  --input eks.csv --output plot.png --raw-csv raw.csv
python run_pipeline.py visualize --mode qc-plot   --analysis-root /data/converted/

# Global flag
python run_pipeline.py --log-level DEBUG <subcommand> ...
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: cv2` | `pip install opencv-python` in active env |
| `ffmpeg not found` | `conda install -c conda-forge ffmpeg` |
| `SyncError: drift > 2 ms` | Check camera trigger cables; inspect TSV timestamps |
| `SyncError: frame count mismatch` | Check acquisition software for dropped frames |
| `ImportError: deeplabcut` | `conda activate DEEPLABCUT` before any annotation step |
| napari GUI exits immediately | Always use `scripts/run_e2e_test.py --step label-*`; never call `deeplabcut.label_frames()` directly |
| `ValueError: No <bodypart>_x / _y columns` | CSV is MultiIndex format — update to latest `postprocess.py` which auto-detects both formats |
| `EnvironmentLocationNotFound: eks` | No `eks` env needed — EKS runs natively in the `lp` env via `pipeline/eks_smoother.py` |
| `tables` read error | `pip install tables` |
| `ValueError: No LP CSVs in pose-2d/` | Run `--step build-lp` first |
| LP predictions look noisy | 50 epochs is a smoke test; retrain with `max_epochs: 500` or more |
