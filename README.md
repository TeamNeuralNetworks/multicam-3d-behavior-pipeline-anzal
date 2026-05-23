# Multicam 3D Animal Behavior Tracking Pipeline

A modular, **100% configuration-driven** CLI toolset bridging raw
multi-camera recordings through a complete 3D pose-estimation workflow:

> **Batch Ingestion → Preflight Sync → DeepLabCut → Lightning Pose → EKS → Anipose**

---

## Repository Layout

```
Behavior_Pipeline_Multicam/
├── config.yml            ← Pipeline config (cameras, tolerances) — git-tracked
├── README.md             ← This file
├── run_pipeline.py       ← Single CLI entry point
├── pipeline/             ← Python package (all processing modules)
│   ├── __init__.py
│   ├── batch_convert.py  ← AVI → MP4 (H.264 CRF 15 / preset slow / GOP 1)
│   ├── preflight.py      ← Camera sync validator (≤ 2 ms drift)
│   ├── dlc_builder.py    ← DLC project auto-builder (secondary cams)
│   ├── lp_builder.py     ← Lightning Pose project scaffolder
│   ├── preprocess.py     ← Video standardise / concatenate / crop-mirror
│   ├── format_utils.py   ← DLC→LP CSV,  EKS→Anipose H5
│   └── postprocess.py    ← EKS plots, label-overlay videos
└── docs/
    ├── environments.md          ← Conda environment setup guide
    └── batch_conversion_guide.md
```

**All data lives outside the repository.**
Every path is passed as a CLI argument at runtime.

---

## `config.yml` — Pipeline Configuration

The only file you may need to edit.  It lives at the repo root and is
version-controlled.

```yaml
cameras:
  - FaceCam
  - FrontCam
  - SideCam
reference_camera: SideCam    # DLC project labelled manually for this camera first

sync:
  tolerance_seconds: 0.002   # 2 ms max temporal drift between cameras

conversion:
  archive_crf:     15   # H.264 quality (0=lossless, 51=worst; 15 is high quality — new default)
  archive_preset: slow  # Encoder speed preset; 'slow' maximises compression ratio
  archive_gop:      1   # Keyframe interval — 1 = all-keyframe, eliminates B-frame smearing
  archive_pix_fmt: gray # 8-bit grayscale; matches B&W MJPEG source
  workers: 3    # Parallel FFmpeg threads
```

---

## Source Data Layout

Raw recordings must follow this folder naming convention:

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

> Date folders **must** match `YYYY-MM-DD`.  Others are skipped with a warning.

### Timestamp TSV format

Each `{CameraName}-relative times.txt` is a **headerless** whitespace-delimited
file with three columns:

| Column | Type | Description |
|---|---|---|
| `frame_index` | int | 0-based frame counter |
| `relative_time` | float | Seconds since trial start |
| `system_time` | float | Absolute wall-clock timestamp (Unix epoch, seconds) |

---

## Output Layout (created by `batch-ingest`)

All converted files land directly in `--analysis-root`; subdirectories mirror the source:

```
<analysis-root>/
├── conversion_ledger.csv          ← per-file audit log (SSIM, frame counts, sizes)
└── YYYY-MM-DD/Exp/Trial/
    ├── FaceCam.mp4                 ← H.264 CRF 15, preset slow, GOP 1, gray
    ├── FrontCam.mp4
    ├── SideCam.mp4
    └── *.mat / *.txt               ← mirrored verbatim from source (shutil.copy2)
```

---

## Prerequisites

```bash
conda activate dlc            # or whichever base env you use
conda install -c conda-forge ffmpeg
pip install opencv-python ffmpeg-python pandas numpy tables matplotlib pyyaml
```

See [`docs/environments.md`](docs/environments.md) for full environment setup.

---

## Step-by-Step CLI Guide

All commands are run from the **repo root** (where `run_pipeline.py` lives).

```bash
cd /path/to/Behavior_Pipeline_Multicam
```

---

### Step 1 — Batch Ingest

```bash
python run_pipeline.py batch-ingest \
    --src-root      /data/RawRecordings \
    --analysis-root /data/cfr_15_converted
```

Converts every AVI found under `--src-root` directly to H.264 MP4 (CRF 15 / preset slow / GOP 1, gray).
This is the **new default standard** offering optimal size-to-quality ratio (~50% file-size reduction, SSIM ≥ 0.987).
All files land in `--analysis-root`; the CSV ledger is written there too.

---

### Step 2 — Preflight Sync Check

```bash
python run_pipeline.py preflight \
    --input  /data/Processed/2024-01-15/ExpName/Trial_01 \
    --config config.yml
```

Validates frame counts and ≤ 2 ms temporal drift.  Run on every trial.

---

### Step 3 — DLC Labelling (reference camera — manual)

```bash
conda activate dlc
# Create project + label frames for SideCam in the DLC GUI
```

---

### Step 4 — Build DLC Projects for Secondary Cameras

```bash
conda activate dlc
python run_pipeline.py build-dlc \
    --input      /data/Processed/analysis \
    --config     config.yml \
    --ref-camera SideCam
```

---

### Step 5 — DLC Inference (manual)

```bash
conda activate dlc
python -c "
import deeplabcut
deeplabcut.analyze_videos('path/to/project/config.yaml',
    ['/data/Processed/analysis/2024-01-15/ExpName/Trial_01/FaceCam.mp4'],
    save_as_csv=True)
"
```

Repeat per camera.

---

### Step 6 — Convert DLC → Lightning Pose

```bash
python run_pipeline.py convert \
    --mode   dlc2lp \
    --input  /data/Processed/analysis/2024-01-15/ExpName/Trial_01/FaceCam_DLC.csv \
    --output /data/Processed/analysis/2024-01-15/ExpName/Trial_01/pose-2d/FaceCam_lp.csv
```

---

### Step 7 — Build Lightning Pose Project

```bash
python run_pipeline.py build-lp \
    --input  /data/Processed/analysis/2024-01-15/ExpName \
    --output /data/LP_Projects/ExpName_lp \
    --config config.yml
```

---

### Step 8 — LP Training & Inference (manual)

```bash
conda activate lightning_pose_env
litpose train   --config /data/LP_Projects/ExpName_lp/config.yaml
litpose predict --config /data/LP_Projects/ExpName_lp/config.yaml \
                --video-dir /data/LP_Projects/ExpName_lp/video/
```

---

### Step 9 — EKS Smoothing (manual)

```bash
conda activate eks
python multicam_example.py --input-dir /data/LP_predictions/ --output-dir /data/EKS/
```

---

### Step 10 — Convert EKS → Anipose

```bash
# Batch Trial-dir mode (--input is a Trial directory):
python run_pipeline.py convert \
    --mode   eks2anipose \
    --input  /data/Processed/analysis/2024-01-15/ExpName/Trial_01 \
    --scorer EKS
```

---

### Step 11 — Anipose Triangulation (manual)

```bash
conda activate anipose
anipose calibrate && anipose triangulate
```

---

### Step 12 — Visualise

```bash
# EKS diagnostic plot:
python run_pipeline.py visualize \
    --mode   eks-plot \
    --input  /data/EKS/Trial_01_SideCam_smoothed.csv \
    --output /data/EKS/Trial_01_diagnostic.png

# Overlay video (Trial-dir batch):
python run_pipeline.py visualize \
    --mode  overlay \
    --input /data/Processed/2024-01-15/ExpName/Trial_01

# Conversion QC scatter plot (reads conversion_ledger.csv):
python run_pipeline.py visualize \
    --mode           qc-plot \
    --analysis-root  /data/cfr_10_converted
```

---

## CLI Quick Reference

```
python run_pipeline.py batch-ingest  --src-root PATH --analysis-root PATH [--workers N] [--crf N] [--gop N]
python run_pipeline.py preflight     --input PATH --config PATH
python run_pipeline.py build-dlc     --input PATH --config PATH --ref-camera NAME
python run_pipeline.py build-lp      --input PATH --output PATH --config PATH
python run_pipeline.py convert       --mode {dlc2lp|eks2anipose} --input PATH [--output PATH]
python run_pipeline.py visualize     --mode {eks-plot|overlay|qc-plot} --input PATH [--output PATH]
python run_pipeline.py visualize     --mode qc-plot --analysis-root PATH

# Global:
python run_pipeline.py --log-level DEBUG <subcommand> ...
python run_pipeline.py <subcommand> --help
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: cv2` | `pip install opencv-python` in active env |
| `ffmpeg not found` | `conda install -c conda-forge ffmpeg` |
| `SyncError: drift > 2 ms` | Check camera trigger cables; inspect TSV timestamps |
| `SyncError: frame count mismatch` | Check acquisition software for dropped frames |
| `ImportError: deeplabcut` | `conda activate dlc` before running `build-dlc` |
| `ValueError: No LP CSVs in pose-2d/` | Run `convert` step first |
| `tables` read error | `pip install tables` |
