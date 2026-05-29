# Multicam 3D Animal Behavior Tracking Pipeline

A modular, **100% configuration-driven** CLI toolset that takes raw multi-camera
recordings through a complete 3D pose-estimation workflow:

> **Batch Ingestion → Preflight Sync → DeepLabCut → Lightning Pose → EKS → Anipose**

No hardcoded paths. Switching video quality, adding cameras, or moving to HPC
requires editing **only `config.yml`**.

---

## Repository Layout

```
Behavior_Pipeline_Multicam/
├── config.yml              ← Pipeline configuration (cameras, paths, LP settings)
├── README.md               ← This file
├── HANDOUT.md              ← Session state, step checklist, bugs fixed
├── run_pipeline.py         ← Single CLI entry point
├── pipeline_state.json     ← Step state manifest (auto-generated)
├── pipeline/
│   ├── __init__.py
│   ├── orchestrator.py     ← Config-driven phase/step runner + state manifest
│   ├── batch_convert.py    ← AVI → MP4 (H.264, configurable CRF/GOP/preset)
│   ├── preflight.py        ← Camera sync validator (≤ 2 ms temporal drift)
│   ├── dlc_builder.py      ← DLC project auto-builder for secondary cameras
│   ├── lp_builder.py       ← Lightning Pose project scaffolder from DLC labels
│   ├── preprocess.py       ← Video standardise / concatenate / crop-mirror
│   ├── format_utils.py     ← DLC→LP CSV conversion, EKS→Anipose HDF5
│   ├── postprocess.py      ← EKS plots, label-overlay videos
│   └── eks_smoother.py     ← RTS Kalman smoother (pure NumPy, no extra env)
├── scripts/
│   └── run_e2e_test.py     ← Full 14-step end-to-end smoke test
├── projects/               ← DLC + LP project directories
│   ├── SideCam_DLC-*/           ← Reference-cam DLC project (manual labels)
│   ├── FaceCam_dlc-*/           ← Auto-built secondary DLC project
│   ├── FrontCam_dlc-*/          ← Auto-built secondary DLC project
│   ├── MirrorSideCam_dlc-*/     ← Auto-built secondary DLC project
│   ├── LP_SideCam_cfr_15_GOP_30/     ← LP project — SideCam, quality set 1
│   ├── LP_FaceCam_cfr_15_GOP_30/     ← LP project — FaceCam, quality set 1
│   ├── LP_FrontCam_cfr_15_GOP_30/    ← LP project — FrontCam, quality set 1
│   ├── LP_MirrorSideCam_cfr_15_GOP_30/
│   ├── LP_{cam}_{root}/  ...         ← one dir per camera × quality set
│   └── multiview/                    ← Multiview LP projects (PCA + temporal)
│       └── LP_Multiview_{root}/      ← Unified config.yaml + symlinked assets
├── Calibration/
│   └── calibration/        ← Raw calibration AVIs (4 sessions)
└── docs/
    ├── environments.md
    └── batch_conversion_guide.md
```

---

## `config.yml` — Pipeline Configuration

The only file you need to edit. Version-controlled at the repo root.

```yaml
cameras:
  - FaceCam
  - FrontCam
  - SideCam
  - MirrorSideCam
reference_camera: SideCam        # DLC project labeled manually for this camera first

paths:
  raw_root: "C:/path/to/raw_avi_source"

  # Multiple converted training sets — add as many as needed.
  # Each entry is an independent H.264 re-encode of the same raw AVIs.
  analysis_roots:
    cfr_15_GOP_30: "C:/path/to/cfr_15_GOP_30"    # primary (CRF 15, GOP 30)
    cfr_17_GOP_30: "C:/path/to/cfr_17_GOP_30"    # smaller files (CRF 17)
    cfr_15_4exp:   "C:/path/to/cfr_15_4exp"      # all-keyframe archive
    test_raw:      "C:/path/to/test_raw"          # lossless CRF 0

  # Change this ONE key to switch which set train/predict/eks/eks2anipose use.
  # No other edits required.
  active_analysis_root: cfr_15_GOP_30

  projects_root:    "C:/path/to/projects"
  calibration_root: "C:/path/to/Calibration/calibration"

annotation:
  scorer:              anzalks
  bodyparts:           [left_paw, right_paw, head_bar]
  num_frames:          250
  labeling_date:       "2026-05-08"
  labeling_experiment: "experiment_1"
  labeling_trial:      "09-35-24"

sync:
  tolerance_seconds: 0.002

conversion:
  archive_crf:     15
  archive_preset:  slow
  archive_gop:     30
  archive_pix_fmt: gray
  workers:         3

lightning_pose:
  image_height: 256
  image_width:  256
  backbone:     resnet50_animal_ap10k
  max_epochs:   750

envs:
  dlc:     DEEPLABCUT
  lp:      lightning-pose-env
  anipose: anipose
```

---

## Conda Environments

| Env | Tool | Steps |
|---|---|---|
| `DEEPLABCUT` | DeepLabCut | Steps 1–9 (annotation only — no DLC training) |
| `lightning-pose-env` | Lightning Pose + EKS | Steps 10–13 (train, predict, EKS, HDF5 export) |
| `anipose` | Anipose | Steps 14–15 (calibration + 3D triangulation) |
| `video_conv` | ffmpeg + imageio | Batch conversion only (standalone, no numpy needed) |

> **No separate `eks` environment needed.** EKS smoothing runs in `lightning-pose-env`
> via `pipeline/eks_smoother.py` (pure NumPy RTS Kalman smoother).

---

## Source Data Layout

```
<raw_root>/
└── YYYY-MM-DD/
    └── Experiment_Name/
        └── Trial_Name/
            ├── FaceCam.avi
            ├── FrontCam.avi
            ├── SideCam.avi
            ├── MirrorSideCam.avi
            ├── FaceCam-relative times.txt
            ├── FrontCam-relative times.txt
            ├── SideCam-relative times.txt
            └── MirrorSideCam-relative times.txt
```

Date folders must match `YYYY-MM-DD`. Others are skipped with a warning.

### Timestamp TSV format

Each `{CameraName}-relative times.txt` is a headerless whitespace-delimited
file with three columns:

| Column | Type | Description |
|---|---|---|
| `frame_index` | int | 1-based frame counter |
| `relative_time` | float | Milliseconds since trial start |
| `system_time` | string or float | Wall-clock — either `DD-MM-YYYY;HH:MM:SS.SSSS` or Unix epoch float. `preflight.py` auto-detects both. |

---

## Output Layout

### After `ingest`

```
<analysis_root>/
├── conversion_ledger.csv
└── YYYY-MM-DD/Exp/Trial/
    ├── FaceCam.mp4
    ├── FrontCam.mp4
    ├── SideCam.mp4
    ├── MirrorSideCam.mp4
    └── *.txt / *.mat       ← mirrored verbatim from source
```

### After LP training + inference + EKS

```
projects/LP_{cam}_{root}/
├── config.yaml
├── labeled-data/{cam}/     ← 250 labeled PNGs + CollectedData_{cam}.csv
├── videos/{cam}.mp4
└── outputs/
    ├── train_status.json
    ├── predictions.csv
    └── video_preds/
        ├── {cam}.csv               ← raw LP predictions (full video)
        ├── {cam}_temporal_norm.csv
        ├── {cam}_labeled.mp4       ← overlay video — raw markers
        ├── {cam}_eks.csv           ← RTS Kalman-smoothed predictions
        ├── {cam}_eks_plot.png      ← diagnostic plot (raw vs smoothed)
        ├── {cam}_eks_labeled.mp4   ← overlay video — smoothed markers
        └── {cam}_eks.h5            ← Anipose-compatible HDF5

### Multiview LP Projects (Parallel Training)

```
projects/multiview/LP_Multiview_{root}/
├── config.yaml                     ← Unified multiview config with PCA/temporal losses
├── labeled-data/default_{cam}/     ← Symlinked frames for all 4 cameras (named default_*)
├── videos/default_{view}.mp4       ← Symlinked videos (named Face/Front/Side/Mirror)
└── outputs/                        ← Multiview training checkpoints
```
```

---

## Step-by-Step Guide

All commands run from the repo root. Check status at any time:

```bash
python run_pipeline.py status
```

---

### Phase 1 — Local: Annotation (`DEEPLABCUT` env)

```bash
conda activate DEEPLABCUT

# --- Non-interactive (run automatically) ---
python run_pipeline.py step ingest          # AVI → MP4 for active_analysis_root
python run_pipeline.py step preflight       # camera sync check
python run_pipeline.py step dlc-setup       # create SideCam DLC project + extract frames

# --- Interactive (opens napari GUI) ---
python run_pipeline.py step dlc-label       # label SideCam frames; save + close when done

# --- Non-interactive ---
python run_pipeline.py step build-secondary # auto-build FaceCam/FrontCam/MirrorSideCam DLC

# --- Interactive ---
python run_pipeline.py step label-face
python run_pipeline.py step label-front
python run_pipeline.py step label-mirrorside

# --- Non-interactive ---
python run_pipeline.py step build-lp        # scaffold LP projects (LP_{cam}_{root}/)
```

Or run all non-interactive steps automatically (pauses at GUI steps):
```bash
python run_pipeline.py phase local
```

> **DLC is annotation-only.** There is no `train_network` or `analyze_videos` step.
> Lightning Pose trains directly from the labeled frames exported by DLC.

---

### Phase 2 — HPC/Local: Training + Inference (`lightning-pose-env`)

Each LP project is named `LP_{cam}_{active_root}`.  
The `train`, `predict`, `eks`, and `eks2anipose` steps automatically scope to
whichever `active_analysis_root` is set in `config.yml`.

#### Single quality set
```bash
conda activate lightning-pose-env
# active_analysis_root: cfr_15_GOP_30 in config.yml
python run_pipeline.py step train
python run_pipeline.py step predict
python run_pipeline.py step eks
python run_pipeline.py step eks2anipose
```

#### All quality sets in one pass (PowerShell loop)

```powershell
conda activate lightning-pose-env
$roots = @("cfr_15_GOP_30", "cfr_17_GOP_30", "cfr_15_4exp", "test_raw")
foreach ($root in $roots) {
    (Get-Content config.yml) -replace 'active_analysis_root:.*',
        "active_analysis_root: `"$root`"" | Set-Content config.yml
    Write-Host "=== Training for $root ===" -ForegroundColor Cyan
    python run_pipeline.py step train        --force
    python run_pipeline.py step predict      --force
    python run_pipeline.py step eks          --force
    python run_pipeline.py step eks2anipose  --force
}
# Restore default active root
(Get-Content config.yml) -replace 'active_analysis_root:.*',
    'active_analysis_root: "cfr_15_GOP_30"' | Set-Content config.yml
```

**Why `--force`?**  
`pipeline_state.json` marks each step `done` after its first completion.
`--force` overrides that check so the step re-runs with the new active root.
Each run writes to a **separate** `LP_{cam}_{root}/` directory, so no data is
overwritten between runs.

**What each step does:**

| Step | Input | Output |
|---|---|---|
| `train` | `LP_{cam}_{root}/config.yaml` | trained model weights in `LP_{cam}_{root}/` |
| `predict` | trained model + `videos/{cam}.mp4` | `outputs/video_preds/{cam}.csv` |
| `eks` | `{cam}.csv` (raw predictions) | `{cam}_eks.csv` + `{cam}_eks_plot.png` |
| `eks2anipose` | `{cam}_eks.csv` | `{cam}_eks.h5` (Anipose HDF5 format) |

---

### Phase 3 — 3D: Calibration + Triangulation (`anipose` env)

Calibration reads raw AVIs from `calibration_root`. Triangulation reads the
`.h5` files from the `LP_{cam}_{active_root}` projects.

```bash
# Prerequisite: create config.toml in Calibration/calibration/
# Set active_analysis_root in config.yml to the quality set you want to triangulate

conda activate anipose
python run_pipeline.py step calibrate
python run_pipeline.py step triangulate
```

To triangulate a different quality set, just change `active_analysis_root` and re-run:
```bash
# Edit config.yml: active_analysis_root: cfr_17_GOP_30
python run_pipeline.py step triangulate --force
```

---

## `run_pipeline.py` CLI Quick Reference

```bash
# Phase runner
python run_pipeline.py phase local          # steps 1–9 (pauses at GUI steps)
python run_pipeline.py phase hpc            # steps 10–13 (train/predict/eks)
python run_pipeline.py phase 3d             # steps 14–15 (calibrate/triangulate)

# Single step runner
python run_pipeline.py step ingest --force  # --force re-runs even if marked done
python run_pipeline.py step preflight
python run_pipeline.py step dlc-label       # interactive: opens napari GUI
python run_pipeline.py step build-lp
python run_pipeline.py step train
python run_pipeline.py step predict
python run_pipeline.py step eks
python run_pipeline.py step eks2anipose
python run_pipeline.py step calibrate
python run_pipeline.py step triangulate

# Status
python run_pipeline.py status

# Global debug flag
python run_pipeline.py --log-level DEBUG step ingest
```

---

## Evaluating Compression Accuracy

If you have trained and generated predictions for multiple video quality sets (e.g., a raw uncompressed baseline alongside highly compressed videos), you can quantify the exact pixel error introduced by compression using this script:

```bash
# Outputs 8 box plot images (4 cameras x 2 smoothing states) to outputs/evaluation/
python scripts/evaluate_compression_error.py --mode singleview --baseline cfr_15_GOP_30
```
This tool dynamically reads `config.yml` to automatically structure the plots by cameras, body parts, and compression sets. It computes the Euclidean pixel error between the specified baseline and all other compressed models.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: cv2` | `pip install opencv-python` in active env |
| `ffmpeg not found` | `conda install -c conda-forge ffmpeg` |
| `SyncError: drift > 2 ms` | Check camera trigger cables; inspect TSV timestamps |
| `SyncError: frame count mismatch` | Check acquisition software for dropped frames |
| `ImportError: deeplabcut` | `conda activate DEEPLABCUT` before any annotation step |
| Step already done, need to re-run | Add `--force`: `python run_pipeline.py step ingest --force` |
| Switched `active_analysis_root`, steps skip | Add `--force` or delete `pipeline_state.json` |
| napari GUI shows black canvas / no images | Use `python run_pipeline.py step dlc-label` — do not call `deeplabcut.label_frames()` directly |
| `ValueError: No {bodypart}_x/_y columns` | LP CSV is MultiIndex format — update to latest `postprocess.py` |
| `EnvironmentLocationNotFound: eks` | No `eks` env needed — EKS runs in `lightning-pose-env` |
| `tables` read error on HDF5 | `pip install tables` in active env |
| `ValueError: No LP CSVs in pose-2d/` | Run `step build-lp` first |
| LP predictions noisy | 750 epochs default; reduce `max_epochs` for smoke tests |
| Training wrong quality set | Check `active_analysis_root` in `config.yml` |
| HPC `litpose`/`anipose` binary not found | Binary auto-discovered via `shutil.which()`; ensure correct env is activated |
| `ValueError: Folder does not match <session>_<view>` | LP bug: Rename `labeled-data/{cam}` folders to `labeled-data/default_{cam}` |
| `RuntimeError: Mismatched video names across views` | LP substring bug: Change `view_names` to unique non-overlapping suffixes (e.g. `Face`, `Front`, `Side`, `Mirror`) |
| `TypeError: 'NoneType' object is not subscriptable` | LP pca_multiview bug: Explicitly set `mirrored_column_matches: [0, 1, 2]` in `config.yaml` |
