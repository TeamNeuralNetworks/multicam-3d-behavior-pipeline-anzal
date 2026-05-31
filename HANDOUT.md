# Behavior Pipeline Multicam — Session Handout (v3)

**Multicam 3-D animal-behavior tracking pipeline.**  
A modular, configuration-driven CLI toolset that takes raw multi-camera AVI
recordings through every stage of a 3-D pose-estimation workflow.

All pipeline stages are driven by **`config.yml`** and run via **`python run_pipeline.py`**.
No hardcoded paths anywhere.

---

## Current Run — Session State (2026-05-27)

### Video Sets

| Key | CRF | GOP | Description | Converted |
|---|---|---|---|---|
| `cfr_15_GOP_30` ← **active** | 15 | 30 | Primary training set | ✅ 16 MP4s (4 cams × 4 trials) |
| `cfr_17_GOP_30` | 17 | 30 | Alt training set (smaller files) | ✅ 16 MP4s |
| `cfr_15_4exp` | 15 | 1 | All-keyframe archive | ✅ 16 MP4s |
| `test_raw` | 0 | 1 | Lossless ingest reference | ✅ 16 MP4s |

All 80 videos verified: **1440×1080 @ 230 fps CFR, no VFR**.

Switch the active training set by editing **one line** in `config.yml`:
```yaml
active_analysis_root: cfr_17_GOP_30   # was cfr_15_GOP_30
```

---

### Cameras

4 cameras: `FaceCam`, `FrontCam`, `SideCam` (reference), `MirrorSideCam`

---

### DLC Projects (`projects/`)

| Project dir | Camera | Frames | Labeled |
|---|---|---|---|
| `SideCam_DLC-anzalks-2026-05-27/` | SideCam | 250 | ✅ |
| `FaceCam_dlc-auto_builder-2026-05-27/` | FaceCam | 250 | ✅ |
| `FrontCam_dlc-auto_builder-2026-05-27/` | FrontCam | 250 | ✅ |
| `MirrorSideCam_dlc-auto_builder-2026-05-27/` | MirrorSideCam | 250 | ✅ |

---

### LP Projects (`projects/`)

16 projects: 4 cameras × 4 quality sets. Each contains 250 labeled PNGs,
`CollectedData_{cam}.csv`, and `config.yaml`.

**Project Scaffolding Status (Static State):**
| Set | FaceCam | FrontCam | SideCam | MirrorSideCam |
|---|---|---|---|---|
| `cfr_15_GOP_30` | ✅ Scaffolded | ✅ Scaffolded | ✅ Scaffolded | ✅ Scaffolded |
| `cfr_17_GOP_30` | ✅ Scaffolded | ✅ Scaffolded | ✅ Scaffolded | ✅ Scaffolded |
| `cfr_15_4exp` | ✅ Scaffolded | ✅ Scaffolded | ✅ Scaffolded | ✅ Scaffolded |
| `test_raw` | ✅ Scaffolded | ✅ Scaffolded | ✅ Scaffolded | ✅ Scaffolded |

**Current Training Activity:**
- **`cfr_15_GOP_30`**: ✅ **Completed** (Training, Prediction, and Labelled Videos for all 4 cameras)
- **`cfr_17_GOP_30`**: ✅ **Completed** (All cameras finished successfully)
- **`test_raw`**: ✅ **Completed** (All cameras finished via CPU fallback)
- **`cfr_15_4exp`**: ❌ **Failed at Predict** (FaceCam/FrontCam Done; SideCam/MirrorSideCam failed due to NVDEC hardware decoder bug on `yuvj420p` + `High` profile)

| Set | FaceCam | FrontCam | SideCam | MirrorSideCam |
|---|---|---|---|---|
| `cfr_15_GOP_30` | ✅ Done | ✅ Done | ✅ Done | ✅ Done |
| `cfr_17_GOP_30` | ✅ Done | ✅ Done | ✅ Done | ✅ Done |
| `test_raw` | ✅ Done | ✅ Done | ✅ Done | ✅ Done |
| `cfr_15_4exp` | ✅ Done | ✅ Done | ❌ Failed (NVDEC error) | ❌ Failed (NVDEC error) |

---

### Multiview LP Projects (`projects/multiview/`)

4 projects: 1 for each quality set. Incorporates `temporal` and `pca_multiview` losses. Each contains symlinked videos, labeled frames from all cameras, and unified `config.yaml`.

| Set | Multiview Scaffolded | Training Status |
|---|---|---|
| `cfr_15_GOP_30` | ✅ | ✅ Done |
| `cfr_17_GOP_30` | ✅ | ✅ Done |
| `test_raw` | ✅ | ⏳ Queued |
| `cfr_15_4exp` | ✅ | 🏃 Running (Evaluating at Epoch 750) |

---

### Pipeline Step Status

| Step | Command | Status |
|---|---|---|
| ingest | `step ingest` | ✅ Done |
| preflight | `step preflight` | ✅ Done |
| dlc-setup | `step dlc-setup` | ✅ Done |
| dlc-label | `step dlc-label` | ✅ Done (SideCam, 250 frames) |
| build-secondary | `step build-secondary` | ✅ Done |
| label-face | `step label-face` | ✅ Done |
| label-front | `step label-front` | ✅ Done |
| label-mirrorside | `step label-mirrorside` | ✅ Done |
| build-lp | `step build-lp` | ✅ Done (all 16 projects) |
| **train** | `step train` | 🔄 **In Progress** (cfr_15 done, cfr_17 running) |
| predict | `step predict` | 🔄 **In Progress** |
| eks | `step eks` | 🔄 **In Progress** |
| eks2anipose | `step eks2anipose` | 🔄 **In Progress** |
| label-videos | `step label-videos` | 🔄 **In Progress** (cfr_15 done) |
| calibrate | `step calibrate` | ⬜ Pending |
| triangulate | `step triangulate` | ⬜ Pending |

---

## Next Steps — Training All 4 Quality Sets

> Requires: `conda activate lightning-pose-env`

Because every quality set gets its own LP project dirs (`LP_{cam}_{root}/`),
you can train all 4 sets sequentially by swapping `active_analysis_root` each
time. The `train` / `predict` / `eks` / `eks2anipose` steps **scope to the
active root** automatically — they glob `LP_*_{active_root}/config.yaml`.

### Single quality set
```powershell
conda activate lightning-pose-env
# config.yml already has active_analysis_root: cfr_15_GOP_30
python run_pipeline.py step train
python run_pipeline.py step predict
python run_pipeline.py step eks
python run_pipeline.py step eks2anipose
```

### All 4 quality sets in one loop (PowerShell)
```powershell
conda activate lightning-pose-env
$roots = @("cfr_15_GOP_30", "cfr_17_GOP_30", "cfr_15_4exp", "test_raw")
foreach ($root in $roots) {
    (Get-Content config.yml) -replace 'active_analysis_root:.*',
        "active_analysis_root: `"$root`"" | Set-Content config.yml
    Write-Host "=== $root ===" -ForegroundColor Cyan
    python run_pipeline.py step train        --force
    python run_pipeline.py step predict      --force
    python run_pipeline.py step eks          --force
    python run_pipeline.py step eks2anipose  --force
}
# Restore preferred active root
(Get-Content config.yml) -replace 'active_analysis_root:.*',
    'active_analysis_root: "cfr_15_GOP_30"' | Set-Content config.yml
```

`--force` is required because `pipeline_state.json` marks a step `done` after
the first run; without `--force`, later iterations skip the step.

Outputs land in `projects/LP_{cam}_{root}/outputs/video_preds/`:
- `{cam}.csv`         — raw LP predictions
- `{cam}_eks.csv`     — RTS Kalman-smoothed predictions
- `{cam}_eks.h5`      — Anipose-compatible HDF5

---

## After Training — 3D Phase

Once all desired quality sets are trained and predictions exported, run the
3D phase once. Calibration uses raw AVIs; triangulation consumes one set of
`.h5` files (set by `active_analysis_root`).

```powershell
conda activate anipose
# active_analysis_root in config.yml determines which LP outputs are used
python run_pipeline.py step calibrate
python run_pipeline.py step triangulate
```

### Evaluating Compression Accuracy

If you want to quantify the impact of video compression on tracking accuracy, you can run the evaluation script *after* all quality sets have finished training and prediction:

```bash
# Outputs 8 box plots (4 cameras x 2 smoothing states) to outputs/evaluation/
python scripts/evaluate_compression_error.py --mode singleview --baseline cfr_15_GOP_30
```
This script computes the Euclidean pixel error between the baseline (`cfr_15_GOP_30` or `test_raw`) and the compressed models for every body part.

---

## Annotation Reference

| Item | Value |
|---|---|
| Labeling date | 2026-05-08 |
| Experiment | `experiment_1` |
| Trial | `09-35-24` |
| Scorer | `anzalks` |
| Body-parts | `left_paw`, `right_paw`, `head_bar` |
| Frames per camera | 250 |
| LP backbone | `resnet50_animal_ap10k` |
| LP max_epochs | 750 |

---

## Known Bugs Fixed (this project)

| File | Bug | Fix |
|---|---|---|
| `orchestrator.py` | napari GUI showed black canvas — no image layers | After `launch_napari()`, open each `labeled-data/{cam}/` folder via `viewer.open(folder, plugin="napari-deeplabcut")` |
| `orchestrator.py` | `build-secondary` skipped all cameras when DLC **copied** (not symlinked) the video | Reconstructs `trial_dir` from `config.yml` annotation paths |
| `dlc_builder.py` | `_find_ref_dlc_project` matched `MirrorSideCam` when searching for `SideCam` | `cam_lower in dir_name` → `dir_name.startswith(cam_lower)` |
| `orchestrator.py` | `build-lp` for a different root overwrote the same LP dir | LP dirs named `LP_{cam}_{active_root}` |
| `orchestrator.py` | `train`/`predict`/`eks`/`eks2anipose` not scoped to active root | All downstream steps glob `LP_*_{active_root}` |
| `preflight.py` | `system_time` column `DD-MM-YYYY;HH:MM:SS.SSSS` — pandas cast failed | `_parse_tsv` tries `float()` first, then datetime |
| `postprocess.py` | LP 3-row MultiIndex CSV — `_x/_y` columns not found | `_load_pose_csv()` auto-detects and flattens MultiIndex |
| `lightning_pose (dataset.py)` | `ValueError: Folder does not match <session>_<view>` | Renamed `labeled-data/{cam}` folders to `labeled-data/default_{cam}` |
| `lightning_pose (io.py)` | `RuntimeError: Mismatched video names across views` (substring bug: `Side` matched `MirrorSide`) | Changed view names to `Face, Front, Side, Mirror` and renamed videos |
| `lightning_pose (scripts.py)` | `TypeError: 'NoneType' is not subscriptable` during `pca_multiview` | Explicitly added `mirrored_column_matches: [0, 1, 2]` to `config.yaml` |

---

## Known Unresolved Bugs (For Next AI Agent)

| File | Bug | Root Cause & Context |
|---|---|---|
| `pipeline/preprocess.py` | `RuntimeError: Decoder hardware does not support this video codec and/or chroma format` during the `predict` phase for `SideCam` and `MirrorSideCam` on the `cfr_15_4exp` dataset. | **Root Cause:** `preprocess.py` uses `cv2.VideoWriter(..."mp4v")` to crop `SideCam` and `MirrorSideCam`. `cv2` bakes the files in a non-standard `yuvj420p` (PC color range) format. During the `predict` step, Lightning Pose uses NVIDIA DALI, which attempts to decode the MP4 using the GPU's NVDEC hardware chip. NVDEC does not support `yuvj420p`.<br><br>**Why did other sets work?**<br>- `test_raw` worked because it was compressed with `High 4:4:4 Intra`, which forced DALI to use a software CPU fallback.<br>- `cfr_15_GOP_30` and `cfr_17_GOP_30` worked because heavy compression stripped the PC color range, inadvertently fixing the metadata.<br>- `cfr_15_4exp` crashed because light compression preserved the `yuvj420p` metadata but used a standard `High` profile, triggering the hardware decoder to crash.<br><br>**Fix Required:** Rewrite `split_side_and_mirror` in `pipeline/preprocess.py` to use `ffmpeg` (via subprocess) instead of `cv2` to ensure the crops are natively encoded as standard `yuv420p`.

---

## GPU Optimizations

- **Batch Size:** Increased `train_batch_size`, `val_batch_size`, and `test_batch_size` from `2` to `16` in all multiview configurations to fully utilize the GPU.
