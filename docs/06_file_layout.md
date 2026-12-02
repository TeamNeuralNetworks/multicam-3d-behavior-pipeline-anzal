# File Layout, State Scoping, and Sentinel Reference

Authoritative specification of all directories, data artifacts, provenance sidecars, state keys, and filesystem sentinels read or written by `behavior-pipeline`.

---

## 1. Top-Level Analysis Layout

```text
~/.behavior_pipeline/                              # Host-level Web Platform and compute state
├── web_state.db                                   # WAL-mode SQLite store (projects, jobs, job_logs, backlog_runs)
└── compute_profiles.json                          # Saved local, SSH, and HPC ComputeProfile definitions

<output>/                                          # Passed to --output during ingest
├── config.yml                                     # Project configuration; created by ingest/adopt, updated by CLI/Web UI
├── config.hpc.yml                                 # Optional HPC config snapshot pulled by ssh_sync / sync_from_hpc.sh
└── run_YYYYMMDD_HHMMSS/                           # Active analysis_root (one per ingest batch)
    ├── pipeline_state.json                        # Atomic step state manifest (guarded by pipeline_state.json.lock)
    ├── config.toml                                # Anipose project config written dynamically by step triangulate
    ├── calibration/                               # Calibration directory (or synchronized copy for Anipose)
    │   └── calibration.toml                       # Intrinsic and extrinsic camera matrices
    ├── tracking_export/                           # Clean export bundle for avialsync
    │   ├── avialsync_manifest.json                # Trial video + calibration_toml + bodyparts manifest (Web UI Step 8)
    │   └── <trial_slug>__<tag>__pose3d.csv        # Ensemble-level 3D CSVs (or mirrored 2D/3D CSVs via export_tracking_csvs.py)
    ├── outputs/
    │   ├── hardware_analysis/
    │   │   ├── conversion_ledger.csv              # Per-file transcoding metrics from ingest or adopt
    │   │   ├── .ingest_complete                   # Sentinel written only upon zero-failure ingest completion
    │   │   └── crop_statistics_*.png              # Frame-drop scatter from step ingest
    │   ├── ssim_report.csv                        # Grayscale FFmpeg SSIM report (behavior-pipeline ssim-audit)
    │   └── 3D_trajectory/                         # Centralized outputs from step visualize-3d
    │       ├── static_plots/
    │       └── videos/
    └── <YYYY-MM-DD>/                              # Date directory (strictly YYYY-MM-DD during ingest)
        └── <experiment>/
            └── <trial>/                           # Trial directory discovered by get_configured_trial_dirs()
                ├── SideCam.mp4
                ├── FaceCam.mp4
                ├── FrontCam.mp4
                ├── <Cam>-relative times.txt       # Hardware frame-timestamp TSVs
                ├── .preflight_ok                  # Sentinel: trial passed hardware sync check
                ├── .preflight_failed              # Sentinel: trial excluded from all downstream steps
                ├── predictions/
                ├── pose-2d/
                ├── pose-3d/
                └── labeled_videos/
```

When multiple `--dropzone` directories are passed to `ingest`, each source root is namespaced beneath `run_YYYYMMDD_HHMMSS/<dropzone_name>/<YYYY-MM-DD>/<experiment>/<trial>/` to prevent trial collisions.

---

## 2. `config.yml` Keys Persisted Automatically by CLI and Web Platform

| Key | Written By | Stored Value |
|---|---|---|
| `paths.analysis_roots.<run_name>` | `ingest` | Absolute path to `run_YYYYMMDD_HHMMSS` |
| `paths.active_analysis_root` | `ingest` / Web UI | Run identifier string (e.g., `run_20260625_153823`) |
| `paths.selected_trials` | Web UI Step 2 (`Ingest`) | Optional list of trial selectors scoping `get_configured_trial_dirs()` |
| `paths.active_model_tag` | `step` / `phase --model-tag` / Web UI | Base tag **without** `_sv`/`_mv` suffix (e.g., `default`) |
| `paths.model_dir` | `step` / `phase --model-dir` | Absolute path to model weights root |
| `paths.calibration_root` | `ingest --calibration-source` / `step --calibration-dir` / Web UI | Normalized Anipose calibration project root |
| `virtual_cameras.<ViewName>` | Web UI Step 1 (`crop_drawer.js`) | `{source_camera, crop: [x1, y1, x2, y2], flip_horizontal, flip_vertical}` |
| `sync` | Web UI Step 2 (`Ingest`) | `{mode, pattern, delimiter, timestamp_col, frame_col, time_unit, tolerance_ms}` |
| `compute_profiles` | Web UI `Manage Servers...` (optional project scope) | Project-scoped `ComputeProfile` list |
| `lightning_pose.multiview` | `step` / `phase --multiview` or `--singleview` / Web UI | `true` or `false` |
| `lightning_pose.multiview_overrides.losses_to_use` | `step` / `phase --use-temporal` | `["pca_multiview", "temporal"]` |
| `anipose.triangulation.score_threshold` | `step` / `phase --score-threshold` / Web UI | Float in `[0.0, 1.0]` |

The `_sv` (singleview) or `_mv` (multiview) suffix is derived dynamically at runtime from `lightning_pose.multiview` and appended to `paths.active_model_tag` to form the active `<tag>`.

---

## 3. Shared Project and Model Weight Directories

```text
projects/                                          # paths.projects_root
├── dlc_source_videos/                             # Collision-safe <trial>_<Cam>.mp4 symlinks
├── <Cam>_DLC-<scorer>-YYYY-MM-DD/                 # Reference and secondary DLC projects
│   ├── config.yaml
│   └── labeled-data/
│       ├── <trial>_<Cam>/
│       │   ├── img00000.png
│       │   └── CollectedData_<scorer>.csv
│       └── outliers_YYYYMMDD_HHMMSS/              # Deposited by step extract-outliers
├── LP_<Cam>_<tag>/                                # Single-view LP project (step build-lp)
│   ├── config.yaml
│   ├── CollectedData_<Cam>.csv
│   ├── labeled-data/<trial>_<Cam>/
│   └── videos/<trial>_<Cam>.mp4
└── multiview/
    └── LP_Multiview_<tag>/                        # Unified multiview LP project (step build-lp --multiview)
        ├── config.yaml
        ├── CollectedData_<Cam>.csv
        └── videos/

outputs/                                           # paths.model_dir (default: <projects_root>/../outputs)
└── <tag>/                                         # e.g., default_sv or default_mv
    ├── single/
    │   ├── training_seeds.json                    # Persistent per-slot RNG seed pairs
    │   └── model_<0..4>/                          # Bounded ensemble slots
    │       └── <Cam>/
    │           ├── config.yaml
    │           ├── train_status.json              # Completion state & epoch progress
    │           ├── train.log
    │           ├── metrics.csv
    │           ├── tb_logs/                       # TensorBoard events and .ckpt checkpoints
    │           └── prediction_logs/
    │               └── predict_<Cam>_model_<slot>.log
    └── multiview/
        ├── training_seeds.json
        └── model_<0..4>/
            ├── config.yaml
            ├── train_status.json
            ├── train.log
            ├── metrics.csv
            ├── tb_logs/
            └── prediction_logs/
```

---

## 4. Per-Trial Pipeline Outputs

All paths below are relative to a single `<trial>/` directory:

### 4.1 `step predict` and `step eks` -> `<trial>/predictions/<tag>/`
```text
predictions/<tag>/
├── model_0/
│   ├── <Cam>.csv                                  # Raw LP 2D predictions for slot 0
│   ├── <Cam>.metadata.json                        # Provenance sidecar (predict)
│   ├── <Cam>_model_provenance.txt                 # Checkpoint and prediction log paths
│   └── <Cam>_eks_input.csv                        # Frozen slot snapshot consumed by step eks
├── model_1/
│   └── ...
├── <Cam>.csv                                      # Ensemble mean across slots (written by step eks)
├── <Cam>.metadata.json                            # Provenance sidecar (eks)
├── <Cam>_eks.csv                                  # Paninski Lab EKS smoothed 2D trajectory
├── <Cam>_eks.metadata.json                        # Provenance sidecar (eks)
└── <Cam>_eks_model_provenance.txt                 # Audit log of slots, smooth_param, and EKS function
```

### 4.2 `step eks2anipose` -> `<trial>/pose-2d/<tag>/`
```text
pose-2d/<tag>/
├── <Cam>.h5                                       # Anipose MultiIndex 2D HDF5 (crop-shifted & mirror-flipped)
└── <Cam>.metadata.json
```

### 4.3 `step triangulate` -> `<trial>/pose-3d/<tag>/`
```text
pose-3d/<tag>/
├── <stem>.csv                                     # Triangulated 3D coordinates ({bp}_x, {bp}_y, {bp}_z, {bp}_score)
└── <stem>.metadata.json
```

### 4.4 `step label-videos` -> `<trial>/labeled_videos/`
```text
labeled_videos/
└── <Cam>_eks_raw_models_labeled_<tag>_<mode>_ens<N>.mp4
```

### 4.5 `step visualize-3d` -> `<analysis_root>/outputs/3D_trajectory/`
```text
outputs/3D_trajectory/
├── static_plots/
│   ├── date-<date>__experiment-<exp>__trial-<trial>__camera-3D__tag-<tag>__filter-eks__source-<stem>__static.png
│   └── date-<date>__experiment-<exp>__trial-<trial>__camera-3D__tag-<tag>__filter-eks__source-<stem>__static.metadata.json
└── videos/
    └── date-<date>__experiment-<exp>__trial-<trial>__camera-3D__tag-<tag>__filter-eks__source-<stem>__trajectory.mp4
```

---

## 5. Calibration Directory Layout

```text
<calibration_root>/                                # paths.calibration_root
├── config.toml                                    # Anipose board parameters & camera names (nesting = 0)
├── calibration.toml                               # Solved intrinsics & extrinsics (sentinel for step calibrate)
└── calibration/
    ├── FaceCam.mp4
    ├── FrontCam.mp4
    ├── SideCam.mp4                                # Cropped direct view (after auto-split)
    ├── SideCam_combined.mp4                       # Original unsplit backup (preserved automatically)
    └── MirrorSideCam.mp4                          # Cropped/flipped mirror view (derived automatically)
```

---

## 6. Reserved Directories, State Scoping, and Sentinels

### Reserved Directory Names (`path_utils.RESERVED_DIRECTORIES`)
Excluded automatically when scanning for trial directories:
```text
labeled_videos   pose-2d   pose-3d   predictions   outputs
projects         comparisons         calibration   .snakemake
```

### State Scoping Rules (`core/config.py`)

| Category | Steps | State Behavior in `pipeline_state.json` |
|---|---|---|
| `TAG_STEPS` | `build-lp`, `eks2anipose`, `label-videos`, `triangulate`, `visualize-3d` | Keyed as `<step>:<tag>` so switching `--model-tag` or `--singleview`/`--multiview` triggers automatic execution without `--force`. |
| `REPEATABLE_STEPS` | `train`, `predict`, `eks`, `repath-dlc` | Always dispatch even if previously marked `done` (individual steps check per-slot/per-file completion internally). |
| Standard Steps | `ingest`, `adopt`, `preflight`, `dlc-setup`, `dlc-label`, `build-secondary`, `label-*`, `extract-outliers`, `calibrate` | Keyed by bare `<step>` name; skipped once `done` unless `--force` is passed. |

### Filesystem Sentinels

| File | Location | Producer | Effect |
|---|---|---|---|
| `pipeline_state.json` | `<analysis_root>/` | `orchestrator` | Canonical step completion record |
| `pipeline_state.json.lock` | `<analysis_root>/` | `fasteners.InterProcessLock` | Cross-process write lock for state updates |
| `.ingest_complete` | `<analysis_root>/outputs/hardware_analysis/` | `ingest` / `adopt` | Marks `ingest` complete on resume |
| `.preflight_ok` | `<trial>/` | `preflight` | Records successful hardware timestamp verification |
| `.preflight_failed` | `<trial>/` | `ingest` / `adopt` / `preflight` | Excludes trial from `get_configured_trial_dirs()` across all steps |
| `calibration.toml` | `<calibration_root>/` | `calibrate` | Sentinel causing `step calibrate` to skip unless `--force` is given |
| `training_seeds.json` | `outputs/<tag>/{single,multiview}/` | `train` | Persists per-slot PyTorch data/model RNG seeds |
| `train_status.json` | `outputs/<tag>/{single,multiview}/model_<slot>[/<Cam>]/` | `lp_train_skip_eval` | Records `"COMPLETED"` status and epoch counts verified by `_is_training_complete()` |
