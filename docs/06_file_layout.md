# File Layout Reference

Authoritative map of every file and directory written or read by the pipeline.
All paths are relative to the locations defined below unless noted otherwise.

---

## Top-level layout

```
<output>/                           ← value passed to --output at ingest time
├── config.yml                      ← project config; created by ingest, updated by every step
└── run_YYYYMMDD_HHMMSS/            ← analysis_root; one per ingest run
    ├── pipeline_state.json         ← step completion tracking (atomic write)
    ├── config.toml                 ← Anipose config (written/symlinked by triangulate)
    ├── calibration/                ← symlinked calibration folder (written by triangulate)
    │   └── calibration.toml
    ├── outputs/
    │   ├── hardware_analysis/
    │   │   └── .ingest_complete    ← sentinel written when ingest finishes
    │   └── 3D_trajectory/          ← orchestrated visualize-3d outputs
    │       ├── static_plots/
    │       └── videos/
    └── <date>/                     ← e.g. 2024-01-15
        └── <experiment>/
            └── <trial>/            ← trial directory (discovered by get_trial_dirs)
                ├── SideCam.mp4
                ├── FaceCam.mp4
                ├── FrontCam.mp4
                ├── MirrorSideCam.mp4       ← cropped from SideCam by calibrate/anipose
                ├── .preflight_failed       ← sentinel: this trial is excluded from all steps
                ├── .smart_sync_applied     ← sentinel: TSV hardware sync was applied
                ├── predictions/
                ├── pose-2d/
                ├── pose-3d/
                ├── outputs/
                └── labeled_videos/
```

**When multiple dropzones are ingested**, each source folder is namespaced:
```
run_YYYYMMDD_HHMMSS/
├── day_1/<date>/<experiment>/<trial>/
└── day_2/<date>/<experiment>/<trial>/
```

---

## config.yml keys written automatically

| Key | Written by | Value |
|---|---|---|
| `paths.analysis_roots.<name>` | `ingest` | Absolute path to the run folder |
| `paths.active_analysis_root` | `ingest` | Short name of the current run folder (e.g. `run_20240115_143022`) |
| `paths.active_model_tag` | `step`/`phase` | Base tag **without** `_sv`/`_mv` suffix (e.g. `run_20240115_143022`) |
| `paths.model_dir` | `step --model-dir` | Absolute path to model outputs |
| `paths.calibration_root` | `step calibrate --calibration-dir` | Absolute calibration path |
| `lightning_pose.multiview` | `step --multiview/--singleview` | `true` or `false` |

The `_sv` (singleview) or `_mv` (multiview) suffix is appended **at runtime** from the current `lightning_pose.multiview` flag — it is never stored in config.

---

## Shared project outputs (not per-trial)

```
projects/                           ← paths.projects_root in config.yml
├── <Cam>_DLC-<scorer>-YYYY-MM-DD/  ← primary DLC project (dlc-setup)
│   └── labeled-data/
│       └── <trial>_<Cam>/
│           ├── img0000.png
│           └── CollectedData_<scorer>.csv
├── <Cam>_secondary_DLC-.../        ← secondary camera projects (build-secondary)
│   └── labeled-data/
│       └── <trial>_<Cam>/
│           └── CollectedData_<scorer>.csv
├── LP_<Cam>_<tag>/                 ← single-view LP project (build-lp, tag = active_model_tag + _sv)
│   ├── CollectedData_<Cam>.csv
│   ├── labeled-data/<trial>_<Cam>/
│   └── videos/<trial>_<Cam>.mp4
└── multiview/
    └── LP_Multiview_<tag>/         ← multiview LP project (build-lp, tag = active_model_tag + _mv)
        ├── CollectedData_<Cam>.csv
        └── videos/

outputs/                            ← paths.model_dir (default: projects/../outputs)
└── <tag>/                          ← active_model_tag + _sv or _mv
    ├── single/
    │   ├── training_seeds.json     ← persistent per-slot random seeds (train)
    │   └── model_0/                ← ensemble slot 0 (up to model_4)
    │       ├── <Cam>/
    │       │   ├── tb_logs/        ← TensorBoard logs + .ckpt weights
    │       │   ├── metrics.csv
    │       │   └── config.yaml
    │       └── <Cam2>/
    └── multiview/
        ├── training_seeds.json
        └── model_0/
            ├── tb_logs/
            ├── metrics.csv
            └── config.yaml
```

---

## Per-trial outputs

All paths below are relative to a single `<trial>/` directory.

### predict → `<trial>/predictions/<tag>/`

```
predictions/<tag>/
├── model_0/
│   ├── <Cam>.csv           ← raw LP predictions for slot 0
│   └── <Cam>.metadata.json
├── model_1/
│   └── <Cam>.csv
├── <Cam>.csv               ← ensemble mean (averaged across slots; EKS input)
├── <Cam>_eks.csv           ← Kalman-smoothed EKS output (use this downstream)
├── <Cam>_eks_model_provenance.txt  ← audit: which slots and weights contributed
└── <Cam>_eks.metadata.json
```

`<tag>` = `active_model_tag + _sv` or `_mv` depending on `lightning_pose.multiview`.

### eks2anipose → `<trial>/pose-2d/<tag>/`

```
pose-2d/<tag>/
└── *.h5                    ← Anipose-format 2D pose HDF5 files (one per camera)
```

Reads from `predictions/<tag>/<Cam>_eks.csv`.  
Written by `behavior-pipeline step eks2anipose`.

### triangulate → `<trial>/pose-3d/<tag>/`

```
pose-3d/<tag>/
└── *.csv                   ← Anipose triangulated 3D coordinates (one CSV per trial)
```

Reads from `pose-2d/<tag>/*.h5`.  
Written by `behavior-pipeline step triangulate`.

### label-videos → `<trial>/labeled_videos/`

```
labeled_videos/
└── <Cam>_labeled_<tag>.mp4
```

### visualize-3d → `<analysis_root>/outputs/3D_trajectory/`

```
outputs/3D_trajectory/
├── static_plots/
│   └── date-<date>__experiment-<experiment>__trial-<trial>__camera-3D__tag-<tag>__filter-eks__source-<csv>__static.png
├── videos/
│   └── date-<date>__experiment-<experiment>__trial-<trial>__camera-3D__tag-<tag>__filter-eks__source-<csv>__trajectory.mp4
```

Written by `behavior-pipeline step visualize-3d`. The filenames include the
date, experiment, trial, 3D camera marker, active model tag, EKS filter marker,
and source CSV stem. The standalone `behavior-pipeline visualize-3d --input ...`
command still writes to its `--outdir` for one-off rendering.

---

## Calibration

```
<calibration_root>/              ← paths.calibration_root in config.yml
├── calibration.toml             ← Anipose calibration result (calibrate step)
├── SideCam.mp4                  ← checkerboard video (input)
│   or SideCam_combined.mp4      ← backup of original before crop_mirror split
├── MirrorSideCam.mp4            ← mirror crop derived from SideCam (calibrate step)
└── config.toml                  ← Anipose project config
```

`calibrate` is the only step with a filesystem sentinel (`calibration.toml` exists → skip).

---

## Analytics outputs

```
outputs/
├── summary/
│   └── crop_statistics_*.png   ← frame-loss scatter (written by ingest)
├── ssim_report.csv             ← SSIM quality audit (behavior-pipeline ssim-audit)
└── evaluation/
    ├── <Cam>_<mode>_error_plot.png
    ├── summary_<mode>_error_plot.png
    └── model_comparison_<mode>_error_plot.png
```

---

## Reserved directory names

The following names are never treated as trial directories by `get_trial_dirs`:

```
labeled_videos   pose-2d   pose-3d   predictions   outputs
projects   comparisons   calibration   .snakemake
```

---

## State and sentinels quick-reference

| File | Location | Written by | Means |
|---|---|---|---|
| `pipeline_state.json` | `analysis_root/` | every step | step completion tracking |
| `.ingest_complete` | `analysis_root/outputs/hardware_analysis/` | ingest / adopt | ingest finished (or bootstrapped by `step adopt`) |
| `.preflight_failed` | `<trial>/` | preflight | trial excluded from all downstream steps |
| `.smart_sync_applied` | `<trial>/` | ingest | TSV hardware sync applied successfully |
| `calibration.toml` | `calibration_root/` | calibrate | calibration exists; step is skipped on re-run |
| `training_seeds.json` | `outputs/<tag>/single/` | train | per-slot random seeds (persistent across re-runs) |
