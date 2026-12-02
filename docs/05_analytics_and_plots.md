# Analytics and Diagnostic Plotting Guide

The `behavior_pipeline.analytics` package produces quantitative error distributions, hardware synchronization diagnostics, video compression audits, and 3D kinematic visualizations. This guide specifies how each output is triggered, where it is written, and how to interpret the resulting metrics.

---

## 1. Hardware Synchronization and Compression Diagnostics

### 1.1 Frame-Loss and Auto-Crop Scatter (`crop_statistics_*.png`)
- **Trigger**: Generated automatically during `behavior-pipeline ingest` (or `step ingest`) whenever inter-camera frame-count discrepancies trigger tail-cropping or TSV frame repair.
- **Output Location**: `<repo_root>/outputs/summary/` (top-level `ingest`) or `<analysis_root>/outputs/hardware_analysis/` (`step ingest`).
- **Interpretation**: Jittered scatter of dropped/cropped frames (Y-axis) per trial (X-axis), colored by camera. Persistent elevated counts on a single camera across trials indicate hardware trigger signal loss or disk write bottlenecks during acquisition.

### 1.2 Grayscale SSIM Compression Audit (`behavior-pipeline ssim-audit`)
- **Purpose**: Quantifies structural visual fidelity between raw MJPEG `.avi` recordings and converted H.264 `.mp4` files using FFmpeg's `ssim` filter. Executed separately from `ingest` so routine batch conversion remains fast.
- **Command**:
  ```bash
  behavior-pipeline ssim-audit \
    --raw       /path/to/raw_dropzone \
    --converted /path/to/output/run_YYYYMMDD_HHMMSS \
    --workers   2
  ```
- **Output Location**: `<converted>/outputs/ssim_report.csv` (or custom `--output` path), with columns `Source_AVI`, `Converted_MP4`, `Trial`, `Camera`, `SSIM`, and `Status` (`OK`, `ERROR`, `TIMEOUT`).
- **Underlying Mechanics**: Pairs `.avi` and `.mp4` files by relative path and converts both streams to grayscale prior to comparison so `yuvj420p` vs `yuv420p` luminance-range metadata differences do not artificially depress similarity scores.
- **Score Thresholds**:
  - `>= 0.98`: Visually transparent compression (expected at default `CRF 15`); pose estimation is unaffected.
  - `0.95 - 0.98`: Minor compression artifacts; verify keypoint error via `evaluate --metric compression`.
  - `< 0.95`: Degraded visual quality; reduce `--crf` (for example, `12`) or inspect source recording integrity.

---

## 2. 3D Kinematic Visualizations

### 2.1 Static Three-View Orthographic World Plots (`*__static.png`)
- **Trigger**:
  ```bash
  # Fast static-only batch generation across all CPU cores:
  behavior-pipeline step visualize-3d --static-only
  # Also generated alongside MP4 videos during standard `step visualize-3d`
  ```
- **Output Location**: `<analysis_root>/outputs/3D_trajectory/static_plots/` (with `.metadata.json` sidecar).
- **Visual Encoding**: Renders three orthographic world-coordinate projections (**Top-down XY**, **Front XZ**, and **Side YZ**). Keypoints are colored by anatomical level along the `viridis` colormap (distal landmarks such as toes darkest, proximal landmarks such as shoulders/hips lightest) with `head_bar`/nose rendered in black and automatic Z-axis orientation normalization.
- **Interpretation**: Enables rapid quality screening across dozens or hundreds of trials without playing full videos, exposing arena boundary warping, Z-snapping, or missing limb trajectories at a glance.

### 2.2 Animated 3D Skeletal Trajectory Videos (`*__trajectory.mp4`)
- **Trigger**:
  ```bash
  behavior-pipeline step visualize-3d --trail-len 230 --n-workers 8
  # Or standalone for one CSV:
  behavior-pipeline visualize-3d --input /path/to/pose-3d/default_sv/trial.csv --outdir outputs/3d_triangulation
  ```
- **Output Location**: `<analysis_root>/outputs/3D_trajectory/videos/` (batch step) or `--outdir` (standalone command).
- **Interpretation**: Draws the triangulated 3D skeleton per frame with fading `--trail-len` historical trajectories. Smooth continuous curves confirm well-calibrated EKS + Anipose reconstruction; abrupt vertical jumps or erratic cross-arena zigzags indicate calibration coverage gaps or low-confidence 2D views.

### 2.3 Static Temporal-Gradient 3D Scatter (`evaluate --metric gradient`)
- **Trigger**:
  ```bash
  behavior-pipeline evaluate --metric gradient --input-csv pose-3d/default_sv/trial.csv --outdir outputs/evaluation
  ```
- **Output Location**: `outputs/evaluation/`
- **Interpretation**: Plots every 3D coordinate across a trial colored along a continuous start-to-end temporal gradient, summarizing spatial occupancy and behavioral progression over time in a single figure.

---

## 3. Pose Error and Ensemble Evaluation (`evaluate --metric compression`)

`CompressionEvaluator` computes frame-wise Euclidean pixel distance between a target quality/model set and a baseline reference (`--baseline`, default `test_raw`) across frames where both predictions satisfy `likelihood > 0.6`, always evaluating both `raw` (`<Cam>.csv`) and `smoothed (EKS)` (`<Cam>_eks.csv`) variants.

### 3.1 Per-Camera Raincloud Distributions (`{cam}_{mode}_error_plot.png`)
- **Trigger**: `behavior-pipeline evaluate --metric compression`
- **Output Location**: `outputs/evaluation/`
- **Visual Encoding**: Combines a kernel-density half-violin, median/IQR boxplot, and frame-level jittered scatter per bodypart, contrasting `Raw` and `Smoothed (EKS)` predictions side by side.
- **Interpretation**: Reveals heavy-tailed outlier frames hidden by summary means and quantifies the variance reduction achieved by Paninski Lab EKS smoothing.

### 3.2 Cross-Camera and Cross-Model Summaries
- **Camera Comparison (`summary_{mode}_error_plot.png`)**: Triggered by `--camera-comparison`. Plots mean +/- SEM pixel error across compression levels colored by camera view, identifying which camera angle is most sensitive to bitrate reduction.
- **Model Comparison (`model_comparison_{mode}_error_plot.png`)**: Triggered by `--model-comparison`. Plots grand-mean diamonds and per-camera markers colored by quality/model tag.

### 3.3 Per-Slot vs. Ensemble Consensus Rainclouds (`{cam}_{mode}_slot_comparison.png`)
- **Trigger**: `behavior-pipeline evaluate --metric compression --slot-comparison`
- **Output Location**: `outputs/evaluation/`
- **Required Inputs**: Both `<trial>/predictions/<tag>/<Cam>.csv` (ensemble mean) and `<trial>/predictions/<tag>/model_<slot>/<Cam>.csv`.
- **Interpretation**: Measures how strongly each individual ensemble member (`model_0` .. `model_4`) diverges from the ensemble consensus. If a specific slot exhibits substantially wider error spread (e.g., failed convergence), exclude it when re-running EKS via `behavior-pipeline step eks --force 0,1,3`.

### 3.4 Singleview vs. Multiview Architecture Comparison (`{cam}_mode_comparison_{mode}_vs_{compare_mode}.png`)
- **Trigger**:
  ```bash
  behavior-pipeline evaluate --metric compression --mode singleview --compare-mode multiview
  ```
- **Output Location**: `outputs/evaluation/`
- **Interpretation**: Plots mean +/- SEM error bars for both `singleview` and `multiview` models evaluated on identical trial directories across raw and EKS-smoothed columns. When combined with `--camera-comparison` or `--model-comparison`, comparison-mode series are overlaid with a two-letter mode prefix (such as `(mu)`).

### 3.5 Per-Trial Frame-Level Error CSV Export (`{cam}_{mode}_errors.csv`)
- **Trigger**:
  ```bash
  behavior-pipeline evaluate --metric compression --export-errors-csv
  ```
- **Output Location**: `outputs/evaluation/{cam}_{mode}_errors.csv`
- **Schema**:

| Column | Description |
|---|---|
| `Quality` | Dataset/quality label (prefixed when `--compare-mode` is active) |
| `BodyPart` | Canonical keypoint name |
| `Error` | Euclidean pixel distance relative to `--baseline` |
| `Trial` | Trial directory name (enables mixed-effects modeling with `Trial` as a random effect) |
| `Smoothing` | `raw` or `eks` |

---

## 4. Browser Diagnostics and `avialsync` Export (`behavior-pipeline ui` Steps 4 & 8)

Per-epoch `metrics.csv` training and validation convergence curves render inline in **Step 4 (`Train`)** once training metrics exist, while static PNG diagnostics (`outputs/3D_trajectory/static_plots/`, `outputs/3d_triangulation/`, `outputs/evaluation/`, `outputs/hardware_analysis/`, and `outputs/summary/`), `conversion_ledger.csv` tables, and `ssim_report.csv` audits are surfaced in **Step 8 (`Export`)** of `behavior-pipeline ui`.

Interactive 2D/3D synchronized trajectory-video playback is delegated to `avialsync` (consult https://avialsync.readthedocs.io/en/stable/index.html if needed). Triggering **Export 3D Trajectories** (`POST /api/reports/export-avialsync`) copies verified `pose-3d` CSVs and writes `avialsync_manifest.json` into `<analysis_root>/tracking_export/` for direct loading in `avialsync`.
