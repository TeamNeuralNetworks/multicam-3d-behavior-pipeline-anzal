# Anipose Calibration, 3D Triangulation, and Trajectory Rendering

This document details camera calibration preparation (`ingest --calibration-source` and `step calibrate`), physical 3D volume coverage requirements, dynamic-nesting triangulation (`step triangulate`), confidence/likelihood diagnostics, and 3D trajectory visualization (`step visualize-3d`).

---

## 1. Preparing and Running Camera Calibration

### 1.1 Automated Calibration Scaffolding (`ingest --calibration-source`)

Raw checkerboard or ChArUco calibration recordings (`.avi`, `.mp4`, `.mkv`, `.mov`, `.mts`) can be transcoded and organized into a valid Anipose calibration project in one command without modifying trial folders:

```bash
behavior-pipeline ingest \
  --calibration-source /path/to/raw_calibration_videos \
  --output /path/to/analysis_root_or_parent
```

**Underlying Mechanics:**
1. Matches source video stems case-insensitively against the configured `cameras` list (`MirrorSideCam` is excluded because `step calibrate` derives it automatically from `SideCam.mp4`).
2. Re-encodes each calibration video to H.264 `yuv420p` (`-crf 15 -an`) at `<output>/calibration/calibration/<Cam>.mp4` and verifies readability via `ffprobe`.
3. Generates `<output>/calibration/config.toml` (`nesting = 0`, `[calibration]`, `[cameras]`) if not already present.
4. Persists `paths.calibration_root` into `<output>/config.yml` when `config.yml` exists.

Before running `step calibrate`, edit `<output>/calibration/config.toml` to set the exact inner corner dimensions (`board_size = [inner_rows, inner_cols]`) and physical square size (`board_square_side_length` in mm).

### 1.2 Calibration Preflight and Execution (`step calibrate`)

```bash
behavior-pipeline step calibrate
# Or explicitly specify/persist a calibration path:
behavior-pipeline step calibrate --calibration-dir /path/to/calibration
```

Note that `_resolve_calib_root()` normalizes any of the following `--calibration-dir` inputs to the Anipose calibration project root: the project directory itself, its `calibration/` video subdirectory, `config.toml`, or a video file inside it.

Before invoking `anipose calibrate`, `_calibration_preflight()` verifies that:
- `config.toml` and the `calibration/` video subfolder exist (configurable either manually or in `behavior-pipeline ui` Step 6: `Calibrate`).
- Every physical camera (`cameras` excluding derived `virtual_cameras` views) has a readable video file in a supported codec.
- For all configured `virtual_cameras` (or legacy `SideCam` / `MirrorSideCam` `preprocess` bounds), `split_virtual_calibration_videos()` (`core/virtual_cameras.py`) splits combined physical recordings into direct-cropped `<SourceCam>.mp4` and derived `<VirtualCam>.mp4` streams while preserving the unsplit source recording as `<SourceCam>_combined.mp4`. Calibration provenance records `virtual_cameras` and `preprocess` in `calibration.metadata.json`; modifying crop coordinates (including fixed-dimension shifts) or removing a direct crop marks `calibration.toml` stale and automatically re-splits or restores from `<SourceCam>_combined.mp4` on the next `step calibrate` run.

Anipose then executes four internal stages:
1. **Board Detection**: `findChessboardCorners` (checkerboard) or `detectMarkers` + `estimatePoseBoard` (ChArUco) per frame.
2. **Camera Intrinsics**: Solves focal lengths `(fx, fy)`, principal point `(cx, cy)`, and radial/tangential distortion `(k1, k2, p1, p2, k3)` per camera (`cv2.calibrateCamera`).
3. **Camera Extrinsics**: Solves 3x3 rotation `R` and 3D translation `T` between camera pairs from co-visible board detections.
4. **Bundle Adjustment**: Globally minimizes 2D reprojection error via `scipy.optimize.least_squares` and writes `<calibration_root>/calibration.toml`.

A mean reprojection error `< 0.5 px` is optimal; `< 1.0 px` is acceptable; `> 2.0 px` indicates inadequate board visibility, incorrect `board_size`, or camera movement during recording.

---

## 2. Physical Calibration Requirements: Full 3D Volume Coverage

> [!IMPORTANT]
> Low reprojection error at the arena center does **not** guarantee valid 3D coordinates at arena boundaries or during vertical rearing.

### Polynomial Extrapolation Risk

Radial lens distortion is modeled as a degree-6 polynomial in image radius `r` from `(cx, cy)`:

```text
x_corrected = x_raw * (1 + k1*r^2 + k2*r^4 + k3*r^6)
y_corrected = y_raw * (1 + k1*r^2 + k2*r^4 + k3*r^6)
```

If calibration board detections cluster near the center of the field of view, `(k1, k2, k3)` are unconstrained near image borders and diverge nonlinearly when extrapolated. In triangulated 3D coordinates, this produces smooth, frame-consistent boundary warping and sudden vertical discontinuities (**Z-snapping**) during rearing.

### Recommended Spatial Coverage Protocol

| Axis / Region | Minimum Detection Target |
|---|---|
| Arena XY center (inner 50% area) | `>= 30%` of detected board frames |
| Arena XY perimeter (outer 25% area) | `>= 30%` of detected board frames |
| Four arena corners | `>= 5` clear multi-camera detections per corner (2-3 s stationary holds) |
| Floor level (`Z ~ 0`) | `>= 20%` of detected frames |
| Mid-height (`Z ~ arena_height / 2`) | `>= 40%` of detected frames |
| Maximum vertical animal reach | `>= 20%` of detected frames |
| Pairwise camera co-visibility | `>= 20` simultaneous detections per camera pair |

### Reusing Existing Calibrations Across Runs

For inference on subsequent recording sessions from an unchanged camera rig, point `triangulate` to an existing folder containing `config.toml` and `calibration.toml`:

```bash
behavior-pipeline step triangulate --calibration-dir /path/to/existing_calibration
```

`--calibration-dir` is persisted to `paths.calibration_root` in `config.yml` for all future runs.

---

## 3. Dynamic-Nesting 3D Triangulation (`step triangulate`)

### Underlying Mechanics

Unlike standalone Anipose projects with fixed folder depth, `behavior-pipeline` supports arbitrary run hierarchies (single-dropzone `run_.../YYYY-MM-DD/exp/trial/` at depth 3, multi-dropzone `run_.../day_1/YYYY-MM-DD/exp/trial/` at depth 4, or flat trial roots at depth 1). During `step triangulate`:

1. Validates TOML syntax on both source `config.toml` and `calibration.toml`.
2. Discovers configured, preflight-passing trial directories and verifies that `<trial>/pose-2d/<tag>/*.h5` files exist (produced by `step eks2anipose`).
3. Computes `nesting = len(trial_dir.relative_to(analysis_root).parts)` dynamically and writes `<analysis_root>/config.toml` with:
   - `pipeline.pose_2d = "pose-2d/<tag>"`
   - `pipeline.pose_3d = "pose-3d/<tag>"`
   - `pipeline.calibration_results = "calibration"`
4. Copies `calibration.toml` into `<analysis_root>/calibration/calibration.toml` and executes `anipose triangulate`.
5. Writes `.metadata.json` provenance sidecars next to every new or updated `<trial>/pose-3d/<tag>/*.csv`.

### Controlling `score_threshold` and Finite-Coordinate Diagnostics

Anipose filters input 2D keypoints whose likelihood falls below `triangulation.score_threshold` (`0.0` to `1.0`) prior to triangulation. Override and persist this threshold via CLI:

```bash
behavior-pipeline step triangulate --score-threshold 0.3 --force
```

After `anipose triangulate` exits, `step triangulate` audits every generated `pose-3d` CSV (`_pose3d_finite_summary`). If zero complete finite `(x, y, z)` rows were produced across all bodyparts, the step raises a `RuntimeError` containing a per-camera, per-bodypart `pose-2d` likelihood report (`mean`, `max`, and count of frames `>= score_threshold`) so the operator can distinguish upstream 2D model failure from an overly strict threshold.

---

## 4. Pipeline 3D Directory Structure and Schemas

```text
<analysis_root>/
├── config.toml                                    # Auto-generated Anipose config (dynamic nesting)
├── calibration/
│   └── calibration.toml                           # Camera intrinsics (K, distortions) and extrinsics (R, T)
├── outputs/
│   └── 3D_trajectory/                             # Centralized step visualize-3d outputs
│       ├── static_plots/
│       │   └── date-<date>__experiment-<exp>__trial-<trial>__camera-3D__tag-<tag>__filter-eks__source-<stem>__static.png
│       └── videos/
│           └── date-<date>__experiment-<exp>__trial-<trial>__camera-3D__tag-<tag>__filter-eks__source-<stem>__trajectory.mp4
└── <YYYY-MM-DD>/<experiment>/<trial>/
    ├── pose-2d/<tag>/
    │   └── <Cam>.h5                               # MultiIndex 2D EKS poses (crop-shifted & mirror-flipped)
    └── pose-3d/<tag>/
        ├── <stem>.csv                             # Triangulated 3D world coordinates + reprojection scores
        └── <stem>.metadata.json                   # Provenance sidecar
```

### `pose-3d` CSV Columns and Quality Control Gates

Each trajectory contains one row per video frame (`fnum = 0 .. N-1`) along with `frame_time_s` (the verified reference timeline in seconds anchored at `0.0`). `{bp}_x`, `{bp}_y`, and `{bp}_z` use the physical units of `board_square_side_length`. `{bp}_error` is the 2D reprojection error in pixels, `{bp}_ncams` is the integer number of contributing views, and `{bp}_score` is the combined 3D confidence score. When pose-2d HDF5 inputs carry bare camera names (`<Cam>.h5` without a trial prefix), Anipose's empty-group output is normalized to `trajectory.csv`.

Before running Anipose filtering and triangulation, `_mask_pose2d` masks any 2D observation with non-finite coordinates/likelihood, out-of-bounds image coordinates, or likelihood outside `[score_threshold, 1.0]` to `(NaN, NaN, 0.0)`, and re-applies the mask against raw inputs after temporal filtering so originally invalid observations cannot contribute to multi-camera reconstruction.

After triangulation, `_publishable_pose3d` masks 3D `(x, y, z)` coordinates to `NaN` on any frame that fails `0 <= {bp}_error <= max_pose3d_reprojection_error_px`, integer `{bp}_ncams >= 2`, or `0 <= {bp}_score <= 1.0`. Calibration defaults to `quality_control.max_calibration_error_px: 2.0`, 3D reprojection gating defaults to `quality_control.max_pose3d_reprojection_error_px: 5.0`, and per-bodypart completeness defaults to `quality_control.min_pose3d_coverage: 0.5` (requiring at least two valid frames and `>= 50%` valid frames for every bodypart). Export (`tracking_export/`), HPC backlog tracking verification, and remote video cleanup audits all enforce `verified_pose3d_record` and current provenance sidecars.



---

## 5. 3D Trajectory Visualization (`step visualize-3d` and `visualize-3d`)

### Orchestrated Batch Visualization (`behavior-pipeline step visualize-3d`)

Processes all per-trial `pose-3d/<tag>/*.csv` files across the active analysis root and deposits outputs centrally into `<analysis_root>/outputs/3D_trajectory/`:

- **Static Orthographic Multi-View PNGs (`static_plots/*__static.png`)**: Three orthographic world-model panels — **Top-down XY**, **Front XZ**, and **Side YZ** — colored anatomically via the `viridis` colormap (distal keypoints such as toes dark, proximal keypoints such as shoulders/hips light, and `head_bar`/nose rendered in black). Pass `--static-only` to generate static PNGs across all CPU cores without rendering MP4 animations:
  ```bash
  behavior-pipeline step visualize-3d --static-only
  ```
- **Animated 3D Trajectory Videos (`videos/*__trajectory.mp4`)**: Renders rotating/multi-panel 3D trajectories with fading `--trail-len` (default `230` frames) historical tails, encoded to H.264 (`CRF 15`, `GOP 1`). Parallel frame-chunk rendering is enabled by default (`--no-parallel` forces serial `FuncAnimation`).

### Standalone Single-CSV Visualization (`behavior-pipeline visualize-3d`)

For ad-hoc rendering of a single CSV or native Anipose combined-view overlays (`anipose run-viz`):

```bash
# Matplotlib 3D trajectory render for a single file:
behavior-pipeline visualize-3d --input /path/to/pose-3d/default_sv/trial.csv --outdir outputs/3d_triangulation

# Native Anipose multi-view + 3D combined video:
behavior-pipeline visualize-3d --input /path/to/pose-3d/default_sv/trial.csv --anipose-viz --anipose-dir /path/to/analysis_root
```

For interactive 3D camera-angle exploration in a browser, run `python scripts/inspect_3d_orientation.py <path/to/pose-3d.csv>` to export an interactive Plotly HTML viewer alongside multi-angle azimuth/elevation sheets.

### Synchronized 2D/3D Trajectory-Video Playback via `avialsync`

The Web Platform (`behavior-pipeline ui`, Step 8: `Export`) intentionally displays static diagnostic plots and tabular ledgers rather than embedding a redundant browser video player. For interactive frame-synchronized 2D multi-camera video and 3D skeletal trajectory playback:

1. Click **Export 3D Trajectories** under **Export for avialsync** in `behavior-pipeline ui` Step 8 (`POST /api/reports/export-avialsync`) or run `python scripts/export_tracking_csvs.py`.
2. The exporter writes clean ensemble-level `pose-3d` CSVs (`<trial_slug>__<tag>__pose3d.csv`) and `<analysis_root>/tracking_export/avialsync_manifest.json` (recording `calibration_toml`, `bodyparts`, `cameras`, and resolved per-camera video paths).
3. Load `<analysis_root>/tracking_export/` directly in `avialsync` (consult the `avialsync` documentation at https://avialsync.readthedocs.io/en/stable/index.html if needed).
