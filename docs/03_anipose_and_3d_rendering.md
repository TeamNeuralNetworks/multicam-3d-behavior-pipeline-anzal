# Anipose and 3D Rendering

This document details the Anipose calibration pipeline, expected output directory structure, triangulation confidence interpretation, and the methodology behind the analysis and visualization tools.

---

## 1. Anipose Calibration Pipeline

### Prerequisites

Before running `behavior-pipeline step calibrate`, you must have:
- Synchronized calibration videos (checkerboard or ChArUco board) for all cameras
- An `AniposeProject/config.toml` configured with camera names, board type, and board dimensions

### Step-by-Step Calibration Process

Anipose calibration runs in four internal stages:

#### Stage 1 — Board Detection
Anipose uses OpenCV's `findChessboardCorners` (checkerboard) or `detectMarkers` + `estimatePoseBoard` (ChArUco) to find the calibration target in each frame of every camera.

```bash
behavior-pipeline step calibrate
```

Internally, Anipose processes all videos matching `calibration/*.mp4` (or the path set in `config.toml`). Detection runs per-frame; frames where the board is not found are silently skipped.

#### Stage 2 — Camera Intrinsics
For each camera independently, Anipose solves for:

- **Focal length** `(fx, fy)` in pixels — how the camera maps real-world distances to image distances
- **Principal point** `(cx, cy)` — where the optical axis intersects the image plane (ideally image center)
- **Distortion coefficients** `(k1, k2, p1, p2, k3)` — radial and tangential lens distortion corrections

Intrinsics are fit using `cv2.calibrateCamera` with a minimum of 10 board detections. More frames → lower reprojection error.

#### Stage 3 — Camera Extrinsics
Anipose then maps the relative spatial positions of all cameras using the board detections where ≥2 cameras see the board simultaneously:

- **Rotation matrix** `R` — 3×3 matrix describing camera orientation in world space
- **Translation vector** `T` — 3D vector describing camera position in world space

The coordinate origin (world `[0, 0, 0]`) is set at the first detected board corner in the reference camera.

#### Stage 4 — Bundle Adjustment
Anipose runs bundle adjustment (`scipy.optimize.least_squares`) to globally minimize the **reprojection error**:

```
reprojection_error = mean( || project(X_3d, K, R, T) - x_2d || )  for all detected corners
```

A final reprojection error below **0.5 pixels** is excellent. Below **1.0 pixel** is acceptable. Above **2.0 pixels** indicates poor calibration (insufficient board coverage, wrong board parameters, or camera movement during capture).

---

## 1.5 Physical Calibration Requirements: Full 3D Volume Coverage

> **Critical:** This section describes the most commonly misunderstood calibration requirement. Failing to satisfy it produces coordinate distortions that are impossible to detect without ground-truth measurement.

### Why Spatial Coverage Determines Accuracy at the Boundaries

Camera distortion is modelled by a polynomial in image coordinates. For a radial distortion model:

```
x_corrected = x_raw · (1 + k1·r² + k2·r⁴ + k3·r⁶)
y_corrected = y_raw · (1 + k1·r² + k2·r⁴ + k3·r⁶)
r = sqrt((x - cx)² + (y - cy)²)
```

The coefficients `(k1, k2, k3)` are fit by minimizing reprojection error **at the detected board corners**. If all detected corners cluster in the image center, the polynomial is well-constrained only near `r ≈ 0`. At large `r` (corners and edges of the image — which correspond to the boundaries of the physical arena), the polynomial is **extrapolated** far beyond its training data. Extrapolation of a degree-6 polynomial is numerically unstable and produces divergent corrections.

**In world coordinates:** Anipose projects the 2D pixel coordinates through the distortion model and then triangulates. Any systematic bias in the corrected 2D coordinates becomes a systematic warp in the 3D world coordinates. This warp is:
- **Non-linear:** It is not a uniform scale or shift. It cannot be corrected by a post-hoc affine transform.
- **Spatially concentrated at the boundaries:** Arena corners and extreme vertical positions are most affected.
- **Frame-consistent:** The same warp applies to every frame, so the trajectory will look smooth and plausible while being absolutely incorrect in world units.

### Concrete Coverage Requirements

#### XY (Horizontal Plane)

| Region | Minimum coverage |
|---|---|
| Arena center (inner 50% of XY area) | ≥ 30% of detected board frames |
| Arena perimeter (outer 25% of XY area) | ≥ 30% of detected board frames |
| Four arena corners | At least 5 unambiguous corner detections each |

**Practical approach:** Begin at one corner, move in a slow diagonal sweep to the opposite corner, then complete a perimeter pass. Include stationary holds at each corner for 2–3 seconds to accumulate multiple detection frames.

#### Z (Vertical Axis) — Frequently Neglected

Anipose's calibration captures 3D information because the board is detected from multiple camera angles simultaneously. The Z-axis constraint comes from **co-visibility of the board at different heights**:

| Z position | Minimum coverage |
|---|---|
| Floor level (Z ≈ 0) | ≥ 20% of detected frames |
| Mid-height (Z ≈ arena_height / 2) | ≥ 40% of detected frames |
| Maximum animal reach height | ≥ 20% of detected frames |

> **Why the Z axis matters:** If the animal can rear up to 30 cm but the calibration board never exceeded 10 cm, the triangulation of the head keypoint during rearing is extrapolated. This manifests as **Z-snapping** — sudden discrete jumps in the Z coordinate during rearing bouts visible in `behavior-pipeline visualize-3d`.

#### Multi-Camera Co-visibility

Intrinsics (per-camera) and extrinsics (between cameras) are estimated from different frame subsets:
- **Intrinsics:** Estimated from frames where any single camera detects the board. More total detections → better intrinsics.
- **Extrinsics:** Estimated **only** from frames where ≥ 2 cameras simultaneously detect the board. If cameras have limited fields of view overlap, you may need to record the calibration board in the overlap region specifically.

Check co-detection counts in the Anipose log. If `n_frames_used_for_extrinsics` is below 20 for any camera pair, extend the calibration video.

### Diagnosing Calibration Coverage Failures

After running `behavior-pipeline step calibrate`, check the debug overlay videos in `calibration/`:

```bash
# Inspect board detections per camera
ls -la AniposeProject/calibration/*_calibration.mp4
```

Scrub through each `{cam}_calibration.mp4`. Detected board frames show the board corners highlighted in color. Count how many frames show the board at:
- [ ] Arena corners
- [ ] Perimeter
- [ ] Maximum vertical reach

If any region has sparse coverage, collect a supplementary calibration video focused on that region and append it to your calibration directory before re-running `behavior-pipeline step calibrate`.

### Reprojection Error Is Necessary But Not Sufficient

A reprojection error below 0.5 px does **not** guarantee valid boundary triangulation. Reprojection error measures fit quality at the calibration board positions — not at arbitrary 3D points. You can achieve a perfect reprojection error with a calibration board that never left the arena center, and still have severe triangulation distortion at the boundaries.

**Ground-truth validation protocol (recommended):**
1. Place a ruler or calibration object of known length at three positions: arena center, one arena corner, maximum vertical extent.
2. After triangulating, compute the Euclidean distance between the ruler endpoints in `pose-3d/trial_.csv` coordinates.
3. Compare to the known physical length. Deviation > 5% indicates boundary distortion requiring re-calibration.

---



## 1.6 Reusing Calibration Data (Inference-Only Workflow)

If you are running an inference-only pipeline on new videos recorded from an already calibrated physical rig, you **do not need to re-run the `calibrate` step**.

Instead, you can explicitly point the pipeline to your pre-existing calibration data using the `--calibration-dir` flag:
```bash
behavior-pipeline step triangulate --calibration-dir /path/to/Exp1/calibration/
```
The pipeline automatically saves this path to your `config.yml` so you never have to pass it again. 

**File Requirements for Reuse:**
When reusing calibration data, the target directory does **not** need to contain the heavy raw `.mp4` calibration videos or the Anipose `config.toml`. It strictly only needs to contain the final **`calibration.toml`** file (which stores the calculated K, R, and T matrices).

---

## 2. Expected Directory Structure

After running `behavior-pipeline step calibrate`, `behavior-pipeline step triangulate`, and `anipose run-viz`, your project directory will look like:

```
AniposeProject/
├── config.toml                          ← Anipose project configuration
├── calibration/
│   ├── calibration.toml                 ← ★ Final calibration output
│   │                                       Contains K, R, T for each camera
│   ├── FaceCam_calibration.mp4          ← Debug: board detections overlaid
│   ├── FrontCam_calibration.mp4
│   ├── MirrorSideCam_calibration.mp4
│   └── SideCam_calibration.mp4
├── pose-2d/                             ← 2D predictions per session
│   └── {session}/
│       ├── FaceCam.csv
│       ├── FrontCam.csv
│       ├── MirrorSideCam.csv
│       └── SideCam.csv
├── pose-2d-filtered/                    ← After `anipose filter` (Viterbi-smoothed)
│   └── {session}/
│       └── *.csv
├── pose-3d/                             ← ★ Triangulated 3D output
│   └── trial_.csv                       ← Columns: {bp}_x, {bp}_y, {bp}_z, {bp}_score
├── videos/
│   └── {session}/
│       ├── FaceCam.mp4
│       └── ...
└── videos-labeled/                      ← `anipose run-viz` outputs
    └── {session}/
        ├── FaceCam.mp4                  ← label-2d: 2D skeleton overlaid
        ├── combined.mp4                 ← label-combined: all views + 3D side panel
        └── ...
```

---

## 3. `calibration.toml` Schema

The `calibration.toml` file stores the complete camera model for every camera. Example excerpt:

```toml
[cameras.FaceCam]
size     = [1280, 1024]         # image resolution in pixels [width, height]
matrix   = [                    # 3×3 intrinsic matrix K
  [920.4,   0.0,   641.2],
  [  0.0, 921.1,   513.8],
  [  0.0,   0.0,     1.0],
]
distortions = [-0.132, 0.089, 0.0014, -0.0006, -0.021]
             # [k1, k2, p1, p2, k3]
rotation    = [  0.021, -0.005,  0.998,   # 3×3 rotation matrix R
                -0.012,  0.999,  0.005,   # (camera → world)
                -0.998, -0.012,  0.021]
translation = [-112.3, 48.7, 981.2]       # 3D translation vector T (mm)

[cameras.FrontCam]
size         = [1280, 1024]
matrix       = [...]
distortions  = [...]
rotation     = [...]
translation  = [...]
```

**Key interpretation:**
- `translation` values are in the same unit as your calibration board square size. If board squares are 25 mm, translation is in mm.
- `rotation` is the camera's orientation relative to the global coordinate system. The global origin is fixed at the first calibration corner of the reference camera.

---

## 4. Pose-3D Output — Triangulation Columns

The triangulated CSV at `pose-3d/trial_.csv` has one row per frame:

```
head_bar_x  head_bar_y  head_bar_z  head_bar_score
left_paw_x  left_paw_y  left_paw_z  left_paw_score
right_paw_x right_paw_y right_paw_z right_paw_score
```

**`{bp}_score`** — This is Anipose's triangulation confidence. It is the mean reprojection error of the 3D point back onto each camera view that contributed to this triangulation:

```
score_for_frame = mean(|| project(X3d, K_i, R_i, T_i) - x2d_i || for each camera i)
```

- `score < 5 px` — Good triangulation. Cameras agree.
- `5–15 px` — Marginal. Check which cameras had poor 2D predictions.
- `> 15 px` — Triangulation failure. Point likely occluded in ≥ 2 cameras simultaneously.

Anipose automatically rejects points with score above the `threshold` set in `config.toml` (default: `10`).

---

## 5. Analysis Tools — Methodology

### 5.1 Overlay Quality Markers (`behavior-pipeline render --quality-markers`)

**Purpose:** Visually compare how different video encoding qualities affect keypoint localization accuracy by overlaying predictions from all quality sets simultaneously.

**Algorithm:**
1. Discovers all quality sets present in `outputs/<tag>/single/model_0/<camera>/`
2. For each quality, loads the full prediction CSV and extracts `(x, y, likelihood)` arrays
3. Assigns each quality a **fixed draw order** (raw → cfr15g1 → cfr15g30 → cfr17g30) with decreasing alpha: 1.0 → 0.80 → 0.60 → 0.40
4. For each frame, uses an OpenCV → ffmpeg rawvideo pipe:
   - Reads raw BGR frame from source video
   - Draws filled circles with `cv2.addWeighted` blending for each quality
   - Draws quality label text next to each circle
   - Writes raw BGR bytes to ffmpeg stdin
5. ffmpeg re-encodes at **CRF 15, GOP 1** for output

**What to look for:** If a compressed quality set (e.g. cfr17g30) shows markers offset from the raw set, the network is hallucinating pose from compression artifacts.

### 5.2 Compression Error Evaluation (`behavior-pipeline evaluate --metric compression`)

**Purpose:** Quantify how much pose-estimation accuracy degrades as a function of video compression level.

**Metric definition:**

```
Error(frame, bodypart) = sqrt(
    (x_baseline[frame, bp] - x_quality[frame, bp])^2 +
    (y_baseline[frame, bp] - y_quality[frame, bp])^2
)
```

Computed only for frames where both `likelihood_baseline > 0.6` AND `likelihood_quality > 0.6` (i.e., both models are confident). The baseline is the `test_raw` quality (uncompressed source).

**Output plots:**

| Plot file | What it shows |
|---|---|
| `{cam}_{mode}_error_plot.png` | Raincloud (KDE half-violin + box + jitter) per body-part, separate panels for raw and EKS-smoothed predictions |
| `summary_{mode}_error_plot.png` | Mean ± SEM per quality, all cameras overlaid (colour per camera) |
| `model_comparison_{mode}_error_plot.png` | Colour = quality/model, shape = camera; grand-mean diamond per quality |

**What a good result looks like:** Error below 2 pixels for all qualities → the CRF 15 / GOP 1 encoding is not affecting pose accuracy. Error increasing monotonically with compression → higher CRF causes detectable pose drift.

### 5.3 3D Trajectory Visualization (`behavior-pipeline step visualize-3d` / `behavior-pipeline visualize-3d`)

**Purpose:** Visually inspect triangulated 3D kinematics for biological plausibility.

**What to check in the 3D animation:**
- **No axis snapping:** The `{bp}_z` axis should change smoothly. Sudden vertical jumps (Z-snapping) indicate miscalibration or poor 2D predictions in one camera.
- **No impossible joint angles:** The skeleton (head_bar ↔ left_paw ↔ right_paw) should not produce anatomically impossible configurations (e.g., paws crossing the head_bar).
- **Temporal continuity:** Trails should be smooth continuous curves, not jagged point clouds.

**Three rendering options:**

| Mode | When to use | Speed |
|---|---|---|
| Parallel (default) | Standard operation, long recordings, batch processing | 4–8× (CPU bound) |
| `--no-parallel` | Short recordings (< 5000 frames), interactive inspection, debugging | 1× |
| `--anipose-viz` | Multi-view side-by-side + 3D panel; uses calibration context | Fastest end-to-end |

There are two user-facing entry points:

- `behavior-pipeline step visualize-3d` is the pipeline step. It uses the active analysis root, auto-discovers the relevant Anipose output, and writes batch outputs under `<analysis_root>/outputs/3D_trajectory/static_plots/` and `<analysis_root>/outputs/3D_trajectory/videos/`.
- `behavior-pipeline visualize-3d --input path/to/pose-3d.csv` is the standalone renderer. It requires an explicit input CSV.

**`--anipose-viz` vs. custom matplotlib:**

| Aspect | `--anipose-viz` (`anipose run-viz`) | Custom matplotlib |
|---|---|---|
| Output | Multi-view labeled videos + combined panel | Single 3D scatter animation |
| Calibration context | Uses `calibration.toml` → accurate projection | Not used |
| Skeleton definition | Reads from `config.toml` `[labeling] scheme` | Hardcoded head↔paws |
| Speed | Fast (OpenCV-based) | Slow (matplotlib 3D is CPU-intensive) |
| Requires | Valid Anipose project directory | Only pose-3d CSV |

Use `--anipose-viz` for final production-quality exports. Use the default serial mode for quick exploratory inspection of the pose-3d CSV.
