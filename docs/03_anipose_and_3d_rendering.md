# Anipose and 3D Rendering

This document details the Anipose calibration pipeline, expected output directory structure, triangulation confidence interpretation, and the methodology behind the analysis and visualization tools.

---

## 1. Anipose Calibration Pipeline

### Prerequisites

Before running `anipose calibrate`, you must have:
- Synchronized calibration videos (checkerboard or ChArUco board) for all cameras
- An `AniposeProject/config.toml` configured with camera names, board type, and board dimensions

### Step-by-Step Calibration Process

Anipose calibration runs in four internal stages:

#### Stage 1 — Board Detection
Anipose uses OpenCV's `findChessboardCorners` (checkerboard) or `detectMarkers` + `estimatePoseBoard` (ChArUco) to find the calibration target in each frame of every camera.

```bash
anipose calibrate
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

## 2. Expected Directory Structure

After running `anipose calibrate`, `anipose triangulate`, and `anipose run-viz`, your project directory will look like:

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
1. Discovers all quality sets present in `projects/LP_{cam}_{quality}/outputs/video_preds/`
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

### 5.3 3D Trajectory Visualization (`behavior-pipeline visualize-3d`)

**Purpose:** Visually inspect triangulated 3D kinematics for biological plausibility.

**What to check in the 3D animation:**
- **No axis snapping:** The `{bp}_z` axis should change smoothly. Sudden vertical jumps (Z-snapping) indicate miscalibration or poor 2D predictions in one camera.
- **No impossible joint angles:** The skeleton (head_bar ↔ left_paw ↔ right_paw) should not produce anatomically impossible configurations (e.g., paws crossing the head_bar).
- **Temporal continuity:** Trails should be smooth continuous curves, not jagged point clouds.

**Three rendering options:**

| Mode | When to use | Speed |
|---|---|---|
| Serial (default) | Short recordings (< 5000 frames), interactive inspection | 1× |
| `--parallel` | Long recordings (> 10000 frames), batch processing | 4–8× (CPU bound) |
| `--anipose-viz` | Multi-view side-by-side + 3D panel; uses calibration context | Fastest end-to-end |

**`--anipose-viz` vs. custom matplotlib:**

| Aspect | `--anipose-viz` (`anipose run-viz`) | Custom matplotlib |
|---|---|---|
| Output | Multi-view labeled videos + combined panel | Single 3D scatter animation |
| Calibration context | Uses `calibration.toml` → accurate projection | Not used |
| Skeleton definition | Reads from `config.toml` `[labeling] scheme` | Hardcoded head↔paws |
| Speed | Fast (OpenCV-based) | Slow (matplotlib 3D is CPU-intensive) |
| Requires | Valid Anipose project directory | Only pose-3d CSV |

Use `--anipose-viz` for final production-quality exports. Use the default serial mode for quick exploratory inspection of the pose-3d CSV.
