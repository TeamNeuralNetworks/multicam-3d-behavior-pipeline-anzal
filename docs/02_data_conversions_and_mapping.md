# Data Conversions and Mapping

This document explains the full mechanics of every data transformation in the pipeline: raw `.avi` → H.264 `.mp4`, DLC annotation → LP format, and single-camera project → synchronized multi-camera workspace.

---

## 1. FFmpeg Conversion (`behavior-pipeline step ingest`)

### Why Re-encode?

Raw `.avi` files from multi-camera rigs are typically encoded as **MJPEG** (Motion JPEG). Each frame is an independent JPEG — there are no inter-frame references, no temporal compression. This makes them ideal for capture (no encoding latency, easy seek) but very large for storage and slow to decode frame-by-frame in Python.

The ingest step re-encodes to H.264 `.mp4` while preserving spatial fidelity for pose estimation.

### Complete Annotated FFmpeg Command

```bash
ffmpeg -y \
  -i   "{source.avi}"     \  # Input: MJPEG .avi
  -vcodec  libx264        \  # Encoder: H.264 via libx264
  -crf     15             \  # Constant Rate Factor: 15 = near-lossless quality
                             # (0=lossless, 51=worst; 15 adds ~0.2px pose error vs. raw)
  -g       1              \  # GOP (Group of Pictures) = 1 = ALL KEYFRAMES
                             # No B-frames, no P-frames → temporal smearing impossible
                             # Every frame is independently decodable
  -pix_fmt yuv420p        \  # Force 4:2:0 chroma subsampling (NOT yuvj420p)
                             # Required for OpenCV / imageio compatibility downstream
  -profile:v high         \  # H.264 High Profile → modern decoders only
  -level:v   4.1          \  # Level 4.1 → max 1920×1080 @ 30fps; broad compatibility
  -preset    fast         \  # Encoder speed preset: trades file size for encode speed
                             # "fast" is 2–3× faster than "medium" at ~5% size penalty
  -movflags +faststart    \  # Move moov atom to start of file → enables HTTP streaming
                             # and fast seeking in media players
  "{destination.mp4}"
```

### Why CRF 15 and Not Lower?

CRF 15 produces files that are visually indistinguishable from the MJPEG source to human observers and introduce less than **0.2 pixels** of average keypoint error when pose-estimated by Lightning Pose (confirmed by `behavior-pipeline evaluate --metric compression`). File sizes are reduced by **40–60%** vs. the MJPEG source.

CRF 0 (lossless) produces files 3–5× larger than CRF 15 with no measurable pose accuracy benefit.

### Why GOP = 1?

For pose estimation, the critical requirement is that every frame can be decoded independently without reference to surrounding frames. A non-trivial GOP (e.g. GOP 30) introduces B-frames and P-frames, which can produce **temporal smearing artifacts** when a frame is rendered out of order. Setting GOP = 1 guarantees:

- No inter-frame prediction artifacts
- Fully random-access decoding (every frame is an I-frame)
- No blocking from incomplete reference chains

### Output Pixel Format: `yuv420p` vs. `yuvj420p`

MJPEG sources often declare `yuvj420p` (full-range YUV). OpenCV's `VideoCapture` and Python `imageio` both default to **limited-range** color space interpretation when receiving `yuv420p`. Mismatched range declarations cause washed-out or clipped pixel values.

The explicit `-pix_fmt yuv420p` flag strips the range annotation and outputs a clean limited-range signal that all downstream tools handle correctly.

---

## 2. DLC Annotation → LP Format Conversion

### CSV Schema Comparison

**DeepLabCut output (multi-index CSV):**
```
scorer          DLC_resnet50  DLC_resnet50  DLC_resnet50  DLC_resnet50  ...
bodyparts       head_bar      head_bar      left_paw      left_paw      ...
coords          x             y             x             y             ...
0               412.3         287.1         501.2         312.8         ...
1               413.1         286.5         502.0         311.9         ...
```

**Lightning Pose input (identical multi-index CSV):**
```
scorer          lightning_tracker  lightning_tracker  lightning_tracker  ...
bodyparts       head_bar           head_bar           left_paw           ...
coords          x                  y                  x                  y  ...
0               412.3              287.1              501.2              312.8  ...
```

### Column Mapping Performed by `lp_builder.py`

| Operation | Detail |
|---|---|
| **Scorer rename** | `DLC_resnet50_*` → `lightning_tracker` in level 0 |
| **Likelihood drop** | The `likelihood` column at level 2 is removed entirely. LP does not use likelihood annotations at training time |
| **Index reset** | DLC uses string frame-path index; LP expects integer frame index starting at 0 |
| **Header reformat** | Ensures `pd.read_csv(..., header=[0, 1, 2], index_col=0)` reads the file without error |

### Python Implementation Sketch

```python
# Inside lp_builder.py: dlc_to_lp_csv()
df = pd.read_csv(dlc_csv, header=[0, 1, 2], index_col=0)

# 1. Drop likelihood level
df = df.drop(columns=[c for c in df.columns if c[2] == "likelihood"])

# 2. Rename scorer in level 0
df.columns = pd.MultiIndex.from_tuples(
    [("lightning_tracker", bp, coord) for (_, bp, coord) in df.columns],
    names=["scorer", "bodyparts", "coords"],
)

# 3. Reset to integer index
df.index = range(len(df))
df.to_csv(lp_csv)
```

---

## 3. Single-Camera DLC → Synchronized Multi-Camera Workspace

### The Problem

A human annotator can only practically label one camera view at a time. DeepLabCut projects are intrinsically single-camera. To train a multi-view model, Lightning Pose needs the exact same physical moment annotated in every camera simultaneously.

### Algorithm: Synchronized Frame Extraction

The `dlc_builder.py` replication algorithm:

```
1. Read reference_cam DLC project config.yaml
2. Extract: labeled_frame_indices = [i for "img{i:05d}.png" in labeled-data/]
3. For each secondary_camera in config.cameras:
     a. deeplabcut.create_new_project(
            project=f"{secondary_camera}_DLC",
            experimenter="auto",
            videos=[],
            copy_videos=False,           # no video duplication
        )
     b. For each frame_index in labeled_frame_indices:
            cap = cv2.VideoCapture(str(secondary_camera_video))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = cap.read()
            cv2.imwrite(
                f"labeled-data/{secondary_camera}/img{frame_index:05d}.png",
                frame,
            )
     c. Copy DLC config fields: bodyparts, skeleton, numframes2pick
        → secondary_camera DLC config.yaml
4. Annotator manually labels secondary camera frames in DLC GUI
   (frames are spatially paired with reference camera frames by index)
```

**Guarantee:** `labeled_frame_indices` are read from the disk file listing, not from DLC internals. This ensures frame-perfect correspondence even if DLC updates its frame naming convention.

### Data Immutability

Raw `.avi` files are **never modified**. The pipeline creates:

- Non-destructive symlinks into structured output directories
- `pipeline_state.json` tracks which conversions have completed
- `audit_manifest.md` logs every file processed with SHA-256 hash

---

## 4. Multi-Index CSV Schema (Reference)

All prediction and annotation CSVs in this pipeline use the DLC/LP 3-level MultiIndex format:

```
Level 0 (scorer)    : model identifier string
Level 1 (bodyparts) : keypoint name (e.g. "head_bar", "left_paw")
Level 2 (coords)    : "x" | "y"   [annotations] or "x" | "y" | "likelihood" [predictions]
Row index           : integer frame number (0-based)
```

### Reading the CSV in Python

```python
import pandas as pd

df = pd.read_csv("path/to/predictions.csv", header=[0, 1, 2], index_col=0)

# Access x-coordinates for left_paw:
x_coords = df.xs(("left_paw", "x"), level=(1, 2), axis=1).values.flatten()

# Access likelihood for head_bar:
likelihood = df.xs(("head_bar", "likelihood"), level=(1, 2), axis=1).values.flatten()
```

### Writing a Prediction CSV

```python
import pandas as pd
import numpy as np

scorer    = "my_model"
bodyparts = ["head_bar", "left_paw", "right_paw"]
n_frames  = 5000

columns = pd.MultiIndex.from_tuples(
    [(scorer, bp, coord)
     for bp in bodyparts
     for coord in ["x", "y", "likelihood"]],
    names=["scorer", "bodyparts", "coords"],
)
df = pd.DataFrame(np.zeros((n_frames, len(columns))), columns=columns)
df.to_csv("predictions.csv")
```

---

## 5. Strict Bodypart Taxonomy Enforcement

### Why Exact String Matching Is a Mathematical Prerequisite

Lightning Pose's multiview PCA (Pose PCA) constructs a joint covariance matrix across all camera views. Concretely, for a two-camera setup with `K` body parts, the algorithm builds a `(2K × 2K)` covariance matrix where **column ordering is determined by bodypart name**. The matrix has this structure:

```
                Cam1/head_bar  Cam1/left_paw  Cam2/head_bar  Cam2/left_paw
Cam1/head_bar  [   var_hb_c1       cov ...        cov ...        cov ...  ]
Cam1/left_paw  [   cov ...         var_lp_c1      cov ...        cov ...  ]
Cam2/head_bar  [   cov ...         cov ...        var_hb_c2      cov ...  ]
Cam2/left_paw  [   cov ...         cov ...        cov ...        var_lp_c2]
```

The PCA eigenvectors that are learned as "plausible pose constraints" only make biological sense if `Cam1/head_bar` and `Cam2/head_bar` refer to **the same anatomical landmark**. This mapping is performed by **exact string lookup** in the DataFrame column index — there is no fuzzy matching, no synonym resolution.

**A single character difference breaks this silently:**

| Cam 1 label | Cam 2 label | Outcome |
|---|---|---|
| `head_bar` | `head_bar` | ✅ Correct — PCA cross-camera covariance computed |
| `head_bar` | `Head_bar` | ❌ PCA treats these as different body parts. Cross-camera cov = 0. Multiview loss disabled without error. |
| `left_paw` | `LeftPaw` | ❌ Same failure. Both views are modelled independently. 3-D reconstruction silently degrades to single-view. |

There is no exception, no warning from Lightning Pose. The model will train to numerical convergence and produce predictions that look plausible while being geometrically wrong.

### The Master YAML Template Pattern

This pipeline enforces taxonomy consistency by maintaining a single authoritative `bodyparts` list in `config_template.yml`:

```yaml
# config_template.yml
bodyparts:
  - head_bar
  - left_paw
  - right_paw
```

The `dlc-setup` CLI command reads this list and:

1. **Validates at project creation:** If `projects/{project}/config.yaml` already exists (re-run scenario), its `bodyparts` list is checked against the master. Any extra or missing label halts with a specific error naming the offending strings.
2. **Propagates at replication:** `dlc_builder.py` copies the `bodyparts` block verbatim from the reference camera config to all secondary camera configs — it does not allow per-camera overrides.

### Adding or Renaming a Body Part

If your experimental protocol changes (e.g. you add a nose keypoint):

1. Edit `bodyparts` in `config.yml`.
2. Delete all existing DLC projects for all cameras in `model_weights/projects/`.
3. Re-run `behavior-pipeline step dlc-setup` (it will autonomously recreate all camera projects).
4. Re-label all frames from scratch.

There is no migration path that preserves existing labels across a bodypart rename. Attempting one will produce the silent mapping failure described above.

### Skeleton Definition Must Also Match

In addition to `bodyparts`, the `skeleton` field in `config_template.yml` defines the edges drawn in DLC's labeled video overlay and passed to Lightning Pose's skeleton loss. Each edge is a `[source, target]` pair using the same string names. Ensure these also match exactly:

```yaml
# config_template.yml
skeleton:
  - [head_bar, left_paw]
  - [head_bar, right_paw]
```

A mismatch between `bodyparts` and `skeleton` entries will cause DLC to silently drop skeleton edges from its diagnostic overlays — the labels will still be saved but you will lose the visual sanity-check of connected skeleton rendering.
