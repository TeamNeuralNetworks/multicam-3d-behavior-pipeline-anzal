# convert_avi_to_mp4.py

Two-stage parallel video conversion pipeline for 3-camera 8-bit grayscale
MJPEG `.avi` behavioural recordings.

```
Stage 1:  AVI (MJPEG)  →  MKV (FFV1 lossless)    ← archival master
Stage 2:  MKV (FFV1)   →  MP4 (H.264 CRF 15)     ← working derivative
```

Optimised for **DeepLabCut**, **Lightning Pose**, and **Anipose**.

---

## Requirements

| Dependency | Version | Purpose |
|---|---|---|
| Python | ≥ 3.10 | f-strings, `dict` / `list` type hints |
| [FFmpeg](https://ffmpeg.org/download.html) | ≥ 5.0 | FFV1 encoding, H.264 encoding, SSIM filter |
| `ffprobe` | ships with FFmpeg | Exact frame counting |

All Python packages used are from the **standard library** — no `pip install` required (except optionally `imageio-ffmpeg` for auto-bundled FFmpeg).

Verify your installation:
```bash
ffmpeg -version
ffprobe -version
```

---

## Quick Start

1. **Edit the three user-configuration variables** near the top of the script:

   ```python
   SOURCE_ROOT               = Path(r"D:\data\raw")          # your .avi files
   DEST_ROOT                 = Path(r"D:\data\converted")    # all outputs go here
   MAX_CONCURRENT_CONVERSIONS = 3   # simultaneous FFmpeg processes
   ```

2. **Run:**

   ```bash
   python convert_avi_to_mp4.py
   ```

---

## Expected Source Directory Layout

```
SOURCE_ROOT/
└── 2024-01-15/               ← Date
    └── ExpA/                 ← Experiment
        └── Trial_01/         ← Trial
            ├── cam-0_session.avi
            ├── cam-1_session.avi
            ├── cam-2_session.avi
            ├── timestamps.txt
            └── sync.mat
```

The script walks **three levels deep** (`Date → Experiment → Trial`) and
processes every `.avi` it finds inside each Trial folder.

---

## Output Directory Layout

```
DEST_ROOT/
├── conversion_ledger.csv          ← master audit log
└── 2024-01-15/
    └── ExpA/
        └── Trial_01/
            ├── cam-0_session.mkv  ← Stage 1: lossless FFV1 archive
            ├── cam-0_session.mp4  ← Stage 2: H.264 working copy
            ├── cam-1_session.mkv
            ├── cam-1_session.mp4
            ├── cam-2_session.mkv
            ├── cam-2_session.mp4
            ├── timestamps.txt     ← copied from source (shutil.copy2)
            └── sync.mat           ← copied from source (shutil.copy2)
```

---

## Two-Stage Pipeline Details

### Stage 1 — Lossless Archive (AVI → MKV)

| FFmpeg Flag | Value | Reason |
|---|---|---|
| `-c:v` | `ffv1` | FFV1 lossless codec (ISO/IEC 9338) |
| `-level` | `3` | Enables multithreading + per-frame CRC error detection |
| `-g` | `1` | Every frame is a keyframe (required for lossless + random access) |
| `-pix_fmt` | `gray` | 8-bit grayscale; matches MJPEG source exactly |
| `-fps_mode` | `passthrough` | Strict 1:1 frame mapping — no frame dropped or duplicated |
| `-an` | *(flag)* | Strip any phantom audio track |

### Stage 2 — Working Derivative (MKV → MP4)

| FFmpeg Flag | Value | Reason |
|---|---|---|
| `-c:v` | `libx264` | CPU H.264 encoder; universal DLC/Anipose compatibility |
| `-crf` | `15` | Visually lossless quality for pose estimation |
| `-g` | `30` | Keyframe every 30 frames for exact DLC frame-seeking |
| `-pix_fmt` | `yuv420p` | Broadest decoder support; chroma is flat (source is grayscale) |
| `-fps_mode` | `passthrough` | Strict 1:1 frame mapping |
| `-movflags` | `+faststart` | Re-order MP4 atoms for fast frame-seek init in Python/OpenCV |
| `-an` | *(flag)* | No audio track |

> **Note on `yuv400p`:** True 4:0:0 grayscale H.264 is specified in the user
> requirements. To enable it, change `-pix_fmt yuv420p` to `-pix_fmt yuv400p`
> in `convert_ffv1_to_h264()`. If any downstream tool rejects the file,
> revert to `yuv420p` — with a grayscale source the chroma planes are flat
> either way.

---

## Parallelism Architecture

```
                    ┌─────────────────────────┐
                    │   Main Thread            │
                    │  discover_trial_tasks()  │
                    │  builds task list        │
                    └────────────┬────────────┘
                                 │  submits N tasks
                    ┌────────────▼────────────┐
                    │  ThreadPoolExecutor      │
                    │  max_workers =           │
                    │  MAX_CONCURRENT_CONVERSIONS
                    │                         │
                    │  Worker 1  Worker 2  … │
                    │  [S1→S2]  [S1→S2]   … │
                    └────────────┬────────────┘
                                 │  completed rows
                    ┌────────────▼────────────┐
                    │  LedgerWriter thread     │
                    │  Queue → CSV append      │
                    └─────────────────────────┘
```

**Why `ThreadPoolExecutor` over `ProcessPoolExecutor`?**
- Each task is dominated by blocking `subprocess.run()` calls (FFmpeg), not Python CPU work.
- Threads release the GIL during `subprocess.run()`, giving true concurrency without Windows process-spawn overhead or pickling constraints.

---

## Quality Auditing

After each file completes both stages:

| Metric | How computed |
|---|---|
| **AVI frame count** | `ffprobe -count_packets` (pre-conversion) |
| **MKV frame count** | `ffprobe -count_packets` (post Stage 1) |
| **MP4 frame count** | `ffprobe -count_packets` (post Stage 2) |
| **Post-conversion mismatch** | `AVI_Frames − MP4_Frames`  (0 = perfect) |
| **Inter-camera mismatch** | This cam's frames − cam-0 baseline frames |
| **SSIM (AVI vs MP4)** | FFmpeg `ssim` lavfi filter, `All:` value |

---

## CSV Ledger — Column Reference

| Column | Description |
|---|---|
| `Source_AVI` | Absolute path to the original `.avi` |
| `Archive_MKV` | Absolute path to the Stage-1 FFV1 `.mkv` |
| `Working_MP4` | Absolute path to the Stage-2 H.264 `.mp4` |
| `Camera_Name` | Normalised camera ID extracted from filename (e.g. `cam-0`) |
| `AVI_Frames` | Frame count of source `.avi` |
| `MKV_Frames` | Frame count of `.mkv` (Stage 1 output) |
| `MP4_Frames` | Frame count of `.mp4` (Stage 2 output) |
| `Post_Conversion_Mismatch` | `AVI_Frames − MP4_Frames` (0 = perfect) |
| `Trial_Cam_Mismatch` | This camera's frame count minus cam-0 baseline |
| `SSIM_Score_AVI_vs_MP4` | Structural similarity (0–1); values ≥ 0.99 are excellent |
| `AVI_Size_MB` | Source file size in MB |
| `MKV_Size_MB` | Stage-1 output size in MB |
| `MP4_Size_MB` | Stage-2 output size in MB |
| `Total_Process_Time_Seconds` | Wall-clock seconds for both stages combined |
| `CRF_Used` | H.264 CRF value applied in Stage 2 |

One row is **appended immediately and flushed** after each file finishes.
The ledger writer runs on a dedicated daemon thread using a `queue.Queue`
— fully thread-safe, no file locking required.

---

## Resuming an Interrupted Batch

A file is skipped entirely if both its `.mkv` **and** `.mp4` already exist
in the destination with `size > 0`. Re-run the script with the same paths
to pick up exactly where it stopped. No duplicate CSV rows will be written
for resumed files.

---

## Error Handling

- Every `subprocess.run()` call (Stage 1, Stage 2, SSIM, ffprobe) is wrapped in `try/except`.
- A failing file logs the error to the console and the worker continues.
- Failed columns in the ledger are marked `ERROR`.
- An exception in one worker never affects other concurrent workers.

---

## Configuration Reference

```python
# ── Change source / destination paths ────────────────────────────────────────
SOURCE_ROOT = Path(r"D:\data\raw")
DEST_ROOT   = Path(r"D:\data\converted")

# ── Throttle parallel FFmpeg processes ───────────────────────────────────────
MAX_CONCURRENT_CONVERSIONS = 3   # lower if Windows becomes unresponsive

# ── Stage-2 H.264 quality ────────────────────────────────────────────────────
H264_CRF = 15    # 0=lossless … 51=worst; 15 is visually lossless
H264_GOP = 30    # keyframe interval; 30 is standard for DLC

# ── Switch to true grayscale H.264 (check decoder support first) ─────────────
# In convert_ffv1_to_h264():
"-pix_fmt", "yuv400p",   # instead of "yuv420p"
```

---

## File Map

```
multicam_tracking/
├── convert_avi_to_mp4.py          ← main script
└── README_convert_avi_to_mp4.md   ← this file
```
