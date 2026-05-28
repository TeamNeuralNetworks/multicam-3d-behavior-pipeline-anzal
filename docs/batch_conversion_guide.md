# Batch Conversion Guide (`batch-ingest`)

Single-stage parallel video conversion pipeline for 3-camera 8-bit grayscale
MJPEG `.avi` behavioural recordings.

```
AVI (MJPEG)  →  MP4 (H.264 CRF 15 / preset slow / GOP 1)   ← working copy + optimal size-to-quality ratio
```

> **New default standard (CRF 15 / GOP 1 / Preset Slow):** empirical tests on
> 8-bit grayscale MJPEG sources show SSIM ≥ 0.987 and ~50 % file-size
> reduction versus the raw AVI.  The `slow` preset squeezes additional
> compression from the same CRF value at the cost of longer encode time.

All-keyframe encoding (GOP 1) eliminates B-frame temporal smearing, ensuring
every decoded frame is causally independent — a requirement for frame-level
behavioural analysis.

Optimised for **DeepLabCut**, **Lightning Pose**, and **Anipose**.

---

## Requirements

| Dependency | Version | Purpose |
|---|---|---|
| Python | ≥ 3.10 | f-strings, `dict` / `list` type hints |
| [FFmpeg](https://ffmpeg.org/download.html) | ≥ 5.0 | H.264 encoding, SSIM filter |
| `ffprobe` | ships with FFmpeg | Exact frame counting |

All Python packages are from the **standard library** — no `pip install` required.

Verify your installation:
```bash
ffmpeg -version
ffprobe -version
```

---

## Quick Start

```bash
python run_pipeline.py batch-ingest \
    --src-root      /data/RawRecordings \
    --analysis-root /data/cfr_15_converted
```

The pipeline walks **three levels deep** (`Date → Experiment → Trial`) and
processes every `.avi` it finds inside each Trial folder.

---

## Expected Source Directory Layout

```
<input_root>/
└── 2024-01-15/               ← Date (must match YYYY-MM-DD)
    └── ExpA/                 ← Experiment
        └── Trial_01/         ← Trial
            ├── FaceCam.avi
            ├── FrontCam.avi
            ├── SideCam.avi
            ├── FaceCam-relative times.txt
            ├── FrontCam-relative times.txt
            ├── SideCam-relative times.txt
            └── sync.mat      ← (optional)
```

> Date folders **must** match `YYYY-MM-DD`.  Others are skipped with a warning.

---

## Output Directory Layout

```
<output_root>/
├── conversion_ledger.csv          ← master audit log
└── 2024-01-15/
    └── ExpA/
        └── Trial_01/
            ├── FaceCam.mp4        ← H.264 working copy
            ├── FrontCam.mp4
            ├── SideCam.mp4
            ├── FaceCam-relative times.txt   ← mirrored (shutil.copy2)
            ├── FrontCam-relative times.txt  ← mirrored (shutil.copy2)
            ├── SideCam-relative times.txt   ← mirrored (shutil.copy2)
            └── sync.mat           ← mirrored (shutil.copy2)
```

### Auxiliary-file mirroring

All `.txt` and `.mat` files found in a Trial source directory are **copied
verbatim** into the corresponding Trial output directory using `shutil.copy2`
(preserving timestamps).  Pre-existing copies are skipped.  The source tree
is never modified.

---

## Single-Stage Conversion Details

| FFmpeg Flag | Value | Reason |
|---|---|---|
| `-c:v` | `libx264` | CPU H.264 encoder; universal DLC/Anipose compatibility |
| `-crf` | `15` | High quality, optimal size-to-quality ratio (≈ 50 % smaller than MJPEG, SSIM ≥ 0.987) |
| `-preset` | `slow` | Better compression ratio than `medium`; extra CPU cost paid once at ingest |
| `-g` | `1` | All-keyframe (GOP 1) — eliminates B-frame temporal smearing |
| `-pix_fmt` | `gray` | True 8-bit grayscale; no wasted chroma planes |
| `-fps_mode` | `passthrough` | Strict 1:1 frame mapping — no frames dropped or duplicated |
| `-movflags` | `+faststart` | Re-order MP4 atoms for fast frame-seek init in Python/OpenCV |
| `-an` | *(flag)* | Strip any phantom audio track |

> **Why GOP = 1?** With B-frames enabled (the FFmpeg default), a decoded frame
> depends on future frames for reference.  At the pixel level this creates
> acausal temporal smearing of ≈ 10–40 ms — unacceptable for precise
> behavioural timestamps.  All-keyframe encoding eliminates this entirely.

---

## Parallelism Architecture

```
                    ┌─────────────────────────┐
                    │   Main Thread            │
                    │  discover_trial_tasks()  │
                    │  submits as discovered   │
                    └────────────┬────────────┘
                                 │  submits N tasks
                    ┌────────────▼────────────┐
                    │  ThreadPoolExecutor      │
                    │  max_workers = workers   │
                    │                         │
                    │  Worker 1  Worker 2  …  │
                    │  [FFmpeg]  [FFmpeg]   …  │
                    └────────────┬────────────┘
                                 │  completed rows
                    ┌────────────▼────────────┐
                    │  LedgerWriter thread     │
                    │  Queue → CSV append      │
                    └─────────────────────────┘
```

**Streaming design:** the `ThreadPoolExecutor` is opened *before* the directory
walk so conversion workers start as soon as the first trial is discovered.
The main thread submits tasks and scans concurrently — critical for large
datasets where a "scan-all-first" approach would delay the first conversion
by minutes.

**Why `ThreadPoolExecutor` over `ProcessPoolExecutor`?**
- Each task is dominated by blocking `subprocess.run()` calls (FFmpeg), not Python CPU work.
- Threads release the GIL during `subprocess.run()`, giving true concurrency without Windows process-spawn overhead or pickling constraints.

---

## Quality Auditing

After each file completes:

| Metric | How computed |
|---|---|
| **AVI frame count** | `ffprobe -count_packets` (pre-conversion) |
| **MP4 frame count** | `ffprobe -count_packets` (post-conversion) |
| **Post-conversion mismatch** | `AVI_Frames − MP4_Frames` (0 = perfect) |
| **Inter-camera mismatch** | This cam's frames − cam-0 baseline frames |
| **SSIM (AVI vs MP4)** | FFmpeg `ssim` lavfi filter, `All:` value.  Both streams converted to `gray` before comparison. |

---

## CSV Ledger — Column Reference

| Column | Description |
|---|---|
| `Source_AVI` | Absolute path to the original `.avi` |
| `Converted_MP4` | Absolute path to the output `.mp4` |
| `Camera_Name` | Camera ID extracted from the AVI filename (e.g. `FaceCam`) |
| `AVI_Frames` | Frame count of source `.avi` |
| `MP4_Frames` | Frame count of output `.mp4` |
| `Frame_Mismatch` | `AVI_Frames − MP4_Frames` (0 = perfect) |
| `Trial_Cam_Mismatch` | This camera's frame count minus cam-0 baseline for this trial |
| `AVI_Size_MB` | Source file size in MB |
| `MP4_Size_MB` | Output file size in MB |
| `Total_Process_Time_Seconds` | Wall-clock seconds for conversion + SSIM combined |
| `CRF` | H.264 CRF value used |
| `SSIM` | Structural similarity score (0–1); values ≥ 0.98 are excellent |

One row is **appended immediately and flushed** after each file finishes.
The ledger writer runs on a dedicated daemon thread using a `queue.Queue`
— fully thread-safe, no file locking required.

---

## Resuming an Interrupted Batch

A file is skipped entirely if its `.mp4` already exists in the destination
with `size > 0`. Re-run the command with the same paths to pick up exactly
where it stopped. No duplicate CSV rows will be written for resumed files.

---

## Quality Control Plot

After a batch completes, generate a two-panel scatter plot from the ledger:

```bash
python run_pipeline.py visualize \
    --mode           qc-plot \
    --analysis-root  /data/Processed
```

This reads `conversion_ledger.csv` from `--analysis-root` and writes
`quality_analysis_plot.png` to the same directory.

**Panel 1 — File size:** AVI size (x) vs MP4 size (y).  Points below the
dashed `y = x` line represent compression savings.

**Panel 2 — SSIM distribution:** sequential file index (x) vs SSIM (y),
clamped to `[0.95, 1.00]`.  A red dashed line at `0.98` marks the quality
target — files below this threshold warrant re-inspection.

---

## Error Handling

- Every `subprocess.run()` call (FFmpeg, SSIM, ffprobe) is wrapped in `try/except`.
- A failing file logs the error to the console and the worker continues.
- Failed columns in the ledger are marked `ERROR`.
- An exception in one worker never affects other concurrent workers.

---

## Configuration Reference (`config.yml`)

```yaml
conversion:
  archive_crf:    15    # H.264 CRF (0=lossless … 51=worst; 15 = high quality, new default)
  archive_preset: slow  # Encoder preset; 'slow' gives best compression at cost of CPU time
  archive_gop:     1    # GOP = 1 → all-keyframe; eliminates B-frame temporal smearing
  archive_pix_fmt: gray # 8-bit grayscale; matches B&W MJPEG source
  workers:         3    # parallel FFmpeg processes (lower if CPU becomes saturated)
```

All values can be overridden at runtime:
```bash
python run_pipeline.py batch-ingest \
    --src-root      /data/RawRecordings \
    --analysis-root /data/cfr_15_converted \
    --crf 12 --preset medium --workers 6
```

---

## File Map

```
Behavior_Pipeline_Multicam/
├── run_pipeline.py              ← CLI entry point (`batch-ingest` subcommand)
└── pipeline/
    ├── batch_convert.py         ← conversion engine (this module)
    └── postprocess.py           ← QC plot (`plot_conversion_analysis`)
```


