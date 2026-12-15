# Data Conversions and Mapping

This document explains the full mechanics of every data transformation in the pipeline: raw `.avi` → H.264 `.mp4`, DLC annotation → LP format, and single-camera project → synchronized multi-camera workspace.

---

## 1. FFmpeg Conversion (`behavior-pipeline ingest`)

### Why Re-encode?

Raw `.avi` files from multi-camera rigs are typically encoded as **MJPEG** (Motion JPEG). Each frame is an independent JPEG — there are no inter-frame references, no temporal compression. This makes them ideal for capture (no encoding latency, easy seek) but very large for storage and slow to decode frame-by-frame in Python.

The ingest step re-encodes to H.264 `.mp4` while preserving spatial fidelity for pose estimation.

### Complete Annotated FFmpeg Command

```bash
ffmpeg -y \
  -i   "{source.avi}"     \  # Input: MJPEG .avi
  -c:v libx264            \  # Encoder: H.264 via libx264
  -crf 15                 \  # Constant Rate Factor: 15 = near-lossless quality
                             # (0=lossless, 51=worst; 15 adds <0.2 px pose error vs. raw)
  -preset slow            \  # Encoder preset (default 'slow' in config_template.yml / --preset)
  -g   1                  \  # GOP (Group of Pictures) = 1 = ALL KEYFRAMES
                             # Every frame is an independently decodable I-frame
  -pix_fmt yuv420p        \  # Force 4:2:0 limited-range YUV (normalizes yuvj420p MJPEG)
  -fps_mode passthrough   \  # Preserve exact frame timestamps without VFR frame duplication/drop
  -an                     \  # Strip audio streams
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

### Source Directory Layout, Flexible Discovery, and Standalone Conversion

In default legacy mode (`behavior-pipeline ingest` without `--flexible-layout`, `--convert-only`, or `conversion.flexible_layout: true`), `ingest` scans `.avi` streams. When `.avi` files are nested four or more path components below a dropzone root (`<dropzone> / YYYY-MM-DD / Experiment_Name / Trial_Name / *.avi`), the top-level directory must match `^\d{4}-\d{2}-\d{2}$` (non-matching folders at depth `>= 4` are logged with `WARNING` and skipped); shallower `.avi` hierarchies (`1` to `3` components, such as `<dropzone>/*.avi` or `<dropzone>/trial/*.avi`) convert directly without requiring a date prefix.

For heterogeneous acquisition rigs with arbitrary directory depths or non-AVI recordings, pass `--flexible-layout` on the CLI, launch ingestion from `behavior-pipeline ui` Step 2 (`Ingest`), or configure `conversion` in `config.yml`:

```yaml
conversion:
  flexible_layout: true
  require_date_hierarchy: false               # Set true to continue enforcing top-level YYYY-MM-DD
  video_extensions: [".avi", ".mp4", ".mkv", ".mov"]
```

When `flexible_layout` or `video_extensions` is active (`discover_flexible_trials` in `ingest_adapters.py`), any directory at arbitrary nesting depth containing matching `.avi`, `.mp4`, `.mkv`, or `.mov` files (excluding pipeline-internal `RESERVED_DIRECTORIES`) is discovered as a trial and mirrored under `analysis_root` preserving its relative path.

#### Minimal Standalone Batch Video Conversion (`--convert-only`)

Operators who want to batch-convert recordings to all-keyframe H.264 `.mp4` with frame-count verification (`conversion_ledger.csv`) without configuring cameras, `bodyparts`, `config.yml`, or downstream Conda sub-environments can invoke `--convert-only` (which enables `--flexible-layout` automatically unless `--no-flexible-layout` is supplied and skips `config.yml` bootstrapping and `step preflight`):

```bash
behavior-pipeline ingest \
  --dropzone /path/to/raw_recordings \
  --output   /path/to/converted_mp4s \
  --convert-only \
  --no-smart-sync
```

Omit `--no-smart-sync` if `<Camera>-relative times.txt` hardware logs reside alongside the source videos and dropped-frame resampling is desired. In `behavior-pipeline ui`, the equivalent minimal workflow is available directly in Step 2 (`2. Ingest`) either by supplying **Raw Recordings Folder** and **Destination Output Folder** before saving Step 1, or by enabling **Convert videos only (skip sync check)** inside **Encoding & Sync Options**.

### The Auto-Crop Algorithm (Default)

Because hardware cameras often take varying amounts of time to process a "stop recording" trigger, raw `.avi` files in the same trial frequently have slightly different frame counts (usually trailing frames at the end). 
To prevent downstream alignment failures, `ingest` probes all cameras in a trial to find the minimum frame count, and automatically applies a tail-crop (`-vframes N`) to all H.264 outputs so they are exactly identical in length.

### Baseline Camera Selection

During the per-trial scan, one camera is designated the **baseline**: its frame count is used as the reference when computing the sync-crop target. The baseline is selected by matching `reference_camera` from `config.yml` against the AVI filenames (case-insensitive substring match). If no match is found, the first AVI alphabetically is used.

This replaces an older regex (`cam[-_]?0`) that only matched generic names like `cam0` or `cam-0` and never matched real lab camera names such as `SideCam`, `FrontCam`, or `MirrorSideCam`.

To configure:
```yaml
# config.yml
reference_camera: SideCam   # substring-matched against AVI stems at ingest time
```

### Smart Skip and Force Re-run

Every conversion worker validates existing MP4s before deciding whether to re-encode. This prevents `--force` from blindly overwriting fully-functional files alongside broken ones during a partial-failure re-run.

**Validation logic (applied whenever `dst_mp4` already exists and is non-empty):**

| Condition | Action | Log tag |
|---|---|---|
| `ffprobe` returns 0 or −1 frames on the MP4 | Re-encode — file is unreadable or empty | `[CORRUPT]` |
| Frame count differs from expected | Re-encode — file is truncated or has extra frames | `[STALE]` |
| Frame count matches expected | Preserve the file — skip re-encoding | `[SKIP]` |
| Frame count matches and `--force` was passed | Still skip — file is already correct | `[SKIP] (force-verified)` |
| Source AVI frame count unknown (ffprobe failed on source) | Preserve the file — but log a warning that stale validation was skipped | `[SKIP] (unverified)` |

The `(unverified)` case arises when `ffprobe` cannot read the source AVI (e.g. a corrupt container or an unsupported MJPEG variant). The existing MP4 is kept to avoid needlessly re-encoding potentially good data, but the warning in the log recommends running with `--force` to unconditionally re-encode that file.

**How "expected frames" is determined:**

- If the trial was auto-cropped for sync: `expected = end_frame` (the shortest-camera count)
- If no crop was applied: `expected = avi_frame_count` (pre-probed during `discover_trial_tasks()` — no extra ffprobe call at skip time)

A re-run after a partial failure (e.g. three cameras converted successfully, one crashed) will therefore only re-encode the one broken file. Everything previously completed is untouched.

### Hardware Timestamp Mapping

Smart sync maps each reference timestamp to the nearest source frame for each camera. The maximum permitted residual is 2 ms by default. A missing frame whose nearest neighbor falls outside the tolerance fails the trial. Source tables must contain a strictly increasing frame ID and timestamp for each recorded frame. The ingest receipt records the mapping and hashes of the published MP4s and timestamp files. Preflight recomputes the residuals from that mapping.

Use `--no-smart-sync` for direct conversion when the recording is already aligned.

**Camera name extraction for TSV lookup:**

Smart sync looks for a TSV file named `<camera>-relative times.txt` for each AVI. The camera name is extracted from the AVI filename stem using the following priority:

1. Named lab cameras matching the pattern `[Mirror][Side|Face|Front|Top|Bottom|Left|Right]Cam[N]` are matched first. The original capitalisation is preserved because the TSV filenames use it (e.g. `SideCam-relative times.txt`).
2. Generic numeric cameras (`cam-0`, `cam_1`, `cam2`) are matched second and normalised to lowercase.
3. If neither pattern matches, the full filename stem is used as-is.

This means `SideCam_trial01.avi`, `FaceCam.avi`, and `MirrorSideCam_2024-01-15.avi` all resolve to the correct camera names and find their TSVs correctly.

**Missing or incompatible timing evidence**

Timestamp modes require every participating physical camera to have a distinct sidecar file; token-boundary matching prevents substring collisions (for example, `Cam` never reuses `Cam_B_timestamps.csv`), and shared sidecar paths across two physical cameras are rejected during both smart-sync mapping and preflight verification. A virtual view inherits the shared source recording's timing when it uses that recording. Preflight fails for mismatched video lengths, missing cameras, or timing residuals above tolerance. Explicit `strict_sync: false` records a drift override for inspection. Triangulation always invokes `verify_trial_sync` (requiring `reference_camera`) and rejects drift overrides.

### Write-Access Pre-Flight Probe

Before any conversion work begins, `ingest` writes and immediately deletes a tiny sentinel file (`.bp_write_probe`) in the output directory. This confirms the pipeline can actually write to the destination path.

`os.access()` is unreliable on WSL → Windows NTFS mounts — it checks POSIX permission bits, which do not reflect Windows Defender Controlled Folder Access (CFA) blocks, OneDrive sync locks, or Windows ACL restrictions. The real write probe catches all three before any conversion starts, rather than partway through a multi-hour batch.

If the probe fails, the pipeline prints a formatted error box naming the exact cause and exits immediately. See [Known Issues Section 11](known_issues.md#11-wsl---windows-ntfs-write-permission-failures-cfa--onedrive--acls) for the resolution.

### Cross-Filesystem Encode Safety

During smart sync, FFmpeg encodes to a temporary file on the local filesystem first, then moves it to the destination. If the destination is on a WSL→Windows NTFS mount, a simple `rename` may fail due to Controlled Folder Access (CFA) locks or OneDrive sync. The pipeline falls back to `shutil.copyfile` in that case.

If both `rename` and `copyfile` fail (e.g. an active CFA block on the destination), the valid temporary encode is **preserved** at its temporary path rather than deleted. The error log will print the exact temp path so the file can be manually moved once the lock is released. This prevents losing a potentially hours-long encode to a transient filesystem lock.

### Conversion Ledger (`conversion_ledger.csv`)

Every `.avi` file processed — whether it succeeded, failed with a known error, or failed with an unhandled exception — produces exactly one row in `<analysis_root>/outputs/hardware_analysis/conversion_ledger.csv`. Columns:

| Column | Content |
|---|---|
| `Source_AVI` | Absolute path to the source `.avi` |
| `Converted_MP4` | Absolute path to the output `.mp4` |
| `Camera_Name` | Camera identifier extracted from the filename |
| `AVI_Frames` | Frame count of the source (or `ERROR` if ffprobe failed) |
| `MP4_Frames` | Frame count of the output (or `ERROR`) |
| `Frame_Mismatch` | `AVI_Frames − MP4_Frames` — should be 0 or equal to frames cropped for sync |
| `Trial_Cam_Mismatch` | This camera's frame count minus the baseline camera's frame count |
| `AVI_Size_MB` | Source file size |
| `MP4_Size_MB` | Output file size |
| `Total_Process_Time_Seconds` | Wall-clock time for this file's conversion |
| `CRF` | CRF value used |

> **Note on SSIM:** Structural Similarity (SSIM) is **not** in the conversion ledger. It is computed separately as a post-ingest audit step to keep conversion fast. See `behavior-pipeline ssim-audit` and [`docs/05_analytics_and_plots.md`](05_analytics_and_plots.md#12-grayscale-ssim-compression-audit-behavior-pipeline-ssim-audit).

### Completion Sentinels

Two sentinel files communicate ingest and preflight health to the pipeline state machine:

| File | Location | Meaning |
|---|---|---|
| `.ingest_complete` | `<analysis_root>/outputs/hardware_analysis/` | Written at the end of a zero-failures `ingest` run. The pipeline state check reads this file (not `conversion_ledger.csv`, which exists even after a mid-run crash). |
| `.preflight_failed` | `<trial_converted>/` (per trial) | Written per trial whenever synchronization sidecars fail to copy, hardware smart-sync alignment fails (falling back to standard FFmpeg transcoding so raw videos are still converted), or `verify_trial_sync` detects inter-camera drift/missing streams. Downstream steps automatically exclude `.preflight_failed` trials while allowing verified sibling trials in the same `run_*` batch to activate and proceed. |

If you need to force the pipeline to re-run ingest from scratch (for example after recovering from a disk-full crash), delete `.ingest_complete` from the `outputs/hardware_analysis/` directory. The ledger CSV can remain — conversion workers will validate existing MP4s via frame-count checks before re-encoding.

### Adopt: bootstrapping from pre-converted MP4s

> **Only needed when `ingest` was never run.** If you ran `ingest` normally, skip this entirely.

When MP4s already exist but the ingest side-files are missing, `step adopt` recreates them:

1. Walks the analysis root and discovers trial directories from MP4 filenames.
2. ffprobes every MP4 — flags corrupt files and trials where cameras have mismatched frame counts by writing `.preflight_failed` (same sentinel `preflight` and DLC use to exclude bad trials).
3. Writes a synthetic `conversion_ledger.csv` and `.ingest_complete` from the probe data.
4. Bootstraps `config.yml` with auto-detected camera names and `paths.analysis_root`.
5. Marks `ingest` as done in `pipeline_state.json`.

After `step adopt`, run `step preflight` as normal — trials with hardware TSV files get full sync validation; trials without TSVs are skipped.

Note that the synthetic ledger's `Source_AVI` column is `(adopted)` and `CRF` is `(unknown)` since there is no source AVI to compare against.

---

## 2. Temporal Synchronization and Adapter Modes (`sync.mode` & `step preflight`)

Both `ingest` (frame-drop resampling via `calculate_frame_mapping()`) and `step preflight` (mathematical drift validation) read the declarative `sync` block in `config.yml` (`SyncSpec` in `behavior_pipeline.pipeline.ingest_adapters`):

```yaml
sync:
  mode: aol_tsv                      # "aol_tsv" | "bonsai_tsv" | "generic_table" | "video_only"
  pattern: null                      # e.g. "{camera}-relative times.txt" or "{camera}_timestamps.csv"
  delimiter: null                    # e.g. "\t", ",", ";", or "\\s+" (auto-detected when null)
  timestamp_col: 2                   # 0-based column index or header column name (displayed 1-based in Web UI)
  frame_col: 0                       # 0-based column index, header name, or null (sequential 0..N-1)
  time_unit: s                       # "s" | "ms" | "us" | "ns"
  tolerance_ms: 2.0                  # Maximum permitted inter-camera drift in milliseconds
  externally_synchronized: false     # Required (true) before 3D triangulation in video_only mode
```

### Supported Synchronization Modes and Automatic Format Detection

1. **`aol_tsv` *(Web UI default preset)* and `bonsai_tsv` *(legacy alias)***:
   - Reads headerless 3-column tab- or whitespace-delimited `<Camera>-relative times.txt` files (`[frame_index, relative_time, system_time]`). In standard AOL rig recordings (e.g. `1\t0.000\t08-05-2026;09:35:26.3120`), Column 1 records 1-based frame counters, Column 2 records elapsed milliseconds, and Column 3 records wall-clock timestamps (`DD-MM-YYYY;HH:MM:SS.ffff`), which are converted directly into `float64` seconds (scaling Column 2 from milliseconds to seconds automatically when paired with `DD-MM-YYYY;HH:MM:SS.ffff` system timestamps).
   - Verifies each published frame against the corresponding hardware timestamp from every physical recording, and falls back seamlessly to `generic_table` column/delimiter overrides whenever an operator customizes `delimiter`, `frame_col`, or `timestamp_col`.
2. **`generic_table` *(including Bonsai CSV and custom `.txt` / `.csv` / `.tsv` sidecars)***:
   - Reads headered or headerless `.txt`, `.csv`, or `.tsv` sidecars located via `pattern` (supporting `{camera}` placeholders). Converts `timestamp_col` into seconds from ISO-8601 strings, `DD-MM-YYYY;HH:MM:SS.ffff` strings, or numeric `s`, `ms`, `us`, or `ns`, and validates frame indices in acquisition order.
3. **`video_only`**:
   - Validates container frame counts, frame rates, and relative presentation timestamps across cameras. Because matching MP4 playback timelines cannot prove that cameras started simultaneously at acquisition, `verify_trial_sync` records `acquisition_sync: "unverified"` unless `sync.externally_synchronized: true` is configured, and `step triangulate` refuses to reconstruct 3D coordinates until either acquisition timestamp sidecars or `sync.externally_synchronized: true` is provided.

### Automatic Candidate Discovery and 1-Based Web UI Indexing

When scanning or selecting a directory in `behavior-pipeline ui` Step 2 (`Ingest`), `inspect_sync_candidates()` (`GET /api/sync/inspect`) inspects trial folders for `.txt`, `.csv`, and `.tsv` files (excluding pipeline outputs such as `conversion_ledger.csv` and `sync_drift_report.csv`), groups per-camera `{camera}` sidecar patterns separately from non-camera auxiliary files (such as `encoder_log.txt`), and calls `detect_sync_file_format()` to infer:

- Column separator (`\t`, `,`, `;`, or whitespace, masking semicolons embedded inside `DD-MM-YYYY;HH:MM:SS.ffff` timestamps).
- Header row presence, 1-based column labels with sample values, frame index column, timestamp column, wall-clock format or numeric physical time unit (`s`, `ms`, `us`, `ns`), and estimated acquisition frame rate.
- Note on column indexing: `config.yml` and `SyncSpec` store **0-based** integer indices (`0, 1, 2, ...`), whereas the browser UI displays **1-based** column numbers (`Column 1`, `Column 2`, `Column 3`, ...) and translates automatically between the two representations.

### Smart-Sync Temporal Overlap Trimming and Isolated Pulse Recovery

During `ingest --smart-sync`, `calculate_frame_mapping()` (`batch_convert.py`) maximizes usable recordings without weakening synchronization guarantees:
- **Shared overlap window trimming**: Asynchronous camera thread start/stop overhang (for example, `SideCam` flushing 10–15 extra buffered frames after `FaceCam` stops recording) is automatically trimmed to the shared temporal intersection `[max_start_t - tolerance_s, min_end_t + tolerance_s]` before checking `<= tolerance_ms` residuals.
- **Isolated dropped-pulse omission**: When an acquisition stream drops isolated mid-trial frames (`<= 5%` of a `>= 20`-frame overlap, max consecutive streak `<= 10` frames), unmatched pulses are omitted synchronously across all views rather than duplicating stale frames or discarding the entire trial, ensuring every retained frame satisfies `<= tolerance_ms`.
- **Stop-flush row clamping and per-trial quarantine**: Minor stop-flush row-count differences (`<= max(5, 1%)` trailing rows) between timestamp logs and video containers are clamped to the common prefix; if a trial still exhibits genuine clock desynchronization, its videos are converted via standard FFmpeg fallback and quarantined individually with `.preflight_failed` while healthy trials in the batch are verified and activated.

---

## 3. DLC Annotation → LP Format Conversion

### CSV Schema Comparison

**DeepLabCut annotation output (multi-index CSV):**
```
scorer                                    unknown_scorer  unknown_scorer  ...
bodyparts                                       left_paw        left_paw  ...
coords                                                 x               y  ...
labeled-data 09-46-10_SideCam img0131.png        706.9           278.0  ...
```

**Lightning Pose input generated by this pipeline:**
```
scorer                                    unknown_scorer  unknown_scorer  ...
bodyparts                                       left_paw        left_paw  ...
coords                                                 x               y  ...
labeled-data/09-46-10_SideCam/img0131.png        706.9           278.0  ...
```

The LP CSV intentionally keeps a path-like row index. This lets Lightning Pose map a coordinate row back to the exact retained PNG under `labeled-data/`.

### Column Mapping Performed by `lp_builder.py`

| Operation | Detail |
|---|---|
| **Scorer preservation** | The scorer level is preserved from DLC, e.g. `unknown_scorer` |
| **Likelihood drop** | The `likelihood` column at level 2 is removed entirely. LP does not use likelihood annotations at training time |
| **Index normalization** | DLC's split index (`labeled-data`, folder, image) is joined into `labeled-data/<folder>/<image>` |
| **Complete-row filter** | Rows are kept only when every retained bodypart has complete x/y coordinates |
| **Header reformat** | Ensures `pd.read_csv(..., header=[0, 1, 2], index_col=0)` reads the file without error |

### Python Implementation Sketch

```python
# Simplified from lp_builder.py
df = read_dlc_csv_with_split_index(dlc_csv)

# 1. Drop likelihood level
df = df.drop(columns=[c for c in df.columns if c[2] == "likelihood"])

# 2. Drop rows with missing x/y for any retained bodypart
df = df.dropna(how="all")
df = df[df.apply(pd.to_numeric, errors="coerce").notna().all(axis=1)]

# 3. Keep exact relative PNG path for LP
df.index = ["/".join(str(v) for v in idx) for idx in df.index]
df.to_csv(lp_csv)
```

### Source, Project, and Output Copies

The pipeline deliberately separates label sources from training outputs:

| Location | Role | Updated by |
|---|---|---|
| `projects/<Cam>_DLC.../labeled-data/<trial>_<Cam>/CollectedData_*.csv` & `.h5` | Source annotations synchronized bi-directionally between the Web UI (`annotation_store.py`) and Napari CLI (`dlc-label`), with full canonical DLC `config.yaml` keys (`pcutoff`, `colormap`, etc.) | `behavior-pipeline ui` (Step 3) / `dlc-label` |
| `projects/LP_<Cam>_<tag>/CollectedData_<Cam>.csv` | Single-view LP training table | `build-lp --singleview` |
| `projects/multiview/LP_Multiview_<tag>/CollectedData_<Cam>.csv` | Multiview LP training table | `build-lp --multiview` |
| `<model_dir>/<tag>/single/model_<slot>/<Cam>/CollectedData_<Cam>.csv` | A copy inside a trained model slot (`paths.model_dir`, defaulting to `<workspace>/outputs/`) | `train` |
| `<trial>/predictions/<tag>/...` | Raw/EKS predictions inside the active run folder (`paths.analysis_root`) | `predict` / `eks` |
| `<trial>/labeled_videos/...mp4` | Diagnostic overlay video | `label-videos` |

`build-lp --force` refreshes the LP projects under `projects/`; it does not rewrite old training output folders, predictions, or rendered videos. If a corrected label appears unchanged, first check which copy you are viewing.

### Single-View vs. Multiview Refresh

`build-lp --singleview` rebuilds the per-camera LP projects. `build-lp --multiview` first rebuilds the per-camera projects in multiview mode and then scaffolds `projects/multiview/LP_Multiview_<tag>/`.

The multiview scaffold uses only frames that are fully labeled and common across all configured cameras. If one camera is missing a bodypart on a frame, that frame is dropped from the multiview LP CSVs.

---

## 4. Single-Camera DLC → Synchronized Multi-Camera Workspace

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
            f"labeled-data/{trial}_{secondary_camera}/img{frame_index:05d}.png",
                frame,
            )
     c. Copy DLC config fields: bodyparts, skeleton, numframes2pick
        → secondary_camera DLC config.yaml
4. Annotator manually labels secondary camera frames in DLC GUI
   (frames are spatially paired with reference camera frames by index)
```

**Guarantee:** Frame numbers are read from trial-scoped reference folders and mapped back to the source trial listed in the DLC config. This prevents stale generic folders such as `labeled-data/SideCam` from accidentally joining a multi-trial project.

### Native DeepLabCut-Free Multi-Camera Extraction and Atomic CSV/HDF5 Persistence

When using `behavior-pipeline ui` (Step 3: `Label`) or setting `annotation.backend: native` in `config.yml` (or when `bp_deeplabcut` is absent), two native modules execute inside `behavior-pipeline` without importing `deeplabcut`:

1. **`native_extractor.py`**: Selects reference frames per trial (`uniform`, `kmean` on `64x64` grayscale vectors via `sklearn.cluster.KMeans`, or `mixed` 50/50, plus incremental `add_frames`), resolves derived virtual cameras to their `source_camera` video via `resolve_camera_video_path()`, extracts synchronized `img{frame:05d}.png` files across all configured cameras in parallel (`ThreadPoolExecutor`), and writes canonical single-animal DeepLabCut `config.yaml` files (including `pcutoff`, `colormap`, `alphavalue`, `dotsize`, `TrainingFraction`, `bodyparts`, and `skeleton`) directly compatible with `napari-deeplabcut`.
2. **`annotation_store.py`**: Reads and writes per-trial multi-camera annotations atomically under an intra-process `threading.RLock` wrapping `fasteners.InterProcessLock` and sibling temporary-file replacement. Saved frames write both `CollectedData_<scorer>.csv` and `CollectedData_<scorer>.h5` (`key="df_with_missing"`), and synchronize newer edits bi-directionally across `.csv` and `.h5` so operators can switch seamlessly between the browser studio and `behavior-pipeline step dlc-label`. Saved tables emit the exact 3-level MultiIndex header `(scorer, bodyparts, coords)` and 3-tuple row index `("labeled-data", "<trial>_<Cam>", "imgNNNNN.png")` consumed by `format_utils._read_dlc_csv` and `lp_builder.py` (`step build-lp --singleview` and `--multiview`).

### Trial-Scoped Video Names in LP Projects

Raw trial videos often share the same basename, e.g. every trial contains `SideCam.mp4`. LP projects store all training videos in one `videos/` directory, so basename-only symlinks would collide.

The builder therefore writes collision-safe names:

```
projects/LP_SideCam_default_sv/videos/
├── 09-45-15_SideCam.mp4
├── 09-46-10_SideCam.mp4
└── 09-48-09_SideCam.mp4
```

If two trial folders have the same session name, a short stable hash is added. The final `_<Camera>` suffix is preserved because Lightning Pose's multiview session matching depends on it. Force rebuilding removes obsolete basename-only videos such as `SideCam.mp4` from generated LP video folders.

### Data Immutability and Provenance Artifacts

Raw `.avi` files are **never modified**. To maintain auditability across conversions, predictions, and triangulation:

- Non-destructive symlinks link trial videos into `projects/dlc_source_videos/` and `projects/LP_<Cam>_<tag>/videos/` (repairable across machines via `behavior-pipeline step repath-dlc`).
- Label readers (`dlc_builder.py` and `lp_builder.py`) prioritize `CollectedData_*.csv` over `.h5` files to avoid PyTables binary compatibility segfaults across environments.
- `<analysis_root>/pipeline_state.json` records step completion timestamps atomically under an inter-process lock.
- `<analysis_root>/outputs/hardware_analysis/conversion_ledger.csv` logs per-file frame counts, sizes, and transcoding durations, while `.metadata.json` sidecars and `*_model_provenance.txt` files record exact model checkpoints and ensemble slots alongside every generated prediction and 3D output.

---

## 5. Multi-Index CSV Schema (Reference)

All prediction and annotation CSVs in this pipeline use the DLC/LP 3-level MultiIndex column format:

```
Level 0 (scorer)    : model identifier string
Level 1 (bodyparts) : keypoint name (e.g. "head_bar", "left_paw")
Level 2 (coords)    : "x" | "y"   [annotations] or "x" | "y" | "likelihood" [predictions]
Row index           : either an integer frame number [predictions] or a relative image path [annotations]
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

For DLC annotation CSVs with split row indices, read with three index columns:

```python
df = pd.read_csv(
    "projects/SideCam_DLC.../labeled-data/09-46-10_SideCam/CollectedData_scorer.csv",
    header=[0, 1, 2],
    index_col=[0, 1, 2],
)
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

## 6. Strict Bodypart Taxonomy Enforcement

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
| `head_bar` | `head_bar` | Valid: PCA cross-camera covariance is computed accurately. |
| `head_bar` | `Head_bar` | Invalid: PCA treats these as distinct landmarks; cross-camera covariance is zeroed without raising an error. |
| `left_paw` | `LeftPaw` | Invalid: Both views are modeled independently and 3D multiview constraints degrade silently. |

There is no exception, no warning from Lightning Pose. The model will train to numerical convergence and produce predictions that look plausible while being geometrically wrong.

### The Master YAML Template Pattern

This pipeline enforces taxonomy consistency by maintaining a single authoritative top-level `bodyparts` list in `config.yml` and `config_template.yml`:

```yaml
# config_template.yml
bodyparts:
  - head_bar
  - left_paw
  - right_paw
```

The DLC and LP build steps read this list and:

1. **Sync at project creation/reopen:** If `projects/{project}/config.yaml` already exists, its `bodyparts` list is synchronized to the configured list before labeling.
2. **Propagates at replication:** `dlc_builder.py` copies the `bodyparts` block verbatim from the reference camera config to all secondary camera configs — it does not allow per-camera overrides.
3. **Filters active bodyparts:** During LP build, bodyparts with fewer than three complete global x/y labels are dropped in memory so empty or under-sampled bodyparts do not corrupt training splits.

### Adding or Renaming a Body Part

If your experimental protocol changes (e.g. you add a nose keypoint):

1. Edit `bodyparts` in `config.yml`.
2. Delete or archive existing DLC/LP projects for all cameras in `projects/`.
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
