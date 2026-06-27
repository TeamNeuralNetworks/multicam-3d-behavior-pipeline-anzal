# Changes Made By Codex

This file tracks code and test changes made by Codex in this conversation.
Update this file whenever Codex modifies the repository.

## 2026-06-28 (continued)

### Smart Force-Rerun: Frame-Count Validation

**`src/behavior_pipeline/pipeline/batch_convert.py`**
- `process_one_avi()`: replaced the old `if not force and dst_mp4.exists()` skip guard with frame-count validation. When an existing MP4 is found the worker now checks:
  - `mp4_n <= 0` → file is unreadable or empty → re-encode, log `[CORRUPT]`
  - `mp4_n != expected` (where `expected = end_frame` if the trial was auto-cropped, else the pre-probed AVI frame count) → frame count mismatch → re-encode, log `[STALE]`
  - `mp4_n == expected` → file is good → skip it and log `[SKIP] … already complete (N frames)`, even when `--force` is given (logs `force-verified` tag instead)
- `discover_trial_tasks()`: added `"avi_frames": n_frames` to every task dict so the pre-probed frame count travels to the worker without an extra ffprobe call.
- `run_batch_ingestion()`: passes `avi_frame_count=task.get("avi_frames", -1)` to every `pool.submit()` call.

This means `--force` no longer blindly re-encodes fully-functional MP4s alongside broken ones. Only actually corrupt or stale files are re-encoded in a partial-failure re-run.

---

### Reliability Fixes (C1 / C2 / H4 / H5 / H6 / H7)

**`src/behavior_pipeline/pipeline/batch_convert.py`**
- **C1** `calculate_frame_mapping()`: now logs the exact missing TSV filename before returning `{}`. Previously the function returned an empty dict silently, giving no indication of which camera's sync file was absent.
- **C2** `discover_trial_tasks()`: accepts an optional `ref_cam` parameter (camera name string from config). Baseline camera is selected by substring match against `ref_cam` rather than the `cam[-_]?0` regex, which never matched real lab camera names (`SideCam`, `FrontCam`, `MirrorSideCam`). Falls back to alphabetically-first AVI when `ref_cam` is not set.
- `run_batch_ingestion()`: accepts and forwards `ref_cam` to `discover_trial_tasks()`.
- **H4** `LedgerWriter`: added `_dropped` counter, incremented in `_writer_loop()` on every `OSError`. `stop()` logs a single `WARNING` with the total dropped count if non-zero, so operators have a clear signal that `conversion_ledger.csv` is incomplete.
- **H5** Ingest sentinel: `run_batch_ingestion()` now writes `outputs/hardware_analysis/.ingest_complete` at the end of a zero-failures run. `_sentinel_exists("ingest")` in `state.py` now checks this file instead of `conversion_ledger.csv`. The ledger CSV exists even after a mid-run crash, so it gave a false "ingest done" signal on pipeline resume — `.ingest_complete` is written only on clean completion.
- **H7** `mirror_aux_files()`: if copying any `*-relative times.txt` (hardware sync TSV) raises `OSError`, a `.preflight_failed` sentinel is immediately written to the destination trial directory. The preflight step can detect this sentinel rather than proceeding silently on a trial whose sync data is incomplete.

**`src/behavior_pipeline/core/state.py`**
- **H6** `save_state()`: now writes atomically. Serialises JSON to a sibling temp file via `tempfile.mkstemp()`, then renames it over the real `pipeline_state.json`. Previously `open("w")` truncated the file before writing; a kill/crash mid-serialise left a zero-byte (invalid JSON) state file that broke all subsequent pipeline state reads on resume.

**`src/behavior_pipeline/pipeline/orchestrator.py`**
- Passes `ref_cam=ref_cam` (from `cfg["reference_camera"]`) into `run_batch_ingestion()` so the baseline camera selection uses the config value consistently.

**`tests/test_batch_convert.py`**
- Updated two `fake_discover` stubs to accept the new `ref_cam=None` keyword argument.

---

### WSL → Windows NTFS Reliability Fixes

**`src/behavior_pipeline/core/utils.py`**
- Added `probe_write_access(directory)` — performs a real write probe (write + delete a sentinel file) before any pipeline step that writes to disk. Replaces the unreliable `os.access()` check, which cannot detect Windows Defender Controlled Folder Access blocks, OneDrive sync locks, or Windows ACL restrictions from WSL. On failure, prints an actionable bordered error message and exits with code 1.

**`src/behavior_pipeline/pipeline/orchestrator.py`**
- Added `probe_write_access(analysis_root)` call before both `ingest` and `preflight` dispatch.
- Wrapped `plot_crop_statistics()` call in try/except so a plot failure after successful conversion does not abort the ingest step.

**`src/behavior_pipeline/pipeline/batch_convert.py`**
- `mirror_aux_files`: replaced `shutil.copy2` with `shutil.copyfile` and added per-file OSError handling. `copy2` raises `OSError: [Errno 22] Invalid argument` on WSL → Windows NTFS mounts when trying to preserve file metadata. The fix prevents entire trials from being skipped when auxiliary TSV/MAT files fail to copy.
- Cross-filesystem move after FFmpeg encode: replaced `shutil.move` with `Path.rename` + `shutil.copyfile` fallback. `shutil.move` internally calls `copystat()` which fails on NTFS for the same reason.

**`src/behavior_pipeline/cli.py`**, **`src/behavior_pipeline/pipeline/lp_builder.py`**, **`src/behavior_pipeline/pipeline/preprocess.py`**, **`src/behavior_pipeline/pipeline/steps/eks.py`**, **`src/behavior_pipeline/pipeline/steps/anipose.py`**
- Replaced every remaining `shutil.copy2` call with `shutil.copyfile` across the pipeline. Metadata/timestamp preservation is never required for pipeline-internal copies and causes `OSError` on NTFS mounts from WSL.

---

### SSIM Extracted to Standalone Audit Module

**`src/behavior_pipeline/analytics/ssim_audit.py`** *(new)*
- New standalone module: `compute_ssim(avi, mp4)`, `run_ssim_audit(raw_root, analysis_root, output_csv, max_workers)`.
- Pairs every `.avi` in `raw_root` with its `.mp4` in `analysis_root` by relative path (same subfolder structure, extension swapped).
- Computes FFmpeg SSIM (grayscale, `All:` score) for each pair in parallel using `ThreadPoolExecutor`.
- Writes a CSV report with columns: `Source_AVI`, `Converted_MP4`, `Trial`, `Camera`, `SSIM`, `Status`.
- On completion logs a summary: count of OK / failed / timed-out, and min / mean / max score for successful pairs.

**`src/behavior_pipeline/analytics/__init__.py`**
- Exported `run_ssim_audit` and `compute_ssim`.

**`src/behavior_pipeline/pipeline/batch_convert.py`**
- Removed `calculate_ssim()` function.
- Removed `SSIM` column from `LEDGER_COLUMNS`.
- Removed SSIM computation block from `process_one_avi()`. Conversion workers no longer run a second FFmpeg pass per file, roughly halving wall-clock time on large batches.

**`src/behavior_pipeline/cli.py`**
- Added `ssim-audit` subcommand with `--raw`, `--converted`, `--output`, `--workers` arguments.

---

### Matplotlib Backend Fix (WSL headless)

**`src/behavior_pipeline/cli.py`**
- Added `os.environ.setdefault("MPLBACKEND", "Agg")` before any imports. Forces the non-interactive file-only backend regardless of import order. Prevents `TclError: no display name` and `xcb` platform plugin crashes in WSL sessions without `$DISPLAY`. All plots are still saved to disk — behaviour is unchanged.

**`src/behavior_pipeline/analytics/metrics.py`**
- Fixed four bare `plt.close()` calls to `plt.close(fig)`. Bare `plt.close()` closes matplotlib's internal "current" figure pointer, which may not be the figure just created. In loops this caused silent figure accumulation until the 20-figure `RuntimeWarning` fired.

---

### Preflight False-Positive Fix

**`src/behavior_pipeline/pipeline/preflight.py`**
- Removed the hard-fail truncation check that raised `IngestError` when `MP4_Frames < TSV_max_frame`. After auto-crop sync, MP4 frames will always be less than or equal to the raw TSV frame count — this is expected behaviour, not truncation. The check now logs an info message only.

**`tests/test_preflight_sentinels.py`**
- Updated `test_ingest_error_on_truncated_mp4` → `test_mp4_frame_count_below_tsv_logs_not_raises` to reflect correct behaviour.
- Removed stale `calculate_ssim` monkeypatches from two `process_one_avi` tests.

---

### Documentation

- `docs/05_analytics_and_plots.md`: Added §1b SSIM Quality Audit — command, flags, output columns, score interpretation table, how the pairing and grayscale comparison work.
- `docs/known_issues.md`: Added §11 WSL → Windows Write Permission Failures (CFA / OneDrive / ACLs) and §12 Matplotlib crashes in WSL headless sessions.
- `docs/02_data_conversions_and_mapping.md`: Added write-access probe explanation, conversion ledger column reference table, and SSIM-is-separate note.
- `docs/daily_lab_routine.md`: Added optional SSIM audit step with example command and score guidance.
- `README.md`: Added `ssim-audit` to quick-start command sequence and added Step 1b walkthrough block.

## 2026-06-16

### `src/behavior_pipeline/pipeline/orchestrator.py`

- Fixed `train` after GUI-launch changes.
  - Removed local `sys`/`subprocess` imports from `_dispatch` that shadowed module-level imports and caused `local variable 'sys' referenced before assignment` in the training branch.
- Fixed DLC/Napari label GUI launch.
  - Trial labeling subprocesses now call `deeplabcut.label_frames(..., image_folder=<trial_folder>)` followed by `napari.run()` so the GUI blocks until the user closes it.
  - Removed temporary hiding/unhiding of unrelated `labeled-data` folders during the GUI loop.
  - Added WSL-safe GUI environment defaults for software Qt/OpenGL rendering and a writable Matplotlib cache directory.
- Fixed multi-trial DLC reference frame extraction.
  - `dlc-setup` now forces DLC `video_sets` to use the pipeline's unique per-trial symlink names before extracting frames.
  - DLC frame extraction now preserves symlink names during extraction so DeepLabCut cannot collapse multiple trial videos into the same camera-named folder.
  - Reference frames are extracted one trial video at a time, so `annotation.num_frames: 250` across 3 trials yields 83 frames in each trial-scoped folder instead of one stale generic camera folder.
  - Existing DLC projects now extract missing trial-scoped folders instead of silently accepting a bad prior extraction.
  - The trial-by-trial labeling GUI loop now ignores stale `labeled-data` folders that are not present in the DLC config.

### `src/behavior_pipeline/pipeline/dlc_builder.py`

- Hardened secondary DLC project builds.
  - Secondary projects now keep config `video_sets` aligned with the same unique folder names used for extracted frames.
  - `MirrorSideCam` fallback still reads from `SideCam.mp4` but writes to `MirrorSideCam`-named trial folders.
  - Secondary extraction now ignores stale reference folders, requires exact label/image frame-name agreement, and errors clearly on unparseable or out-of-range frame numbers.

### `src/behavior_pipeline/pipeline/lp_builder.py`

- Fixed DLC-to-Lightning Pose project builds for multi-trial labeling.
  - `build_lp_from_dlc()` now aggregates every labeled DLC trial folder with a `CollectedData_*.csv` instead of silently using only the first folder.
  - The combined LP CSV preserves each trial folder in the image paths so all copied/symlinked frames resolve under the LP project.

### `tests/test_cli_frame_selection.py`

- Updated the CLI step test stub to accept the current `run_step` keyword arguments.

### `tests/test_dlc_bodyparts.py`

- Added coverage that the DLC label subprocess opens a specific trial folder, calls `napari.run()`, applies GUI-safe environment defaults, and restores the DLC config.

### `tests/test_lp_builder.py`

- Added coverage that LP builds aggregate labeled frames from multiple DLC trial folders.

## 2026-06-15

### `src/behavior_pipeline/analytics/kinematics.py`

- Refactored `visualize-3d` rendering.
  - Separated static 3D trajectory plot generation (`_render_static_plot`) from animated rendering.
  - Enabled static plot generation alongside parallel video rendering.
  - Upgraded parallel renderer to log progress via `logger.info` instead of `print()`.

### `src/behavior_pipeline/cli.py`

- Added `visualize-3d` rendering controls.
  - `behavior-pipeline phase 3d` and `behavior-pipeline step visualize-3d` now accept `--parallel`, `--no-parallel`, `--n-workers`, and `--trail-len` arguments.

### `src/behavior_pipeline/pipeline/orchestrator.py`

- Optimized `visualize-3d` step.
  - `visualize-3d` now defaults to parallel rendering (`parallel=True`).
  - Threaded new visualization options (`parallel`, `n_workers`, `trail_len`) down to the rendering backend.

### `src/behavior_pipeline/pipeline/orchestrator.py`

- Fixed pipeline prediction CSV collection.
  - Replaced `litpose predict` subprocess launches with the internal `lp_predict_video` launcher so each trial writes to an explicit temporary output directory.
  - Removed reliance on `+eval.predict_vids_dir`, which Lightning Pose ignores for video prediction.
  - Requires the expected per-video prediction CSV after each successful subprocess and raises a hard error if it is missing, preventing false `[PASS] predict` runs.
  - Preserves the documented destination layout under `trial/predictions/<tag>/model_<slot>/<camera>.csv`, including `MirrorSideCam` fallback predictions sourced from `SideCam.mp4`.
- Fixed `behavior-pipeline step label-videos`.
  - Prevents `label-videos` from being misrouted into the interactive DLC camera-labeling branch.
  - Raises a clear error when no top-level prediction CSVs are available to render, instead of silently passing with no overlay videos.
- Updated `behavior-pipeline step eks` provenance.
  - Preserves canonical per-slot raw prediction CSVs under `trial/predictions/<tag>/model_<slot>/<camera>.csv`.
  - Writes byte-for-byte per-slot EKS input sidecars as `trial/predictions/<tag>/model_<slot>/<camera>_eks_input.csv`.
  - Expands top-level EKS provenance with resolved trial path, model tag, camera, selected slots, used slot CSVs, sidecar paths, official Paninski function name, and `smooth_param`.
- Hardened prediction and EKS step failure handling.
  - Prediction subprocess output is now written to deterministic per-slot log files and failure messages point at those logs.
  - Prediction temporary folders now include a deterministic relative trial-path slug, preventing collisions when different nested trials share the same folder name.
  - Prediction now defaults to one active subprocess at a time while retaining the existing VRAM check, reducing accidental GPU oversubscription.
  - `eks` now raises a clear error when no smoothed outputs are produced, preventing false `[PASS] eks` runs.
- Fixed `label-videos` for Paninski EKS CSVs.
  - Overlay rendering now detects DLC/Lightning Pose/Paninski MultiIndex CSV headers.
  - Paninski diagnostic columns are ignored for body-part discovery while canonical `x`, `y`, and `likelihood` columns are rendered normally.
  - The failure message is clearer when a prediction CSV contains no usable pose `x/y` pairs.
- Fixed trial-aware Anipose triangulation.
  - `triangulate` now writes an active Anipose config that matches per-trial `pose-2d` / `pose-3d` folders.
  - `triangulate` now fails loudly if Anipose exits successfully without producing per-trial `pose-3d` CSVs.
  - `visualize-3d` now discovers per-trial `pose-3d` outputs while preserving legacy root-level `pose-3d` support.

### `src/behavior_pipeline/pipeline/eks_smoother.py`

- Replaced the local NumPy/RTS production smoother with the official Paninski Lab `ensemble-kalman-smoother` package.
  - Uses `eks.singlecam_smoother.ensemble_kalman_smoother_singlecam`.
  - Converts model-slot prediction CSVs into Paninski `MarkerArray` input shape `(n_models, 1, n_frames, n_keypoints, 3)`.
  - Writes the compatibility ensemble mean CSV and the Paninski-smoothed EKS CSV while preserving existing output paths.
  - Raises a clear error if the official package is unavailable.

### `src/behavior_pipeline/pipeline/format_utils.py`

- Updated `eks_to_anipose_h5()`.
  - Filters Paninski diagnostic columns before writing Anipose HDF5 files.
  - Preserves only canonical `x`, `y`, and `likelihood` pose coordinates for Anipose.
  - Raises a clear error if an EKS CSV contains no canonical pose coordinates.

### `pyproject.toml`

- Added `ensemble-kalman-smoother` as a required project dependency.
- Configured pytest to collect active tests from `tests/`, excluding archived historical tests from default `pytest` runs.

### `src/behavior_pipeline/pipeline/__init__.py`

- Corrected the `eks_smoother` description to identify the Paninski Lab integration instead of the old native NumPy smoother.

### `README.md`

- Updated EKS documentation to state that smoothing uses the official Paninski Lab `ensemble-kalman-smoother` and records per-slot EKS input sidecars.

### `src/behavior_pipeline/pipeline/lp_predict_video.py`

- Added an internal Lightning Pose video prediction launcher.
  - Calls `Model.from_dir2()` and `predict_on_video_file(..., output_dir=..., compute_metrics=False)` directly.
  - Keeps `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for PyTorch 2.6 checkpoint compatibility.

### `tests/test_lp_predict_video.py`

- Added coverage that the internal prediction launcher passes explicit output directories, disables metric computation, forwards Hydra overrides, and sets the PyTorch checkpoint-loading compatibility flag.

### `tests/test_orchestrator_force.py`

- Updated prediction coverage for the internal launcher.
  - Confirms bare `predict --force` still schedules all completed model slots.
  - Confirms successful prediction CSVs are moved into the per-trial model-slot namespace.
  - Confirms missing CSVs fail loudly.
  - Confirms `MirrorSideCam` fallback from `SideCam.mp4` saves as `MirrorSideCam.csv`.
  - Confirms prediction logs are written, relative-path slugs prevent temp directory collisions, and prediction concurrency defaults to one active process.
- Added coverage that `label-videos` dispatches to the overlay renderer and fails clearly when `eks` has not written renderable top-level prediction CSVs.
- Added coverage that selected-slot EKS writes per-slot sidecars and resolved provenance.
- Added coverage that EKS fails when zero outputs are produced while still allowing partial-camera success when at least one output is smoothed.

### `tests/test_format_utils.py`

- Added Anipose conversion regression coverage for Paninski diagnostic-column filtering.
- Added checks that the required EKS dependency and active pytest testpaths are declared.

### `tests/test_eks_smoother.py`

- Replaced local-smoother expectations with Paninski-only coverage.
  - Confirms the official Paninski smoother boundary is called.
  - Confirms MarkerArray conversion shape, keypoints, fields, and model count.
  - Confirms schema mismatches and missing official dependencies fail clearly.

## 2026-06-12

### `src/behavior_pipeline/cli.py`

- Updated `behavior-pipeline ingest --dropzone`.
  - It now accepts one or more raw-data folders after a single `--dropzone`.
  - The parsed dropzone list is passed through to batch ingestion unchanged.
- Ensures the ingest output root exists before bootstrapping `config.yml`.

### `src/behavior_pipeline/pipeline/batch_convert.py`

- Updated `run_batch_ingestion()`.
  - Accepts either one source root or a sequence of source roots.
  - Preserves the previous mirrored output layout when only one dropzone is supplied.
  - Namespaces each source under `analysis_root / <dropzone_folder_name>` when multiple dropzones are supplied, preventing same-named trials from different folders overwriting each other.
  - Handles duplicate dropzone folder names by suffixing later namespaces.

### `src/behavior_pipeline/pipeline/dlc_builder.py`

- Fixed `_prune_unlabeled_frames()` for DLC HDF5 files with MultiIndex columns.
  - Cleaned label files are now rewritten with Pandas fixed-format HDF instead of table-format HDF, avoiding `cannot use a multi-index on axis [1]` failures.
  - If a previous failed run left the DLC HDF5 unreadable, pruning now recovers from the neighboring `CollectedData_*.csv` and rewrites a clean HDF5 file.
  - If a previous failed run left the DLC HDF5 readable but with a malformed index, pruning now detects that the index lacks `imgNNNNN.png` names and repairs the HDF5 from CSV.
  - DLC CSV files whose row index is split across `labeled-data,<camera>,imgNNNNN.png` columns are now parsed correctly.
  - Label files are rewritten before unlabeled PNGs are deleted, preventing image/label desynchronization if a rewrite fails.
  - Pruning now refuses to delete all extracted images when no labeled coordinate rows can be detected.
- Updated `build-secondary` trial resolution.
  - Generic single-video DLC folders such as `labeled-data/SideCam` now map back to the only active trial when the analysis root contains exactly one trial.
  - Generic folders in multi-trial runs now map through the reference DLC config's resolved video path when it points at a discovered trial.
  - Generic folders still fail clearly if neither the folder name nor the reference DLC config can identify a discovered trial.
  - If reference PNGs were deleted by an earlier failed prune but labeled CSV/HDF rows still exist, `build-secondary` restores the missing reference images from the source video before syncing secondary frames.
  - `build-secondary` now raises if no secondary DLC project can be created or updated, preventing false `[PASS] build-secondary` runs.

### `src/behavior_pipeline/pipeline/orchestrator.py`

- Fixed `behavior-pipeline step train` crashing before launch with local import shadowing errors.
  - Removed inner `import shutil`, `import os`, `import sys`, and `import json` statements that shadowed module-level imports across `_dispatch()`.
- Updated `train`.
  - Adds `eval.predict_vids_after_training=false` and `eval.save_vids_after_training=false` Hydra overrides to every Lightning Pose training launch.
  - Passes those overrides through Lightning Pose's required `--overrides` flag so the `litpose train` CLI accepts them.
  - Launches training through the internal skip-evaluation runner instead of the `litpose train` CLI.
  - This prevents Lightning Pose from crashing after successful max-epoch training during its unconditional built-in train/val/test prediction pass on PyTorch 2.6 checkpoint loading.
  - Model-slot completion detection now accepts existing skip-evaluation outputs that contain `config.yaml` and at least one `.ckpt` even if no `train_status.json` was written by an older run.
- Updated `predict`.
  - Raises a clear error when no completed model slots are found, instead of logging per-camera warnings and reporting `[PASS] predict`.
  - Passes Lightning Pose prediction overrides through the required `--overrides` flag.
  - Uses Hydra append syntax for `+eval.predict_vids_dir=...`, since Lightning Pose's structured config does not define that key.
  - Adds `--overwrite` and `--skip_viz` to pipeline-managed prediction launches.
  - Treats bare `--force` as "rerun all completed model slots"; explicit slot selections like `--force 0,1` still restrict prediction to those slots.
  - Tracks each background prediction process's model slot so model_0/model_1 CSVs are filed under the correct prediction directory.
  - Sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for Lightning Pose prediction subprocesses so PyTorch 2.6 can load checkpoints containing Lightning/OmegaConf metadata.

### `src/behavior_pipeline/pipeline/lp_builder.py`

- Fixed LP project image paths for secondary DLC folders.
  - `build-lp` now copies/symlinks frames into `labeled-data/<DLC frame folder>/`, matching the relative image paths written into `CollectedData_<camera>.csv`.
  - This fixes Lightning Pose training failing with missing files such as `labeled-data/11-14-48_FaceCam/img00631.png`.
- Generated LP configs now set `eval.predict_vids_after_training: false`; pipeline-managed inference remains in `behavior-pipeline step predict`.

### `src/behavior_pipeline/pipeline/lp_train_skip_eval.py`

- Added an internal Lightning Pose training launcher.
  - Mirrors the Lightning Pose CLI config loading and override handling.
  - Calls `lightning_pose.train.train(..., skip_evaluation=True)` so training can finish cleanly while inference remains delegated to the pipeline `predict` step.
  - Writes `train_status.json` after successful training so downstream `predict` can discover completed model slots.

### `tests/test_batch_convert.py`

- Added tests for single-root and multi-root ingest layout.
  - Confirms single-dropzone output paths are unchanged.
  - Confirms multiple dropzones are gathered into one analysis root with per-dropzone namespaces.

### `tests/test_dlc_builder.py`

- Added tests for safe DLC HDF5 pruning, unreadable and malformed HDF recovery from CSV, split-index DLC CSV parsing, no-label prune safety, generic labeled-data mapping, unknown generic folder failure, and `build-secondary` fail-loud behavior when no secondary project is built.

### `tests/test_orchestrator_force.py`

- Added a train dispatch smoke test that verifies the Lightning Pose command is reached without the `shutil` scoping crash.
- Added coverage that train launches disable Lightning Pose post-training prediction and that predict fails clearly when no completed model slots exist.
- Added coverage that model-slot completion can be inferred from a config plus checkpoint when a status sentinel is absent.
- Added coverage that bare `predict --force` schedules all completed slots, launches Lightning Pose with `--overrides`, and sets the PyTorch checkpoint-loading compatibility flag.

### `tests/test_lp_train_skip_eval.py`

- Added coverage that the internal Lightning Pose launcher calls the training API with `skip_evaluation=True`.
- Confirms the launcher writes `train_status.json` after successful training.

### `tests/test_lp_builder.py`

- Added coverage that LP CSV image paths resolve to actual copied/symlinked frame files when DLC frame folders include trial-specific names.
- Confirms generated LP configs disable Lightning Pose post-training prediction.

### `tests/test_cli_frame_selection.py`

- Added `test_ingest_accepts_multiple_dropzones()`.
  - Confirms CLI parsing passes multiple `--dropzone` paths into ingestion.

### `README.md`

- Updated ingest documentation.
  - Documents listing several folders after `--dropzone`.
  - Explains that multi-dropzone ingest gathers all sources into one timestamped `run_...` folder and namespaces each source by dropzone folder name.

### `docs/daily_lab_routine.md`

- Added a daily workflow example for multi-dropzone ingest.

### Verification Run

- Ran:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_batch_convert.py tests/test_cli_frame_selection.py -q`
  - `9 passed in 0.48s`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m py_compile src/behavior_pipeline/cli.py src/behavior_pipeline/pipeline/batch_convert.py`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m behavior_pipeline.cli ingest --help`

## 2026-06-11

### `src/behavior_pipeline/pipeline/dlc_builder.py`
- Added initial `_prune_unlabeled_frames` logic for deleting unlabeled reference-camera frames before secondary synchronization.
- Added auto-wipe logic to `build-secondary`: any orphaned frames that were deleted from the reference camera are now automatically wiped from secondary projects before syncing, removing the need to manually delete the `projects` folder.

### `src/behavior_pipeline/pipeline/orchestrator.py`
- Fixed a bug where DeepLabCut's Napari GUI spawned duplicate labeling layers (one from config, one from image folder). The script now clears empty points layers before loading images to preserve manual blocking without duplication.
- Fixed a silent failure bug in the training orchestrator. If a Lightning Pose model crashed due to CUDA OOM or empty datasets while waiting in the background queue, it was previously ignored. The `procs` poll loop now strictly validates exit codes and explicitly crashes the pipeline if any background model fails.
- Added `--training-mode serial-slots` scheduling support. Allows models to be trained strictly slot-by-slot with hard barriers across all cameras.

### `src/behavior_pipeline/cli.py`
- Added `--training-mode` flag for the `train` step to toggle between `parallel` (aggressive) and `serial-slots` (safe, sequential execution).

## 2026-06-10

### `src/behavior_pipeline/pipeline/orchestrator.py`

- Updated `resolve_paths()` so `labeling_trial_dir` can resolve to `analysis_root` directly when `active_analysis_root` points at a flat trial directory containing `.mp4` or `.avi` files.
  - This fixes `dlc-setup` failing with `labeling_trial_dir not found` for ingested folders like `run_20260610_133113/SideCam.mp4`.
- Added `_configured_bodyparts(cfg)`.
  - Reads canonical top-level `bodyparts` from `config.yml`.
  - Falls back to legacy `annotation.bodyparts` if the top-level key is absent.
- Added `_require_configured_bodyparts(cfg)`.
  - Raises a clear error before `dlc-setup` if no bodyparts are configured.
- Added `_validate_dlc_bodyparts(dlc_cfg, expected, config_path)`.
  - Rejects DLC projects with empty bodyparts.
  - Rejects existing DLC projects whose bodyparts differ from `config.yml`.
  - Error messages now explain that the broken DLC project should be deleted/recreated by rerunning `dlc-setup`.
- Updated `dlc-setup`.
  - Uses top-level `bodyparts` instead of only `annotation.bodyparts`.
  - Validates existing DLC project configs before reusing them.
  - Writes configured bodyparts and skeleton into newly created DLC project configs.
  - Delays importing DeepLabCut until after local config/video validation.
- Updated `dlc-label` and secondary label steps.
  - Validate the target DLC config before opening napari.
  - Fail early with a readable error if bodyparts are empty or mismatched, instead of surfacing DLC/napari errors like `nan`.
  - Delay DeepLabCut/napari environment switching until after DLC config validation.
- Updated `build-secondary`.
  - Calls `_require_env("deeplabcut", "build-secondary", "DEEPLABCUT")` before invoking `dlc_builder.auto_build_dlc()`.
  - This makes `build-secondary` use the registered DLC environment auto-switch instead of failing with the builder's manual "activate DLC conda environment" message.
- Updated `run_step()` / `_dispatch()`.
  - Threads the `force` argument from `run_step()` into `_dispatch()`.
  - Fixes `behavior-pipeline step train` failing with `name 'force' is not defined` when the train branch checks whether to skip completed model outputs.
- Added bounded Lightning Pose model slots.
  - Normal `behavior-pipeline step train` now fills the first incomplete/free slot from `model_0` through `model_4`.
  - `behavior-pipeline step train --n <count>` now trains until `<count>` complete model slots exist, up to five total slots.
  - `--n` skips already complete slots and only trains the missing/incomplete slots needed to reach the requested count.
  - Each camera/tag model is stored under `outputs/LP_<camera>_<tag>/model_<slot>/`.
  - Once all five slots are complete, training skips and instructs the user to retrain a selected slot.
  - `--force 0` retrains model slot 0; comma/list forms like `--force 0,2`, `--force [0,2]`, and `--force [0, 2]` are parsed as explicit slot selections for multi-slot retraining.
- Updated `predict`.
  - Discovers completed model slots below each `outputs/LP_<camera>_<tag>/` directory.
  - By default predicts with every completed slot.
  - With `--force <slot-list>`, predicts only the selected slots.
  - Stores raw predictions under `trial/predictions/<tag>/model_<slot>/<camera>.csv` with per-slot provenance files.
- Updated `eks`.
  - By default gathers all available per-slot predictions for each camera.
  - With `--force <slot-list>`, gathers only the selected slot predictions.
  - Passes selected prediction CSVs together into the ensemble smoother instead of smoothing only after a pre-average.
  - Writes the ensemble mean to the compatibility path `trial/predictions/<tag>/<camera>.csv`.
  - Writes the uncertainty-aware smoothed output to `trial/predictions/<tag>/<camera>_eks.csv`.
  - Writes `*_eks_model_provenance.txt` listing all model-slot prediction CSVs used.
- Added model-slot helpers.
  - `_parse_model_slots(force)`, `_model_slot_dir()`, `_available_model_slots()`, `_select_next_training_slot()`, `_complete_training_slots()`, `_select_training_slots_for_count()`, and `_model_slot_label()`.
- Added `REPEATABLE_STEPS = {"train", "predict", "eks"}`.
  - Prevents the state file from skipping these steps before their model-slot logic runs.
  - Allows repeated `train` calls to fill the next model slot even after the train step was previously marked done.
- Removed a local `import yaml` inside `_dispatch()`.
  - This prevented Python from treating `yaml` as a local variable throughout `_dispatch()` and fixed `UnboundLocalError`.
- Added configurable DLC frame selection for `dlc-setup`.
  - `frame_selection=None` keeps the previous DLC uniform extraction behavior.
  - `frame_selection="kmean"` maps to DeepLabCut's `algo="kmeans"`.
  - `frame_selection="mixed"` extracts a 50/50 uniform/kmeans mix, deduplicates frame filenames, caps the final frame set at `annotation.num_frames`, and restores `numframes2pick` afterward.
  - Secondary camera extraction remains synchronized because `build-secondary` still reuses the reference project frame numbers.

### `src/behavior_pipeline/cli.py`

- Updated `phase --force` and `step --force`.
  - `--force` still works as a bare flag.
  - It can now also accept model slot selections for `train`, `predict`, and `eks`, such as `--force 0`, `--force 0,2`, or `--force [0, 2]`.
- Added `step --n`.
  - Used by `behavior-pipeline step train --n <count>` to train enough new slots to reach the requested model count.
  - Ignored with a warning for non-`train` steps.
- Added `step --frame-selection`.
  - Used by `behavior-pipeline step dlc-setup` to choose `uniform`, `kmean`, or `mixed` initial frame extraction.
  - Ignored with a warning for non-`dlc-setup` steps.
- Removed the public `--frame_selection` alias.
  - Keeps the CLI style consistent with the rest of the command options.

### `src/behavior_pipeline/pipeline/dlc_builder.py`

- Added `_resolve_secondary_video(trial_dir, sec_camera)`.
  - Uses `{Camera}.mp4` when the secondary camera has its own video.
  - Falls back from `MirrorSideCam.mp4` to combined `SideCam.mp4` when labeling a mirror view and no split mirror video exists.
  - Returns `(None, False)` for missing non-mirror secondary videos so they still skip cleanly.
- Updated `auto_build_dlc()`.
  - Uses `_resolve_secondary_video()` for each secondary camera.
  - Creates a `MirrorSideCam_dlc` project from the combined `SideCam.mp4` instead of skipping `MirrorSideCam`.
  - Logs the mirror fallback explicitly.

### `src/behavior_pipeline/pipeline/eks_smoother.py`

- Added `smooth_ensemble_pose_csvs()`.
  - Loads multiple same-schema Lightning Pose/DLC prediction CSVs.
  - Keeps selected model-slot predictions separate until smoothing.
  - Uses the per-frame ensemble mean as the observation.
  - Uses model-to-model coordinate variance as additional measurement uncertainty, so disagreement reduces trust in the observation.
  - Optionally writes the ensemble mean CSV for compatibility with existing downstream raw-prediction paths.
- Updated `kalman_smooth_1d()`.
  - Accepts optional `measurement_variance`.
  - Adds model disagreement to likelihood-based measurement noise during smoothing.
- Added `_load_prediction_csv()`.
  - Centralizes MultiIndex vs flat prediction CSV loading for ensemble smoothing.

### `tests/test_path_utils.py`

- Imported `resolve_paths`.
- Added `test_resolve_paths_uses_flat_active_root_for_labeling()`.
  - Covers the flat trial directory case where `active_analysis_root` points directly at a folder containing camera videos and no legacy `annotation.labeling_*` fields.

### `tests/test_dlc_bodyparts.py`

- Added new test module for DLC bodypart handling.
- Added `test_dlc_setup_uses_top_level_bodyparts()`.
  - Confirms `dlc-setup` writes canonical top-level `bodyparts` into the generated DLC config.
- Added `test_dlc_label_rejects_empty_bodyparts_before_gui()`.
  - Confirms `dlc-label` fails before opening napari when the DLC project has `bodyparts: []`.
- Added `test_dlc_setup_rejects_existing_bodypart_mismatch_before_env()`.
  - Confirms stale/mismatched DLC projects are rejected before DeepLabCut environment switching.
- Added `test_build_secondary_uses_registered_dlc_env()`.
  - Confirms `build-secondary` requests the registered `DEEPLABCUT` environment before calling the secondary DLC builder.
- Added DLC frame-selection tests.
  - Confirms default `dlc-setup` extraction remains uniform.
  - Confirms `frame_selection="kmean"` calls DLC with `algo="kmeans"`.
  - Confirms mixed extraction uses a 50/50 split, deduplicates frames, caps frame count, and restores `numframes2pick`.

### `tests/test_cli_frame_selection.py`

- Added new CLI parsing test module.
- Added tests for `--frame-selection`.
  - Confirms the dashed option passes the selected mode into `orchestrator.run_step()`.

### `tests/test_dlc_builder.py`

- Added new test module for DLC builder helpers.
- Added `test_resolve_secondary_video_uses_mirror_video_when_present()`.
  - Confirms a real `MirrorSideCam.mp4` takes precedence when present.
- Added `test_resolve_secondary_video_falls_back_to_sidecam_for_mirror()`.
  - Confirms missing `MirrorSideCam.mp4` falls back to `SideCam.mp4`.
- Added `test_resolve_secondary_video_missing_non_mirror_returns_none()`.
  - Confirms non-mirror missing videos still return no video.

### `tests/test_orchestrator_force.py`

- Added new test module for force propagation.
- Added `test_run_step_passes_force_to_dispatch()`.
  - Confirms `run_step(..., force=True)` passes `force=True` into `_dispatch()`.
- Added `test_train_is_repeatable_even_when_state_done()`.
  - Confirms the train step still dispatches when pipeline state already marks it as done.
- Added model slot parser tests.
  - Covers bare `False`, bare `True`, bare argparse list form, `0`, `0,2`, `[0, 2]`, and shell-split `[1, 2, 4]` slot inputs.
  - Confirms out-of-range slot IDs are rejected.
- Added `test_run_step_passes_train_n_to_dispatch()`.
  - Confirms the CLI/orchestrator path can pass the requested training count into `_dispatch()`.
- Added training slot count selection tests.
  - Confirms complete slots are skipped when training to `--n`.
  - Confirms partial slots are selected so missing camera runs can be filled.
  - Confirms invalid `--n` values are rejected.

### `tests/test_eks_smoother.py`

- Added new test module for ensemble-aware smoothing.
- Added `test_smooth_ensemble_pose_csvs_writes_mean_and_smoothed_outputs()`.
  - Confirms selected model predictions produce both the compatibility ensemble mean CSV and EKS-smoothed CSV with the expected schema.
- Added `test_smooth_ensemble_pose_csvs_uses_disagreement_as_uncertainty()`.
  - Confirms transient model disagreement influences smoothing instead of silently returning the raw ensemble mean.
- Added `test_smooth_ensemble_pose_csvs_rejects_schema_mismatch()`.
  - Confirms incompatible model-slot prediction CSVs fail clearly.

### `README.md`

- Updated the train/predict/EKS usage section.
  - Documents `model_0` through `model_4`.
  - Documents `behavior-pipeline step train --n 3`.
  - Documents `behavior-pipeline step train --force 0`.
  - Documents multi-slot retraining such as `behavior-pipeline step train --force [1, 2, 4]`.
  - Documents default all-slot prediction/EKS behavior.
  - Documents slot-restricted prediction/EKS examples such as `--force 0` and `--force 0,2`.
  - Clarifies that EKS keeps selected model predictions separate through smoothing and uses model disagreement as uncertainty; `{cam}.csv` is only the compatibility ensemble mean.
- Updated the DLC setup section.
  - Documents `--frame-selection uniform`, `--frame-selection kmean`, and `--frame-selection mixed`.
  - Explains that `mixed` is 50/50 uniform plus kmeans and that secondary cameras remain frame-synchronized.

### `config_template.yml`

- Added comments under `annotation`.
  - Documents that initial frame selection defaults to uniform.
  - Points users to `behavior-pipeline step dlc-setup --frame-selection uniform|kmean|mixed`.

### Verification Run

- Ran:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_path_utils.py -q`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_dlc_bodyparts.py tests/test_path_utils.py -q`
- Final focused result:
  - `5 passed in 0.16s`
- Additional run after the `build-secondary` env-switch fix:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_dlc_bodyparts.py tests/test_path_utils.py -q`
  - `6 passed in 0.18s`
- Additional run after the `MirrorSideCam` build-secondary fallback fix:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_dlc_builder.py tests/test_dlc_bodyparts.py tests/test_path_utils.py -q`
  - `9 passed in 0.23s`
- Additional run after the train `force` propagation fix:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_orchestrator_force.py tests/test_dlc_builder.py tests/test_dlc_bodyparts.py tests/test_path_utils.py -q`
  - `10 passed in 0.26s`
- Additional run after bounded model-slot train/predict/EKS support:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_orchestrator_force.py tests/test_dlc_builder.py tests/test_dlc_bodyparts.py tests/test_path_utils.py -q`
  - `18 passed in 0.47s`
  - `python -m py_compile src/behavior_pipeline/cli.py src/behavior_pipeline/pipeline/orchestrator.py`
- Additional run after correcting EKS to use model disagreement as uncertainty:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_eks_smoother.py tests/test_orchestrator_force.py tests/test_dlc_builder.py tests/test_dlc_bodyparts.py tests/test_path_utils.py -q`
  - `20 passed in 0.47s`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m py_compile src/behavior_pipeline/cli.py src/behavior_pipeline/pipeline/orchestrator.py src/behavior_pipeline/pipeline/eks_smoother.py`
  - `git diff --check -- src/behavior_pipeline/pipeline/eks_smoother.py tests/test_eks_smoother.py`
- Additional run after adding `train --n` and multi-token `--force` slot lists:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_orchestrator_force.py tests/test_eks_smoother.py tests/test_dlc_builder.py tests/test_dlc_bodyparts.py tests/test_path_utils.py -q`
  - `26 passed in 0.57s`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m py_compile src/behavior_pipeline/cli.py src/behavior_pipeline/pipeline/orchestrator.py src/behavior_pipeline/pipeline/eks_smoother.py`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m behavior_pipeline.cli step train --help`
- Additional run after adding configurable DLC frame selection:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_cli_frame_selection.py tests/test_dlc_bodyparts.py tests/test_orchestrator_force.py tests/test_eks_smoother.py tests/test_dlc_builder.py tests/test_path_utils.py -q`
  - `31 passed in 0.68s`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m py_compile src/behavior_pipeline/cli.py src/behavior_pipeline/pipeline/orchestrator.py`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m behavior_pipeline.cli step dlc-setup --help`
- Additional run after removing the public `--frame_selection` alias:
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m pytest tests/test_cli_frame_selection.py tests/test_dlc_bodyparts.py tests/test_orchestrator_force.py -q`
  - `23 passed in 0.52s`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m py_compile src/behavior_pipeline/cli.py src/behavior_pipeline/pipeline/orchestrator.py`
  - `/home/eferrand/miniconda3/envs/behaviour/bin/python -m behavior_pipeline.cli step dlc-setup --help`

### Notes

- Existing unrelated modified files were left untouched:
  - `README.md`
  - `docs/environments.md`
  - `src/behavior_pipeline/pipeline/dlc_builder.py`
- `git diff --check` reports whitespace issues in those unrelated modified files, but the files changed by Codex for the fixes above pass `git diff --check`.

### Pipeline Robustness and QoL Fixes (Latest)

#### `src/behavior_pipeline/pipeline/orchestrator.py`
- **Safe DLC Bodypart Sync**: `dlc-setup` no longer throws a destructive error when `config.yml` bodyparts differ from an existing DLC project. It now safely syncs the bodyparts into the DLC config.
- **Labeling Warnings**: `label-*` and `dlc-label` now detect if `labeled-data/` lacks `.png` files and warns users to extract frames before launching the empty Napari GUI.
- **GPU VRAM Squeezing and Fallbacks**:
  - `train` step evaluates total VRAM vs 6000 MiB target.
  - Prompts users with low VRAM (`<6000 MiB`) to dynamically halve `train_batch_size` instead of hard failing or blindly falling back to CPU.
  - Only falls back to CPU automatically if the hardware physically can't meet the target and the user declines to squeeze.
  - Fixes bypass where `train` could launch and OOM crash if no other models were actively training.
- **Dynamic Ensemble Size**: `train` no longer hardcodes 5 ensemble slots. It respects `config.yml`'s `ensemble_size` parameter (with fallback to 5) and allows `--model-ensemble-size` CLI overrides.
- **Pristine Inference Checkpoints**: `predict` uses Hydra overrides (`data.csv_file=/path/to/dummy.csv`) to pass dummy datasets on new machines instead of permanently modifying the model's `config.yaml` on disk.
- **Race Condition Safety in Predict**: Recursively deletes any existing `video_preds` folder before invoking LitPose prediction, guaranteeing no old predictions get mistakenly ingested.
- **Safe 3D Triangulation Sync**: `triangulate` correctly parses TOML files for syntax errors before launching Anipose and safely copies without overwriting manual user edits to `calibration.toml` or `config.toml`.

#### `src/behavior_pipeline/pipeline/lp_builder.py`
- **Storage Optimization**: Replaced `shutil.copy2` with `symlink_to` (on POSIX systems) when migrating `.png` frames from DeepLabCut projects into Lightning Pose projects, eliminating data duplication.

#### `src/behavior_pipeline/cli.py`
- **CLI Enhancements**: Added `--model-ensemble-size` to `behavior-pipeline phase` and `behavior-pipeline step` to dynamically override the training ensemble slot count.

### Path Resolution Robustness and Output Decoupling

#### `src/behavior_pipeline/utils/path_utils.py`
- **Fuzzy Path Resolution (`robust_resolve`)**: Added a utility to handle human error when running commands one folder up or down. Resolves paths relative to current directory, config directory, or by fuzzy searching up to two levels in either direction.

#### `src/behavior_pipeline/pipeline/orchestrator.py`
- **Smart Path Defaults**: Refactored `resolve_paths()` to use `robust_resolve()`. Auto-assigns `projects_root`, `calibration_root`, and `model_dir` based on the existence of conventional folders (e.g. `analysis_root/projects`).
- **Decoupled Inference Models**: Introduced `model_dir` to specify the location of pre-trained models independently from the local projects root. `predict` and `eks` use this path to locate models.
- **Synced Training Output**: `train` step now saves models directly to `model_dir` (which defaults to `projects_root.parent / "outputs"`).

#### `src/behavior_pipeline/cli.py`
- **CLI Flags for Model Paths**: Added `--model-dir` to `phase`, `step`, `render`, `evaluate`, and `visualize-3d` parsers.
- **Config Auto-Saving**: Automatically saves `--model-dir` and `--calibration-dir` to the `config.yml` if passed in by the user so the settings persist across subsequent runs.

#### `tests/test_robustness_fixes.py`
- Added comprehensive unit tests for `robust_resolve()`.

### Incremental Outlier Extraction
- **Incremental Frame Selection (`--add-frames`)**: Added support for the `--add-frames N` flag in `dlc-setup` and `build-secondary`. This safely appends `N` frames to an existing DeepLabCut project without overwriting the original labeled dataset, making the outlier-extraction K-Means feedback loop fully incremental.

### Hierarchical Model Outputs
- **Nested Tuple Hierarchy**: Re-architected model slot output paths. The orchestrator now saves checkpoints and tensorboard logs to `outputs/{tag}/single/model_{slot}/{cam}` instead of the legacy flat structure (`outputs/LP_{cam}_{tag}/model_{slot}`).
- **Ensemble-Aware Prediction**: Updated `predict` and `eks` commands to recursively discover and traverse the new `single/model_*` slots. EKS now seamlessly calculates cross-model prediction variance by pulling from all 5 parallel slot directories.
- **Documentation Overhaul**: Completely updated `README.md` and `docs/04_active_learning_and_training.md` to reflect the new nested directory hierarchy.
- **Fast Track Run Definition**: Added a clear definition of the "Run" (analysis root) structure in the README Fast Track guide.

### Environment & Testing Fixes
- **Base Conda Env Instructions**: Added explicit instructions to the `README.md` Installation section outlining how to create and activate the base `behavior-pipeline` Python 3.10 Conda environment before pip installation.
- **Test Suite Robustness (`test_batch_convert.py`)**: Fixed an issue where the OpenCV mock decorator would fail module discovery if `cv2` wasn't installed globally. Refactored the test to use `monkeypatch` and `sys.modules` to safely mock OpenCV and guarantee test isolation.
