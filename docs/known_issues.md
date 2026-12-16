# Known Issues and Operational Troubleshooting

This document catalogs verified platform quirks, mathematical edge cases, and operational failure modes in `behavior-pipeline`, along with their root causes and resolutions.

---

## 1. WSL "Ghost Directory" Logger Failures (`FileNotFoundError`)

**Symptom:**
Executing a CLI command inside WSL raises an immediate error before step dispatch:
```text
FileNotFoundError: [Errno 2] No such file or directory: '.../pipeline_run.log'
```

**Cause:**
The active WSL shell's working directory was deleted, renamed, or recreated from Windows (e.g., via File Explorer), leaving the shell attached to an unlinked directory inode. Although `log_utils.py` survives initial startup by falling back to `/tmp` until `redirect_log_to(analysis_root)` runs, relative path resolution from a stale CWD will still fail.

**Resolution:**
Close and reopen the WSL terminal (or execute `cd / && cd /mnt/c/...` to bind the new inode) and re-run the command.

---

## 2. K-Means Frame Extraction Bounds on Large Trial Counts

**Symptom:**
`behavior-pipeline step dlc-setup --frame-selection kmean` raises:
```text
ValueError: [dlc-setup] K-Means clustering requires at least 2 frames per video.
```

**Cause:**
`dlc-setup` divides `annotation.num_frames` (default `250`) evenly across `n_videos` (`frames_per_video = max(1, num_frames // n_videos)`). When `n_videos > num_frames // 2` (for example, 200 trials with `num_frames: 250`), `frames_per_video` evaluates to `1`, which cannot form multiple K-Means clusters per video.

**Resolution:**
1. Increase `annotation.num_frames` in `config.yml` to at least `2 * n_videos`, or
2. Use `--frame-selection uniform` for 1-frame-per-trial sampling.

---

## 3. `MirrorSideCam` Fallback Frame Storage Size

**Symptom:**
When `MirrorSideCam.mp4` is absent from trial directories, `build-secondary` extracts synchronized `.png` frames from the combined `SideCam.mp4` sensor at full resolution rather than pre-cropping the `.png` files on disk.

**Cause:**
Secondary frame extraction writes raw OpenCV sensor frames so pixel coordinates remain aligned with the full-frame coordinate system used during `predict` and subsequently shifted/flipped by `eks2anipose`.

**Resolution:**
No action is required; training and 3D triangulation account for the full-sensor coordinate space automatically, with only a modest increase in `.png` disk usage under `projects/`.

---

## 4. `dlc-setup --add-frames` and Newly Added Trial Directories

**Symptom:**
If new trial folders are added after a DLC project already exists, check that `paths.selected_trials` / `annotation.labeling_trials` in `config.yml` includes the new trials before running `dlc-setup --add-frames N`.

**Cause:**
`dlc-setup` patches `video_sets` from `get_configured_trial_dirs(analysis_root, cfg)`. Any trial excluded by configured trial selectors or bearing a `.preflight_failed` sentinel is omitted from `video_sets`.

**Resolution:**
Update `selected_trials` (if set) in `config.yml`, verify the new trials pass `behavior-pipeline step preflight`, and then run `dlc-setup --add-frames N` followed by `build-secondary`.

---

## 5. Physical Calibration Volume Coverage and Arena Boundary Distortion

**Symptom:**
Triangulated 3D trajectories warp near arena corners or exhibit abrupt vertical discontinuities (**Z-snapping**) when the animal rears, despite a calibration reprojection error `< 0.5 px`.

**Cause:**
Lens distortion polynomials `(k1, k2, k3)` and extrinsic parameters are constrained only within the 3D volume spanned by detected checkerboard positions. Extrapolating beyond center-only board detections produces nonlinear boundary warps.

**Resolution:**
Record calibration videos sweeping the checkerboard across all four arena corners, perimeter edges, floor level, and maximum vertical reach height. Consult [`docs/03_anipose_and_3d_rendering.md`](03_anipose_and_3d_rendering.md#2-physical-calibration-requirements-full-3d-volume-coverage).

---

## 6. Stale Downstream Artifacts After Relabeling in DeepLabCut

**Symptom:**
After correcting annotations in Napari and running `behavior-pipeline step build-lp --force`, old coordinates still appear in `outputs/`, `predictions/`, or `labeled_videos/`.

**Cause:**
For provenance isolation, `build-lp` refreshes `projects/LP_<Cam>_<tag>/` (and `projects/multiview/LP_Multiview_<tag>/` when `--multiview` is passed), without mutating historical model checkpoints or downstream predictions.

**Resolution:**
Explicitly force-regenerate downstream stages after relabeling:
```bash
behavior-pipeline step build-lp --singleview --force
behavior-pipeline step train --singleview --force 0,1,2
behavior-pipeline step predict --singleview --force
behavior-pipeline step eks --singleview --force
behavior-pipeline step eks2anipose --singleview --force
behavior-pipeline step triangulate --singleview --force
behavior-pipeline step label-videos --singleview --force
```

---

## 7. Fewer Rows in Generated LP CSVs Than Extracted DLC PNGs

**Symptom:**
`projects/LP_<Cam>_<tag>/CollectedData_<Cam>.csv` contains fewer rows than the number of `.png` files in the corresponding DLC `labeled-data/` folder, or drops a bodypart entirely.

**Cause:**
1. Any bodypart with **fewer than 3 complete `(x, y)` annotations globally** across all cameras is dropped from the LP dataset (`Bodyparts dropped` in the `build-lp` summary).
2. Among retained bodyparts, a frame is included in single-view LP training only when every retained bodypart has finite `x` and `y` coordinates on that frame (and across all cameras simultaneously for `multiview`).

**Resolution:**
Open `behavior-pipeline step dlc-label --force` (and `label-<camera> --force`), complete missing bodypart clicks across at least 3 frames globally, save, and re-run `build-lp --force`.

---

## 8. `--singleview` Rebuild Does Not Refresh Multiview Scaffolds

**Symptom:**
`projects/LP_<Cam>_<tag>/CollectedData_<Cam>.csv` reflects updated labels, while `projects/multiview/LP_Multiview_<tag>/CollectedData_<Cam>.csv` remains unchanged.

**Cause:**
Single-view (`_sv`) and multiview (`_mv`) projects are independent scaffolds.

**Resolution:**
Run `behavior-pipeline step build-lp --multiview --force` whenever multiview datasets also require updating.

---

## 9. Apparent Small File Sizes of LP Images on Windows Explorer

**Symptom:**
`.png` files under `projects/LP_<Cam>_<tag>/labeled-data/` appear to be only a few hundred bytes when inspected from Windows tools.

**Cause:**
Under WSL/Linux, `lp_builder.py` creates POSIX symlinks to the source DLC `.png` files whenever supported by the filesystem. Some Windows utilities report the size of the symlink metadata rather than the target image.

**Resolution:**
Inspect targets inside WSL via `ls -lh` — OpenCV and Lightning Pose follow POSIX symlinks transparently.

---

## 10. Legacy Basename-Only Videos in Older LP Projects

**Symptom:**
An older LP project's `videos/` directory contains a single `SideCam.mp4` symlink instead of `<trial>_SideCam.mp4` symlinks.

**Cause:**
Historical builds linked videos by camera basename alone, causing multi-trial filename collisions.

**Resolution:**
Run `behavior-pipeline step build-lp --singleview --force` (and/or `--multiview --force`) to replace legacy symlinks with collision-safe `<trial>_<Cam>.mp4` links.

---

## 11. WSL -> Windows NTFS Write Permission Failures (CFA / OneDrive / ACLs)

**Symptom:**
`ingest` or `preflight` exits immediately with a bordered `WRITE PERMISSION ERROR` referencing `.bp_write_probe`.

**Cause:**
`probe_write_access()` performs a physical file write-and-unlink check on `analysis_root` to detect three Windows-side blocks invisible to POSIX `os.access()`:
1. **Windows Defender Controlled Folder Access (CFA)** blocking `wsl.exe` / `python` under `Documents` or `Desktop`.
2. **OneDrive** holding exclusive file sync locks.
3. **NTFS ACLs** denying write access to the WSL user.

**Resolution:**
Place `analysis_root` outside protected/OneDrive trees (for example, `/mnt/c/data/analysis`), pause OneDrive sync, or allow `wsl.exe` under Windows Defender Controlled Folder Access settings.

---

## 12. Headless Matplotlib Backend Errors in Custom Scripts

**Symptom:**
Calling plotting helpers from an external script or notebook in WSL/SSH without `$DISPLAY` raises `_tkinter.TclError` or `Could not load the Qt platform plugin "xcb"`.

**Cause:**
`behavior-pipeline` sets `MPLBACKEND=Agg` in `cli.py` prior to all imports, whereas custom Python scripts importing `matplotlib.pyplot` directly may select an interactive GUI backend.

**Resolution:**
Set `os.environ["MPLBACKEND"] = "Agg"` (or `matplotlib.use("Agg")`) at the top of custom scripts before importing `pyplot` or `behavior_pipeline`.

---

## 13. Preflight Exclusions Caused by `.preflight_failed` Sentinels

**Symptom:**
Specific trials are skipped across `dlc-setup`, `predict`, `eks`, and `triangulate` with `[preflight] Excluding trial '<name>' — preflight validation failed.`

**Cause:**
Either (a) `mirror_aux_files()` encountered an `OSError` copying `*-relative times.txt` during `ingest`, (b) `adopt` detected cross-camera MP4 frame mismatches, or (c) `preflight` measured `> 2 ms` inter-camera timestamp drift, writing `.preflight_failed` into that trial folder.

**Resolution:**
Inspect `<trial>/.preflight_failed`. If the underlying file/permission issue has been resolved, clear stale sentinels and re-validate all trials via:
```bash
behavior-pipeline step preflight --force
```

---

## 14. WSL2 NVIDIA DALI `NVDEC` Video Reader Crash During `train` or `predict`

**Symptom:**
Running `step train` or `step predict` on a local WSL2 NVIDIA GPU fails inside `train.log` or `predict_*.log` with a DALI `NVDEC` initialization error or `Operator "readers__Video" not registered for cpu`.

**Cause:**
WSL2 does not expose hardware NVDEC video decoding to NVIDIA DALI's default `fn.readers.video(device="gpu")` operator, and `fn.readers.video` lacks a CPU backend in DALI `>= 1.x`.

**Resolution:**
`lp_train_skip_eval` and `lp_predict_video` now invoke `ensure_wsl2_dali_compatible()` automatically at startup on WSL2 hosts (leaving native Linux and HPC NVDEC untouched), patching `lightning_pose/data/dali.py` on disk or wrapping `fn.readers.video` in memory when `site-packages` is read-only. You can also apply, inspect, or test the patch manually at any time:
```bash
conda activate bp_lightning-pose-eks
python scripts/patch_dali_wsl2.py
python scripts/test_dali_video.py /path/to/trial/SideCam.mp4
```
When moving an environment back to native Linux / HPC where NVDEC is supported, run `python scripts/patch_dali_wsl2.py --revert` (or click **Use Native GPU Reader** in `behavior-pipeline ui` -> **System**).

---

## 15. Broken Absolute Paths in DLC Projects After Copying Across Machines

**Symptom:**
Opening `dlc-label` after copying `projects/` from another workstation or OS mount fails to locate `project_path` or `video_sets`.

**Cause:**
DeepLabCut stores absolute host paths inside `projects/<Cam>_DLC-.../config.yaml`.

**Resolution:**
Run the built-in path repair step (no DeepLabCut installation required):
```bash
behavior-pipeline step repath-dlc --projects-root /path/to/projects
```
This rewrites `project_path` to the current on-disk directory and reconstructs `video_sets` from `labeled-data/` subfolders and `dlc_source_videos/` symlinks.


### Reconciling a legacy HPC state file

Legacy pulls save remote step records in `pipeline_state.hpc.json`. To merge completed remote steps into pending local entries after reviewing the downloaded results, run `behavior-pipeline reconcile-hpc-state --analysis-root <workspace>`. Existing local results and the remote state file are preserved.

---

## 16. Accidental Native Windows Execution or Windows `conda.exe` Bleed in WSL2 (`'ffprobe' not found` / `C:\Users\...` Paths)

**Symptom:**
- `behavior-pipeline` exits at startup with `CRITICAL: Native Windows Python/Conda execution is not supported`, or
- Logs display Windows drive paths (`C:\Users\...` instead of `/mnt/c/Users/...`) or fail during `ingest` with `'ffprobe' not found or not executable` or `compiled without the GPL 'libx264' H.264 encoder`.

**Cause:**
1. The command was executed in native Windows PowerShell/Anaconda Prompt, **or** inside a WSL2 shell where no Linux Conda distribution was installed — causing WSL2's Windows `PATH` interoperability to invoke `/mnt/c/.../conda.exe` or `/mnt/c/.../python.exe`.
2. Either `ffmpeg`/`ffprobe` was never installed in the Linux/WSL2 environment, `pip install imageio-ffmpeg` was used (which omits `ffprobe`), or `ffmpeg` was installed from a non-`conda-forge` channel lacking GPL `libx264`.

**Resolution:**
1. Inside Ubuntu WSL2 (or your Linux server), verify that `conda` and `python` are Linux binaries:
   ```bash
   which conda python
   # Expected: /home/<user>/miniforge3/... or /home/<user>/miniconda3/..., NEVER /mnt/c/...
   ```
2. Install complete `ffmpeg` (with `libx264`) and `ffprobe` inside the active `behavior-pipeline` Conda environment (works on both WSL2 and rootless Linux HPC servers):
   ```bash
   conda activate behavior-pipeline
   conda install -c conda-forge ffmpeg -y
   ffprobe -version
   ffmpeg -hide_banner -encoders | grep libx264
   ```

---

## 17. Napari `dlc-label` Interoperability With Natively Extracted or Web-Labeled Projects (`KeyError: 'pcutoff'` / `.h5` Sync)

**Symptom:**
- Launching `behavior-pipeline step dlc-label` on an older natively extracted project fails inside `napari_deeplabcut/core/io.py` with `KeyError: 'pcutoff'` (or `KeyError: 'colormap'`), or
- Switching between the browser **Step 3: Label** studio and desktop Napari (`step dlc-label`) previously showed blank keypoints or duplicate layers.

**Cause:**
1. `napari-deeplabcut` indexes `config.yaml` directly for visualization defaults (`pcutoff`, `colormap`, `alphavalue`, `dotsize`, `skeleton_color`) and expects `CollectedData_<scorer>.h5` (`key="df_with_missing"`).
2. Calling `deeplabcut.label_frames()` on a folder that already has `CollectedData_<scorer>.h5` passes both `[config.yaml, folder]` to `launch_napari`, creating duplicate Napari layers and triggering Qt shutdown aborts on some Linux OpenGL stacks.

**Resolution:**
`native_extractor.py`, `annotation_store.py`, `dlc_builder.py`, and `steps/dlc.py` now automatically populate and heal the full canonical single-animal DeepLabCut `config.yaml` schema, persist and synchronize `CollectedData_<scorer>.csv` and `CollectedData_<scorer>.h5` bi-directionally, and launch `launch_napari(files=[folder])` directly whenever `.h5` annotations already exist. Running `behavior-pipeline step dlc-label` or saving any frame in `behavior-pipeline ui` heals legacy project folders automatically.

---

## 18. Asynchronous Camera Start/Stop Overhang During `ingest --smart-sync`

**Symptom:**
In multi-camera high-speed recordings (for example, 200+ fps AOL trials), one camera records 5-20 extra buffered frames at recording start or stop after sibling cameras finish, previously causing `Smart-sync residual exceeds 2 ms (maximum ~50 ms)` before FFmpeg ran.

**Cause:**
Software stop triggers reach independent camera acquisition threads asynchronously, leaving leading or trailing frames on one camera outside the sibling camera's active recording interval.

**Resolution:**
`calculate_frame_mapping()` (`batch_convert.py`) automatically trims the master timeline to the shared inter-camera temporal overlap `[max_start_t - tolerance_s, min_end_t + tolerance_s]`, clamps minor stop-flush row differences (`<= max(5, 1%)` trailing rows), and omits isolated mid-trial dropped hardware pulses (`<= 5%` of a `>= 20`-frame overlap, max streak `<= 10`) synchronously across all views so every retained frame satisfies `<= tolerance_ms`. If a trial still exhibits genuine clock drift, `ingest` converts its videos via standard FFmpeg fallback and quarantines only that trial with `.preflight_failed` while activating healthy sibling trials in the batch.

---

## 19. Small Pilot / Smoke-Test Runs (`--max-epochs 5` or Few Labeled Frames) and Single-GPU 6–16 GiB Serialization

**Symptom:**
- Running a quick smoke test on a small pilot dataset (`--max-epochs 5`, or `< 2 * num_keypoints` labeled frames) previously failed inside `KeypointPCA` (`ValueError: cannot fit PCA with N samples < D observation dimensions`) or skipped validation checkpointing when `min_epochs` / `check_val_every_n_epoch` exceeded `max_epochs`.
- On 6–16 GiB workstation/laptop GPUs or WSL2 (where Windows WDDM hides per-PID VRAM in `nvidia-smi --query-compute-apps`), launching multiple ensemble slots in parallel previously risked CUDA/DALI OOM or multi-minute VRAM-settle stalls.

**Resolution:**
1. `lp_train_skip_eval` automatically clamps `min_epochs` and `check_val_every_n_epoch` to `<= max_epochs`, clamps DALI `sequence_length` when test clips are shorter than 32/96 frames, and temporarily falls back to supervised `HeatmapTracker` (`losses_to_use=[]`) with an explicit log message whenever the training split has fewer labeled frames than `2 * num_keypoints` PCA dimensions. Label at least `2 * num_keypoints + 2` frames to activate semi-supervised `pca_singleview` constraints.
2. `steps/lp.py` automatically serializes training to 1 active subprocess per `< 20 GiB` GPU (`< 24 GiB` on WSL2) and defaults single-GPU `< 16 GiB` / WSL2 prediction concurrency to `1` batched subprocess per slot while streaming live epoch and per-trial progress lines into the Console and printing the trailing 40 lines of `train.log` / `predict_*.log` on any failure.

---

## 20. Sub-Environment Mapping (`bp_lightning-pose-eks` vs. `lightning-pose`), Missing `pytables`, and Post-Training `eks` Provenance

**Symptom:**
1. Selecting `bp_lightning-pose-eks` in `System` previously cleared the dropdown selection on refresh (when `bin/python` resolved to `bin/python3.10`) and printed `Loading isolated 'lightning-pose' environment...` (showing the internal role key rather than the Conda environment name).
2. `step eks` logged `Missing optional dependency 'pytables'` when inspecting `CollectedData_*.h5` inside a `bp_lightning-pose-eks` environment created without `tables`, and failed with `Missing or stale ensemble prediction: .../FaceCam.csv` immediately after `step predict` succeeded when tracking new trial selections or after editing labels.

**Resolution:**
1. Open **`System`** in the top-right header of `behavior-pipeline ui` -> **`This Machine (Local / WSL)`** to view, remap (`Save Mapping`), or repair (`Provision`) Conda environments for **Lightning Pose + EKS**, **Anipose 3D**, and optional **DeepLabCut**. Symlinked `bin/python` paths are preserved, mapped environment names (`Mapped: bp_lightning-pose-eks`) and missing-package checks are displayed inline, and step logs print the exact Conda environment name and interpreter path.
2. `setup-envs` and UI `Provision` now install `tables`, `fasteners`, and `pyyaml` alongside `lightning-pose` and `ensemble-kalman-smoother` (or run `conda run -n bp_lightning-pose-eks pip install tables fasteners pyyaml` on an existing environment). `provenance.py` treats trained checkpoints as a frozen model boundary for downstream inference steps (`predict` -> `eks` -> `eks2anipose` -> `triangulate`) so tracking new trial batches never invalidates fresh predictions.


