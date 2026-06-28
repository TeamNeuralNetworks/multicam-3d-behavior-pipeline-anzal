# Known Issues

This document tracks known edge cases, hardware-specific quirks, and limitations within the Behavior Pipeline Multicam, along with their workarounds or fixes.

## 1. WSL "Ghost Directory" Logger Crashes (`FileNotFoundError`)

**Symptom:**
When running the pipeline via Windows Subsystem for Linux (WSL), you may encounter a critical crash immediately upon executing a command:
```python
FileNotFoundError: [Errno 2] No such file or directory: '.../pipeline_run.log'
```

**Cause:**
This occurs because your WSL terminal is sitting inside a directory that has been modified, moved, or deleted from the Windows side (e.g., via File Explorer). WSL maintains an expired memory pointer to this "ghost directory." When the pipeline boots up and attempts to create `pipeline_run.log` in the current directory, the underlying OS rejects the file creation because the physical path no longer exists.

**Fix:**
Doing a simple `cd` is not enough to clear WSL's internal file handle caching. **You must completely close and restart your terminal.** Once restarted, navigate back to your project folder and re-run your command.

---

## 2. K-Means Math Failures on Massive Datasets

**Symptom:**
The `dlc-setup` step crashes with a `ValueError` explaining that K-Means clustering requires at least 2 frames per video.

**Cause:**
If you process a massive dropzone (e.g., 500 trials) but request a standard number of frames (e.g., `--num-frames 250`), the pipeline divides `250 / 500` which equals `0.5` frames per video. The pipeline safely enforces a minimum of `1` frame per video. However, the K-Means clustering algorithm requires multiple data points to form "clusters" of representative postures. If it only receives exactly 1 frame per video, the math breaks down.

**Fix:**
You must either:
1. Increase `annotation.num_frames` in `config.yml` so that it evaluates to at least `2 * n_videos` (e.g., 1000 frames for 500 videos).
2. Override the selection algorithm in the CLI by passing `--frame-selection uniform`.

---

## 3. MirrorSideCam Fallback Storage

**Symptom:**
If the pipeline cannot find an explicit `MirrorSideCam.mp4`, it successfully falls back to extracting frames from the combined `SideCam.mp4` video. However, the extracted `.png` images in the DeepLabCut `labeled-data` folder show the entire combined view rather than just the mirror crop.

**Cause:**
The fallback mechanism uses raw OpenCV indices to extract the exact synchronized frames from the sensor. It does not dynamically apply DeepLabCut's crop logic during raw image extraction. The DLC config crop parameters are correctly patched, so the DLC GUI will properly crop the images when you open it to label, but the raw images on disk remain full-sized.

**Fix:**
This is physically harmless and has no effect on training or evaluation. The only side effect is slightly higher `.png` storage space usage on your hard drive. 

---

## 4. `dlc-setup --add-frames` Ignores New Videos

**Symptom:**
You drop 5 new trial folders into an existing pipeline dropzone and run `behavior-pipeline step dlc-setup --add-frames`. The pipeline successfully extracts new frames, but none of them come from the 5 new videos.

**Cause:**
The `add-frames` flag triggers DeepLabCut's internal frame extraction engine, which only pulls frames from the specific videos the DeepLabCut project was originally scaffolded with. It does not automatically scaffold or symlink newly discovered videos into the existing project.

**Fix:**
Currently, new videos cannot be automatically retrofitted into an existing DLC project via the CLI. You must either create a new pipeline run, or manually inject the new videos into the DLC project using `deeplabcut.add_new_videos()` in a Python terminal before extracting frames.

---

## 5. Physical Calibration Spatial Coverage — Arena Boundary Distortion

**Symptom:**
3D coordinates in the corners and edges of the arena — and especially along the extreme vertical Z-axis (e.g. when the animal rears up on its hind legs) — will be systematically warped or "snap" violently.

**Cause:**
Anipose's triangulation algorithm applies the calibration matrix fit to the spatial distribution of ChArUco/checkerboard detections. If the calibration video only covers the center of the enclosure, the algorithm has no constraints from the boundary regions and will extrapolate the distortion model beyond its valid domain. The distortion is nonlinear, so poses will appear plausible frame-to-frame in 2D while being absolutely wrong in world coordinates.

**Fix:**
You must move the calibration board through the entire physical 3D volume of the recording arena during recording, including all four corners, the floor, and the maximum vertical height the animal can reach. See `docs/03_anipose_and_3d_rendering.md` for calibration diagnostic procedures.

---

## 6. Relabeled Points Look Old After Rebuilding LP

**Symptom:**
You correct labels in the DLC GUI, run `behavior-pipeline step build-lp --force`, and then still find old coordinates somewhere in the project tree.

**Cause:**
There are several legitimate copies of label-like data:

- DLC source labels under `projects/<Cam>_DLC.../labeled-data/<trial>_<Cam>/CollectedData_*.csv`
- rebuilt LP project labels under `projects/LP_<Cam>_<tag>/CollectedData_<Cam>.csv`
- multiview LP labels under `projects/multiview/LP_Multiview_<tag>/CollectedData_<Cam>.csv`
- old training-run copies under `outputs/<tag>/single/model_<slot>/<Cam>/CollectedData_<Cam>.csv`
- old predictions under `<trial>/predictions/<tag>/`
- old diagnostic videos under `<trial>/labeled_videos/`

`build-lp` refreshes the LP project under `projects/`. It does not rewrite old `outputs/` model folders, prediction CSVs, EKS outputs, or labeled videos.

**Fix:**
Check the path and timestamp of the file you are viewing. To update the full downstream chain after relabeling, run:

```bash
behavior-pipeline step build-lp --singleview --force
behavior-pipeline step train --singleview --force 0,1,2,3
behavior-pipeline step predict --singleview --force
behavior-pipeline step eks --singleview --force
behavior-pipeline step label-videos --singleview --force
```

If you use multiview, also rebuild/retrain with `--multiview`.

---

## 7. LP CSV Has Fewer Frames Than DLC

**Symptom:**
The DLC folder contains 50 labeled images, but `projects/LP_<Cam>_<tag>/CollectedData_<Cam>.csv` contains fewer rows.

**Cause:**
The LP builder keeps only fully labeled rows for the retained bodyparts. If a frame is missing `left_paw` x/y, for example, that frame is dropped even if `right_paw` and `nose` are labeled.

**Fix:**
Open the DLC GUI, complete the missing bodyparts, save, close the GUI, and rerun:

```bash
behavior-pipeline step build-lp --singleview --force
```

For multiview, every camera must have the same frame fully labeled for that frame to survive the multiview scaffold.

---

## 8. Singleview Rebuild Does Not Refresh Multiview

**Symptom:**
`projects/LP_<Cam>_<tag>/CollectedData_<Cam>.csv` is updated, but `projects/multiview/LP_Multiview_<tag>/CollectedData_<Cam>.csv` still looks old.

**Cause:**
`--singleview` rebuilds only the per-camera LP projects. The multiview project is a separate scaffold.

**Fix:**
Run:

```bash
behavior-pipeline step build-lp --multiview --force
```

---

## 9. Tiny LP Image Files Under WSL / Windows

**Symptom:**
PNG files inside `projects/LP_<Cam>_<tag>/labeled-data/...` appear to be tiny files, often around a few hundred bytes.

**Cause:**
On WSL/Linux, the LP builder uses symlinks for image and video files when possible. The symlink itself is tiny, but it points to the real DLC PNG. Python/OpenCV and Lightning Pose resolve these links correctly. Some Windows tools display the symlink size rather than the target image size.

**Fix:**
Use `ls -l` to inspect the symlink target, or open the image through a tool that follows WSL symlinks. If you need physical copies instead of symlinks on a specific filesystem, build/run from an environment where symlink creation fails or copy the generated project explicitly.

---

## 10. Old Basename-Only LP Videos

**Symptom:**
An LP project's `videos/` folder contains only `SideCam.mp4` even though the training run has several trials.

**Cause:**
Older builds used camera basenames for video symlinks. Multi-trial datasets often contain one `SideCam.mp4` per trial, so basename-only storage caused collisions.

**Fix:**
Rebuild LP with the current pipeline:

```bash
behavior-pipeline step build-lp --singleview --force
```

The current builder writes trial-scoped names such as `09-46-10_SideCam.mp4` and removes obsolete basename-only generated videos.

---

## 11. WSL → Windows Write Permission Failures (CFA / OneDrive / ACLs)

**Symptom:**
The pipeline exits immediately before any conversion or preflight work with a message like:

```
╔══ WRITE PERMISSION ERROR ════════════════════════════════════╗
║  Cannot write files to:                                      ║
║    /mnt/c/Users/.../Documents/analysis                       ║
║  Error: [Errno 13] Permission denied: '.bp_write_probe'      ║
...
╚═══════════════════════════════════════════════════════════════╝
```

**Cause:**
The pipeline performs a real write-probe (writes and deletes a tiny sentinel file) before starting any file operations. This catches three distinct Windows permission problems that `os.access()` cannot detect:

1. **Windows Defender Controlled Folder Access (CFA)** is enabled and blocks WSL processes from writing to protected folders (Documents, Desktop, Pictures). CFA is common on managed lab machines.
2. **OneDrive sync** has an exclusive lock on the folder while syncing. WSL cannot write into a folder another process has locked.
3. **Windows ACLs** deny write access to the WSL Linux user even though the POSIX permission bits look fine.

**Fix (choose one):**
- **Easiest:** Move `analysis_root` outside the protected tree — e.g. `C:\data\analysis` (maps to `/mnt/c/data/analysis` in WSL). Documents, Desktop, and OneDrive-managed folders are the most common CFA targets.
- **CFA:** Settings → Virus & threat protection → Manage Controlled Folder Access → Add an allowed app → select `python.exe` (the WSL Python binary) or `wsl.exe`.
- **OneDrive:** Pause OneDrive sync, run the pipeline, then resume. Or configure OneDrive to exclude the analysis folder from sync.
- **ACLs:** Right-click the folder in Windows Explorer → Properties → Security → Edit → grant your Windows user Full Control, then re-mount in WSL.

---

## 13. Preflight Aborts on a Trial Where Sync TSV Copy Failed

**Symptom:**
Preflight fails on a specific trial with a message like:

```
[PREFLIGHT] Skipping trial <trial_name> — .preflight_failed sentinel found (hardware sync TSV copy error during ingest)
```

**Cause:**
During ingest, `mirror_aux_files()` copies all `.txt` and `.mat` files from the source trial into the converted destination. If a `*-relative times.txt` file (the hardware sync timestamp log) cannot be copied — typically due to a WSL → Windows NTFS permission error or a full disk — the conversion still completes but preflight cannot verify sync for that trial. A `.preflight_failed` sentinel is written to the destination trial directory to mark this gap explicitly rather than letting preflight silently pass on incomplete data.

**Fix (ingest-written sentinel — TSV was never copied):**
1. Find the `.preflight_failed` file: `find <analysis_root> -name ".preflight_failed"`. Its contents name the exact file and error.
2. Fix the underlying write issue (see §11 for NTFS permission fixes or check disk space).
3. Re-run `behavior-pipeline ingest` — the smart skip validation will preserve already-converted MP4s and only retry the failed auxiliary copies. Once the TSV is successfully copied, `.preflight_failed` is not written again for that trial.
4. Re-run `behavior-pipeline step preflight --force`.

**Fix (stale sentinel — underlying problem is already resolved):**
If the TSV files are now present and the problem no longer exists, stale `.preflight_failed` files from a previous failed run will still block all downstream steps. Clear them and re-validate in one command:

```bash
behavior-pipeline step preflight --force
```

`--force` deletes all `.preflight_failed` sentinels under the analysis root before re-running validation, so every trial gets a fresh check regardless of its prior state.

---

## 12. Matplotlib Crashes in WSL (`TclError` / `xcb` Platform Error)

**Symptom:**
Any pipeline step that generates a plot (frame-loss scatter, SSIM report, evaluation raincloud) crashes with one of:

```
_tkinter.TclError: no display name and no $DISPLAY environment variable
qt.qpa.plugin: Could not load the Qt platform plugin "xcb"
```

**Cause:**
Matplotlib's default backends (`TkAgg`, `Qt5Agg`) require a live graphical display. WSL sessions typically have no `$DISPLAY` set. If any transitive import (DLC, Lightning Pose, scipy) pulls in `matplotlib.pyplot` before the pipeline sets the backend explicitly, all subsequent `plt.figure()` calls fail.

**Fix (already applied in the pipeline):**
The CLI sets `MPLBACKEND=Agg` as an environment variable before any imports, which forces the non-interactive file-only backend regardless of import order. This is transparent — all plots are saved to disk exactly as before; nothing changes visually.

If you are calling pipeline analytics functions from your own script or Jupyter notebook and hit this error, add the following at the very top of your file before any other imports:

```python
import os
os.environ["MPLBACKEND"] = "Agg"
```

Or equivalently, call `matplotlib.use("Agg")` before the first `import matplotlib.pyplot` statement.
