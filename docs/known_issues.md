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
