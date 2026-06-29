# Daily Lab Routine: Multicam Behavior Pipeline

Welcome to your fully automated daily workflow! This guide outlines exactly how a researcher will process a brand new day of data from start to finish.

## Phase 1: Data Ingestion & Setup (Local Workstation)

At the end of your recording session, you have a massive folder of raw `.avi` videos on an external hard drive (e.g., `/media/lab/Raw_Data_Monday/`). 

You sit down at your workstation and run a single command:

```bash
behavior-pipeline ingest --dropzone /media/lab/Raw_Data_Monday --output /home/user/processed_data
```

You can also gather several raw folders into one processed run:

```bash
behavior-pipeline ingest --dropzone /media/lab/Raw_Data_Monday /media/lab/Raw_Data_Tuesday --output /home/user/processed_data
```

**What the code does under the hood:**
1. It scans your dropzone folder, or all supplied dropzone folders, for any new `.avi` files.
2. It generates a brand new folder called `/home/user/processed_data/run_YYYYMMDD_HHMMSS` (timestamped exactly when you hit enter).
3. It spins up parallel FFmpeg workers to compress all `.avi` files to H.264 `.mp4` and drops them perfectly into the new timestamped folder.
4. **The Magic:** It silently opens your `config.yml` file, registers the new folder under `paths.analysis_roots`, and sets `paths.active_analysis_root` to `run_YYYYMMDD_HHMMSS`. You don't have to touch anything.

You can then run `behavior-pipeline step preflight` to verify that the cameras were synchronized properly without any temporal drift.

> **Received pre-converted MP4s?** If you already have MP4 files but skipped `ingest` (e.g. files converted on another machine or given by a collaborator), run `behavior-pipeline step adopt --analysis-root <folder>` first. It validates the MP4s, flags any sync mismatches, and creates all the side-files that downstream steps expect. You do not need this under normal circumstances.

**Optional — SSIM quality check:**
You do not need to do this every day, but it is worth running once when you set up a new camera rig, change the CRF compression setting, or suspect encoding artifacts. It pairs each original `.avi` with its converted `.mp4` and measures how faithfully the content was preserved:

```bash
behavior-pipeline ssim-audit \
    --raw       /media/lab/Raw_Data_Monday \
    --converted /home/user/processed_data/run_YYYYMMDD_HHMMSS \
    --workers   2
```

The report is written to `run_.../outputs/ssim_report.csv`. A score ≥ 0.98 means the compression is visually transparent for pose estimation. If scores fall below 0.95, lower the CRF value in `config.yml` (e.g. from 15 to 12) and re-ingest.

---

## Phase 2: Inference & Prediction (HPC Cluster)

Now that the data is compressed and your `config.yml` is automatically pointing to the new timestamped folder, you are ready to predict 2D keypoints using the models you trained months ago!

```bash
# Predict 2D coordinates
behavior-pipeline step predict

# Smooth the predictions
behavior-pipeline step eks
```

**What the code does under the hood:**
1. **Prediction Fallback:** It iterates over all your cameras. When it looks for `MirrorSideCam.mp4` and sees you only have a combined `SideCam.mp4`, it doesn't crash! It automatically falls back and runs the prediction on the full combined sensor.
2. It reads the model weights from your decoupled `outputs/` folder.
3. It writes per-slot raw predictions into each trial under `predictions/<tag>/model_<slot>/`.
4. `eks` writes the ensemble mean and smoothed CSVs into `predictions/<tag>/`.

### Active Learning (Optional within Phase 2)

If you notice the model is struggling to predict coordinates accurately on a new mouse, you should trigger the active learning engine to extract the failure cases for relabeling.

```bash
# Extract high-confidence errors and low-likelihood failures
behavior-pipeline step extract-outliers --threshold 0.6 --max-frames 50 --jump-threshold 50.0
```

**What the code does under the hood during `extract-outliers`:**
1. It scans your freshly generated 2D `.csv` predictions.
2. It mathematically calculates the pixel-distance every body part moves between frames. If it jumps more than 50 pixels (physically impossible) and the model was confident, it flags it as an error.
3. It also flags frames where the likelihood drops below `0.6`.
4. It groups these errors and uses a K-Means diversity algorithm to extract exactly 50 distinct failure frames across all cameras and drops them into your DeepLabCut folders.
5. You can then run `behavior-pipeline step dlc-label --force` to fix these mistakes in the GUI.
6. After relabeling, run `build-lp --force` before retraining so the LP project sees the corrected labels.

```bash
behavior-pipeline step dlc-label --force
behavior-pipeline step build-lp --singleview --force
behavior-pipeline step train --singleview --force 0,1,2,3
behavior-pipeline step predict --singleview --force
behavior-pipeline step eks --singleview --force
behavior-pipeline step label-videos --singleview --force
```

`build-lp` updates `projects/LP_<Cam>_<tag>/...`. Old files under `outputs/` and old videos under `labeled_videos/` are previous downstream artifacts until you regenerate them.

---

## Phase 3: 3D Kinematics (Calibration & Triangulation)

Your 2D coordinates are smoothed, so you now want to build the 3D skeleton.

```bash
# Format coordinates for Anipose
behavior-pipeline step eks2anipose

# Calibrate the 3D space
behavior-pipeline step calibrate

# Triangulate the 3D points
behavior-pipeline step triangulate
```

**What the code does under the hood during `eks2anipose` and `calibrate`:**
1. It reads the `preprocess` block in your `config.yml`.
2. It mathematically shifts the predicted coordinates from the full sensor space into the isolated mirror crop box (`[720, 0, 1440, 1080]`), mathematically flipping the mirror coordinates so they face the right way.
3. It packages these perfectly aligned coordinates into an Anipose HDF5 file.
4. **Physical Auto-Split:** It enters your `Calibration` folder and sees you only have a checkerboard `SideCam.mp4`.
5. It automatically fires up OpenCV and uses your `config.yml` bounds to physically slice the video into two perfectly dimensioned files (`SideCam_cropped.mp4` and `MirrorSideCam.mp4`), completely hiding the mirror from the main view.
6. It passes these cleanly separated videos into Anipose, which successfully computes the 3D matrices without ever getting confused by the mirror reflection!

---

## The "I'm in a Rush" Alternative 

If you don't even want to run the ingest step and just want to predict on a random folder a colleague gave you, you can bypass the config file entirely using the CLI overrides:

```bash
behavior-pipeline step predict --analysis-root /path/to/colleagues_data --model-dir /path/to/my_models
```

This overrides the config in memory and runs the prediction directly on their folder using your specified models!
