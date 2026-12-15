# Browser UI guide

Use this guide to operate Behavior Pipeline in a browser and find out what each action changes. Every screenshot uses example data. Open **What the numbers mean** below a screenshot to match each blue rectangle to its control. Numbers restart in each screenshot. Tables below explain the actions, their effects, and what to do next. Examples of remote jobs and 2FA are simulated.

## Launch and choose a workflow

> [!IMPORTANT]
> **Native Windows execution is unsupported.** On Windows workstations, always run `behavior-pipeline ui` inside **Ubuntu on WSL2** (`user@pc:~$`, never PowerShell or Windows Anaconda Prompt) using a Linux Conda environment with `ffmpeg`, `ffprobe`, `ssh`, and `rsync` installed. WSL2 forwards `http://127.0.0.1:8765` to your Windows browser automatically, and Windows drives (`C:\...`, `D:\...`) appear inside the UI `Browse` folder picker under `/mnt/c/...` and `/mnt/d/...`.

Run the UI from the Linux or WSL2 Conda environment that executes local jobs (pass `--config /path/to/experiment/config.yml` to open an existing workspace immediately):

```bash
# Run inside Ubuntu (WSL2) or Linux terminal — NEVER Windows PowerShell / Anaconda Prompt:
conda activate behavior-pipeline
behavior-pipeline ui --host 127.0.0.1 --port 8765 --open-browser
```

![Start screen with numbered workflow buttons](images/ui_start.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Track new recordings Import or reuse videos, then use an existing model to track them. | Open this workflow and show its relevant steps. |
| 15 | Train a new model Set up the rig, label frames, and train a pose model. | Open this workflow and show its relevant steps. |
| 16 | Convert videos only Save MP4 copies to a folder, with no tracking setup needed. | Open this workflow and show its relevant steps. |
| 17 | Continue with the current dataset | Go to Track using the active dataset and saved model. |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Start** | Opens the workflow chooser. The individual stage tabs remain available. | Pick a task. |
| **Track new recordings** | Opens Ingest when a workspace is available. Starting without one opens Rig. Progress follows Import, Track, Triangulate, and Export. | Import or use existing videos, then confirm the dataset and trained model before tracking. |
| **Continue with the current dataset** | Opens Track when the active workspace has selected trials and a trained model. | Choose This Computer or Cluster. |
| **Train a new model** | Opens Rig and follows Rig, Ingest, Label, and Train. | Save the rig, then use synchronized recordings to extract training frames. |
| **Convert videos only** | Opens standalone conversion. A workspace and sync setup are optional. | Choose a source and destination, then click Convert Videos. |

The browser reads `GET /api/pipeline/status` for the active workspace and selected trials. FastAPI starts local subprocesses, records jobs in `~/.behavior_pipeline/web_state.db`, and streams status and logs over `/ws/events`. Detached remote jobs run on their configured server or scheduler.

## Workspace, folders, and run context

![Workspace dialog with numbered actions](images/ui_workspace_modal.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Close | Close modal (Esc) |
| 2 | Recent Workspaces | Switch immediately to a previously opened experiment workspace |
| 3 | Workspace Folder or Configuration File | Path to an experiment workspace directory or an existing config.yml file |
| 4 | Browse | Browse local directories and config.yml files |
| 5 | Project Name (Optional) | Optional human-readable label displayed in the top workspace selector |
| 6 | Create a new project configuration automatically if this folder is empty | Create config.yml automatically when missing |
| 7 | Cancel | Close without changing the active workspace |
| 8 | Open Workspace | Open the specified workspace and load its configuration |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Open Workspace** in the header | Opens recent workspaces and the folder or configuration picker. | Pick a recent entry or use Browse. |
| **Recent Workspaces** | Switches directly to the chosen workspace through `POST /api/projects/open`. | Confirm the dataset and model shown in the run context. |
| **Browse**, **Open**, **Up**, and the directory shortcuts | Browses the filesystem on the machine hosting the UI using `GET /api/fs/browse`. Use Open or Enter for typed paths and Up for the parent. Select a directory or click a file where the picker supports files. | Click **Select Folder** or **Select File** to fill the original field. |
| **Create a new project configuration automatically** | Allows Open Workspace to create a starter `config.yml` in the chosen folder. An optional project name labels the workspace. | Open the workspace and save its rig settings. |
| **Open Workspace** in the dialog | Opens the selected config or creates it when allowed, then registers the workspace in the recent list. | Go to Rig, Ingest, or Track as appropriate. |
| **Cancel** or **×** | Dismisses the picker or dialog. | Continue in the current workspace. |

![Folder browser with numbered actions](images/ui_folder_browser.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Close | Close modal (Esc) |
| 2 | Current Working Directory | Open /opt/behavior-pipeline |
| 3 | Home Directory | Open /home/researcher |
| 4 | Windows C: (/mnt/c) | Open /mnt/c |
| 5 | Enter a directory or file path and press Enter to open it | Enter a path on the machine hosting the UI. |
| 6 | Open | Open the path typed in the address box |
| 7 | Up | Navigate up to the parent folder |
| 8 | calibration Folder | Open folder /data/reaching_cohort_01/calibration |
| 9 | outputs Folder | Open folder /data/reaching_cohort_01/outputs |
| 10 | projects Folder | Open folder /data/reaching_cohort_01/projects |
| 11 | run_20261115_103000 Folder | Open folder /data/reaching_cohort_01/run_20261115_103000 |
| 12 | config.yml File | Select file /data/reaching_cohort_01/config.yml |
| 13 | Cancel | Cancel folder or file selection |
| 14 | Select Folder | Confirm and use the currently open folder path |

</details>

![Run context with numbered dataset and model controls](images/ui_run_context.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 12 | Recording Dataset | Select which imported run_YYYYMMDD_HHMMSS dataset batch is active for downstream pipeline steps |
| 13 | Model Tag | Base identifier that namespaces trained models, 2D predictions, and 3D trajectories (_mv or _sv is appended automatically) |
| 14 | Tracking Mode | Multi-View applies cross-camera geometric constraints; Single-View trains an independent model per camera |
| 15 | Apply | Save active dataset, model tag, and tracking mode to config.yml |
| 16 | This Computer | Run the job on the machine or WSL environment where the UI was started. |
| 17 | Cluster | Show server and job options for remote execution. |
| 18 | Run Individual Sub-steps & Options | Show or hide these options. |
| 19 | Kalman Smoothness Parameter | Set the smoothing strength passed to EKS. |
| 20 | Re-run completed sub-steps | Run the selected tracking steps again even if their outputs already exist. |
| 21 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 22 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 23 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 24 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 25 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 26 | Predict | Run pose inference for this selection with the active model. |
| 27 | Smooth (EKS) | Smooth predicted 2D coordinates with the Ensemble Kalman Smoother. |
| 28 | Format 2D | Write Anipose-compatible 2D pose files. |
| 29 | Render Labeled Videos | Render videos with pose predictions overlaid. |
| 30 | Track Selected Trials | Run prediction, smoothing, and 2D formatting in sequence. |
| 31 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 32 | Previous: Import | Return to Import |
| 33 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

</details>

The **Tag** button and **Change Dataset or Model** open the same settings. **Recording Dataset** selects a registered run or the base working folder. **Model Tag** selects the namespace for checkpoints and derived outputs. **Tracking Mode** selects independent per-camera models or a multiview model. The pipeline appends `_sv` or `_mv` to the effective tag.

**Apply** saves through `PUT /api/config`. Changing datasets clears the previous dataset’s explicit trial selection. Use **Review Trials** to inspect and save the desired selection in the new dataset. Use the stage’s run button to start processing.

## Console and job controls

![Console and live job banner with numbered controls](images/ui_console_drawer.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | This Computer | Run the job on the machine or WSL environment where the UI was started. |
| 17 | Cluster | Show server and job options for remote execution. |
| 18 | Run Individual Sub-steps & Options | Show or hide these options. |
| 19 | Kalman Smoothness Parameter | Set the smoothing strength passed to EKS. |
| 20 | Re-run completed sub-steps | Run the selected tracking steps again even if their outputs already exist. |
| 21 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 22 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 23 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 24 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 25 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 26 | Predict | Run pose inference for this selection with the active model. |
| 27 | Smooth (EKS) | Smooth predicted 2D coordinates with the Ensemble Kalman Smoother. |
| 28 | Format 2D | Write Anipose-compatible 2D pose files. |
| 29 | Render Labeled Videos | Render videos with pose predictions overlaid. |
| 30 | Track Selected Trials | Run prediction, smoothing, and 2D formatting in sequence. |
| 31 | Running Prediction & Smoothing — completed | Select a current or recent background job to inspect its output |
| 32 | Clear | Clear visible console text without deleting stored job logs |
| 33 | Stop Job | Terminate the selected running or queued background job Unavailable in this example. |
| 34 | Close | Hide the Console drawer while background jobs continue running |
| 35 | Auto-scroll | Toggle automatic log scrolling |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Console** or **View Logs** | The process drawer slides up automatically from the bottom of the screen whenever a background job starts so progress and live output are immediately visible, and can also be toggled at any time via **Console** or **View Logs**. The job selector loads stored output through `GET /api/jobs/{job_id}/logs` and the live stream appends new lines. | Pick the affected job and read its first error or final summary. |
| **Auto-scroll**, **Clear**, **Close** | Follows new lines, clears the visible text, or hides the drawer. Stored logs remain available. | Reopen the drawer to check on a running job. |
| **Stop** or **Stop Job** | Requests cancellation of the current or selected job through `POST /api/jobs/{job_id}/cancel`. | Wait for the final status and inspect the saved output before retrying. Use Cluster Jobs to stop a detached job. |

## Rig and virtual cameras

![Rig configuration with numbered actions](images/ui_step1_rig.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Working Folder | Root workspace directory storing config.yml, imported trial runs, and exported 3D trajectories |
| 15 | Browse | Browse for the workspace working folder |
| 16 | Remove SideCam | Remove camera |
| 17 | Remove MirrorSideCam | Remove camera |
| 18 | Remove FaceCam | Remove camera |
| 19 | Reference Camera | Primary camera whose timestamps anchor multi-camera synchronization and synchronized frame sampling |
| 20 | Remove FrontCam | Remove camera |
| 21 | Cameras | Type a camera view identifier matching your recording filenames and press Enter or click Add |
| 22 | Add | Add camera view identifier to the rig configuration |
| 23 | Remove snout | Remove keypoint |
| 24 | Remove head_bar | Remove keypoint |
| 25 | Remove left_paw | Remove keypoint |
| 26 | Remove right_paw | Remove keypoint |
| 27 | Remove tail_base | Remove keypoint |
| 28 | Keypoints | Type an anatomical landmark name (case-sensitive across all camera views) and press Enter or click Add |
| 29 | Add | Add anatomical landmark to the canonical keypoint list |
| 30 | Skeleton Connections | Expand to connect pairs of keypoints into skeletal edges for labeling and 3D plots |
| 31 | × | Remove connection |
| 32 | × | Remove connection |
| 33 | × | Remove connection |
| 34 | × | Remove connection |
| 35 | First landmark | Select the first landmark of the skeleton edge |
| 36 | Second landmark | Select the second landmark of the skeleton edge |
| 37 | Connect Landmarks | Add an anatomical connection between the two selected landmarks |
| 38 | Custom Folder Overrides | Expand to customize default directories for raw recordings, training projects, calibration, or scorer name |
| 39 | Raw Video Source Folder | Optional default source directory pre-filled in Step 2 (Ingest) |
| 40 | Browse | Browse for default raw video source folder |
| 41 | Training Projects Folder | Directory storing extracted annotation frames, CollectedData CSVs, and Lightning Pose datasets |
| 42 | Browse | Browse for training projects folder |
| 43 | Calibration Folder | Directory storing calibration videos, board config.toml, and solved calibration.toml |
| 44 | Browse | Browse for camera calibration folder |
| 45 | Annotator Name | Scorer label written into CollectedData_&lt;scorer>.csv annotation headers |
| 46 | Save Rig Configuration | Save workspace folders, camera list, reference camera, keypoints, and skeleton edges to config.yml |
| 47 | Continue to Ingest | Proceed to Ingest |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Browse**, camera and keypoint **Add**, and chip **×** | Set **Workspace / Base Run Folder** (`config.yml` home and base directory for new `run_YYYYMMDD_HHMMSS` imports), add case-sensitive camera or keypoint names (single items, comma- or semicolon-separated lists, or pasted multi-line lists split into individual chips automatically), or remove entries from the draft. **Reference Camera** sets the sync anchor. | Check the camera identifiers and landmark list before saving. Any un-added text remaining in the camera or keypoint inputs is committed automatically when saving. |
| **Skeleton Connections** and **Connect Landmarks** | Add pairs used for drawing the skeleton in the labeler and diagnostic plots. Remove a pair with its **×**. | Save the rig to apply the draft. |
| **Storage Locations — Raw Data, Training Labels, Trained Models & Calibration** | Configure separate paths for **Raw Video Source Folder** (`paths.raw_root`), **Training Datasets & Labels Folder** (`paths.projects_root`), **Trained Models Folder** (`paths.model_dir`, allowing trained checkpoints `<model_dir>/<tag>/` to reside completely outside `run_YYYYMMDD_HHMMSS` trial folders and be shared across datasets), **Calibration Folder** (`paths.calibration_root`), and **Annotator Name**. The live **Resolved Folder Layout** box displays exact target paths as fields are edited, and Steps 4 (`Train`) and 5 (`Track`) surface the active model and run directories at the top of the page. | The raw folder pre-fills Step 2 (Ingest), while `paths.model_dir` decouples trained model checkpoints from individual run folders. |
| **Save Rig Configuration** | Auto-commits pending camera/keypoint input text, creates or opens the workspace if needed, and saves cameras, landmarks, separated storage folders, and skeleton edges through `PUT /api/config`. | Go to Ingest or define virtual views first. |

![Virtual camera crop editor with numbered actions](images/ui_step1_virtual_cameras.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Working Folder | Root workspace directory storing config.yml, imported trial runs, and exported 3D trajectories |
| 15 | Browse | Browse for the workspace working folder |
| 16 | Reference Camera | Primary camera whose timestamps anchor multi-camera synchronization and synchronized frame sampling |
| 17 | Remove SideCam | Remove camera |
| 18 | Remove MirrorSideCam | Remove camera |
| 19 | Remove FaceCam | Remove camera |
| 20 | Remove FrontCam | Remove camera |
| 21 | Cameras | Type a camera view identifier matching your recording filenames and press Enter or click Add |
| 22 | Add | Add camera view identifier to the rig configuration |
| 23 | Remove snout | Remove keypoint |
| 24 | Remove head_bar | Remove keypoint |
| 25 | Remove left_paw | Remove keypoint |
| 26 | Remove right_paw | Remove keypoint |
| 27 | Remove tail_base | Remove keypoint |
| 28 | Keypoints | Type an anatomical landmark name (case-sensitive across all camera views) and press Enter or click Add |
| 29 | Add | Add anatomical landmark to the canonical keypoint list |
| 30 | Skeleton Connections | Expand to connect pairs of keypoints into skeletal edges for labeling and 3D plots |
| 31 | Custom Folder Overrides | Expand to customize default directories for raw recordings, training projects, calibration, or scorer name |
| 32 | Save Rig Configuration | Save workspace folders, camera list, reference camera, keypoints, and skeleton edges to config.yml |
| 33 | Save Virtual Views | Save all configured virtual view bounding boxes and mirror flips to config.yml |
| 34 | Sample Trial | Select an imported workspace trial from which to decode a sample frame |
| 35 | Source Camera | Select the physical camera recording that contains the direct and/or mirror views |
| 36 | Frame | Zero-based frame index to decode and preview |
| 37 | Load Frame | Decode the selected frame in memory and render it on the crop canvas |
| 38 | Crop canvas | Click and drag on the frame to draw the &#91;x1, y1, x2, y2&#93; crop box for the active virtual view |
| 39 | Virtual View | Select an existing virtual or cropped view to inspect or adjust |
| 40 | Remove | Remove the selected virtual view from the current list |
| 41 | Add New View | Enter a derived view identifier (for example, MirrorSideCam) |
| 42 | Add | Create a new virtual view derived from the selected source camera |
| 43 | Physical Source Camera | Physical camera stream from which this virtual view is cropped |
| 44 | Left (x1) | Left crop boundary in pixels (inclusive) |
| 45 | Top (y1) | Top crop boundary in pixels (inclusive) |
| 46 | Right (x2) | Right crop boundary in pixels (exclusive) |
| 47 | Bottom (y2) | Bottom crop boundary in pixels (exclusive) |
| 48 | Flip Horizontally | Toggle horizontal mirror reflection |
| 49 | Flip Vertically | Toggle vertical mirror reflection |
| 50 | Preview | Preview the cropped and reflected view in memory without writing files to disk |
| 51 | Load Custom Video File | Expand to load a sample recording directly from disk before saving Step 1 or importing trials |
| 52 | Continue to Ingest | Proceed to Ingest |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Split a camera into virtual or mirror views** | Shows the crop editor using the current rig draft. | Select a sample trial and camera, or open **Load Custom Video File** and **Browse** for a sample. |
| **Load Frame** | Decodes a frame through `GET /api/video/info` and `GET /api/video/frame`. | Draw a rectangle on the canvas or enter exact pixel bounds. |
| Virtual View **Add**, **Remove**, and view selector | Create, remove, or select a derived view in the editor. Set the physical source camera and flip controls for mirrors. | Click **Preview** to check the crop and orientation in the browser. |
| **Save Virtual Views** | Saves crop bounds, source cameras, and flips through `POST /api/virtual-cameras/save`. Downstream frame extraction, pose formatting, and calibration use these settings. | Verify camera names and start Ingest. |

## Ingest and verify

![Raw import form and trial selection with numbered actions](images/ui_step2_ingest.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Import raw recordings | Choose conversion and synchronization verification. |
| 16 | Use existing MP4s | Choose videos that are already converted. Verify them before activating the folder. |
| 17 | Convert videos only | Choose MP4 conversion to an output folder with synchronization checks skipped. |
| 18 | Raw Recordings Folder | Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth) |
| 19 | Browse | Browse for raw session recordings folder |
| 20 | Scan | Scan the selected folder and count candidate trial directories before converting |
| 21 | Synchronization Method | Choose how inter-camera frame alignment and temporal drift are validated |
| 22 | Encoding & Sync Options | Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit |
| 23 | Video Quality (CRF) | H.264 Constant Rate Factor (0 = lossless, 15 = visually lossless default, higher = smaller files) |
| 24 | Keyframe Interval | Keyframe GOP interval (1 = every frame is an I-frame for artifact-free random seeking) |
| 25 | Parallel Workers | Number of concurrent FFmpeg transcoding workers |
| 26 | Drift Tolerance (ms) | Maximum allowed inter-camera timestamp drift in milliseconds before flagging Sync Failed |
| 27 | Repair dropped frames from hardware timestamps | Toggle hardware timestamp dropped-frame repair |
| 28 | Re-import existing videos | Toggle forced video re-import |
| 29 | Run SSIM Quality Audit | Compute grayscale Structural Similarity (SSIM >= 0.98 visually lossless) between raw .avi and converted .mp4 files |
| 30 | Verify Sync | Re-run inter-camera synchronization preflight on imported trials without re-encoding |
| 31 | Import & Verify Videos | Start parallel video import (or adoption) and synchronization verification |
| 32 | Select All | Check all verified trials for inclusion in downstream steps |
| 33 | Save Trial Selection | Save the checked trial subset for later processing |
| 34 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 35 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 36 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 37 | Excluded automatically because synchronization verification failed | Fix the sync issue and verify the trial again before selecting it. Unavailable in this example. |
| 38 | Previous: Rig | Return to Rig |
| 39 | Continue to Label | Proceed to Label |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Import raw recordings**, **Browse**, **Scan** | Choose a source folder. The browser scans trial directories (`GET /api/trials?source_root=...`) and inspects `.txt`, `.csv`, and `.tsv` timing candidates (`GET /api/sync/inspect`), listing camera sidecars (such as `{camera}-relative times.txt`) separately from non-camera logs (such as `encoder_log.txt`) alongside an auto-detected format summary and 3-row parsed preview table. | Click a discovered timing file candidate if multiple exist, verify the previewed columns and frame rate, or open **Customize Separator & Columns** to override. |
| **Synchronization Template / Time Format** | Defaults to **AOL Rig Timestamp File (`{camera}-relative times.txt`)** (`aol_tsv`: Tab-separated 1-based Frame in Column 1, Relative ms in Column 2, and `DD-MM-YYYY;HH:MM:SS.ffff` wall-clock timestamp in Column 3). Also offers **Bonsai Timestamp CSV (`{camera}_timestamps.csv`)**, **Custom Timestamp Table (`.txt` / `.csv` / `.tsv`)**, **Spinnaker / Legacy Relative Times**, and **Externally Synchronized Videos** (which exposes `sync.externally_synchronized: true` required before 3D triangulation when no sidecar files exist). Manual controls support **Auto-detect**, **Tab (`\t`)**, **Comma (`,`)**, **Space / Whitespace**, **Semicolon (`;`)**, and **Custom** separators plus **1-based** **Frame Number Column** (`None` or `Column 1..N`) and **Timestamp Column** (`Column 1..N` or header name), translated automatically to 0-based indices in `config.yml`. | Confirm that the live 3-row preview highlights the intended `[Frame]` and `[Timestamp]` columns before importing. |
| **Encoding & Sync Options** | Set video quality (CRF), keyframe interval, worker count, drift tolerance, dropped-frame repair, and re-import behavior. Timestamp-based repair requires usable timestamp data. | Keep the workspace settings unless the recordings need different values. |
| **Import & Verify Videos** | `POST /api/ingest` launches FFmpeg conversion and scoped preflight. The pipeline saves a conversion ledger and activates the run after the applicable checks and config write succeed. | Read the import result and review the trial table. |
| **Select All** and **Save Trial Selection** | Select eligible trial rows and persist the scope through `POST /api/config/active-run`. Failed trials are excluded automatically. | Confirm the selected and verified counts before Label or Track. |
| **Verify Sync** | Re-runs preflight through `POST /api/pipeline/run` against the active selection without re-encoding. | Inspect **Sync Status** and review a failed trial’s reason before trying again. |
| **Run SSIM Quality Audit** | Compares supported source and converted recordings, then writes an SSIM report. | Open Export → Diagnostics to review the report. |

![Custom timestamp table controls with numbered fields](images/ui_step2_custom_sync.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Import raw recordings | Choose conversion and synchronization verification. |
| 16 | Use existing MP4s | Choose videos that are already converted. Verify them before activating the folder. |
| 17 | Convert videos only | Choose MP4 conversion to an output folder with synchronization checks skipped. |
| 18 | Raw Recordings Folder | Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth) |
| 19 | Browse | Browse for raw session recordings folder |
| 20 | Scan | Scan the selected folder and count candidate trial directories before converting |
| 21 | Synchronization Method | Choose how inter-camera frame alignment and temporal drift are validated |
| 22 | Filename Pattern | Timestamp sidecar filename template using {camera} for the camera name |
| 23 | Column Separator | Column delimiter character in the timestamp file (for example ',' or '\t') |
| 24 | Timestamp Column | Zero-based column index or column header name containing frame timestamps |
| 25 | Time Unit | Physical time unit of values recorded in the timestamp column |
| 26 | Encoding & Sync Options | Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit |
| 27 | Video Quality (CRF) | H.264 Constant Rate Factor (0 = lossless, 15 = visually lossless default, higher = smaller files) |
| 28 | Keyframe Interval | Keyframe GOP interval (1 = every frame is an I-frame for artifact-free random seeking) |
| 29 | Parallel Workers | Number of concurrent FFmpeg transcoding workers |
| 30 | Drift Tolerance (ms) | Maximum allowed inter-camera timestamp drift in milliseconds before flagging Sync Failed |
| 31 | Repair dropped frames from hardware timestamps | Toggle hardware timestamp dropped-frame repair |
| 32 | Re-import existing videos | Toggle forced video re-import |
| 33 | Run SSIM Quality Audit | Compute grayscale Structural Similarity (SSIM >= 0.98 visually lossless) between raw .avi and converted .mp4 files |
| 34 | Verify Sync | Re-run inter-camera synchronization preflight on imported trials without re-encoding |
| 35 | Import & Verify Videos | Start parallel video import (or adoption) and synchronization verification |
| 36 | Select All | Check all verified trials for inclusion in downstream steps |
| 37 | Save Trial Selection | Save the checked trial subset for later processing |
| 38 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 39 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 40 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 41 | Excluded automatically because synchronization verification failed | Fix the sync issue and verify the trial again before selecting it. Unavailable in this example. |
| 42 | Previous: Rig | Return to Rig |
| 43 | Continue to Label | Proceed to Label |

</details>

![Existing MP4 workflow with numbered actions](images/ui_step2_existing_mp4.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Import raw recordings | Choose conversion and synchronization verification. |
| 16 | Use existing MP4s | Choose videos that are already converted. Verify them before activating the folder. |
| 17 | Convert videos only | Choose MP4 conversion to an output folder with synchronization checks skipped. |
| 18 | Existing MP4 Trials Folder | Directory containing pre-converted per-trial MP4 files |
| 19 | Browse | Browse for pre-converted MP4 trials folder |
| 20 | Synchronization Method | Choose how inter-camera frame alignment and temporal drift are validated |
| 21 | Encoding & Sync Options | Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit |
| 22 | Video Quality (CRF) | H.264 Constant Rate Factor (0 = lossless, 15 = visually lossless default, higher = smaller files) |
| 23 | Keyframe Interval | Keyframe GOP interval (1 = every frame is an I-frame for artifact-free random seeking) |
| 24 | Parallel Workers | Number of concurrent FFmpeg transcoding workers |
| 25 | Drift Tolerance (ms) | Maximum allowed inter-camera timestamp drift in milliseconds before flagging Sync Failed |
| 26 | Run SSIM Quality Audit | Compute grayscale Structural Similarity (SSIM >= 0.98 visually lossless) between raw .avi and converted .mp4 files |
| 27 | Re-import existing videos | Toggle forced video re-import |
| 28 | Verify Sync | Re-run inter-camera synchronization preflight on imported trials without re-encoding |
| 29 | Use These MP4s | Start parallel video import (or adoption) and synchronization verification |
| 30 | Select All | Check all verified trials for inclusion in downstream steps |
| 31 | Save Trial Selection | Save the checked trial subset for later processing |
| 32 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 33 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 34 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 35 | Excluded automatically because synchronization verification failed | Fix the sync issue and verify the trial again before selecting it. Unavailable in this example. |
| 36 | Previous: Rig | Return to Rig |
| 37 | Continue to Label | Proceed to Label |

</details>

**Use existing MP4s** browses for already-converted trial folders. **Use These MP4s** runs `adopt` and `preflight` via `POST /api/pipeline/run-sequence`. After success the browser registers and selects that folder. Existing MP4s are used in place. If adoption fails, the current dataset stays selected. Correct the reported issue, then try again or verify the folder already open in the workspace.

![Standalone conversion form with numbered actions](images/ui_step2_convert.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Convert videos | Return to the conversion form. |
| 15 | Import raw recordings | Choose conversion and synchronization verification. |
| 16 | Use existing MP4s | Choose videos that are already converted. Verify them before activating the folder. |
| 17 | Convert videos only | Choose MP4 conversion to an output folder with synchronization checks skipped. |
| 18 | Raw Recordings Folder | Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth) |
| 19 | Browse | Browse for raw session recordings folder |
| 20 | Scan | Scan the selected folder and count candidate trial directories before converting |
| 21 | Destination Output Folder | Target folder where converted H.264 MP4 trials and conversion_ledger.csv will be written |
| 22 | Browse | Browse for destination output folder |
| 23 | Encoding & Sync Options | Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit |
| 24 | Video Quality (CRF) | H.264 Constant Rate Factor (0 = lossless, 15 = visually lossless default, higher = smaller files) |
| 25 | Keyframe Interval | Keyframe GOP interval (1 = every frame is an I-frame for artifact-free random seeking) |
| 26 | Parallel Workers | Number of concurrent FFmpeg transcoding workers |
| 27 | Run SSIM Quality Audit | Compute grayscale Structural Similarity (SSIM >= 0.98 visually lossless) between raw .avi and converted .mp4 files |
| 28 | Re-import existing videos | Toggle forced video re-import |
| 29 | Convert Videos | Start parallel video import (or adoption) and synchronization verification |
| 30 | Previous: Rig | Return to Rig |
| 31 | Continue to Label | Proceed to Label |

</details>

**Convert videos only** and **Convert Videos** send `convert_only` to `POST /api/ingest`. Choose the destination explicitly. The job writes MP4s to a run folder there and saves conversion records. Next, copy the output folder from the result card or use the completed MP4s in a workspace.

![Partial import result showing the saved folder and follow-up actions](images/ui_step2_import_result.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Import raw recordings | Choose conversion and synchronization verification. |
| 16 | Use existing MP4s | Choose videos that are already converted. Verify them before activating the folder. |
| 17 | Convert videos only | Choose MP4 conversion to an output folder with synchronization checks skipped. |
| 18 | Raw Recordings Folder | Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth) |
| 19 | Browse | Browse for raw session recordings folder |
| 20 | Scan | Scan the selected folder and count candidate trial directories before converting |
| 21 | Synchronization Method | Choose how inter-camera frame alignment and temporal drift are validated |
| 22 | Encoding & Sync Options | Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit |
| 23 | Verify Sync | Re-run inter-camera synchronization preflight on imported trials without re-encoding |
| 24 | Import & Verify Videos | Start parallel video import (or adoption) and synchronization verification |
| 25 | Select All | Check all verified trials for inclusion in downstream steps |
| 26 | Save Trial Selection | Save the checked trial subset for later processing |
| 27 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 28 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 29 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 30 | Excluded automatically because synchronization verification failed | Fix the sync issue and verify the trial again before selecting it. Unavailable in this example. |
| 31 | Previous: Rig | Return to Rig |
| 32 | Continue to Label | Proceed to Label |

</details>

**Copy Output Path** copies the saved folder. **View Job Log** selects the corresponding job in Console. Expand **Import details** for conversion, verification, conversion record, and activation outcomes. If videos were saved and verified but activation failed, keep the output folder, resolve the config write issue, then use **Use existing MP4s** to verify and register the saved folder. This is a new adoption and verification step. A separate activation-only retry is unavailable. **Continue to Tracking** appears when the active dataset matches the successful import and has a usable model and trial selection.

## Label frames and prepare training data

![Frame extraction with numbered sampling options](images/ui_step3_extract.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | Number of Frames | Set how many synchronized frames to extract from the selected trials. |
| 17 | Sampling Options | Show or hide these options. |
| 18 | Sampling Strategy | Choose how the extractor distributes samples across time and appearance. |
| 19 | Re-extract existing frames | Allow extraction to replace previously sampled frames. |
| 20 | Extract Frames | Sample synchronized frames from the selected trials. |
| 21 | Previous: Ingest | Return to Ingest |
| 22 | Continue to Train | Proceed to Train |

</details>

**Extract Frames** calls `POST /api/annotator/extract`. Open **Sampling Options** to choose uniform, appearance-diverse, or mixed frame sampling and whether to re-extract. The extractor reads synchronized camera frames from the selected trials, using virtual camera crops when configured. Wait for the studio to show the extracted sessions.

![Labeling studio with numbered annotation controls](images/ui_step3_label.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | Session | Open another extracted trial or outlier session. |
| 17 | Active frame | Open a synchronized frame across all camera views. |
| 18 | Previous frame (&#91;) | Save pending edits and open the previous synchronized frame. |
| 19 | Next frame (&#93;) | Save pending edits and open the next synchronized frame. |
| 20 | Save | Save the current frame to the annotation CSV files. |
| 21 | Prepare Training Dataset | Build Lightning Pose training datasets from the saved labels. |
| 22 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 23 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 24 | Occlude | Mark active keypoint occluded in active view |
| 25 | Image Adjustments | Show or hide these options. |
| 26 | Brightness | Adjust the display brightness of the camera views. |
| 27 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 28 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 29 | Contrast | Adjust the display contrast of the camera views. |
| 30 | Session Filter | Show all sessions or only sessions with extracted outliers. |
| 31 | Show skeleton lines | Display the saved connections between visible keypoints. |
| 32 | Auto-advance keypoint | Select the next keypoint after placing the current one. |
| 33 | Reset Zoom & Pan | Restore the original framing of the camera canvases. |
| 34 | Extract More / Outlier Frames | Show or hide these options. |
| 35 | Add Frames per Trial | Set how many additional synchronized frames to sample per trial. |
| 36 | Add | Extract additional frames per trial while preserving existing labels. |
| 37 | Sampling | Choose how to sample the additional frames. |
| 38 | Confidence &lt; | Flag predictions below this confidence when extracting outliers. |
| 39 | Jump (px) > | Flag predictions that move more than this threshold when extracting outliers. |
| 40 | Extract Outlier Frames | Sample prediction frames that need review based on confidence and motion. |
| 41 | Keyboard Shortcuts | Show or hide these options. |
| 42 | Previous: Ingest | Return to Ingest |
| 43 | Continue to Train | Proceed to Train |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Session**, frame selector, first (`<<`), previous (`<`), next (`>`), last (`>>`), and **View** menu | Preloads the session via `GET /api/annotator/session` and caches frame images via `GET /api/annotator/image` for fast cycling. Use **Left / Right Arrow** (or `[` / `]`) and `<` / `>` to step through frames (wrapping around from the last frame back to the first across all cameras), `<<` / `>>` to jump directly to the first or last frame, and the **View** selector to switch between **All Cameras** and a single-camera stage. | Confirm the frame and camera view before labeling. |
| **Click Mode**, keypoint list, camera canvas, **Occlude** | Choose **Next Label on Click** (default, advances to the next unlabeled landmark in the clicked camera), **Next Frame on Click** (keeps the active landmark locked, auto-saves, and advances to the next frame on every click), or **Stay on Current Label**. Use **Up / Down Arrow** or `1-9` to select landmarks, click to place, or right-click / **Delete** / **Occlude** (`Shift+Occlude` across views) for obscured landmarks. | Review landmarks across cameras or sweep a single landmark across frames. |
| **Undo** (`Ctrl+Z` / `Ctrl+Y`), **Image Adjustments**, **Reset Zoom & Pan** | **Undo** reverts the last placement or occlusion (including stepping back across frames after **Next Frame on Click**). Scroll wheel zooms toward the cursor, and **Middle-mouse drag** or **Shift + Drag** pans the canvas without scrolling the page. | Use **Reset Zoom & Pan** to restore default framing. |
| **Save** or `Ctrl+S` | Atomically writes both `CollectedData_<scorer>.csv` and `CollectedData_<scorer>.h5` (`df_with_missing`) via `POST /api/annotator/frame` for full interoperability with CLI `dlc-label` (Napari). Moving between frames or sessions also saves pending edits. | If saving fails, stay on the frame and resolve the write error before continuing. |
| **Add** in Extract More | Adds synchronized samples per trial through `POST /api/annotator/extract` while retaining existing labels. | Label the new frames. |
| **Extract Outlier Frames** | Uses the confidence and motion thresholds with `POST /api/annotator/extract-outliers` after pilot predictions are available. | Filter to outlier sessions, correct labels, and save. |
| **Prepare Training Dataset** | Builds Lightning Pose datasets from saved labels through `POST /api/annotator/build-lp`. | Go to Train when the job succeeds. |

## Train a model

![Local training with numbered actions](images/ui_step4_train_local.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | This Computer | Run the job on the machine or WSL environment where the UI was started. |
| 17 | Cluster | Show server and job options for remote execution. |
| 18 | Multi-View | Use a model with cross-camera constraints. |
| 19 | Single-View | Use independent per-camera models. |
| 20 | Ensemble Size (Models) | Set the number of Lightning Pose models in the ensemble. |
| 21 | Advanced Training Options | Show or hide these options. |
| 22 | Maximum Epochs | Set the training epoch limit for each model. |
| 23 | Backbone Network | Choose the feature extractor used by Lightning Pose. |
| 24 | Image Size (Height x Width) | Set the training input image height in pixels. |
| 25 | cfg-lp-w | Set the training input image width in pixels. |
| 26 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 27 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 28 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 29 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 30 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 31 | Re-train completed models | Train the selected models again even if checkpoints already exist. |
| 32 | Rebuild LP Dataset | Refresh the Lightning Pose dataset from the current labels. |
| 33 | Train Pose Model | Start local Lightning Pose training for the active model. |
| 34 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 35 | Previous: Label | Return to Label |
| 36 | Continue to Track | Proceed to Track |

</details>

![Cluster training with numbered actions](images/ui_step4_train_hpc.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | This Computer | Run the job on the machine or WSL environment where the UI was started. |
| 17 | Cluster | Show server and job options for remote execution. |
| 18 | Training target server | Choose the compute profile that will run training. |
| 19 | Connect | Open SSH or show the terminal login command for interactive authentication. |
| 20 | Manage Servers... | Open server profiles and SSH settings. |
| 21 | Session persistence mode | Choose how the remote training process stays active after disconnecting. |
| 22 | Upload local training inputs | Stage training projects and dependencies before submitting the remote job. |
| 23 | Multi-View | Use a model with cross-camera constraints. |
| 24 | Single-View | Use independent per-camera models. |
| 25 | Ensemble Size (Models) | Set the number of Lightning Pose models in the ensemble. |
| 26 | Advanced Training Options | Show or hide these options. |
| 27 | Maximum Epochs | Set the training epoch limit for each model. |
| 28 | Backbone Network | Choose the feature extractor used by Lightning Pose. |
| 29 | Image Size (Height x Width) | Set the training input image height in pixels. |
| 30 | cfg-lp-w | Set the training input image width in pixels. |
| 31 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 32 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 33 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 34 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 35 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 36 | Re-train completed models | Train the selected models again even if checkpoints already exist. |
| 37 | Rebuild LP Dataset | Refresh the Lightning Pose dataset from the current labels. |
| 38 | Submit Detached Training | Stage training inputs as configured and start a durable remote job. |
| 39 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 40 | Previous: Label | Return to Label |
| 41 | Continue to Track | Proceed to Track |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **This Computer** or **Cluster** | Choose the local GPU environment or a remote server. On Cluster, select the target and session mode. **Connect** checks SSH and **Manage Servers** opens the server profiles. | Confirm the runtime and whether local training inputs should be uploaded. |
| **Multi-View**, **Single-View**, **Ensemble Size**, and **Advanced Training Options** | Set the view mode and number of Lightning Pose models. Advanced options control epochs, backbone, image size, individual slots, and rerunning completed models. | Review the model tag before submitting or replacing checkpoints. |
| **Rebuild LP Dataset** | Rebuilds the datasets from the current labels before training. | Confirm it completed and then launch training. |
| **Train Pose Model** | Saves the training settings and starts local training through `POST /api/pipeline/run`. | Watch Console and the Training Convergence plot, which reads `metrics.csv`. |
| **Submit Detached Training** | Saves settings and calls `POST /api/compute/sessions/launch`. The selected profile stages the configured inputs and starts the remote scheduler or detached session. | Check **Cluster Jobs**, then download results when the job finishes. |

## Track and manage cluster jobs

![Local tracking and sub-step actions with numbered controls](images/ui_step5_track_local.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | This Computer | Run the job on the machine or WSL environment where the UI was started. |
| 17 | Cluster | Show server and job options for remote execution. |
| 18 | Run Individual Sub-steps & Options | Show or hide these options. |
| 19 | Kalman Smoothness Parameter | Set the smoothing strength passed to EKS. |
| 20 | Re-run completed sub-steps | Run the selected tracking steps again even if their outputs already exist. |
| 21 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 22 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 23 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 24 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 25 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 26 | Predict | Run pose inference for this selection with the active model. |
| 27 | Smooth (EKS) | Smooth predicted 2D coordinates with the Ensemble Kalman Smoother. |
| 28 | Format 2D | Write Anipose-compatible 2D pose files. |
| 29 | Render Labeled Videos | Render videos with pose predictions overlaid. |
| 30 | Track Selected Trials | Run prediction, smoothing, and 2D formatting in sequence. |
| 31 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 32 | Previous: Import | Return to Import |
| 33 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **This Computer → Track Selected Trials** | Runs `predict`, `eks`, and `eks2anipose` through `POST /api/pipeline/run-sequence`. This produces predictions, smoothed coordinates, and Anipose-compatible 2D files. | When 2D output is ready, go to Reconstruct 3D. |
| **Run Individual Sub-steps & Options** | Set Kalman smoothness, select model slots, or rerun completed work. **Predict**, **Smooth (EKS)**, **Format 2D**, and **Render Labeled Videos** start the corresponding individual jobs through `POST /api/pipeline/run`. | Review the resulting files and run only the remaining stages. |
| **Cluster → One Job → Submit Tracking Job** | Select the server, choose which steps to run, and optionally upload local trials and dependencies. `POST /api/compute/sessions/launch` records the durable job and its result destination. | Open Cluster Jobs to monitor or download. |

![Single cluster tracking job form with numbered actions](images/ui_step5_track_sessions.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | This Computer | Run the job on the machine or WSL environment where the UI was started. |
| 17 | Cluster | Show server and job options for remote execution. |
| 18 | One Job | Configure a detached remote tracking job. |
| 19 | Process a Backlog | Configure batches of untracked recordings within available scratch space. |
| 20 | Remote tracking server | Choose the compute profile that will run tracking. |
| 21 | Connect | Open SSH or show the terminal login command for interactive authentication. |
| 22 | Manage Servers... | Open server profiles and SSH settings. |
| 23 | Tracking session persistence mode | Choose how the remote tracking process stays active after disconnecting. |
| 24 | Upload local trials and dependencies | Stage the selected trials and their dependencies before starting tracking. |
| 25 | Predict | Run pose inference for this selection with the active model. |
| 26 | Smooth (EKS) | Smooth predicted 2D coordinates with the Ensemble Kalman Smoother. |
| 27 | Format 2D | Write Anipose-compatible 2D pose files. |
| 28 | Triangulate 3D | Include 3D reconstruction in the remote job after the selected 2D steps. |
| 29 | Force re-run | Rerun the selected remote steps even if earlier results exist. |
| 30 | Submit Tracking Job | Stage inputs as configured and queue the selected tracking steps. |
| 31 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 32 | Previous: Import | Return to Import |
| 33 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

</details>

![Shared Cluster Jobs view with numbered actions](images/ui_cluster_jobs.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Refresh Jobs | Poll the cluster and update the status of recorded or discovered jobs. |
| 2 | Close | Dismiss this panel. |
| 3 | Reuse Settings | Load the server and batch settings for review before starting. |
| 4 | Logs | Open the selected remote job’s log viewer. |
| 5 | Download Results | This session has no recorded result destination. Unavailable in this example. |
| 6 | Stop | Request cancellation of the selected job or backlog. |
| 7 | Logs | Open the selected remote job’s log viewer. |
| 8 | Download Results | Transfer artifacts from the completed job to its recorded local workspace. |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Cluster Jobs** in Train or Track | Lists recorded remote sessions and recent backlogs for the current workspace. | Choose the relevant job. |
| **Refresh Jobs** | Queries the server through `GET /api/compute/sessions?refresh=true`. | If authentication expired, reconnect from the server profile and refresh again. |
| **Logs**, **Refresh Output**, **Copy Attach Command** | Reads the selected job’s status and recent log lines. The attach control copies a terminal command for a supported tmux session. | Review the failure details or wait for completion. |
| **Download Results** or **Retry Download** | `POST /api/compute/sessions/{id}/pull` transfers results for that recorded job into its saved local destination. A failed transfer can be retried from the same row. | Confirm the local results before reconstruction, export, or cleanup. |
| **Reuse Settings** | Loads the recorded server and batch policy into the backlog form for review. | Check the current dataset and model before clicking Start or Resume Backlog. It uses a matching checkpoint when one exists. |
| **Stop** | Requests cancellation of the selected remote session or backlog. | Refresh to confirm the final status before selecting another action. |

![Remote log viewer and attach command with numbered actions](images/ui_remote_logs_modal.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Refresh Output | Poll remote job status and fetch the latest log lines over SSH |
| 2 | Close | Close modal (Esc) |
| 3 | Copy Attach Command | Copy SSH command to attach interactively to this remote tmux session |

</details>

![Completed cluster job with a numbered Retry Download button after an expired connection](images/ui_cluster_retry_download.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Refresh Jobs | Poll the cluster and update the status of recorded or discovered jobs. |
| 2 | Close | Dismiss this panel. |
| 3 | Reuse Settings | Load the server and batch settings for review before starting. |
| 4 | Logs | Open the selected remote job’s log viewer. |
| 5 | Download Results | This session has no recorded result destination. Unavailable in this example. |
| 6 | Stop | Request cancellation of the selected job or backlog. |
| 7 | Logs | Open the selected remote job’s log viewer. |
| 8 | Retry Download | Repeat the result transfer for the same job. |

</details>

Detached scheduler and tmux jobs continue when you close the browser. If the local backlog coordinator stops, open the same workspace and choose the same server and model. The coordinator uses its checkpoint under `.bp_runs/` to resume the appropriate stage. Live institutional 2FA and quota checks still need an authenticated session on the target cluster.

### Backlog and remote cleanup

![Backlog and cleanup audit with numbered actions](images/ui_step5_quota_loop.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | This Computer | Run the job on the machine or WSL environment where the UI was started. |
| 17 | Cluster | Show server and job options for remote execution. |
| 18 | One Job | Configure a detached remote tracking job. |
| 19 | Process a Backlog | Configure batches of untracked recordings within available scratch space. |
| 20 | Backlog target server | Choose the cluster profile and scratch location for batch processing. |
| 21 | Connect | Open SSH or show the terminal login command for interactive authentication. |
| 22 | Manage Servers... | Open server profiles and SSH settings. |
| 23 | Batch Policy | Limit each batch by upload size, trials per experiment, or the remaining backlog. |
| 24 | Maximum Trial Upload per Batch (GiB) | Cap the recording data selected for upload in one batch. |
| 25 | Preview the first batch without connecting | Run the backlog in preview mode using the local trial selection. |
| 26 | Remote Disk Cleanup | Show or hide these options. |
| 27 | Cleanup workspace | Choose the remote workspace whose eligible videos will be audited. |
| 28 | 1. Run Cleanup Audit | Preview eligible remote videos and their reclaimable size. This records an approval. |
| 29 | 2. Confirm Delete Verified Videos | Apply the recorded approval after rechecking the file set and 3D results. |
| 30 | Discard Approval | Remove the saved cleanup approval. |
| 31 | Allow this backlog to remove remote videos after local 3D verification | Allow automatic cleanup for this backlog after verifying the batch’s downloaded 3D results. |
| 32 | Preview Batch | Estimate the first batch from local recordings, sizes, and the chosen policy. |
| 33 | Start or Resume Backlog | Start processing or use a matching dataset, model, and server checkpoint. |
| 34 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 35 | Previous: Import | Return to Import |
| 36 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Process a Backlog** and **Batch Policy** | Choose a per-batch upload cap, a trial count per experiment, or all untracked trials. | Preview the first batch and review the available scratch quota. |
| **Preview Batch** | Calculates the first selection from local trial sizes through `POST /api/hpc/backlog/preview`. | Adjust the policy if the upload estimate is too large. |
| **Start or Resume Backlog** | `POST /api/hpc/backlog/start` starts or resumes work for the matching dataset, model, and server. The coordinator stages inputs, checks disk space and available quota, runs cluster steps, and verifies downloaded results. | Check Cluster Jobs and reconnect before resuming after an SSH interruption. |
| **Run Cleanup Audit** | `POST /api/hpc/cleanup` with confirmation off computes the approved file set and reclaimable space. | Review the files and the batch’s matching local 3D results. |
| **Confirm Delete Verified Videos** | Rechecks the approved targets and result evidence before deleting the listed remote videos. Cleanup records its progress. | Review the audit outcomes. Resume or discard the approval if the cleanup was interrupted. |
| **Discard Approval**, or the automatic cleanup option | Discard drops the pending approval. The optional automatic setting lets this backlog clean up after batch-specific verification succeeds. | Leave automatic cleanup off when you want to review the eligible files yourself. |

## Calibrate and reconstruct 3D

![Calibration setup and saved-calibration action with numbered controls](images/ui_step6_calibrate.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | Checkerboard | Standard checkerboard pattern parameterized by inner corner intersections |
| 17 | ChArUco | ChArUco board combining checkerboard corners with ArUco markers for partial-occlusion robustness |
| 18 | Board rows | Number of inner corner rows (Checkerboard) or grid square rows (ChArUco) |
| 19 | Board columns | Number of inner corner columns (Checkerboard) or grid square columns (ChArUco) |
| 20 | Square Size (mm) | Physical side length of one board square in millimeters |
| 21 | Import Raw Calibration Videos... | Expand to convert raw checkerboard or ChArUco recordings into the workspace calibration folder |
| 22 | Calibration Recordings Folder | Directory containing camera-named raw calibration videos (.avi, .mp4, .mkv, or .mov) |
| 23 | Browse | Browse for raw calibration recordings folder |
| 24 | Import Videos | Transcode calibration recordings into &lt;calibration_root>/calibration/ and write a starter config.toml |
| 25 | Lens & Board File Options | Expand for fisheye distortion modeling, forced re-calibration, or writing config.toml without solving |
| 26 | Save Board Config Only | Write board parameters to &lt;calibration_root>/config.toml without running calibration yet |
| 27 | Fisheye lens distortion model | Toggle fisheye lens distortion model |
| 28 | Re-calibrate from scratch | Toggle forced re-calibration |
| 29 | Use Saved Calibration | Continue to 3D reconstruction using the existing calibration. |
| 30 | Recalibrate Cameras | Save board configuration and solve camera calibration |
| 31 | Previous: Track | Return to Track |
| 32 | Continue to Triangulate | Proceed to Triangulate |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Checkerboard** or **ChArUco**, geometry fields, and **Lens & Board File Options** | Set the board type, dimensions, and lens settings used by Anipose. **Save Board Config Only** writes `config.toml` through `POST /api/calibration/config`. | Double-check measured board dimensions and units before solving. |
| **Import Raw Calibration Videos**, **Browse**, and **Import Videos** | Sends recordings and the configured calibration destination to `POST /api/ingest`. A video re-import preserves board settings. | Confirm the calibration video folder, then solve. |
| **Calibrate Cameras** or **Recalibrate Cameras** | Saves board settings and queues Anipose calibration through `POST /api/pipeline/run`. A successful solve publishes `calibration.toml`. | If a solve fails, inspect the job log and use the previously saved calibration if appropriate. |
| **Use Saved Calibration** | Opens the 3D stage with the calibration already configured for the workspace. | Confirm 2D poses exist for the selected trials. |

![ChArUco calibration settings with numbered marker and dictionary fields](images/ui_step6_charuco.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | Checkerboard | Standard checkerboard pattern parameterized by inner corner intersections |
| 17 | ChArUco | ChArUco board combining checkerboard corners with ArUco markers for partial-occlusion robustness |
| 18 | Board rows | Number of inner corner rows (Checkerboard) or grid square rows (ChArUco) |
| 19 | Board columns | Number of inner corner columns (Checkerboard) or grid square columns (ChArUco) |
| 20 | Square Size (mm) | Physical side length of one board square in millimeters |
| 21 | Marker Size (mm) | Physical side length of each ArUco marker printed inside a ChArUco white square (mm) |
| 22 | ArUco Bits & Dictionary Size | Bit width of the ArUco marker grid (e.g., 4 for 4x4 markers) |
| 23 | Number of distinct markers in the ArUco dictionary (e.g., 50, 100, 250, 1000) | Choose the dictionary size that matches the printed ChArUco board. |
| 24 | Import Raw Calibration Videos... | Expand to convert raw checkerboard or ChArUco recordings into the workspace calibration folder |
| 25 | Calibration Recordings Folder | Directory containing camera-named raw calibration videos (.avi, .mp4, .mkv, or .mov) |
| 26 | Browse | Browse for raw calibration recordings folder |
| 27 | Import Videos | Transcode calibration recordings into &lt;calibration_root>/calibration/ and write a starter config.toml |
| 28 | Lens & Board File Options | Expand for fisheye distortion modeling, forced re-calibration, or writing config.toml without solving |
| 29 | Save Board Config Only | Write board parameters to &lt;calibration_root>/config.toml without running calibration yet |
| 30 | Fisheye lens distortion model | Toggle fisheye lens distortion model |
| 31 | Re-calibrate from scratch | Toggle forced re-calibration |
| 32 | Use Saved Calibration | Continue to 3D reconstruction using the existing calibration. |
| 33 | Recalibrate Cameras | Save board configuration and solve camera calibration |
| 34 | Previous: Track | Return to Track |
| 35 | Continue to Triangulate | Proceed to Triangulate |

</details>

![3D reconstruction and plot options with numbered actions](images/ui_step7_triangulate.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | Also generate static 3D trajectory plots | Queue the plots after reconstructing the selected trials. |
| 17 | Triangulation Options | Show or hide these options. |
| 18 | Confidence Threshold | Set the minimum 2D prediction confidence used for 3D reconstruction. |
| 19 | Run Static Plots Only | Generate plots from already reconstructed coordinates. |
| 20 | Re-run completed trials | Regenerate 3D results for selected trials that already have reconstruction output. |
| 21 | Reconstruct 3D | Triangulate selected trials using formatted 2D poses and camera calibration. |
| 22 | Previous: Calibrate | Return to Calibrate |
| 23 | Continue to Export | Proceed to Export |

</details>

**Calibrate Cameras** and **Go to Tracking** are navigation links shown when a prerequisite is missing. **Reconstruct 3D** uses saved calibration and formatted 2D poses. **Confidence Threshold** and **Re-run completed trials** affect the selected reconstruction. **Also generate static 3D trajectory plots** queues plot generation after triangulation. **Run Static Plots Only** reads existing reconstructions. The job stages and publishes validated 3D CSVs and their provenance per trial. After completion, review the result count and changed-input or unknown-freshness indicators before exporting.

## Review and export

![Export results and diagnostics with numbered controls](images/ui_step8_export.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda and FFmpeg detected) — click to manage Conda environments and GPUs |
| 5 | Start | Open the workflow chooser. |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2. Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4 Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Open the run context. Apply saves the dataset, model, and view mode. |
| 15 | Review Trials | Open the active dataset’s trial table. |
| 16 | Copy Export Folder | Copy the local export folder path. |
| 17 | Export 3D Trajectories | Write trajectory CSVs and the avialsync manifest into the export folder. |
| 18 | Diagnostics | Show or hide these options. |
| 19 | Run Evaluation Plots | Generate evaluation diagnostics from available data. |
| 20 | 3D Trajectory Static Plots: date-2026-11-15__experiment-reaching__trial-trial_01__camera-3D__tag-cohort1_mv__filter-eks__static.png | Open this figure in the larger preview. |
| 21 | Evaluation Raincloud & Error Plots: SideCam_multiview_error_plot.png | Open this figure in the larger preview. |
| 22 | Repository Summary Plots: frame_loss_scatter.png | Open this figure in the larger preview. |
| 23 | Sync & Quality Ledgers | Show or hide these options. |
| 24 | Run SSIM Quality Audit | Compare source and converted image quality where both videos are available. |
| 25 | Previous: Triangulate | Return to Triangulate |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Export 3D Trajectories** | `POST /api/reports/export-avialsync` writes trajectory CSVs and `avialsync_manifest.json` under `tracking_export/`. | Check the result count and export folder. |
| **Copy Export Folder** | Copies the local folder path. | Open the bundle in avialsync separately. [avialsync user documentation](https://avialsync.readthedocs.io/en/stable/index.html) |
| **Diagnostics**, figure tile, and **Close** | Loads reports with `GET /api/reports/summary` and serves plot images through `GET /api/reports/image`. Clicking a tile opens the selected image. | Close the preview to return to the reports. |
| **Run Evaluation Plots**, **Sync & Quality Ledgers**, **Run SSIM Quality Audit** | Runs the requested diagnostic job or shows saved conversion and image quality records. | Inspect the ledger for the affected trial before rerunning work. |

![Expanded figure with numbered close action](images/ui_figure_preview.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Close | Close figure preview (Esc) |

</details>

## System and server setup

![Local and WSL environment settings with numbered actions](images/ui_system_envs.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Refresh Status | Re-scan Conda installations, FFmpeg tools, and visible GPUs |
| 2 | Close | Close modal (Esc) |
| 3 | This Machine (Local / WSL) | Inspect Conda environments, FFmpeg, NVIDIA GPUs, and WSL2 DALI settings on this machine |
| 4 | Remote Server / HPC | Inspect and map Conda environments on a remote SSH GPU server or HPC cluster |
| 5 | Save Mapping | Save the selected Python interpreter path to ~/.behavior_pipeline_envs.json |
| 6 | Provision | Create and install this Conda sub-environment automatically in a background job |
| 7 | Discovered Conda environment | Choose a discovered local Conda environment to populate its Python binary path |
| 8 | Python executable path | Full path to the Python interpreter for Lightning Pose + EKS |
| 9 | Save Mapping | Save the selected Python interpreter path to ~/.behavior_pipeline_envs.json |
| 10 | Provision | Create and install this Conda sub-environment automatically in a background job |
| 11 | Discovered Conda environment | Choose a discovered local Conda environment to populate its Python binary path |
| 12 | Python executable path | Full path to the Python interpreter for Anipose 3D |
| 13 | Save Mapping | Save the selected Python interpreter path to ~/.behavior_pipeline_envs.json |
| 14 | Provision | Create and install this Conda sub-environment automatically in a background job |
| 15 | Discovered Conda environment | Choose a discovered local Conda environment to populate its Python binary path |
| 16 | Python executable path | Full path to the Python interpreter for DeepLabCut (Optional Legacy) |
| 17 | Apply WSL2 CPU Patch | Patch NVIDIA DALI in bp_lightning-pose-eks to decode frames on CPU before GPU transfer (required on WSL2) |
| 18 | Use Native GPU Reader | Restore native GPU NVDEC frame decoding in NVIDIA DALI (use on Linux workstations and HPC clusters) |
| 19 | Detected NVIDIA GPUs | Expand to view detected NVIDIA GPUs, VRAM usage, and temperature |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **System**, **This Machine (Local / WSL)**, **Refresh Status** | Reads Conda, FFmpeg, GPU, and environment diagnostics through `GET /api/environments`. | Select the correct runtime for each pipeline role. |
| **Save Mapping** or **Provision** | Saves the selected Python interpreter through `POST /api/environments/map` or queues installation through `POST /api/environments/provision`. | After provisioning, check Console and refresh the System view. DeepLabCut is optional for browser labeling. |
| **Apply WSL2 CPU Patch** or **Use Native GPU Reader** | `POST /api/environments/dali` switches the DALI video reader implementation for the mapped Lightning Pose environment. | Refresh status and use the matching setting for the execution host. |

![Remote environment roles with numbered actions](images/ui_system_remote_envs.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Refresh Status | Re-scan Conda installations, FFmpeg tools, and visible GPUs |
| 2 | Close | Close modal (Esc) |
| 3 | This Machine (Local / WSL) | Inspect Conda environments, FFmpeg, NVIDIA GPUs, and WSL2 DALI settings on this machine |
| 4 | Remote Server / HPC | Inspect and map Conda environments on a remote SSH GPU server or HPC cluster |
| 5 | Target Server | Select the configured SSH server or HPC cluster profile to inspect |
| 6 | Scan Remote Environments | Query remote Conda environments, tmux availability, and GPUs over SSH |
| 7 | Manage Servers... | Open Compute Server Profiles to configure hosts or authenticate SSH / 2FA |
| 8 | Save Remote Mapping | Write this Python interpreter path into ~/.behavior_pipeline_envs.json on the remote host |
| 9 | Discovered remote Conda environment | Select a discovered remote Conda environment to populate its Python path |
| 10 | Remote Python interpreter path | Explicit path to the Python binary for Lightning Pose + EKS on the remote host |
| 11 | Save Remote Mapping | Write this Python interpreter path into ~/.behavior_pipeline_envs.json on the remote host |
| 12 | Discovered remote Conda environment | Select a discovered remote Conda environment to populate its Python path |
| 13 | Remote Python interpreter path | Explicit path to the Python binary for Anipose 3D on the remote host |
| 14 | Remote Login / Compute Node GPUs | Expand to inspect GPUs visible on the remote login or compute node |

</details>

**Remote Server / HPC** switches the System view to a connected profile. **Scan Remote Environments** queries Conda, SSH, tmux, and GPU readiness through the profile environment endpoint. **Save Remote Mapping** writes the role’s interpreter path to the remote mapping file. If SSH needs interactive authentication, use **Open SSH / 2FA Login** or **Manage Servers** and then scan again.

![Compute server profile and SSH controls with numbered actions](images/ui_hpc_server_modal.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Close | Close modal (Esc) |
| 2 | Saved Server | Select a saved server or cluster profile to inspect or edit |
| 3 | New Server Profile | Initialize a new SSH GPU server or HPC cluster profile |
| 4 | Display Name | Human-readable server name shown across Training, Tracking, and System menus |
| 5 | Profile Identifier | Unique short identifier used in compute_profiles.json and remote session records |
| 6 | Server Type | Local Workstation runs locally; SSH GPU Server targets a standalone Linux host; HPC Cluster uses Slurm, SGE, or PBS |
| 7 | Host | Hostname or IP address of the remote SSH server or HPC login node |
| 8 | Username & Port | SSH username on the remote host |
| 9 | SSH port | SSH TCP port (default 22) |
| 10 | SSH Key Path | Optional path to a private SSH key; leave empty to use SSH agent or default keys |
| 11 | Session Persistence Mode | Execution wrapper used so remote jobs survive closing the browser or stopping the local Web UI |
| 12 | Connect SSH Session | Save profile and open a 12-hour multiplexed SSH session (or display a 2FA terminal login command) |
| 13 | Disconnect | Close the active multiplexed SSH ControlMaster socket |
| 14 | Copy Login Command | Copy the one-line SSH ControlMaster command to complete interactive 2FA or Duo login in a terminal |
| 15 | Remote Data Folder | Remote scratch or project directory where staged workspaces, trial recordings, and outputs are stored |
| 16 | Remote Pipeline Folder | Path to the cloned behavior-pipeline repository on the remote host |
| 17 | Quota Command | Optional command that prints available bytes. {path} is the batch directory. |
| 18 | Environment Activation | Shell command run inside batch or tmux scripts to activate the base behavior-pipeline Conda environment |
| 19 | Remote Conda Environments | Pick a discovered remote Conda environment to fill Environment Activation automatically |
| 20 | Scan HPC Envs | Scan Conda environments installed on the remote server over SSH |
| 21 | Scheduler | Cluster batch workload manager used to generate job directives |
| 22 | Partition | Cluster queue or partition name (for example, gpu or a100) |
| 23 | Account | Optional institutional allocation or billing account (--account) |
| 24 | GPUs | Number of GPUs requested per job |
| 25 | GPU Type | Optional GPU hardware constraint (for example, a100, v100, or l40s) |
| 26 | CPUs | CPU cores requested per task |
| 27 | Memory GB | System RAM in gigabytes requested per job |
| 28 | Walltime | Maximum batch job duration formatted as HH:MM:SS |
| 29 | Preview Generated Batch Script & Module Loads | Expand to specify module loads, custom scheduler flags, and preview the generated batch script |
| 30 | Update Script Preview | Regenerate the scheduler batch script preview from the current profile fields |
| 31 | Train | Toggle train in script preview |
| 32 | Predict | Toggle predict in script preview |
| 33 | Smooth (EKS) | Toggle eks in script preview |
| 34 | Format 2D | Toggle eks2anipose in script preview |
| 35 | Triangulate | Toggle triangulate in script preview |
| 36 | Save Profile | Save this server profile to ~/.behavior_pipeline/compute_profiles.json |
| 37 | Test SSH & Cluster | Verify non-interactive SSH connectivity and scheduler availability on the remote host |
| 38 | Delete | Delete this remote server profile |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Saved Server**, **New Server Profile**, and profile fields | Select or draft a profile. Fill in the SSH host, login, connection mode, scratch and pipeline folders, and scheduler resources. A custom **Quota Command** can report available bytes for the batch directory. | Use **Test SSH & Cluster** to check the connection and scheduler. |
| **Connect SSH Session**, **Copy Login Command**, **Disconnect** | Opens or closes a reusable SSH connection. For interactive 2FA, copy the terminal command and finish authentication in the environment hosting the SSH client. | Return to the browser and refresh or continue the job. |
| **Scan HPC Envs** and **Remote Conda Environments** | Saves usable profile details, queries the remote environments, and fills the activation command for a chosen environment. | Set the pipeline role mappings in System when needed. |
| **Update Script Preview** and step checkboxes | Sends the draft profile and selected steps to `POST /api/compute/preview-script`. The preview shows the scheduler script without submitting compute. | Check module loads and resource requests, then save. |
| **Save Profile**, **Test SSH & Cluster**, **Delete** | Creates or edits the profile, verifies connectivity, or removes the saved profile using the compute-profile API. | Select the saved profile in Train or Track. Use Cluster Jobs to stop a running job. |

## Operational follow-up

| If you see… | Do this next |
| --- | --- |
| Sync failure or missing timestamp input | Check the camera names, source sidecars, and selected sync method. Re-run Verify Sync for the intended trials. |
| Conversion saved but a later step failed | Copy the output path and read Import details and the job log before re-importing videos. |
| Cluster idle, disconnected, or job state unknown | Reconnect using the saved profile. Refresh Jobs and inspect the existing job before starting another. |
| Download interrupted | Use Retry Download for the same completed session, or resume its matching backlog checkpoint. |
| Missing 2D or calibration files | Follow the prerequisite link on the 3D screen. Confirm the model and dataset match before regenerating. |
| Export ready | Copy the export folder, launch avialsync separately, and open the bundle. |

## Regenerate and verify these screenshots

Run from a Git clone in a supported Python environment with the project dependencies, FFmpeg, and Chromium, Chrome or Edge.

```bash
python scripts/generate_ui_screenshots.py
python scripts/generate_ui_screenshots.py --verify-only
```

The generator starts a temporary local workspace and browser session. It captures clean README previews and numbered screenshots for this guide using synthetic data. A capture into `docs/images/` updates the numbered controls beside each regenerated screenshot. A capture into another directory pairs the screenshots and control tables in `ui_screenshots.md`. Use `--only` to capture specific views. [Screenshot generator](../scripts/generate_ui_screenshots.py)
