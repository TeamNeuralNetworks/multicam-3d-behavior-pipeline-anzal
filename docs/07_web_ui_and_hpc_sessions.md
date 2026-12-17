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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Track new recordings Import or reuse recordings, then use an existing model to track them. | Open this workflow and show its relevant steps. |
| 15 | Train a new model Set up the rig, label frames, and train a pose model. | Open this workflow and show its relevant steps. |
| 16 | Convert videos only Save MP4 copies to a folder, with no tracking setup needed. | Open this workflow and show its relevant steps. |
| 17 | Continue with the current dataset | Resume 2D tracking on the currently active dataset and trained model |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Start** | Opens the workflow chooser. The individual stage tabs remain available. | Pick a task. |
| **Track new recordings** | Opens Ingest when a workspace is available. Starting without one opens Rig. Progress follows Import, Track, Triangulate, and Export. | Import or use existing videos, then confirm the dataset and trained model before tracking. |
| **Continue with the current dataset** | Opens Track when the active workspace has selected trials and a trained model. | Choose This Computer or Cluster. |
| **Train a new model** | Opens Rig and follows Rig, Ingest, Label, and Train. | Save the rig, then use synchronized recordings to extract training frames. |
| **Convert videos only** | Opens standalone conversion. A workspace and sync setup are optional. | Choose a source and destination, then click Convert Videos. |

The browser reads `GET /api/pipeline/status` for the active workspace and selected trials. FastAPI starts local subprocesses, records jobs in `~/.behavior_pipeline/web_state.db`, and streams status and logs over `/ws/events`. Detached remote jobs run on their configured server or scheduler. Configuration cards display live inline persistence badges (`Unsaved changes` -> `Saving...` -> `Saved`) next to their save/apply buttons alongside a viewport-pinned top-right notification banner (`#global-toast`, click to dismiss) so confirmation feedback remains visible regardless of scroll depth or open modals.

## Workspace, folders, and run context

![Workspace dialog with numbered actions](images/ui_workspace_modal.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Close | Close modal (Esc) |
| 2 | Recent Workspaces | Switch immediately to a previously opened experiment workspace |
| 3 | Workspace Folder or config.yml File ? | Path to an experiment workspace directory (home of config.yml) or an existing config.yml file |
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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 12 | Recording Dataset | Select which imported run_YYYYMMDD_HHMMSS dataset batch is active for downstream pipeline steps |
| 13 | Model Tag | Base identifier that namespaces trained models, 2D predictions, and 3D trajectories (_mv or _sv is appended automatically) |
| 14 | Tracking Mode | Multi-View applies cross-camera geometric constraints; Single-View trains an independent model per camera |
| 15 | Apply | Save active dataset, model tag, and tracking mode to config.yml |
| 16 | Folders | Open Step 1 (Rig) to inspect or separate the Trained Models Folder from the Run Folder |
| 17 | This Computer | Run 2D pose prediction and Kalman smoothing on this machine |
| 18 | Cluster | Run detached batch tracking or quota-aware backlog streaming on a remote SSH/HPC server |
| 19 | Run Individual Sub-steps & Options | Expand to adjust EKS smoothness, target individual model slots, or run a single sub-step |
| 20 | Kalman Smoothness Parameter ? | Temporal smoothing strength passed to Ensemble Kalman Smoother (default 10.0) |
| 21 | Re-run completed sub-steps | Toggle forced re-execution of completed tracking sub-steps |
| 22 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 23 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 24 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 25 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 26 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 27 | Predict | Run 2D keypoint inference only across selected trials |
| 28 | Smooth (EKS) | Run Ensemble Kalman Smoothing only on existing model predictions |
| 29 | Format 2D | Convert smoothed 2D CSVs into Anipose pose-2d H5 files ready for triangulation |
| 30 | Render Labeled Videos | Render 2D keypoint overlay MP4s for visual quality inspection |
| 31 | Track Selected Trials | Run Predict, Smooth (EKS), and Format 2D sequentially across all selected trials |
| 32 | Cluster Jobs | View active and completed remote training and tracking jobs |
| 33 | Previous: Import | Return to Import |
| 34 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Folders | Open Step 1 (Rig) to inspect or separate the Trained Models Folder from the Run Folder |
| 17 | This Computer | Run 2D pose prediction and Kalman smoothing on this machine |
| 18 | Cluster | Run detached batch tracking or quota-aware backlog streaming on a remote SSH/HPC server |
| 19 | Run Individual Sub-steps & Options | Expand to adjust EKS smoothness, target individual model slots, or run a single sub-step |
| 20 | Kalman Smoothness Parameter ? | Temporal smoothing strength passed to Ensemble Kalman Smoother (default 10.0) |
| 21 | Re-run completed sub-steps | Toggle forced re-execution of completed tracking sub-steps |
| 22 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 23 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 24 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 25 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 26 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 27 | Predict | Run 2D keypoint inference only across selected trials |
| 28 | Smooth (EKS) | Run Ensemble Kalman Smoothing only on existing model predictions |
| 29 | Format 2D | Convert smoothed 2D CSVs into Anipose pose-2d H5 files ready for triangulation |
| 30 | Render Labeled Videos | Render 2D keypoint overlay MP4s for visual quality inspection |
| 31 | Track Selected Trials | Run Predict, Smooth (EKS), and Format 2D sequentially across all selected trials |
| 32 | Cluster Jobs | View active and completed remote training and tracking jobs |
| 33 | Previous: Import | Return to Import |
| 34 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |
| 35 | Running Prediction & Smoothing — completed | Select a current or recent background job to inspect its output |
| 36 | Clear | Clear visible console text without deleting stored job logs |
| 37 | Stop Job | Terminate the selected running or queued background job Unavailable in this example. |
| 38 | Close | Hide the Console drawer while background jobs continue running |
| 39 | Auto-scroll | Toggle automatic log scrolling |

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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Workspace / Base Run Folder ? | Root workspace directory storing config.yml, imported run_YYYYMMDD_HHMMSS trial folders, and exported 3D trajectories |
| 15 | Browse | Browse for the workspace working folder |
| 16 | Remove SideCam | Remove camera |
| 17 | Remove MirrorSideCam | Remove camera |
| 18 | Remove FaceCam | Remove camera |
| 19 | Reference Camera ? | Primary camera whose timestamps anchor multi-camera synchronization and synchronized frame sampling |
| 20 | Remove FrontCam | Remove camera |
| 21 | Cameras ? | Type one or more camera identifiers (comma-separated or pasted) matching your recording filenames and press Enter or click Add |
| 22 | Add | Add camera view identifier(s) to the rig configuration |
| 23 | Remove snout | Remove keypoint |
| 24 | Remove head_bar | Remove keypoint |
| 25 | Remove left_paw | Remove keypoint |
| 26 | Remove right_paw | Remove keypoint |
| 27 | Remove tail_base | Remove keypoint |
| 28 | Keypoints ? | Type one or more anatomical landmark names (comma-separated or pasted, case-sensitive) and press Enter or click Add |
| 29 | Add | Add anatomical landmark(s) to the canonical keypoint list |
| 30 | Skeleton Connections | Expand to connect pairs of keypoints into skeletal edges for labeling overlays and 3D trajectory plots |
| 31 | × | Remove connection |
| 32 | × | Remove connection |
| 33 | × | Remove connection |
| 34 | × | Remove connection |
| 35 | First landmark | Select the first landmark of the skeleton edge |
| 36 | Second landmark | Select the second landmark of the skeleton edge |
| 37 | Connect Landmarks | Add an anatomical connection between the two selected landmarks |
| 38 | Storage Locations — Raw Data, Training Labels, Trained Models & Calibration | Configure where raw recordings, training datasets/labels, trained model checkpoints, and camera calibration files are stored |
| 39 | Raw Video Source Folder ? | Optional default source directory pre-filled in Step 2 (Ingest); original recordings are never modified |
| 40 | Browse | Browse for default raw recordings source folder |
| 41 | Training Datasets & Labels Folder ? | Directory storing extracted annotation frames, CollectedData CSVs, and Lightning Pose training datasets |
| 42 | Browse | Browse for training datasets and labels folder |
| 43 | Trained Models Folder ? | Directory storing trained Lightning Pose checkpoints (&lt;model_dir>/&lt;model_tag>/); can be placed anywhere separate from trial run folders |
| 44 | Calibration Folder ? | Directory storing calibration recordings, board config.toml, and solved calibration.toml |
| 45 | Browse | Browse for a dedicated trained models folder |
| 46 | Browse | Browse for camera calibration folder |
| 47 | Annotator Name ? | Scorer label written into CollectedData_&lt;scorer>.csv annotation headers |
| 48 | Save Rig Configuration | Save workspace folders, trained models folder, camera list, reference camera, keypoints, and skeleton edges to config.yml |
| 49 | Continue to Ingest | Proceed to Ingest |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Browse**, camera and keypoint **Add**, and chip **×** | Set **Workspace / Base Run Folder** (`config.yml` home and base directory for new `run_YYYYMMDD_HHMMSS` imports), add case-sensitive camera or keypoint names (single items, comma- or semicolon-separated lists, or pasted multi-line lists split into individual chips automatically), or remove entries from the draft. **Reference Camera** sets the sync anchor. | Check the camera identifiers and landmark list before saving. Any un-added text remaining in the camera or keypoint inputs is committed automatically when saving. |
| **Skeleton Connections** and **Connect Landmarks** | Add pairs used for drawing the skeleton in the labeler and diagnostic plots. Remove a pair with its **×**. | Save the rig to apply the draft. |
| **Storage Locations — Raw Data, Training Labels, Trained Models & Calibration** | Configure separate paths for **Raw Video Source Folder** (`paths.raw_root`), **Training Datasets & Labels Folder** (`paths.projects_root`), **Trained Models Folder** (`paths.model_dir`, allowing trained checkpoints `<model_dir>/<tag>/` to reside completely outside `run_YYYYMMDD_HHMMSS` trial folders and be shared across datasets), **Calibration Folder** (`paths.calibration_root`), and **Annotator Name**. The live **Resolved Folder Layout** box displays exact target paths as fields are edited, and Steps 4 (`Train`) and 5 (`Track`) surface the active model and run directories at the top of the page. | The raw folder pre-fills Step 2 (Ingest), while `paths.model_dir` decouples trained model checkpoints from individual run folders. |
| **Save Rig Configuration** | Auto-commits pending camera/keypoint input text, creates or opens the workspace if needed, and saves cameras, landmarks, separated storage folders, and skeleton edges through `PUT /api/config`. An inline status badge (`Not saved yet` -> `Unsaved changes` -> `Saving...` -> `Saved`) and timestamped caption (`Saved to config.yml at HH:MM:SS`) confirm persistence. | Go to Ingest or define virtual views first. |

![Virtual camera crop editor with numbered actions](images/ui_step1_virtual_cameras.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Workspace / Base Run Folder ? | Root workspace directory storing config.yml, imported run_YYYYMMDD_HHMMSS trial folders, and exported 3D trajectories |
| 15 | Browse | Browse for the workspace working folder |
| 16 | Reference Camera ? | Primary camera whose timestamps anchor multi-camera synchronization and synchronized frame sampling |
| 17 | Remove SideCam | Remove camera |
| 18 | Remove MirrorSideCam | Remove camera |
| 19 | Remove FaceCam | Remove camera |
| 20 | Remove FrontCam | Remove camera |
| 21 | Cameras ? | Type one or more camera identifiers (comma-separated or pasted) matching your recording filenames and press Enter or click Add |
| 22 | Add | Add camera view identifier(s) to the rig configuration |
| 23 | Remove snout | Remove keypoint |
| 24 | Remove head_bar | Remove keypoint |
| 25 | Remove left_paw | Remove keypoint |
| 26 | Remove right_paw | Remove keypoint |
| 27 | Remove tail_base | Remove keypoint |
| 28 | Keypoints ? | Type one or more anatomical landmark names (comma-separated or pasted, case-sensitive) and press Enter or click Add |
| 29 | Add | Add anatomical landmark(s) to the canonical keypoint list |
| 30 | Skeleton Connections | Expand to connect pairs of keypoints into skeletal edges for labeling overlays and 3D trajectory plots |
| 31 | Storage Locations — Raw Data, Training Labels, Trained Models & Calibration | Configure where raw recordings, training datasets/labels, trained model checkpoints, and camera calibration files are stored |
| 32 | Save Rig Configuration | Save workspace folders, trained models folder, camera list, reference camera, keypoints, and skeleton edges to config.yml |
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
| **Save Virtual Views** | Saves crop bounds, source cameras, and flips through `POST /api/virtual-cameras/save`, transitioning the inline status pill from `Unsaved changes` to `Saved`. Downstream frame extraction, pose formatting, and calibration use these settings. | Verify camera names and start Ingest. |

## Ingest and verify

![Raw import form and trial selection with numbered actions](images/ui_step2_ingest.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Import raw recordings | Transcode raw recordings into a timestamped run_YYYYMMDD_HHMMSS folder and verify multi-camera synchronization |
| 16 | Use existing MP4s | Verify synchronization on existing pre-converted MP4 trials in place without re-encoding |
| 17 | Convert videos only | Transcode recordings into MP4s in a target folder without synchronization checks or workspace changes |
| 18 | Raw Recordings Folder ? | Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth) |
| 19 | Browse | Browse for raw session recordings folder |
| 20 | Scan | Scan the selected folder, count candidate trials, and auto-detect camera timestamp files and format |
| 21 | Synchronization Template / Time Format ? | Choose how inter-camera frame alignment and timestamp files are parsed and validated |
| 22 | Manual Pattern & Columns | Configure manual filename pattern, column separator, and 1-based column numbers |
| 23 | Encoding & Sync Options | Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit |
| 24 | Video Quality (CRF) | H.264 Constant Rate Factor (0 = lossless, 15 = visually lossless default, higher = smaller files) |
| 25 | Keyframe Interval | Keyframe GOP interval (1 = every frame is an I-frame for artifact-free random seeking) |
| 26 | Parallel Workers | Number of concurrent FFmpeg transcoding workers |
| 27 | Drift Tolerance (ms) | Maximum allowed inter-camera timestamp drift in milliseconds before flagging Sync Failed |
| 28 | Repair dropped frames from hardware timestamps | Toggle hardware timestamp dropped-frame repair |
| 29 | Re-import existing videos | Toggle forced video re-import |
| 30 | Run SSIM Quality Audit | Compute grayscale Structural Similarity (SSIM >= 0.98 visually lossless) between raw .avi and converted .mp4 files |
| 31 | Verify Sync | Re-run inter-camera synchronization preflight on imported trials without re-encoding |
| 32 | Import & Verify Videos | Start parallel video import (or adoption) and synchronization verification |
| 33 | Select All | Unavailable: All eligible trials are already selected. Unavailable in this example. |
| 34 | Save Trial Selection | Save the checked trial subset for later processing |
| 35 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 36 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 37 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 38 | Excluded automatically because synchronization verification failed | Fix the sync issue and verify the trial again before selecting it. Unavailable in this example. |
| 39 | Previous: Rig | Return to Rig |
| 40 | Continue to Label | Proceed to Label |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Import raw recordings**, **Browse**, **Scan** | Choose a source folder. The browser scans trial directories (`GET /api/trials?source_root=...`) and inspects `.txt`, `.csv`, and `.tsv` timing candidates (`GET /api/sync/inspect`), listing camera sidecars (such as `{camera}-relative times.txt`) separately from non-camera logs (such as `encoder_log.txt`) alongside an auto-detected format summary and 3-row parsed preview table. | Click a discovered timing file candidate if multiple exist, verify the previewed columns and frame rate, or open **Customize Separator & Columns** to override. |
| **Synchronization Template / Time Format** | Defaults to **AOL Rig Timestamp File (`{camera}-relative times.txt`)** (`aol_tsv`: Tab-separated 1-based Frame in Column 1, Relative ms in Column 2, and `DD-MM-YYYY;HH:MM:SS.ffff` wall-clock timestamp in Column 3). Also offers **Bonsai Timestamp CSV (`{camera}_timestamps.csv`)**, **Custom Timestamp Table (`.txt` / `.csv` / `.tsv`)**, **Spinnaker / Legacy Relative Times**, and **Externally Synchronized Videos** (which exposes `sync.externally_synchronized: true` required before 3D triangulation when no sidecar files exist). Manual controls support **Auto-detect**, **Tab (`\t`)**, **Comma (`,`)**, **Space / Whitespace**, **Semicolon (`;`)**, and **Custom** separators plus **1-based** **Frame Number Column** (`None` or `Column 1..N`) and **Timestamp Column** (`Column 1..N` or header name), translated automatically to 0-based indices in `config.yml`. | Confirm that the live 3-row preview highlights the intended `[Frame]` and `[Timestamp]` columns before importing. |
| **Encoding & Sync Options** | Set video quality (CRF), keyframe interval, worker count, drift tolerance, dropped-frame repair, and re-import behavior. Timestamp-based repair requires usable timestamp data. | Keep the workspace settings unless the recordings need different values. |
| **Import & Verify Videos** | `POST /api/ingest` launches FFmpeg conversion and scoped preflight. The pipeline saves a conversion ledger and activates the run after the applicable checks and config write succeed. | Read the import result and review the trial table. |
| **Select All** and **Save Trial Selection** | Select eligible trial rows and persist the scope through `POST /api/config/active-run` (updating the inline `Unsaved changes` -> `Selection saved` badge). Failed trials are excluded automatically. | Confirm the selected and verified counts before Label or Track. |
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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Import raw recordings | Transcode raw recordings into a timestamped run_YYYYMMDD_HHMMSS folder and verify multi-camera synchronization |
| 16 | Use existing MP4s | Verify synchronization on existing pre-converted MP4 trials in place without re-encoding |
| 17 | Convert videos only | Transcode recordings into MP4s in a target folder without synchronization checks or workspace changes |
| 18 | Raw Recordings Folder ? | Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth) |
| 19 | Browse | Browse for raw session recordings folder |
| 20 | Scan | Scan the selected folder, count candidate trials, and auto-detect camera timestamp files and format |
| 21 | Synchronization Template / Time Format ? | Choose how inter-camera frame alignment and timestamp files are parsed and validated |
| 22 | Manual Pattern & Columns | Configure manual filename pattern, column separator, and 1-based column numbers |
| 23 | Filename Pattern ? | Timestamp sidecar filename template using {camera} for the camera name (for example, {camera}-relative times.txt or {camera}_timestamps.csv) |
| 24 | Column Separator ? | Choose the column separator character or leave on Auto-detect |
| 25 | Timestamp Column (1-based) ? | Select which 1-based column holds frame timestamps (Column 1 = leftmost column) |
| 26 | Time Unit ? | Physical time unit of numeric values recorded in the timestamp column |
| 27 | Frame Number Column (1-based) ? | Select which 1-based column holds frame numbers, or None to number rows sequentially 1..N |
| 28 | Encoding & Sync Options | Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit |
| 29 | Video Quality (CRF) | H.264 Constant Rate Factor (0 = lossless, 15 = visually lossless default, higher = smaller files) |
| 30 | Keyframe Interval | Keyframe GOP interval (1 = every frame is an I-frame for artifact-free random seeking) |
| 31 | Parallel Workers | Number of concurrent FFmpeg transcoding workers |
| 32 | Drift Tolerance (ms) | Maximum allowed inter-camera timestamp drift in milliseconds before flagging Sync Failed |
| 33 | Repair dropped frames from hardware timestamps | Toggle hardware timestamp dropped-frame repair |
| 34 | Re-import existing videos | Toggle forced video re-import |
| 35 | Run SSIM Quality Audit | Compute grayscale Structural Similarity (SSIM >= 0.98 visually lossless) between raw .avi and converted .mp4 files |
| 36 | Verify Sync | Re-run inter-camera synchronization preflight on imported trials without re-encoding |
| 37 | Import & Verify Videos | Start parallel video import (or adoption) and synchronization verification |
| 38 | Select All | Unavailable: All eligible trials are already selected. Unavailable in this example. |
| 39 | Save Trial Selection | Save the checked trial subset for later processing |
| 40 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 41 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 42 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 43 | Excluded automatically because synchronization verification failed | Fix the sync issue and verify the trial again before selecting it. Unavailable in this example. |
| 44 | Previous: Rig | Return to Rig |
| 45 | Continue to Label | Proceed to Label |

</details>

![Existing MP4 workflow with numbered actions](images/ui_step2_existing_mp4.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Import raw recordings | Transcode raw recordings into a timestamped run_YYYYMMDD_HHMMSS folder and verify multi-camera synchronization |
| 16 | Use existing MP4s | Verify synchronization on existing pre-converted MP4 trials in place without re-encoding |
| 17 | Convert videos only | Transcode recordings into MP4s in a target folder without synchronization checks or workspace changes |
| 18 | Existing MP4 Trials Folder ? | Directory containing pre-converted per-trial MP4 files |
| 19 | Browse | Browse for pre-converted MP4 trials folder |
| 20 | Scan | Scan the selected MP4 folder and auto-detect camera timestamp files and time format |
| 21 | Synchronization Template / Time Format ? | Choose how inter-camera frame alignment and timestamp files are parsed and validated |
| 22 | Manual Pattern & Columns | Configure manual filename pattern, column separator, and 1-based column numbers |
| 23 | Encoding & Sync Options | Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit |
| 24 | Video Quality (CRF) | H.264 Constant Rate Factor (0 = lossless, 15 = visually lossless default, higher = smaller files) |
| 25 | Keyframe Interval | Keyframe GOP interval (1 = every frame is an I-frame for artifact-free random seeking) |
| 26 | Parallel Workers | Number of concurrent FFmpeg transcoding workers |
| 27 | Drift Tolerance (ms) | Maximum allowed inter-camera timestamp drift in milliseconds before flagging Sync Failed |
| 28 | Run SSIM Quality Audit | Compute grayscale Structural Similarity (SSIM >= 0.98 visually lossless) between raw .avi and converted .mp4 files |
| 29 | Re-import existing videos | Toggle forced video re-import |
| 30 | Verify Sync | Re-run inter-camera synchronization preflight on imported trials without re-encoding |
| 31 | Use These MP4s | Start parallel video import (or adoption) and synchronization verification |
| 32 | Select All | Unavailable: All eligible trials are already selected. Unavailable in this example. |
| 33 | Save Trial Selection | Save the checked trial subset for later processing |
| 34 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 35 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 36 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 37 | Excluded automatically because synchronization verification failed | Fix the sync issue and verify the trial again before selecting it. Unavailable in this example. |
| 38 | Previous: Rig | Return to Rig |
| 39 | Continue to Label | Proceed to Label |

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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Convert videos | Return to the conversion form. |
| 15 | Import raw recordings | Transcode raw recordings into a timestamped run_YYYYMMDD_HHMMSS folder and verify multi-camera synchronization |
| 16 | Use existing MP4s | Verify synchronization on existing pre-converted MP4 trials in place without re-encoding |
| 17 | Convert videos only | Transcode recordings into MP4s in a target folder without synchronization checks or workspace changes |
| 18 | Raw Recordings Folder ? | Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth) |
| 19 | Browse | Browse for raw session recordings folder |
| 20 | Scan | Scan the selected folder, count candidate trials, and auto-detect camera timestamp files and format |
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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Import raw recordings | Transcode raw recordings into a timestamped run_YYYYMMDD_HHMMSS folder and verify multi-camera synchronization |
| 16 | Use existing MP4s | Verify synchronization on existing pre-converted MP4 trials in place without re-encoding |
| 17 | Convert videos only | Transcode recordings into MP4s in a target folder without synchronization checks or workspace changes |
| 18 | Raw Recordings Folder ? | Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth) |
| 19 | Browse | Browse for raw session recordings folder |
| 20 | Scan | Scan the selected folder, count candidate trials, and auto-detect camera timestamp files and format |
| 21 | Synchronization Template / Time Format ? | Choose how inter-camera frame alignment and timestamp files are parsed and validated |
| 22 | Manual Pattern & Columns | Configure manual filename pattern, column separator, and 1-based column numbers |
| 23 | Encoding & Sync Options | Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit |
| 24 | Verify Sync | Re-run inter-camera synchronization preflight on imported trials without re-encoding |
| 25 | Import & Verify Videos | Start parallel video import (or adoption) and synchronization verification |
| 26 | Select All | Unavailable: All eligible trials are already selected. Unavailable in this example. |
| 27 | Save Trial Selection | Save the checked trial subset for later processing |
| 28 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 29 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 30 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Include this trial when you save the selection. |
| 31 | Excluded automatically because synchronization verification failed | Fix the sync issue and verify the trial again before selecting it. Unavailable in this example. |
| 32 | Previous: Rig | Return to Rig |
| 33 | Continue to Label | Proceed to Label |
| 34 | Running Prediction & Smoothing — completed | Select a current or recent background job to inspect its output |
| 35 | Auto-scroll | Toggle automatic log scrolling |
| 36 | Clear | Clear visible console text without deleting stored job logs |
| 37 | Stop Job | Terminate the selected running or queued background job Unavailable in this example. |
| 38 | Close | Hide the Console drawer while background jobs continue running |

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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Select All | Unavailable: All eligible training trials are already checked. Unavailable in this example. |
| 17 | Clear | Clear the training trial selection so you can pick a specific subset of trials |
| 18 | Training trial 2026-11-15/reaching_block_A/trial_01 | Include 2026-11-15/reaching_block_A/trial_01 in synchronized frame extraction and Lightning Pose dataset preparation |
| 19 | Training trial 2026-11-15/reaching_block_A/trial_02 | Include 2026-11-15/reaching_block_A/trial_02 in synchronized frame extraction and Lightning Pose dataset preparation |
| 20 | Training trial 2026-11-15/reaching_block_B/trial_03 | Include 2026-11-15/reaching_block_B/trial_03 in synchronized frame extraction and Lightning Pose dataset preparation |
| 21 | Training trial 2026-11-15/reaching_block_B/trial_04_drift | Excluded automatically because synchronization verification failed Unavailable in this example. |
| 22 | Number of Frames ? | Total number of synchronized multi-camera frame sets to extract for manual labeling |
| 23 | Sampling Options | Expand to select K-Means diversity, uniform temporal sampling, or forced re-extraction |
| 24 | Sampling Strategy ? | Choose how candidate frames are sampled across trial timelines |
| 25 | Re-extract existing frames | Toggle forced frame re-extraction |
| 26 | Extract Frames | Sample synchronized frames across all camera views into the Training Datasets & Labels folder |
| 27 | Previous: Ingest | Return to Ingest |
| 28 | Continue to Train | Proceed to Train |

</details>

Use **Training Trials** (`Select All`, `Clear`, or per-trial checkboxes) to choose a specific subset of verified trials to sample training frames from without changing the full set of trials selected for tracking in Step 2 (`Ingest`) and Step 5 (`Track`). **Extract Frames** calls `POST /api/annotator/extract`, persisting the chosen subset under `annotation.labeling_trials` in `config.yml`. Open **Sampling Options** to choose uniform, appearance-diverse, or mixed frame sampling and whether to re-extract. The extractor reads synchronized camera frames from the selected training trials, using virtual camera crops when configured, and opens the unified multi-trial labeling studio.

![Labeling studio with numbered annotation controls](images/ui_step3_label.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Trials | Label all selected training trials in one unified frame stream or focus on an individual trial session |
| 17 | Active frame | Jump directly to any extracted frame across the selected training trials |
| 18 | Camera view filter | Display all synchronized camera views side by side or focus on a single camera |
| 19 | First frame | Jump directly to the first frame in the active labeling queue |
| 20 | Previous frame | Previous frame (Left Arrow or &#91;); steps seamlessly across trials and loops from first frame to last |
| 21 | Next frame | Next frame (Right Arrow or &#93;); steps seamlessly across trials and loops from last frame to first |
| 22 | Last frame | Jump directly to the last frame in the active labeling queue |
| 23 | Undo | Undo last keypoint placement or occlusion (Ctrl+Z) Unavailable in this example. |
| 24 | Save | Save annotations on the current frame to CollectedData CSV (Ctrl+S) |
| 25 | Prepare Training Dataset | Compile all labeled frames across sessions into a Lightning Pose training dataset ready for Step 4 (Train) |
| 26 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 27 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 28 | Occlude | Mark the selected keypoint as occluded (NaN) in the active camera view (Right-click or Delete) |
| 29 | Click Mode ? | Choose whether clicking a landmark advances to the next label, advances to the next frame, or stays on the current label |
| 30 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 31 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 32 | Image Adjustments | Expand to adjust display brightness, contrast, skeleton overlay, or session filter |
| 33 | Brightness | Adjust canvas preview brightness (display only; does not alter stored PNGs) |
| 34 | Contrast | Adjust canvas preview contrast (display only; does not alter stored PNGs) |
| 35 | Session Filter | Show all frames across selected sessions, only frames that still need labeling, or active-learning outlier sessions only |
| 36 | Show skeleton lines | Toggle skeleton edge overlay |
| 37 | Reset Zoom & Pan | Reset zoom and pan across all camera canvases to fit frame bounds |
| 38 | Training Trials 3 / 3 | Expand to choose which trials are included in the unified multi-trial labeling queue and training dataset |
| 39 | Select All | Unavailable: All eligible training trials are already checked. Unavailable in this example. |
| 40 | Clear | Uncheck all trials in the training subset picker |
| 41 | Training trial 2026-11-15/reaching_block_A/trial_01 | Include 2026-11-15/reaching_block_A/trial_01 in the unified labeling queue and Lightning Pose training dataset |
| 42 | Training trial 2026-11-15/reaching_block_A/trial_02 | Include 2026-11-15/reaching_block_A/trial_02 in the unified labeling queue and Lightning Pose training dataset |
| 43 | Training trial 2026-11-15/reaching_block_B/trial_03 | Include 2026-11-15/reaching_block_B/trial_03 in the unified labeling queue and Lightning Pose training dataset |
| 44 | Training trial 2026-11-15/reaching_block_B/trial_04_drift | Excluded automatically because synchronization verification failed Unavailable in this example. |
| 45 | Apply Trial Subset | Save the checked training trial subset to config.yml and refresh the unified multi-trial frame queue |
| 46 | Extract More / Outlier Frames | Expand to sample additional frames or run active-learning outlier extraction from model predictions |
| 47 | Add Frames per Trial | Number of additional synchronized frame sets to append per trial |
| 48 | Add | Extract additional synchronized frames into the current labeling workspace |
| 49 | Sampling | Frame sampling strategy for newly added frames |
| 50 | Confidence &lt; ? | Likelihood threshold below which predicted frames are flagged as low-confidence outliers |
| 51 | Jump (px) > ? | Frame-to-frame pixel displacement threshold above which kinematic jumps are flagged as outliers |
| 52 | Extract Outlier Frames | Scan existing 2D predictions using low-confidence, kinematic-jump, and K-Means diversity criteria to extract outlier frames |
| 53 | Keyboard Shortcuts | Expand to view mouse and keyboard shortcuts for faster multi-camera labeling |
| 54 | Previous: Ingest | Return to Ingest |
| 55 | Continue to Train | Proceed to Train |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Trials** (`All Selected Trials`, `Needs Labeling`, or individual session), frame selector, first (`<<`), previous (`<`), next (`>`), last (`>>`), and **View** menu | Defaults to **All Selected Trials**, concatenating every extracted frame across all checked training trials into one unified, preloaded labeling stream (`GET /api/annotator/session` + cached `GET /api/annotator/image`). When some frames are already labeled, **Needs Labeling** appears directly in **Trials** (and under **Image Adjustments -> Session Filter**) so you can cycle continuously through only the remaining unlabeled frames across all selected trials without switching sessions manually. An inline `Trial: <id>` badge indicates the source trial of the active frame. Use **Left / Right Arrow** (or `[` / `]`) and `<` / `>` to step seamlessly across trial boundaries (looping from the last frame back to the first), `<<` / `>>` to jump to the start or end of the queue, and **View** to switch between **All Cameras** and a single-camera stage. | Confirm the active trial, frame, and camera view before labeling. |
| **Click Mode**, keypoint list, camera canvas, **Occlude** | Choose **Next Label on Click** (default, advances to the next unlabeled landmark in the clicked camera), **Next Frame on Click** (keeps the active landmark locked, auto-saves, and advances to the next frame across all selected trials on every click), or **Stay on Current Label**. Use **Up / Down Arrow** or `1-9` to select landmarks, click to place, or right-click / **Delete** / **Occlude** (`Shift+Occlude` across views) for obscured landmarks. | Review landmarks across cameras or sweep a single landmark across the multi-trial queue. |
| **Undo** (`Ctrl+Z` / `Ctrl+Y`), **Image Adjustments**, **Reset Zoom & Pan** | **Undo** reverts the last placement or occlusion (including stepping back across frame and trial boundaries after **Next Frame on Click** while remaining in **All Selected Trials** mode). **Session Filter** switches between **All Selected Frames**, **Needs Labeling Only**, and **Outlier Sessions Only**. Scroll wheel zooms toward the cursor, and **Middle-mouse drag** or **Shift + Drag** pans the canvas without scrolling the page. | Use **Reset Zoom & Pan** to restore default framing. |
| **Save** or `Ctrl+S` | Atomically writes both `CollectedData_<scorer>.csv` and `CollectedData_<scorer>.h5` (`df_with_missing`) for the active frame's trial session via `POST /api/annotator/frame` for full interoperability with CLI `dlc-label` (Napari). Moving between frames or trials also saves pending edits automatically. | If saving fails, stay on the frame and resolve the write error before continuing. |
| **Training Trials** and **Apply Trial Subset** | Filters which verified trials are included in **All Selected Trials** and in the Step 4 training dataset (`annotation.labeling_trials`), keeping `paths.selected_trials` untouched so Step 5 still tracks all verified trials. If any newly checked trials have no extracted frames yet, **Apply Trial Subset** automatically extracts their initial synchronized frames and concatenates them into **All Selected Trials** in one click. | Label the concatenated frames across the selected training trials. |
| **Add** in Extract More | Adds additional synchronized samples per checked training trial through `POST /api/annotator/extract` while retaining existing labels. | Label the newly appended frames across the unified queue. |
| **Extract Outlier Frames** | Uses the confidence and motion thresholds with `POST /api/annotator/extract-outliers` after pilot 2D predictions exist (disabled automatically until predictions are available). | Filter to outlier or unlabeled frames, correct labels, and save. |
| **Prepare Training Dataset** | Unlocks once at least one frame has landmarks placed and builds Lightning Pose datasets from the checked training trial subset through `POST /api/annotator/build-lp`. Downstream workflow actions across Steps 4–8 likewise remain disabled with tooltip explanations until their required prior artifacts exist (while preserving non-linear entry points such as standalone video conversion, pre-trained tracking, independent camera calibration, and cluster-resident remote jobs). | Go to Train when the job succeeds. |

## Train a model

![Local training with numbered actions](images/ui_step4_train_local.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Change Folders in Rig | Open Step 1 (Rig) to change where trained models or training datasets are stored |
| 17 | This Computer | Train directly on this machine's local GPU |
| 18 | Cluster | Stage training inputs over SSH and submit a detached Slurm or tmux job on a remote GPU server |
| 19 | Multi-View | Joint multi-camera model leveraging cross-view geometric consistency (_mv) |
| 20 | Single-View | Independent 2D network per camera view (_sv) |
| 21 | Ensemble Size (Models) ? | Number of independent random-seed models (1-5) to train for EKS smoothing (3+ recommended) |
| 22 | Advanced Training Options | Expand to configure maximum epochs, ResNet/ViT backbone, input resolution, or individual model slots |
| 23 | Maximum Epochs | Upper bound on training epochs per model slot (early stopping halts sooner if validation plateaus) |
| 24 | Backbone Network | Pretrained Lightning Pose feature extractor (for example, resnet50_animal_ap10k or resnet50) |
| 25 | Image Size (Height x Width) | Resized input frame height in pixels (multiple of 32) |
| 26 | Image width | Resized input frame width in pixels (multiple of 32) |
| 27 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 28 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 29 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 30 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 31 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 32 | Re-train completed models | Toggle forced model retraining |
| 33 | Rebuild LP Dataset | Save modified architecture/image-size settings and regenerate the Lightning Pose training scaffold |
| 34 | Train Pose Model | Start training the pose ensemble and save checkpoints into the Trained Models Folder |
| 35 | Cluster Jobs | View active and completed remote training and tracking jobs |
| 36 | Previous: Label | Return to Label |
| 37 | Continue to Track | Proceed to Track |

</details>

![Cluster training with numbered actions](images/ui_step4_train_hpc.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | reaching_cohort_01 | Open an existing experiment workspace or create a new configuration folder |
| 2 | Tag: cohort1 (Multi-View) | Switch the active recording dataset, model tag namespace, or multi-view/single-view mode |
| 3 | Console | Toggle the live background process log drawer |
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Change Folders in Rig | Open Step 1 (Rig) to change where trained models or training datasets are stored |
| 17 | This Computer | Train directly on this machine's local GPU |
| 18 | Cluster | Stage training inputs over SSH and submit a detached Slurm or tmux job on a remote GPU server |
| 19 | Training target server | Choose the configured SSH GPU server or HPC cluster profile |
| 20 | Connect | Establish or verify the multiplexed SSH session to this server |
| 21 | Manage Servers... | Open Compute Server Profiles to add or edit SSH and Slurm settings |
| 22 | Session persistence mode | Choose how the remote training job stays alive when disconnected |
| 23 | Upload local training inputs | Toggle pre-submission upload of local training dataset |
| 24 | Multi-View | Joint multi-camera model leveraging cross-view geometric consistency (_mv) |
| 25 | Single-View | Independent 2D network per camera view (_sv) |
| 26 | Ensemble Size (Models) ? | Number of independent random-seed models (1-5) to train for EKS smoothing (3+ recommended) |
| 27 | Advanced Training Options | Expand to configure maximum epochs, ResNet/ViT backbone, input resolution, or individual model slots |
| 28 | Maximum Epochs | Upper bound on training epochs per model slot (early stopping halts sooner if validation plateaus) |
| 29 | Backbone Network | Pretrained Lightning Pose feature extractor (for example, resnet50_animal_ap10k or resnet50) |
| 30 | Image Size (Height x Width) | Resized input frame height in pixels (multiple of 32) |
| 31 | Image width | Resized input frame width in pixels (multiple of 32) |
| 32 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 33 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 34 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 35 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 36 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 37 | Re-train completed models | Toggle forced model retraining |
| 38 | Rebuild LP Dataset | Save modified architecture/image-size settings and regenerate the Lightning Pose training scaffold |
| 39 | Submit Detached Training | Start training the pose ensemble and save checkpoints into the Trained Models Folder |
| 40 | Cluster Jobs | View active and completed remote training and tracking jobs |
| 41 | Previous: Label | Return to Label |
| 42 | Continue to Track | Proceed to Track |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **This Computer** or **Cluster** | Choose the local GPU environment or a remote server. On Cluster, select the target and session mode. **Connect** checks SSH and **Manage Servers** opens the server profiles. | Confirm the runtime and whether local training inputs should be uploaded. |
| **Multi-View**, **Single-View**, **Ensemble Size**, and **Advanced Training Options** | Set the view mode and number of Lightning Pose models. Advanced options control epochs, backbone, image size, individual slots, and rerunning completed models. When view mode, backbone, or image dimensions differ from the built dataset, the inline status badge switches to `Rebuild LP dataset needed`. | Review the model tag and dataset status badge before submitting or replacing checkpoints. |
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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Folders | Open Step 1 (Rig) to inspect or separate the Trained Models Folder from the Run Folder |
| 17 | This Computer | Run 2D pose prediction and Kalman smoothing on this machine |
| 18 | Cluster | Run detached batch tracking or quota-aware backlog streaming on a remote SSH/HPC server |
| 19 | Run Individual Sub-steps & Options | Expand to adjust EKS smoothness, target individual model slots, or run a single sub-step |
| 20 | Kalman Smoothness Parameter ? | Temporal smoothing strength passed to Ensemble Kalman Smoother (default 10.0) |
| 21 | Re-run completed sub-steps | Toggle forced re-execution of completed tracking sub-steps |
| 22 | 0 | Target model slot 0 when running the selected training or tracking action. |
| 23 | 1 | Target model slot 1 when running the selected training or tracking action. |
| 24 | 2 | Target model slot 2 when running the selected training or tracking action. |
| 25 | 3 | Target model slot 3 when running the selected training or tracking action. |
| 26 | 4 | Target model slot 4 when running the selected training or tracking action. |
| 27 | Predict | Run 2D keypoint inference only across selected trials |
| 28 | Smooth (EKS) | Run Ensemble Kalman Smoothing only on existing model predictions |
| 29 | Format 2D | Convert smoothed 2D CSVs into Anipose pose-2d H5 files ready for triangulation |
| 30 | Render Labeled Videos | Render 2D keypoint overlay MP4s for visual quality inspection |
| 31 | Track Selected Trials | Run Predict, Smooth (EKS), and Format 2D sequentially across all selected trials |
| 32 | Cluster Jobs | View active and completed remote training and tracking jobs |
| 33 | Previous: Import | Return to Import |
| 34 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Folders | Open Step 1 (Rig) to inspect or separate the Trained Models Folder from the Run Folder |
| 17 | This Computer | Run 2D pose prediction and Kalman smoothing on this machine |
| 18 | Cluster | Run detached batch tracking or quota-aware backlog streaming on a remote SSH/HPC server |
| 19 | One Job | Submit a single detached Slurm or tmux tracking session for the active dataset |
| 20 | Process a Backlog | Automatically stream untracked trials in disk-quota-bounded batches, pull results, and optionally clean remote scratch |
| 21 | Remote tracking server | Choose the compute profile that will run tracking. |
| 22 | Connect | Establish or verify the multiplexed SSH connection to this server |
| 23 | Manage Servers... | Open Compute Server Profiles to add or edit remote SSH/HPC servers |
| 24 | Tracking session persistence mode | Select how the remote tracking session persists when disconnected |
| 25 | Upload local trials and dependencies | Toggle pre-submission upload of local trials and model checkpoints |
| 26 | Predict | Run pose inference for this selection with the active model. |
| 27 | Smooth (EKS) | Smooth predicted 2D coordinates with the Ensemble Kalman Smoother. |
| 28 | Format 2D | Write Anipose-compatible 2D pose files. |
| 29 | Triangulate 3D | Include 3D reconstruction in the remote job after the selected 2D steps. |
| 30 | Force re-run | Toggle forced remote re-execution |
| 31 | Submit Tracking Job | Stage inputs and submit a disconnect-safe remote tracking job |
| 32 | Cluster Jobs | View active and completed remote training and tracking jobs |
| 33 | Previous: Import | Return to Import |
| 34 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

</details>

![Shared Cluster Jobs view with numbered actions](images/ui_cluster_jobs.png)

<details>
<summary>What the numbers mean</summary>

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Refresh Jobs | Query remote SSH and cluster profiles to update job states |
| 2 | Close | Close modal (Esc) |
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
| 1 | Refresh Jobs | Query remote SSH and cluster profiles to update job states |
| 2 | Close | Close modal (Esc) |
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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Folders | Open Step 1 (Rig) to inspect or separate the Trained Models Folder from the Run Folder |
| 17 | This Computer | Run 2D pose prediction and Kalman smoothing on this machine |
| 18 | Cluster | Run detached batch tracking or quota-aware backlog streaming on a remote SSH/HPC server |
| 19 | One Job | Submit a single detached Slurm or tmux tracking session for the active dataset |
| 20 | Process a Backlog | Automatically stream untracked trials in disk-quota-bounded batches, pull results, and optionally clean remote scratch |
| 21 | Backlog target server | Choose the remote HPC profile used to stream untracked trial batches |
| 22 | Connect | Establish or verify the multiplexed SSH session to this server |
| 23 | Manage Servers... | Open Compute Server Profiles to add or edit remote SSH/HPC servers |
| 24 | Batch Policy ? | Choose how untracked trials are partitioned into upload batches |
| 25 | Maximum Trial Upload per Batch (GiB) | Maximum total MP4 size uploaded in a single HPC batch (GiB) |
| 26 | Preview the first batch without connecting | Toggle local dry-run batch preview |
| 27 | Remote Disk Cleanup | Expand to audit and delete remote raw MP4s only after verified 3D trajectories are saved locally |
| 28 | Cleanup workspace | Select the remote batch workspace or server data root to audit for cleanup |
| 29 | 1. Run Cleanup Audit | Step 1: Verify byte-for-byte local 3D trajectory provenance before approving any remote MP4 deletion |
| 30 | 2. Confirm Delete Verified Videos | Step 2: Permanently delete only remote MP4s that passed the cleanup audit |
| 31 | Discard Approval | Cancel the pending cleanup approval without deleting remote files |
| 32 | Allow this backlog to remove remote videos after local 3D verification | Toggle automatic post-verification remote MP4 cleanup |
| 33 | Preview Batch | Inspect which untracked trials and total GiB will be included in the next batch |
| 34 | Start or Resume Backlog | Start or resume automated quota-bounded batch upload, remote tracking, and result download |
| 35 | Cluster Jobs | View active and completed remote training and tracking jobs |
| 36 | Previous: Import | Return to Import |
| 37 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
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
| 26 | Fisheye lens distortion model | Toggle fisheye lens distortion model |
| 27 | Re-calibrate from scratch | Toggle forced re-calibration |
| 28 | Save Board Config Only | Write board parameters to &lt;calibration_root>/config.toml without running calibration yet |
| 29 | Use Saved Calibration | Continue to 3D reconstruction using the existing calibration. |
| 30 | Recalibrate Cameras | Save board configuration and solve camera calibration |
| 31 | Previous: Track | Return to Track |
| 32 | Continue to Triangulate | Proceed to Triangulate |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Checkerboard** or **ChArUco**, geometry fields, and **Lens & Board File Options** | Set the board type, dimensions, and lens settings used by Anipose. Editing board fields flips the inline badge to `Unsaved board edits`; **Save Board Config Only** writes `config.toml` through `POST /api/calibration/config` and confirms `Board saved` with a timestamp. | Double-check measured board dimensions and units before solving. |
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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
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
| 29 | Fisheye lens distortion model | Toggle fisheye lens distortion model |
| 30 | Re-calibrate from scratch | Toggle forced re-calibration |
| 31 | Save Board Config Only | Write board parameters to &lt;calibration_root>/config.toml without running calibration yet |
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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Also generate static 3D trajectory plots | Toggle static 3D trajectory figure generation |
| 17 | Triangulation Options | Expand to adjust minimum 2D keypoint confidence threshold, force re-triangulation, or render static 3D plots only |
| 18 | Confidence Threshold ? | Minimum 2D confidence score &#91;0.0, 1.0&#93; required to include a camera view in 3D triangulation |
| 19 | Run Static Plots Only | Regenerate static 3D orthographic figures from existing 3D CSVs without re-running triangulation |
| 20 | Re-run completed trials | Toggle forced 3D re-triangulation |
| 21 | Reconstruct 3D | Triangulate calibrated 3D world coordinates across all selected trials |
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
| 4 | System | System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs |
| 5 | Start | Return to the workflow chooser |
| 6 | 1. Rig | Step 1 (Rig): Define workspace folder, cameras, keypoints, skeleton, and virtual mirror regions |
| 7 | 2 Ingest | Step 2 (Ingest): Import raw recordings or adopt existing MP4s and verify inter-camera synchronization |
| 8 | 3. Label | Step 3 (Label): Extract synchronized frames, annotate landmarks across views, and build the training dataset |
| 9 | 4. Train | Step 4 (Train): Train a Lightning Pose ensemble locally or submit a detached GPU/HPC job |
| 10 | 5. Track | Step 5 (Track): Predict 2D keypoints, apply Ensemble Kalman Smoothing, and format Anipose 2D poses |
| 11 | 6. Calibrate | Step 6 (Calibrate): Configure checkerboard or ChArUco board geometry and solve multi-camera calibration |
| 12 | 7. Triangulate | Step 7 (Triangulate): Reconstruct calibrated 3D world coordinates and generate orthographic static plots |
| 13 | 8. Export | Step 8 (Export): Export 3D trajectories and camera manifests for avialsync playback and review diagnostics |
| 14 | Change Dataset or Model | Switch active run_YYYYMMDD_HHMMSS dataset batch, model tag, or Multi-View/Single-View tracking mode |
| 15 | Review Trials | Open Step 2 (Ingest) to inspect synchronization status and choose included trials |
| 16 | Copy Export Folder | Copy the tracking_export/ directory path to the clipboard |
| 17 | Export 3D Trajectories | Validate and package current 3D trajectories and camera manifests into tracking_export/ |
| 18 | Diagnostics | Expand to view 3D evaluation figures, conversion ledgers, and SSIM quality audit reports |
| 19 | Run Evaluation Plots | Generate 2D/3D tracking accuracy and smoothing diagnostic figures |
| 20 | 3D Trajectory Static Plots: date-2026-11-15__experiment-reaching__trial-trial_01__camera-3D__tag-cohort1_mv__filter-eks__static.png | Open this figure in the larger preview. |
| 21 | Evaluation Raincloud & Error Plots: SideCam_multiview_error_plot.png | Open this figure in the larger preview. |
| 22 | Repository Evaluation Outputs: FaceCam_singleview_error_plot.png | Open this figure in the larger preview. |
| 23 | Repository Summary Plots: frame_loss_scatter.png | Open this figure in the larger preview. |
| 24 | Sync & Quality Ledgers | Expand to inspect per-file transcoding records and grayscale SSIM scores |
| 25 | Run SSIM Quality Audit | Compute Structural Similarity (SSIM >= 0.98 visually lossless) between raw source files and converted MP4s |
| 26 | Previous: Triangulate | Return to Triangulate |

</details>

| Action | What it does | Next |
| --- | --- | --- |
| **Export 3D Trajectories** | `POST /api/reports/export-avialsync` writes trajectory CSVs and `avialsync_manifest.json` under `tracking_export/` and records a `Last exported at HH:MM:SS` timestamp. | Check the result count and export folder. |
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
| 17 | Apply WSL2 CPU Patch | Unavailable: NVIDIA DALI was not detected in the mapped Lightning Pose environment. Unavailable in this example. |
| 18 | Use Native GPU Reader | Unavailable: NVIDIA DALI was not detected in the mapped Lightning Pose environment. Unavailable in this example. |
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
| 30 | Train | Toggle train in script preview |
| 31 | Predict | Toggle predict in script preview |
| 32 | Smooth (EKS) | Toggle eks in script preview |
| 33 | Format 2D | Toggle eks2anipose in script preview |
| 34 | Triangulate | Toggle triangulate in script preview |
| 35 | Update Script Preview | Regenerate the scheduler batch script preview from the current profile fields |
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
| **Save Profile**, **Test SSH & Cluster**, **Delete** | Creates or edits the profile (updating the inline `Unsaved edits` -> `Profile saved` pill), verifies connectivity, or removes the saved profile using the compute-profile API. | Select the saved profile in Train or Track. Use Cluster Jobs to stop a running job. |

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
