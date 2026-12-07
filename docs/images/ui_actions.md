# Screenshot action key

Match each blue numbered outline to its row below. Numbers restart in each image.
The [browser guide](../07_web_ui_and_hpc_sessions.md) explains the workflow, APIs, outputs, and follow-up steps.

## ui_start

[View screenshot](./ui_start.png)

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

## ui_workspace_modal

[View screenshot](./ui_workspace_modal.png)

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

## ui_folder_browser

[View screenshot](./ui_folder_browser.png)

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Close | Close modal (Esc) |
| 2 | Current Working Directory | Open /opt/behavior-pipeline |
| 3 | Home Directory | Open /home/researcher |
| 4 | Windows C: (/mnt/c) | Open /mnt/c |
| 5 | Enter a directory or file path and press Enter to open it | Set this value or toggle this option. |
| 6 | Open | Open the path typed in the address box |
| 7 | Up | Navigate up to the parent folder |
| 8 | calibration Folder | Open folder /data/reaching_cohort_01/calibration |
| 9 | outputs Folder | Open folder /data/reaching_cohort_01/outputs |
| 10 | projects Folder | Open folder /data/reaching_cohort_01/projects |
| 11 | run_20261115_103000 Folder | Open folder /data/reaching_cohort_01/run_20261115_103000 |
| 12 | config.yml File | Select file /data/reaching_cohort_01/config.yml |
| 13 | Cancel | Cancel folder or file selection |
| 14 | Select Folder | Confirm and use the currently open folder path |

## ui_step1_rig

[View screenshot](./ui_step1_rig.png)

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

## ui_step1_virtual_cameras

[View screenshot](./ui_step1_virtual_cameras.png)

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

## ui_step2_ingest

[View screenshot](./ui_step2_ingest.png)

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
| 34 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 35 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 36 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 37 | Excluded automatically because synchronization verification failed | Set this value or toggle this option. Unavailable in this example. |
| 38 | Previous: Rig | Return to Rig |
| 39 | Continue to Label | Proceed to Label |

## ui_step2_custom_sync

[View screenshot](./ui_step2_custom_sync.png)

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
| 38 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 39 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 40 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 41 | Excluded automatically because synchronization verification failed | Set this value or toggle this option. Unavailable in this example. |
| 42 | Previous: Rig | Return to Rig |
| 43 | Continue to Label | Proceed to Label |

## ui_step2_existing_mp4

[View screenshot](./ui_step2_existing_mp4.png)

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
| 32 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 33 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 34 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 35 | Excluded automatically because synchronization verification failed | Set this value or toggle this option. Unavailable in this example. |
| 36 | Previous: Rig | Return to Rig |
| 37 | Continue to Label | Proceed to Label |

## ui_step2_convert

[View screenshot](./ui_step2_convert.png)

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

## ui_step2_import_result

[View screenshot](./ui_step2_import_result.png)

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
| 27 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 28 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 29 | Check to include this trial in downstream extraction, prediction, and 3D reconstruction | Set this value or toggle this option. |
| 30 | Excluded automatically because synchronization verification failed | Set this value or toggle this option. Unavailable in this example. |
| 31 | Previous: Rig | Return to Rig |
| 32 | Continue to Label | Proceed to Label |

## ui_step3_extract

[View screenshot](./ui_step3_extract.png)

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
| 16 | Number of Frames | Set this value or toggle this option. |
| 17 | Sampling Options | Show or hide these options. |
| 18 | Sampling Strategy | Choose a value for this setting. |
| 19 | Re-extract existing frames | Set this value or toggle this option. |
| 20 | Extract Frames | Sample synchronized frames from the selected trials. |
| 21 | Previous: Ingest | Return to Ingest |
| 22 | Continue to Train | Proceed to Train |

## ui_step3_label

[View screenshot](./ui_step3_label.png)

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
| 16 | Session | Choose a value for this setting. |
| 17 | Active frame | Choose a value for this setting. |
| 18 | Previous frame (&#91;) | Save pending edits and open the previous synchronized frame. |
| 19 | Next frame (&#93;) | Save pending edits and open the next synchronized frame. |
| 20 | Save | Save the current frame to the annotation CSV files. |
| 21 | Prepare Training Dataset | Build Lightning Pose training datasets from the saved labels. |
| 22 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 23 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 24 | Occlude | Mark active keypoint occluded in active view |
| 25 | Image Adjustments | Show or hide these options. |
| 26 | Brightness | Set this value or toggle this option. |
| 27 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 28 | Camera canvas | Click to place a landmark. Right-click to mark it occluded. Scroll to zoom. |
| 29 | Contrast | Set this value or toggle this option. |
| 30 | Session Filter | Choose a value for this setting. |
| 31 | Show skeleton lines | Set this value or toggle this option. |
| 32 | Auto-advance keypoint | Set this value or toggle this option. |
| 33 | Reset Zoom & Pan | Restore the original framing of the camera canvases. |
| 34 | Extract More / Outlier Frames | Show or hide these options. |
| 35 | Add Frames per Trial | Set this value or toggle this option. |
| 36 | Add | Extract additional frames per trial while preserving existing labels. |
| 37 | Sampling | Choose a value for this setting. |
| 38 | Confidence &lt; | Set this value or toggle this option. |
| 39 | Jump (px) > | Set this value or toggle this option. |
| 40 | Extract Outlier Frames | Sample prediction frames that need review based on confidence and motion. |
| 41 | Keyboard Shortcuts | Show or hide these options. |
| 42 | Previous: Ingest | Return to Ingest |
| 43 | Continue to Train | Proceed to Train |

## ui_step4_train_hpc

[View screenshot](./ui_step4_train_hpc.png)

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
| 18 | Training target server | Choose a value for this setting. |
| 19 | Connect | Open SSH or show the terminal login command for interactive authentication. |
| 20 | Manage Servers... | Open server profiles and SSH settings. |
| 21 | Session persistence mode | Choose a value for this setting. |
| 22 | Upload local training inputs | Set this value or toggle this option. |
| 23 | Multi-View | Use a model with cross-camera constraints. |
| 24 | Single-View | Use independent per-camera models. |
| 25 | Ensemble Size (Models) | Set this value or toggle this option. |
| 26 | Advanced Training Options | Show or hide these options. |
| 27 | Maximum Epochs | Set this value or toggle this option. |
| 28 | Backbone Network | Set this value or toggle this option. |
| 29 | Image Size (Height x Width) | Set this value or toggle this option. |
| 30 | cfg-lp-w | Set this value or toggle this option. |
| 31 | 0 | Set this value or toggle this option. |
| 32 | 1 | Set this value or toggle this option. |
| 33 | 2 | Set this value or toggle this option. |
| 34 | 3 | Set this value or toggle this option. |
| 35 | 4 | Set this value or toggle this option. |
| 36 | Re-train completed models | Set this value or toggle this option. |
| 37 | Rebuild LP Dataset | Refresh the Lightning Pose dataset from the current labels. |
| 38 | Submit Detached Training | Stage training inputs as configured and start a durable remote job. |
| 39 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 40 | Previous: Label | Return to Label |
| 41 | Continue to Track | Proceed to Track |

## ui_step4_train_local

[View screenshot](./ui_step4_train_local.png)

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
| 20 | Ensemble Size (Models) | Set this value or toggle this option. |
| 21 | Advanced Training Options | Show or hide these options. |
| 22 | Maximum Epochs | Set this value or toggle this option. |
| 23 | Backbone Network | Set this value or toggle this option. |
| 24 | Image Size (Height x Width) | Set this value or toggle this option. |
| 25 | cfg-lp-w | Set this value or toggle this option. |
| 26 | 0 | Set this value or toggle this option. |
| 27 | 1 | Set this value or toggle this option. |
| 28 | 2 | Set this value or toggle this option. |
| 29 | 3 | Set this value or toggle this option. |
| 30 | 4 | Set this value or toggle this option. |
| 31 | Re-train completed models | Set this value or toggle this option. |
| 32 | Rebuild LP Dataset | Refresh the Lightning Pose dataset from the current labels. |
| 33 | Train Pose Model | Start local Lightning Pose training for the active model. |
| 34 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 35 | Previous: Label | Return to Label |
| 36 | Continue to Track | Proceed to Track |

## ui_step5_track_local

[View screenshot](./ui_step5_track_local.png)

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
| 19 | Kalman Smoothness Parameter | Set this value or toggle this option. |
| 20 | Re-run completed sub-steps | Set this value or toggle this option. |
| 21 | 0 | Set this value or toggle this option. |
| 22 | 1 | Set this value or toggle this option. |
| 23 | 2 | Set this value or toggle this option. |
| 24 | 3 | Set this value or toggle this option. |
| 25 | 4 | Set this value or toggle this option. |
| 26 | Predict | Run pose inference for this selection with the active model. |
| 27 | Smooth (EKS) | Smooth predicted 2D coordinates with the Ensemble Kalman Smoother. |
| 28 | Format 2D | Write Anipose-compatible 2D pose files. |
| 29 | Render Labeled Videos | Render videos with pose predictions overlaid. |
| 30 | Track Selected Trials | Run prediction, smoothing, and 2D formatting in sequence. |
| 31 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 32 | Previous: Import | Return to Import |
| 33 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

## ui_step5_track_sessions

[View screenshot](./ui_step5_track_sessions.png)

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
| 20 | Remote tracking server | Choose a value for this setting. |
| 21 | Connect | Open SSH or show the terminal login command for interactive authentication. |
| 22 | Manage Servers... | Open server profiles and SSH settings. |
| 23 | Tracking session persistence mode | Choose a value for this setting. |
| 24 | Upload local trials and dependencies | Set this value or toggle this option. |
| 25 | Predict | Run pose inference for this selection with the active model. |
| 26 | Smooth (EKS) | Smooth predicted 2D coordinates with the Ensemble Kalman Smoother. |
| 27 | Format 2D | Write Anipose-compatible 2D pose files. |
| 28 | Triangulate 3D | Set this value or toggle this option. |
| 29 | Force re-run | Set this value or toggle this option. |
| 30 | Submit Tracking Job | Stage inputs as configured and queue the selected tracking steps. |
| 31 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 32 | Previous: Import | Return to Import |
| 33 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

## ui_cluster_jobs

[View screenshot](./ui_cluster_jobs.png)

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

## ui_cluster_retry_download

[View screenshot](./ui_cluster_retry_download.png)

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

## ui_remote_logs_modal

[View screenshot](./ui_remote_logs_modal.png)

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Refresh Output | Poll remote job status and fetch the latest log lines over SSH |
| 2 | Close | Close modal (Esc) |
| 3 | Copy Attach Command | Copy SSH command to attach interactively to this remote tmux session |

## ui_step5_quota_loop

[View screenshot](./ui_step5_quota_loop.png)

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
| 20 | Backlog target server | Choose a value for this setting. |
| 21 | Connect | Open SSH or show the terminal login command for interactive authentication. |
| 22 | Manage Servers... | Open server profiles and SSH settings. |
| 23 | Batch Policy | Choose a value for this setting. |
| 24 | Maximum Trial Upload per Batch (GiB) | Set this value or toggle this option. |
| 25 | Preview the first batch without connecting | Set this value or toggle this option. |
| 26 | Remote Disk Cleanup | Show or hide these options. |
| 27 | Cleanup workspace | Choose a value for this setting. |
| 28 | 1. Run Cleanup Audit | Preview eligible remote videos and their reclaimable size. This records an approval. |
| 29 | 2. Confirm Delete Verified Videos | Apply the recorded approval after rechecking the file set and 3D results. |
| 30 | Discard Approval | Remove the saved cleanup approval. |
| 31 | Allow this backlog to remove remote videos after local 3D verification | Set this value or toggle this option. |
| 32 | Preview Batch | Estimate the first batch from local recordings, sizes, and the chosen policy. |
| 33 | Start or Resume Backlog | Start processing or use a matching dataset, model, and server checkpoint. |
| 34 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 35 | Previous: Import | Return to Import |
| 36 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |

## ui_step6_calibrate

[View screenshot](./ui_step6_calibrate.png)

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

## ui_step6_charuco

[View screenshot](./ui_step6_charuco.png)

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
| 23 | Number of distinct markers in the ArUco dictionary (e.g., 50, 100, 250, 1000) | Set this value or toggle this option. |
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

## ui_step7_triangulate

[View screenshot](./ui_step7_triangulate.png)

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
| 16 | Also generate static 3D trajectory plots | Set this value or toggle this option. |
| 17 | Triangulation Options | Show or hide these options. |
| 18 | Confidence Threshold | Set this value or toggle this option. |
| 19 | Run Static Plots Only | Generate plots from already reconstructed coordinates. |
| 20 | Re-run completed trials | Set this value or toggle this option. |
| 21 | Reconstruct 3D | Triangulate selected trials using formatted 2D poses and camera calibration. |
| 22 | Previous: Calibrate | Return to Calibrate |
| 23 | Continue to Export | Proceed to Export |

## ui_step8_export

[View screenshot](./ui_step8_export.png)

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

## ui_figure_preview

[View screenshot](./ui_figure_preview.png)

| No. | Control | Detail |
| --- | --- | --- |
| 1 | Close | Close figure preview (Esc) |

## ui_system_envs

[View screenshot](./ui_system_envs.png)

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

## ui_system_remote_envs

[View screenshot](./ui_system_remote_envs.png)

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

## ui_hpc_server_modal

[View screenshot](./ui_hpc_server_modal.png)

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

## ui_console_drawer

[View screenshot](./ui_console_drawer.png)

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
| 19 | Kalman Smoothness Parameter | Set this value or toggle this option. |
| 20 | Re-run completed sub-steps | Set this value or toggle this option. |
| 21 | 0 | Set this value or toggle this option. |
| 22 | 1 | Set this value or toggle this option. |
| 23 | 2 | Set this value or toggle this option. |
| 24 | 3 | Set this value or toggle this option. |
| 25 | 4 | Set this value or toggle this option. |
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

## ui_run_context

[View screenshot](./ui_run_context.png)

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
| 19 | Kalman Smoothness Parameter | Set this value or toggle this option. |
| 20 | Re-run completed sub-steps | Set this value or toggle this option. |
| 21 | 0 | Set this value or toggle this option. |
| 22 | 1 | Set this value or toggle this option. |
| 23 | 2 | Set this value or toggle this option. |
| 24 | 3 | Set this value or toggle this option. |
| 25 | 4 | Set this value or toggle this option. |
| 26 | Predict | Run pose inference for this selection with the active model. |
| 27 | Smooth (EKS) | Smooth predicted 2D coordinates with the Ensemble Kalman Smoother. |
| 28 | Format 2D | Write Anipose-compatible 2D pose files. |
| 29 | Render Labeled Videos | Render videos with pose predictions overlaid. |
| 30 | Track Selected Trials | Run prediction, smoothing, and 2D formatting in sequence. |
| 31 | Cluster Jobs | Open the workspace’s remote jobs and backlog history. |
| 32 | Previous: Import | Return to Import |
| 33 | Continue to Reconstruct 3D | Proceed to Reconstruct 3D |
