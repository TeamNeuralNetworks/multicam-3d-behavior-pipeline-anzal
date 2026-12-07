# Browser UI guide

Use this guide to operate Behavior Pipeline in a browser and find out what each action changes. Every screenshot uses example data. Match a blue numbered rectangle to its entry in the [screenshot action key](images/ui_actions.md). Numbers restart in each image. Tables below explain the actions, their effects, and what to do next. Examples of remote jobs and 2FA are simulated.

## Launch and choose a workflow

Run the UI from the environment that should execute local jobs.

```bash
conda activate behavior-pipeline
behavior-pipeline ui --host 127.0.0.1 --port 8765 --open-browser
```

Pass `--config /path/to/experiment/config.yml` to open an existing workspace. On Windows, launch inside WSL for local jobs that use WSL Conda environments. A UI running natively uses Windows for local jobs and the default WSL distribution for remote SSH and rsync. Install SSH and rsync in that distribution and use a mounted Windows drive for transfers.

![Start screen with numbered workflow buttons](images/ui_start.png)

[Numbered controls](images/ui_actions.md#ui_start)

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

[Numbered controls](images/ui_actions.md#ui_workspace_modal)

| Action | What it does | Next |
| --- | --- | --- |
| **Open Workspace** in the header | Opens recent workspaces and the folder or configuration picker. | Pick a recent entry or use Browse. |
| **Recent Workspaces** | Switches directly to the chosen workspace through `POST /api/projects/open`. | Confirm the dataset and model shown in the run context. |
| **Browse**, **Open**, **Up**, and the directory shortcuts | Browses the filesystem on the machine hosting the UI using `GET /api/fs/browse`. Use Open or Enter for typed paths and Up for the parent. Select a directory or click a file where the picker supports files. | Click **Select Folder** or **Select File** to fill the original field. |
| **Create a new project configuration automatically** | Allows Open Workspace to create a starter `config.yml` in the chosen folder. An optional project name labels the workspace. | Open the workspace and save its rig settings. |
| **Open Workspace** in the dialog | Opens the selected config or creates it when allowed, then registers the workspace in the recent list. | Go to Rig, Ingest, or Track as appropriate. |
| **Cancel** or **×** | Dismisses the picker or dialog. | Continue in the current workspace. |

![Folder browser with numbered actions](images/ui_folder_browser.png)

[Numbered controls](images/ui_actions.md#ui_folder_browser)

![Run context with numbered dataset and model controls](images/ui_run_context.png)

[Numbered controls](images/ui_actions.md#ui_run_context)

The **Tag** button and **Change Dataset or Model** open the same settings. **Recording Dataset** selects a registered run or the base working folder. **Model Tag** selects the namespace for checkpoints and derived outputs. **Tracking Mode** selects independent per-camera models or a multiview model. The pipeline appends `_sv` or `_mv` to the effective tag.

**Apply** saves through `PUT /api/config`. Changing datasets clears the previous dataset’s explicit trial selection. Use **Review Trials** to inspect and save the desired selection in the new dataset. Use the stage’s run button to start processing.

## Console and job controls

![Console and live job banner with numbered controls](images/ui_console_drawer.png)

[Numbered controls](images/ui_actions.md#ui_console_drawer)

| Action | What it does | Next |
| --- | --- | --- |
| **Console** or **View Logs** | Opens the process drawer. The job selector loads stored output through `GET /api/jobs/{job_id}/logs` and the live stream appends new lines. | Pick the affected job and read its first error or final summary. |
| **Auto-scroll**, **Clear**, **Close** | Follows new lines, clears the visible text, or hides the drawer. Stored logs remain available. | Reopen the drawer to check on a running job. |
| **Stop** or **Stop Job** | Requests cancellation of the current or selected job through `POST /api/jobs/{job_id}/cancel`. | Wait for the final status and inspect the saved output before retrying. Use Cluster Jobs to stop a detached job. |

## Rig and virtual cameras

![Rig configuration with numbered actions](images/ui_step1_rig.png)

[Numbered controls](images/ui_actions.md#ui_step1_rig)

| Action | What it does | Next |
| --- | --- | --- |
| **Browse**, camera and keypoint **Add**, and chip **×** | Set the working folder, add the case-sensitive camera/keypoint names, or remove entries from the draft. **Reference Camera** sets the sync anchor. | Check the video names and landmark list before saving. |
| **Skeleton Connections** and **Connect Landmarks** | Add pairs used for drawing the skeleton in the labeler and diagnostic plots. Remove a pair with its **×**. | Save the rig to apply the draft. |
| **Custom Folder Overrides** | Set the raw recordings, training projects, calibration, or annotator name. | The raw folder becomes the default in Ingest. |
| **Save Rig Configuration** | Creates or opens the workspace if needed, then saves cameras, landmarks, folders, and skeleton through `PUT /api/config`. | Go to Ingest or define virtual views first. |

![Virtual camera crop editor with numbered actions](images/ui_step1_virtual_cameras.png)

[Numbered controls](images/ui_actions.md#ui_step1_virtual_cameras)

| Action | What it does | Next |
| --- | --- | --- |
| **Split a camera into virtual or mirror views** | Shows the crop editor using the current rig draft. | Select a sample trial and camera, or open **Load Custom Video File** and **Browse** for a sample. |
| **Load Frame** | Decodes a frame through `GET /api/video/info` and `GET /api/video/frame`. | Draw a rectangle on the canvas or enter exact pixel bounds. |
| Virtual View **Add**, **Remove**, and view selector | Create, remove, or select a derived view in the editor. Set the physical source camera and flip controls for mirrors. | Click **Preview** to check the crop and orientation in the browser. |
| **Save Virtual Views** | Saves crop bounds, source cameras, and flips through `POST /api/virtual-cameras/save`. Downstream frame extraction, pose formatting, and calibration use these settings. | Verify camera names and start Ingest. |

## Ingest and verify

![Raw import form and trial selection with numbered actions](images/ui_step2_ingest.png)

[Numbered controls](images/ui_actions.md#ui_step2_ingest)

| Action | What it does | Next |
| --- | --- | --- |
| **Import raw recordings**, **Browse**, **Scan** | Choose a source folder. The browser scans when a folder is selected or the path is committed, using `GET /api/trials?source_root=...`. Scan repeats the discovery. | Check the candidate trial count and choose a synchronization method. |
| **Synchronization Method** | **Bonsai Timestamp File** reads per-camera sidecars. **Custom CSV / TSV** uses the configured filename pattern, separator, column, and time unit. **Video Frame Count Only** compares video lengths. | Confirm the recording format before importing. Frame-count checks cannot establish timestamp drift. |
| **Encoding & Sync Options** | Set video quality (CRF), keyframe interval, worker count, drift tolerance, dropped-frame repair, and re-import behavior. Timestamp-based repair requires usable timestamp data. | Keep the workspace settings unless the recordings need different values. |
| **Import & Verify Videos** | `POST /api/ingest` launches FFmpeg conversion and scoped preflight. The pipeline saves a conversion ledger and activates the run after the applicable checks and config write succeed. | Read the import result and review the trial table. |
| **Select All** and **Save Trial Selection** | Select eligible trial rows and persist the scope through `POST /api/config/active-run`. Failed trials are excluded automatically. | Confirm the selected and verified counts before Label or Track. |
| **Verify Sync** | Re-runs preflight through `POST /api/pipeline/run` against the active selection without re-encoding. | Inspect **Sync Status** and review a failed trial’s reason before trying again. |
| **Run SSIM Quality Audit** | Compares supported source and converted recordings, then writes an SSIM report. | Open Export → Diagnostics to review the report. |

![Custom timestamp table controls with numbered fields](images/ui_step2_custom_sync.png)

[Numbered controls](images/ui_actions.md#ui_step2_custom_sync)

![Existing MP4 workflow with numbered actions](images/ui_step2_existing_mp4.png)

[Numbered controls](images/ui_actions.md#ui_step2_existing_mp4)

**Use existing MP4s** browses for already-converted trial folders. **Use These MP4s** runs `adopt` and `preflight` via `POST /api/pipeline/run-sequence`. After success the browser registers and selects that folder. Existing MP4s are used in place. If adoption fails, the current dataset stays selected. Correct the reported issue, then try again or verify the folder already open in the workspace.

![Standalone conversion form with numbered actions](images/ui_step2_convert.png)

[Numbered controls](images/ui_actions.md#ui_step2_convert)

**Convert videos only** and **Convert Videos** send `convert_only` to `POST /api/ingest`. Choose the destination explicitly. The job writes MP4s to a run folder there and saves conversion records. Next, copy the output folder from the result card or use the completed MP4s in a workspace.

![Partial import result showing the saved folder and follow-up actions](images/ui_step2_import_result.png)

[Numbered controls](images/ui_actions.md#ui_step2_import_result)

**Copy Output Path** copies the saved folder. **View Job Log** selects the corresponding job in Console. Expand **Import details** for conversion, verification, conversion record, and activation outcomes. If videos were saved and verified but activation failed, keep the output folder, resolve the config write issue, then use **Use existing MP4s** to verify and register the saved folder. This is a new adoption and verification step. A separate activation-only retry is unavailable. **Continue to Tracking** appears when the active dataset matches the successful import and has a usable model and trial selection.

## Label frames and prepare training data

![Frame extraction with numbered sampling options](images/ui_step3_extract.png)

[Numbered controls](images/ui_actions.md#ui_step3_extract)

**Extract Frames** calls `POST /api/annotator/extract`. Open **Sampling Options** to choose uniform, appearance-diverse, or mixed frame sampling and whether to re-extract. The extractor reads synchronized camera frames from the selected trials, using virtual camera crops when configured. Wait for the studio to show the extracted sessions.

![Labeling studio with numbered annotation controls](images/ui_step3_label.png)

[Numbered controls](images/ui_actions.md#ui_step3_label)

| Action | What it does | Next |
| --- | --- | --- |
| **Session**, frame selector, previous and next frame | Reads the chosen frame and image via `GET /api/annotator/frame` and `GET /api/annotator/image`. Use `[` or `]` to move between frames. | Confirm the frame and camera view before labeling. |
| Keypoint list, camera canvas, **Occlude** | Select a point, click the canvas to place it, or right-click or use Occlude for an obscured view. Shift+Occlude applies across views. | Review the same landmark in the other cameras. |
| **Image Adjustments**, **Reset Zoom & Pan** | Changes the browser preview, session filter, skeleton display, or auto-advance. Scroll to zoom and Shift-drag to pan. | Use Reset to return to the original framing. |
| **Save** or Ctrl+S | Writes labels through `POST /api/annotator/frame` into `CollectedData_<scorer>.csv`. Moving between frames or sessions also saves pending edits. | If saving fails, stay on the frame and resolve the write error before continuing. |
| **Add** in Extract More | Adds synchronized samples per trial through `POST /api/annotator/extract` while retaining existing labels. | Label the new frames. |
| **Extract Outlier Frames** | Uses the confidence and motion thresholds with `POST /api/annotator/extract-outliers` after pilot predictions are available. | Filter to outlier sessions, correct labels, and save. |
| **Prepare Training Dataset** | Builds Lightning Pose datasets from saved labels through `POST /api/annotator/build-lp`. | Go to Train when the job succeeds. |

## Train a model

![Local training with numbered actions](images/ui_step4_train_local.png)

[Numbered controls](images/ui_actions.md#ui_step4_train_local)

![Cluster training with numbered actions](images/ui_step4_train_hpc.png)

[Numbered controls](images/ui_actions.md#ui_step4_train_hpc)

| Action | What it does | Next |
| --- | --- | --- |
| **This Computer** or **Cluster** | Choose the local GPU environment or a remote server. On Cluster, select the target and session mode. **Connect** checks SSH and **Manage Servers** opens the server profiles. | Confirm the runtime and whether local training inputs should be uploaded. |
| **Multi-View**, **Single-View**, **Ensemble Size**, and **Advanced Training Options** | Set the view mode and number of Lightning Pose models. Advanced options control epochs, backbone, image size, individual slots, and rerunning completed models. | Review the model tag before submitting or replacing checkpoints. |
| **Rebuild LP Dataset** | Rebuilds the datasets from the current labels before training. | Confirm it completed and then launch training. |
| **Train Pose Model** | Saves the training settings and starts local training through `POST /api/pipeline/run`. | Watch Console and the Training Convergence plot, which reads `metrics.csv`. |
| **Submit Detached Training** | Saves settings and calls `POST /api/compute/sessions/launch`. The selected profile stages the configured inputs and starts the remote scheduler or detached session. | Check **Cluster Jobs**, then download results when the job finishes. |

## Track and manage cluster jobs

![Local tracking and sub-step actions with numbered controls](images/ui_step5_track_local.png)

[Numbered controls](images/ui_actions.md#ui_step5_track_local)

| Action | What it does | Next |
| --- | --- | --- |
| **This Computer → Track Selected Trials** | Runs `predict`, `eks`, and `eks2anipose` through `POST /api/pipeline/run-sequence`. This produces predictions, smoothed coordinates, and Anipose-compatible 2D files. | When 2D output is ready, go to Reconstruct 3D. |
| **Run Individual Sub-steps & Options** | Set Kalman smoothness, select model slots, or rerun completed work. **Predict**, **Smooth (EKS)**, **Format 2D**, and **Render Labeled Videos** start the corresponding individual jobs through `POST /api/pipeline/run`. | Review the resulting files and run only the remaining stages. |
| **Cluster → One Job → Submit Tracking Job** | Select the server, choose which steps to run, and optionally upload local trials and dependencies. `POST /api/compute/sessions/launch` records the durable job and its result destination. | Open Cluster Jobs to monitor or download. |

![Single cluster tracking job form with numbered actions](images/ui_step5_track_sessions.png)

[Numbered controls](images/ui_actions.md#ui_step5_track_sessions)

![Shared Cluster Jobs view with numbered actions](images/ui_cluster_jobs.png)

[Numbered controls](images/ui_actions.md#ui_cluster_jobs)

| Action | What it does | Next |
| --- | --- | --- |
| **Cluster Jobs** in Train or Track | Lists recorded remote sessions and recent backlogs for the current workspace. | Choose the relevant job. |
| **Refresh Jobs** | Queries the server through `GET /api/compute/sessions?refresh=true`. | If authentication expired, reconnect from the server profile and refresh again. |
| **Logs**, **Refresh Output**, **Copy Attach Command** | Reads the selected job’s status and recent log lines. The attach control copies a terminal command for a supported tmux session. | Review the failure details or wait for completion. |
| **Download Results** or **Retry Download** | `POST /api/compute/sessions/{id}/pull` transfers results for that recorded job into its saved local destination. A failed transfer can be retried from the same row. | Confirm the local results before reconstruction, export, or cleanup. |
| **Reuse Settings** | Loads the recorded server and batch policy into the backlog form for review. | Check the current dataset and model before clicking Start or Resume Backlog. It uses a matching checkpoint when one exists. |
| **Stop** | Requests cancellation of the selected remote session or backlog. | Refresh to confirm the final status before selecting another action. |

![Remote log viewer and attach command with numbered actions](images/ui_remote_logs_modal.png)

[Numbered controls](images/ui_actions.md#ui_remote_logs_modal)

![Completed cluster job with a numbered Retry Download button after an expired connection](images/ui_cluster_retry_download.png)

[Numbered controls](images/ui_actions.md#ui_cluster_retry_download)

Detached scheduler and tmux jobs continue when you close the browser. If the local backlog coordinator stops, open the same workspace and choose the same server and model. The coordinator uses its checkpoint under `.bp_runs/` to resume the appropriate stage. Live institutional 2FA and quota checks still need an authenticated session on the target cluster.

### Backlog and remote cleanup

![Backlog and cleanup audit with numbered actions](images/ui_step5_quota_loop.png)

[Numbered controls](images/ui_actions.md#ui_step5_quota_loop)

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

[Numbered controls](images/ui_actions.md#ui_step6_calibrate)

| Action | What it does | Next |
| --- | --- | --- |
| **Checkerboard** or **ChArUco**, geometry fields, and **Lens & Board File Options** | Set the board type, dimensions, and lens settings used by Anipose. **Save Board Config Only** writes `config.toml` through `POST /api/calibration/config`. | Double-check measured board dimensions and units before solving. |
| **Import Raw Calibration Videos**, **Browse**, and **Import Videos** | Sends recordings and the configured calibration destination to `POST /api/ingest`. A video re-import preserves board settings. | Confirm the calibration video folder, then solve. |
| **Calibrate Cameras** or **Recalibrate Cameras** | Saves board settings and queues Anipose calibration through `POST /api/pipeline/run`. A successful solve publishes `calibration.toml`. | If a solve fails, inspect the job log and use the previously saved calibration if appropriate. |
| **Use Saved Calibration** | Opens the 3D stage with the calibration already configured for the workspace. | Confirm 2D poses exist for the selected trials. |

![ChArUco calibration settings with numbered marker and dictionary fields](images/ui_step6_charuco.png)

[Numbered controls](images/ui_actions.md#ui_step6_charuco)

![3D reconstruction and plot options with numbered actions](images/ui_step7_triangulate.png)

[Numbered controls](images/ui_actions.md#ui_step7_triangulate)

**Calibrate Cameras** and **Go to Tracking** are navigation links shown when a prerequisite is missing. **Reconstruct 3D** uses saved calibration and formatted 2D poses. **Confidence Threshold** and **Re-run completed trials** affect the selected reconstruction. **Also generate static 3D trajectory plots** queues plot generation after triangulation. **Run Static Plots Only** reads existing reconstructions. The job stages and publishes validated 3D CSVs and their provenance per trial. After completion, review the result count and changed-input or unknown-freshness indicators before exporting.

## Review and export

![Export results and diagnostics with numbered controls](images/ui_step8_export.png)

[Numbered controls](images/ui_actions.md#ui_step8_export)

| Action | What it does | Next |
| --- | --- | --- |
| **Export 3D Trajectories** | `POST /api/reports/export-avialsync` writes trajectory CSVs and `avialsync_manifest.json` under `tracking_export/`. | Check the result count and export folder. |
| **Copy Export Folder** | Copies the local folder path. | Open the bundle in avialsync separately. [avialsync user documentation](https://avialsync.readthedocs.io/en/stable/index.html) |
| **Diagnostics**, figure tile, and **Close** | Loads reports with `GET /api/reports/summary` and serves plot images through `GET /api/reports/image`. Clicking a tile opens the selected image. | Close the preview to return to the reports. |
| **Run Evaluation Plots**, **Sync & Quality Ledgers**, **Run SSIM Quality Audit** | Runs the requested diagnostic job or shows saved conversion and image quality records. | Inspect the ledger for the affected trial before rerunning work. |

![Expanded figure with numbered close action](images/ui_figure_preview.png)

[Numbered controls](images/ui_actions.md#ui_figure_preview)

## System and server setup

![Local and WSL environment settings with numbered actions](images/ui_system_envs.png)

[Numbered controls](images/ui_actions.md#ui_system_envs)

| Action | What it does | Next |
| --- | --- | --- |
| **System**, **This Machine (Local / WSL)**, **Refresh Status** | Reads Conda, FFmpeg, GPU, and environment diagnostics through `GET /api/environments`. | Select the correct runtime for each pipeline role. |
| **Save Mapping** or **Provision** | Saves the selected Python interpreter through `POST /api/environments/map` or queues installation through `POST /api/environments/provision`. | After provisioning, check Console and refresh the System view. DeepLabCut is optional for browser labeling. |
| **Apply WSL2 CPU Patch** or **Use Native GPU Reader** | `POST /api/environments/dali` switches the DALI video reader implementation for the mapped Lightning Pose environment. | Refresh status and use the matching setting for the execution host. |

![Remote environment roles with numbered actions](images/ui_system_remote_envs.png)

[Numbered controls](images/ui_actions.md#ui_system_remote_envs)

**Remote Server / HPC** switches the System view to a connected profile. **Scan Remote Environments** queries Conda, SSH, tmux, and GPU readiness through the profile environment endpoint. **Save Remote Mapping** writes the role’s interpreter path to the remote mapping file. If SSH needs interactive authentication, use **Open SSH / 2FA Login** or **Manage Servers** and then scan again.

![Compute server profile and SSH controls with numbered actions](images/ui_hpc_server_modal.png)

[Numbered controls](images/ui_actions.md#ui_hpc_server_modal)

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

The generator starts a temporary local workspace and browser session. It captures the actual UI using synthetic data, outlines the controls visible in each example, and writes the matching Markdown key. A full capture updates all examples together. The `--only` option is intended for spot checks in a separate output directory. [Screenshot generator](../scripts/generate_ui_screenshots.py)
