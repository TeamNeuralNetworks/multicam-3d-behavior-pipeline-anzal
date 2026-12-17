import {
  activeWorkspaceJob,
  apiGet,
  apiPost,
  apiPut,
  escapeHtml,
  focusJobInTerminal,
  formatActionTimestamp,
  getWorkspaceConfig,
  openFolderBrowser,
  refreshPipelineStatus,
  registerGateSync,
  reloadWorkspace,
  renderStepFooter,
  runButtonAction,
  setButtonGate,
  setInlineSaveBadge,
  setWideStudio,
  showToast,
  state,
  updateStepperAndProgress,
  waitForJob,
} from "./app.js";
import { mountCropDrawer, syncCropDrawerCameras, syncCropDrawerFromConfig } from "./crop_drawer.js";

let localCameras = [];
let localBodyparts = [];
let localSkeleton = [];
let rigConfigPath = null;
let rigDirty = false;
let lastRigSavedAt = null;
let lastRigSavedConfigPath = null;
let lastCalibBoardSavedAt = null;
let lastCalibBoardConfigPath = null;
let ingestMode = "ingest";
let folderPreviewId = 0;
let syncInspectId = 0;
let syncInspectData = null;
let manualSyncExpanded = false;
let calibBoardType = "checkerboard"; // "checkerboard" | "charuco"

function setRigDirty(dirty) {
  rigDirty = Boolean(dirty);
  const caption = document.getElementById("rig-save-caption");
  if (rigDirty) {
    setInlineSaveBadge("rig-save-status", "dirty", "Unsaved changes");
    if (caption) {
      caption.textContent = "Unsaved rig changes — click Save Rig Configuration to update config.yml.";
    }
    return;
  }
  if (state.activeConfigPath) {
    setInlineSaveBadge("rig-save-status", "saved", "Saved");
    if (caption) {
      caption.textContent =
        lastRigSavedAt && lastRigSavedConfigPath === state.activeConfigPath
          ? `Saved to config.yml at ${lastRigSavedAt}.`
          : "All rig folders, cameras, and keypoints are saved in config.yml.";
    }
  } else {
    setInlineSaveBadge("rig-save-status", "neutral", "Not saved yet");
    if (caption) {
      caption.textContent = "Saves workspace folders, separate model location, cameras, and keypoints to config.yml.";
    }
  }
}

function splitMultiTokens(raw) {
  return String(raw || "")
    .split(/[,;\r\n]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

export function initRigWizard() {
  mountStep1Rig();
  mountStep2Ingest();
  mountStep6Calibrate();
  populateSyncColumnPickers([], false);
  bindRigWizardEvents();
  populateSkeletonLandmarks();
  renderSkeleton();
  syncCropDrawerCameras(localCameras);
  syncStandaloneIngestControls();
  renderResolvedFolderLayout();
  registerGateSync(syncRigIngestCalibGates);
  syncRigIngestCalibGates();
}

function mountStep1Rig() {
  const mount = document.getElementById("step-setup-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <div class="step-eyebrow">Step 1 of 8</div>
        <h1 id="heading-step-setup">Configure Camera Rig &amp; Keypoints</h1>
        <p class="step-subtitle">Define your workspace and storage folders, synchronized camera views, and anatomical landmarks tracked across every view.</p>
      </div>
    </div>

    <div class="hig-card" id="rig-config-card">
      <div class="form-field">
        <label for="cfg-analysis-root">
          Workspace / Base Run Folder
          <span class="help-tip" tabindex="0" data-tip="Home directory for this experiment's config.yml and default base folder where imported batches are created as run_YYYYMMDD_HHMMSS subfolders. Switch between imported run folders anytime from the top Tag / Dataset pill.">?</span>
        </label>
        <div class="input-action-row">
          <input id="cfg-analysis-root" type="text" placeholder="/path/to/experiment_workspace" title="Root workspace directory storing config.yml, imported run_YYYYMMDD_HHMMSS trial folders, and exported 3D trajectories" />
          <button class="btn btn-secondary" data-browse-target="cfg-analysis-root" type="button" title="Browse for the workspace working folder">Browse</button>
        </div>
        <p id="rig-working-folder-hint" class="field-hint">Home folder for <code>config.yml</code> and new <code>run_YYYYMMDD_HHMMSS</code> imports. The top Tag / Dataset pill selects which imported run is active.</p>
      </div>

      <div class="form-grid-2" style="align-items: start;">
        <div class="form-field">
          <label for="rig-new-camera">
            Cameras
            <span class="help-tip" tabindex="0" data-tip="Enter camera view names matching your recording filenames (e.g. FaceCam, FrontCam, SideCam). Separate multiple names with commas, semicolons, or paste a list.">?</span>
          </label>
          <div id="rig-cameras-chips" class="chip-list"></div>
          <div class="input-action-row">
            <input id="rig-new-camera" type="text" placeholder="Add camera(s), comma-separated (e.g. FaceCam, FrontCam, SideCam)" title="Type one or more camera identifiers (comma-separated or pasted) matching your recording filenames and press Enter or click Add" />
            <button id="btn-rig-add-camera" class="btn btn-secondary btn-sm" type="button" title="Add camera view identifier(s) to the rig configuration">Add</button>
          </div>
          <p class="field-hint">Match camera names in recording filenames. Comma-separated lists and pasted items split automatically.</p>
        </div>

        <div class="form-field">
          <label for="cfg-ref-camera">
            Reference Camera
            <span class="help-tip" tabindex="0" data-tip="Primary physical camera whose timestamp timeline anchors inter-camera drift checks (<= 2.0 ms) and synchronized frame extraction.">?</span>
          </label>
          <select id="cfg-ref-camera" title="Primary camera whose timestamps anchor multi-camera synchronization and synchronized frame sampling"></select>
          <p class="field-hint">Master camera used as the temporal synchronization anchor across views.</p>
        </div>
      </div>

      <div class="form-field">
        <label for="rig-new-bodypart">
          Keypoints
          <span class="help-tip" tabindex="0" data-tip="Case-sensitive anatomical landmark names shared identically across every camera view. Enter or paste multiple landmarks separated by commas or semicolons.">?</span>
        </label>
        <div id="rig-bodyparts-chips" class="chip-list"></div>
        <div class="input-action-row">
          <input id="rig-new-bodypart" type="text" placeholder="Add landmark(s), comma-separated (e.g. head_bar, left_paw, right_paw)" title="Type one or more anatomical landmark names (comma-separated or pasted, case-sensitive) and press Enter or click Add" />
          <button id="btn-rig-add-bodypart" class="btn btn-secondary btn-sm" type="button" title="Add anatomical landmark(s) to the canonical keypoint list">Add</button>
        </div>
        <p class="field-hint">Case-sensitive landmark names shared across all views. Comma-separated lists split automatically.</p>
      </div>

      <div class="switch-row" style="margin-top: 18px;">
        <div>
          <div class="switch-row-title">
            Split a camera into virtual or mirror views
            <span class="help-tip" tabindex="0" data-tip="Use when one physical camera captures both a direct view and a reflected mirror view in the same frame (e.g. SideCam + MirrorSideCam).">?</span>
          </div>
          <div class="switch-row-desc">Enable when one physical sensor records both a direct view and a reflected mirror view.</div>
        </div>
        <label class="hig-switch" aria-label="Split a camera into virtual or mirror views" title="Open the interactive crop drawer to configure bounding boxes and mirror flips for derived camera views">
          <input type="checkbox" id="toggle-virtual-cameras" title="Toggle Virtual &amp; Mirror Camera Regions crop drawer" />
          <span class="hig-switch-slider"></span>
        </label>
      </div>

      <details class="hig-disclosure">
        <summary title="Expand to connect pairs of keypoints into skeletal edges for labeling overlays and 3D trajectory plots">Skeleton Connections</summary>
        <div class="disclosure-body">
          <div id="rig-skeleton-chips" class="chip-list"></div>
          <div class="input-action-row">
            <select id="rig-skel-a" aria-label="First landmark" title="Select the first landmark of the skeleton edge"></select>
            <select id="rig-skel-b" aria-label="Second landmark" title="Select the second landmark of the skeleton edge"></select>
            <button id="btn-rig-add-skel" class="btn btn-secondary btn-sm" type="button" title="Add an anatomical connection between the two selected landmarks">Connect Landmarks</button>
          </div>
          <div id="rig-skeleton-hint" class="field-hint" role="status"></div>
        </div>
      </details>

      <details class="hig-disclosure" open>
        <summary title="Configure where raw recordings, training datasets/labels, trained model checkpoints, and camera calibration files are stored">Storage Locations — Raw Data, Training Labels, Trained Models &amp; Calibration</summary>
        <div class="disclosure-body">
          <div class="form-grid-2">
            <div class="form-field">
              <label for="cfg-raw-root">
                Raw Video Source Folder
                <span class="help-tip" tabindex="0" data-tip="Optional default folder where your raw camera recordings (.avi, .mp4, .mkv, .mov) and timestamp logs live. Read-only: original files are never modified.">?</span>
              </label>
              <div class="input-action-row">
                <input id="cfg-raw-root" type="text" placeholder="Optional default raw recordings folder" title="Optional default source directory pre-filled in Step 2 (Ingest); original recordings are never modified" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-raw-root" type="button" title="Browse for default raw recordings source folder">Browse</button>
              </div>
              <p class="field-hint">Pre-fills Step 2 (Ingest). Original source files remain untouched.</p>
            </div>

            <div class="form-field">
              <label for="cfg-projects-root">
                Training Datasets &amp; Labels Folder
                <span class="help-tip" tabindex="0" data-tip="Stores extracted synchronized PNG frames, CollectedData annotation CSVs, and compiled Lightning Pose training scaffolds (defaults to <workspace>/projects/).">?</span>
              </label>
              <div class="input-action-row">
                <input id="cfg-projects-root" type="text" placeholder="Defaults to <workspace>/projects" title="Directory storing extracted annotation frames, CollectedData CSVs, and Lightning Pose training datasets" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-projects-root" type="button" title="Browse for training datasets and labels folder">Browse</button>
              </div>
              <p class="field-hint">Holds extracted labeling PNGs and <code>CollectedData</code> annotation CSVs.</p>
            </div>

            <div class="form-field">
              <label for="cfg-model-dir">
                Trained Models Folder
                <span class="help-tip" tabindex="0" data-tip="Stores trained Lightning Pose model checkpoints (<Trained Models Folder>/<model_tag>/). Set a separate folder outside your Run Folders to reuse trained models across multiple datasets or cohorts.">?</span>
              </label>
              <div class="input-action-row">
                <input id="cfg-model-dir" type="text" placeholder="Defaults to <workspace>/outputs (separate from run folders)" title="Directory storing trained Lightning Pose checkpoints (<model_dir>/<model_tag>/); can be placed anywhere separate from trial run folders" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-model-dir" type="button" title="Browse for a dedicated trained models folder">Browse</button>
              </div>
              <p class="field-hint">Separate from <code>run_YYYYMMDD_HHMMSS</code> trial folders so models can be reused across runs.</p>
            </div>

            <div class="form-field">
              <label for="cfg-calib-root">
                Calibration Folder
                <span class="help-tip" tabindex="0" data-tip="Stores checkerboard or ChArUco recordings, board geometry config.toml, and solved multi-camera intrinsics/extrinsics calibration.toml.">?</span>
              </label>
              <div class="input-action-row">
                <input id="cfg-calib-root" type="text" placeholder="Defaults to <workspace>/calibration" title="Directory storing calibration recordings, board config.toml, and solved calibration.toml" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-calib-root" type="button" title="Browse for camera calibration folder">Browse</button>
              </div>
              <p class="field-hint">Holds calibration target clips, <code>config.toml</code>, and <code>calibration.toml</code>.</p>
            </div>
          </div>

          <div class="form-field" style="max-width: 320px; margin-top: 4px;">
            <label for="cfg-scorer">
              Annotator Name
              <span class="help-tip" tabindex="0" data-tip="Researcher identifier recorded in CollectedData_<scorer>.csv annotation headers during Step 3 (Label).">?</span>
            </label>
            <input id="cfg-scorer" type="text" placeholder="researcher" title="Scorer label written into CollectedData_<scorer>.csv annotation headers" />
          </div>

          <div id="rig-resolved-layout" class="folder-layout-box">
            <div class="folder-layout-title">Resolved Folder Layout (Where Files Are Stored)</div>
            <div id="rig-resolved-layout-grid" class="folder-layout-grid"></div>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span class="subtle-caption" id="rig-save-caption">Saves workspace folders, separate model location, cameras, and keypoints to <code>config.yml</code>.</span>
        <div class="save-feedback-group">
          <span id="rig-save-status" class="hig-pill pill-neutral" role="status" aria-live="polite" title="Shows whether all rig folders, cameras, and keypoints are saved to config.yml">Not saved yet</span>
          <button id="btn-save-full-config" class="btn btn-primary" type="button" title="Save workspace folders, trained models folder, camera list, reference camera, keypoints, and skeleton edges to config.yml">Save Rig Configuration</button>
        </div>
      </div>
    </div>

    <div id="crop-drawer-wrapper" class="hidden">
      <div id="crop-drawer-container"></div>
    </div>

    ${renderStepFooter(null, "", "step-ingest", "Ingest")}
  `;

  mountCropDrawer(document.getElementById("crop-drawer-container"));
}

function mountStep2Ingest() {
  const mount = document.getElementById("step-ingest-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <h1 id="heading-step-ingest">Import &amp; Verify Videos</h1>
      </div>
    </div>

    <div id="ingest-fftools-warning" class="hig-toast toast-error hidden" role="alert">
      <strong>FFmpeg / ffprobe missing in this environment:</strong> run <code>conda install -c conda-forge ffmpeg -y</code> (or <code>sudo apt install -y ffmpeg</code> on Ubuntu / WSL2) before converting or verifying recordings.
    </div>

    <div class="hig-card">
      <div class="form-field">
        <span class="field-title">What do you want to do with these videos?</span>
        <div>
          <div class="segmented-control" role="group" aria-label="Video import mode">
            <button type="button" class="seg-btn active" data-ingest-mode="ingest" title="Transcode raw recordings into a timestamped run_YYYYMMDD_HHMMSS folder and verify multi-camera synchronization">Import raw recordings</button>
            <button type="button" class="seg-btn" data-ingest-mode="adopt" title="Verify synchronization on existing pre-converted MP4 trials in place without re-encoding">Use existing MP4s</button>
            <button type="button" class="seg-btn" data-ingest-mode="convert" title="Transcode recordings into MP4s in a target folder without synchronization checks or workspace changes">Convert videos only</button>
          </div>
        </div>
        <p id="ingest-mode-hint" class="field-hint"></p>
      </div>

      <div id="ingest-raw-folder-field" class="form-field">
        <label for="ingest-source-dir">
          Raw Recordings Folder
          <span class="help-tip" tabindex="0" data-tip="Select the folder containing your session recordings (.avi, .mp4, .mkv, .mov) and per-camera timestamp files (.txt, .csv, .tsv) at any subfolder depth. Click Scan to auto-detect timing files and format.">?</span>
        </label>
        <div class="input-action-row">
          <input id="ingest-source-dir" type="text" placeholder="/path/to/raw_recordings" title="Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth)" />
          <button class="btn btn-secondary" data-browse-target="ingest-source-dir" type="button" title="Browse for raw session recordings folder">Browse</button>
          <button id="btn-preview-raw-trials" class="btn btn-secondary" type="button" title="Scan the selected folder, count candidate trials, and auto-detect camera timestamp files and format">Scan</button>
        </div>
        <div id="raw-preview-summary" class="field-hint" role="status"></div>
      </div>

      <div id="ingest-standalone-output-field" class="form-field hidden">
        <label for="ingest-output-dir">Destination Output Folder</label>
        <div class="input-action-row">
          <input id="ingest-output-dir" type="text" placeholder="/path/to/converted_output" title="Target folder where converted H.264 MP4 trials and conversion_ledger.csv will be written" />
          <button class="btn btn-secondary" data-browse-target="ingest-output-dir" type="button" title="Browse for destination output folder">Browse</button>
        </div>
        <div class="field-hint">Converted videos go into a new <code>run_YYYYMMDD_HHMMSS</code> folder here.</div>
      </div>

      <div id="ingest-adopt-folder-field" class="form-field hidden">
        <label for="adopt-source-dir">
          Existing MP4 Trials Folder
          <span class="help-tip" tabindex="0" data-tip="Select a folder (such as an existing run_YYYYMMDD_HHMMSS directory) containing per-trial MP4 files and timestamp sidecars. Timing files and format are auto-detected automatically.">?</span>
        </label>
        <div class="input-action-row">
          <input id="adopt-source-dir" type="text" placeholder="/path/to/preconverted_trials" title="Directory containing pre-converted per-trial MP4 files" />
          <button class="btn btn-secondary" data-browse-target="adopt-source-dir" type="button" title="Browse for pre-converted MP4 trials folder">Browse</button>
          <button id="btn-preview-adopt-trials" class="btn btn-secondary" type="button" title="Scan the selected MP4 folder and auto-detect camera timestamp files and time format">Scan</button>
        </div>
        <div id="adopt-preview-summary" class="field-hint" role="status"></div>
      </div>

      <div id="ingest-sync-field" class="form-field">
        <label for="cfg-sync-mode">
          Synchronization Template / Time Format
          <span class="help-tip" tabindex="0" data-tip="AOL Rig is the default preset ({camera}-relative times.txt: Tab-separated Frame, Relative ms, and DD-MM-YYYY;HH:MM:SS.ffff). When you select or scan a folder, candidate .txt/.csv/.tsv files and their exact time format are discovered automatically.">?</span>
        </label>
        <select id="cfg-sync-mode" title="Choose how inter-camera frame alignment and timestamp files are parsed and validated">
          <option value="aol_tsv">AOL Rig Timestamp File ({camera}-relative times.txt)</option>
          <option value="bonsai_csv">Bonsai Timestamp CSV ({camera}_timestamps.csv)</option>
          <option value="generic_table">Custom Timestamp Table (.txt / .csv / .tsv)</option>
          <option value="bonsai_tsv">Spinnaker / Legacy Relative Times (.txt)</option>
          <option value="video_only">Externally Synchronized Videos (No Timestamp Files)</option>
        </select>
        <p id="sync-mode-hint" class="field-hint">Reads per-camera <code>{camera}-relative times.txt</code> logs (Tab-separated: Column 1 = frame, Column 2 = relative ms, Column 3 = <code>DD-MM-YYYY;HH:MM:SS.ffff</code>) and enforces &lt;= 2.0 ms drift.</p>
        <label id="external-sync-field" class="checkbox-row hidden" title="Confirm hardware or trigger synchronization was verified at acquisition when no sidecar timestamp files exist">
          <input type="checkbox" id="cfg-external-sync" title="Confirm recordings were externally synchronized at acquisition"> I have independently verified that these recordings are synchronized.
        </label>

        <div id="sync-detection-panel" class="sync-detect-box hidden"></div>
      </div>

      <div id="generic-sync-fields" class="manual-sync-panel hidden">
        <div class="index-basis-note">
          <span>
            <strong>Column numbering starts at 1</strong> (<code>Column 1</code> = leftmost column in your file; header names are also accepted).
            <span class="help-tip" tabindex="0" data-tip="Column 1 refers to the first (leftmost) column, Column 2 to the second, and Column 3 to the third. The UI converts 1-based column choices to 0-based indices in config.yml automatically.">?</span>
          </span>
          <span id="sync-manual-status-hint" class="mono-caption"></span>
        </div>

        <div class="form-grid-2">
          <div class="form-field">
            <label for="cfg-sync-pattern">
              Filename Pattern
              <span class="help-tip" tabindex="0" data-tip="Template matching each camera's timestamp file inside a trial folder. {camera} is replaced by each camera name (e.g. {camera}-relative times.txt matches FaceCam-relative times.txt).">?</span>
            </label>
            <input id="cfg-sync-pattern" type="text" placeholder="{camera}-relative times.txt" title="Timestamp sidecar filename template using {camera} for the camera name (for example, {camera}-relative times.txt or {camera}_timestamps.csv)" />
          </div>

          <div class="form-field">
            <label for="cfg-sync-delimiter-select">
              Column Separator
              <span class="help-tip" tabindex="0" data-tip="Character separating columns in your timestamp file. Auto-detect safely distinguishes tabs, commas, spaces, and semicolons (ignoring semicolons inside DD-MM-YYYY;HH:MM:SS.ffff timestamps).">?</span>
            </label>
            <div class="input-action-row">
              <select id="cfg-sync-delimiter-select" title="Choose the column separator character or leave on Auto-detect">
                <option value="">Auto-detect from file</option>
                <option value="tab">Tab (\\t)</option>
                <option value=",">Comma (,)</option>
                <option value="space">Space / Whitespace</option>
                <option value=";">Semicolon (;)</option>
                <option value="custom">Custom character...</option>
              </select>
              <input id="cfg-sync-delimiter" type="text" class="input-xs hidden" placeholder="|" title="Custom column separator string (for example '|' or ',')" />
            </div>
          </div>
        </div>

        <div class="form-grid-3" style="margin-top: 4px;">
          <div class="form-field">
            <label for="cfg-sync-framecol-picker">
              Frame Number Column (1-based)
              <span class="help-tip" tabindex="0" data-tip="1-based column containing integer frame indices (Column 1 = first column), or choose None if your file only lists timestamps without a frame index column.">?</span>
            </label>
            <div class="input-action-row">
              <select id="cfg-sync-framecol-picker" title="Select which 1-based column holds frame numbers, or None to number rows sequentially 1..N"></select>
              <input id="cfg-sync-framecol" type="text" class="input-sm hidden" placeholder="1 or frame_id" title="1-based column number (1 = leftmost column) or exact column header name for frame indices" />
            </div>
          </div>

          <div class="form-field">
            <label for="cfg-sync-tscol-picker">
              Timestamp Column (1-based)
              <span class="help-tip" tabindex="0" data-tip="1-based column containing wall-clock timestamps (e.g. DD-MM-YYYY;HH:MM:SS.ffff or ISO-8601) or numeric hardware timestamps. Column 1 = first column, Column 3 = third column.">?</span>
            </label>
            <div class="input-action-row">
              <select id="cfg-sync-tscol-picker" title="Select which 1-based column holds frame timestamps (Column 1 = leftmost column)"></select>
              <input id="cfg-sync-tscol" type="text" class="input-sm hidden" value="3" placeholder="3 or timestamp" title="1-based column number (1 = leftmost column) or exact column header name containing frame timestamps" />
            </div>
          </div>

          <div class="form-field">
            <label for="cfg-sync-unit">
              Time Unit
              <span class="help-tip" tabindex="0" data-tip="Physical unit for numeric timestamp columns. Wall-clock date/time strings (such as DD-MM-YYYY;HH:MM:SS.ffff or ISO-8601) are converted to seconds automatically.">?</span>
            </label>
            <select id="cfg-sync-unit" title="Physical time unit of numeric values recorded in the timestamp column">
              <option value="s">Seconds (s)</option>
              <option value="ms">Milliseconds (ms)</option>
              <option value="us">Microseconds (us)</option>
              <option value="ns">Nanoseconds (ns)</option>
            </select>
            <p id="cfg-sync-unit-hint" class="field-hint hidden">Date/time strings convert to seconds automatically.</p>
          </div>
        </div>
      </div>

      <details class="hig-disclosure">
        <summary title="Expand to adjust H.264 video quality, keyframe interval, parallel workers, drift tolerance, and SSIM quality audit">Encoding &amp; Sync Options</summary>
        <div class="disclosure-body">
          <p class="field-hint" style="margin-top: 0; margin-bottom: 12px;">CRF 15 and Keyframe Interval 1 produce visually lossless, all-I-frame MP4s for exact random frame seeking.</p>
          <div class="form-grid-4">
            <div class="form-field">
              <label for="ingest-crf">Video Quality (CRF)</label>
              <input id="ingest-crf" type="number" min="0" max="51" value="15" title="H.264 Constant Rate Factor (0 = lossless, 15 = visually lossless default, higher = smaller files)" />
            </div>
            <div class="form-field">
              <label for="ingest-gop">Keyframe Interval</label>
              <input id="ingest-gop" type="number" min="1" value="1" title="Keyframe GOP interval (1 = every frame is an I-frame for artifact-free random seeking)" />
            </div>
            <div class="form-field">
              <label for="ingest-workers">Parallel Workers</label>
              <input id="ingest-workers" type="number" min="1" max="16" value="3" title="Number of concurrent FFmpeg transcoding workers" />
            </div>
            <div id="ingest-drift-field" class="form-field">
              <label for="cfg-sync-tolerance">Drift Tolerance (ms)</label>
              <input id="cfg-sync-tolerance" type="number" step="0.1" min="0.1" value="2.0" title="Maximum allowed inter-camera timestamp drift in milliseconds before flagging Sync Failed" />
            </div>
          </div>

          <div class="inline-row" style="margin-top: 12px; justify-content: space-between;">
            <div class="inline-row">
              <label id="ingest-smart-sync-field" class="checkbox-row" title="Repair dropped frames using hardware timestamps">
                <input type="checkbox" id="ingest-smart-sync" checked title="Toggle hardware timestamp dropped-frame repair" />
                <span>Repair dropped frames from hardware timestamps</span>
              </label>
              <label class="checkbox-row" title="Re-encode or re-adopt trials even if output MP4s already exist (--force)">
                <input type="checkbox" id="ingest-force" title="Toggle forced video re-import" />
                <span>Re-import existing videos</span>
              </label>
            </div>
            <button id="btn-ingest-ssim" class="btn btn-secondary btn-sm" type="button" title="Compute grayscale Structural Similarity (SSIM >= 0.98 visually lossless) between raw .avi and converted .mp4 files">Run SSIM Quality Audit</button>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span id="ingest-empty-status" class="subtle-caption">No imported trials in this workspace yet.</span>
        <div class="inline-row">
          <button id="btn-verify-sync" class="btn btn-secondary hidden" type="button" title="Re-run inter-camera synchronization preflight on imported trials without re-encoding">Verify Sync</button>
          <button id="btn-launch-ingest" class="btn btn-primary" type="button" title="Start parallel video import (or adoption) and synchronization verification">Import &amp; Verify Videos</button>
        </div>
      </div>
    </div>

    <div id="ingest-result-card" class="hig-card compact-card hidden">
      <h3 id="ingest-result-title" role="status"></h3>
      <p class="mono-caption folder-path" id="ingest-result-path"></p>
      <div class="inline-row">
        <button id="btn-copy-ingest-path" type="button" class="btn btn-secondary btn-sm" title="Copy the output run folder path to the clipboard">Copy Output Path</button>
        <button id="btn-view-ingest-logs" type="button" class="btn btn-secondary btn-sm" title="Open the Console drawer to view transcoding and synchronization logs">View Job Log</button>
        <button id="btn-ingest-result-next" type="button" class="btn btn-primary btn-sm hidden" data-goto-step="step-track" title="Proceed directly to Step 5 (Track) with this verified dataset">Continue to Tracking</button>
      </div>
      <details class="hig-disclosure">
        <summary>Import details</summary>
        <p id="ingest-result-details" class="field-hint"></p>
      </details>
    </div>

    <!-- Trial Scope & Sync Status Table (Only shown when trials exist) -->
    <div id="ingest-trials-card" class="hig-card hidden">
      <div class="card-header-row">
        <div>
          <h3>Trials in the current dataset</h3>
          <p class="field-hint">Uncheck trials to exclude them from downstream processing. Failed synchronization checks are excluded automatically.</p>
          <p id="ingest-trials-summary" class="field-hint"></p>
        </div>
        <div class="inline-row">
          <span id="trial-selection-status" class="hig-pill pill-done" role="status" aria-live="polite" title="Shows whether the checked trial subset has been saved to config.yml">Selection saved</span>
          <button id="btn-select-all-trials" class="btn btn-secondary btn-sm" type="button" title="Check all verified trials for inclusion in downstream steps">Select All</button>
          <button id="btn-save-trial-selection" class="btn btn-secondary btn-sm" type="button" title="Save the checked trial subset for later processing">Save Trial Selection</button>
        </div>
      </div>
      <div class="table-wrap">
        <table class="data-table" id="trials-matrix-table">
          <thead>
            <tr>
              <th>Include</th>
              <th>Trial</th>
              <th>Folder</th>
              <th>Videos</th>
              <th>Sync Status</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    ${renderStepFooter("step-setup", "Rig", "step-label", "Label")}
  `;
}

function mountStep6Calibrate() {
  const mount = document.getElementById("step-calibrate-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <div class="step-eyebrow">Step 6 of 8</div>
        <h1 id="heading-step-calibrate">Calibrate Camera Array</h1>
        <p class="step-subtitle">Specify your calibration target geometry and solve multi-camera intrinsic and extrinsic matrices.</p>
      </div>
    </div>

    <div class="hig-card">
      <div class="card-header-row">
        <h3>Calibration Target</h3>
        <span id="calib-status-pill" class="hig-pill pill-neutral" title="Indicates whether solved camera parameters (calibration.toml) exist in the calibration folder">Not Yet Calibrated</span>
      </div>

      <div class="form-field">
        <span class="field-title">Board Type</span>
        <div>
          <div class="segmented-control" role="tablist" aria-label="Calibration board type">
            <button type="button" class="seg-btn active" data-calib-board="checkerboard" title="Standard checkerboard pattern parameterized by inner corner intersections">Checkerboard</button>
            <button type="button" class="seg-btn" data-calib-board="charuco" title="ChArUco board combining checkerboard corners with ArUco markers for partial-occlusion robustness">ChArUco</button>
          </div>
        </div>
      </div>

      <div class="form-grid-2">
        <div class="form-field">
          <label for="calib-rows">Grid Dimensions (Rows x Columns)</label>
          <div class="input-action-row">
            <input id="calib-rows" type="number" min="2" value="6" aria-label="Board rows" title="Number of inner corner rows (Checkerboard) or grid square rows (ChArUco)" />
            <span class="subtle-caption">x</span>
            <input id="calib-cols" type="number" min="2" value="9" aria-label="Board columns" title="Number of inner corner columns (Checkerboard) or grid square columns (ChArUco)" />
          </div>
          <p id="calib-grid-hint" class="field-hint">Enter inner corner intersections (e.g., a 7 x 10 square board has 6 x 9 inner corners).</p>
        </div>

        <div class="form-field">
          <label for="calib-square-mm">Square Size (mm)</label>
          <input id="calib-square-mm" type="number" step="0.1" min="0.5" value="20.0" title="Physical side length of one board square in millimeters" />
          <p class="field-hint">Physical square side length; defines millimeter units for Step 7 3D coordinates.</p>
        </div>
      </div>

      <div id="charuco-extra-fields" class="form-grid-2 hidden" style="margin-top: 12px;">
        <div class="form-field">
          <label for="calib-marker-mm">Marker Size (mm)</label>
          <input id="calib-marker-mm" type="number" step="0.1" value="15.0" title="Physical side length of each ArUco marker printed inside a ChArUco white square (mm)" />
        </div>
        <div class="form-field">
          <label for="calib-marker-bits">ArUco Bits &amp; Dictionary Size</label>
          <div class="input-action-row">
            <input id="calib-marker-bits" type="number" min="4" max="7" value="4" title="Bit width of the ArUco marker grid (e.g., 4 for 4x4 markers)" />
            <input id="calib-dict-num" type="number" min="50" max="1000" value="50" title="Number of distinct markers in the ArUco dictionary (e.g., 50, 100, 250, 1000)" />
          </div>
        </div>
      </div>

      <details class="hig-disclosure">
        <summary title="Expand to convert raw checkerboard or ChArUco recordings into the workspace calibration folder">Import Raw Calibration Videos...</summary>
        <div class="disclosure-body">
          <div class="form-field">
            <label for="calib-source-dir">Calibration Recordings Folder</label>
            <div class="input-action-row">
              <input id="calib-source-dir" type="text" placeholder="/path/to/calibration_recordings" title="Directory containing camera-named raw calibration videos (.avi, .mp4, .mkv, or .mov)" />
              <button class="btn btn-secondary btn-sm" data-browse-target="calib-source-dir" type="button" title="Browse for raw calibration recordings folder">Browse</button>
              <button id="btn-ingest-calib-videos" class="btn btn-secondary btn-sm" type="button" title="Transcode calibration recordings into <calibration_root>/calibration/ and write a starter config.toml">Import Videos</button>
            </div>
            <p class="field-hint">Virtual or mirror views do not require separate files; calibration splits them automatically from their physical source camera.</p>
          </div>
        </div>
      </details>

      <details class="hig-disclosure">
        <summary title="Expand for fisheye distortion modeling, forced re-calibration, or writing config.toml without solving">Lens &amp; Board File Options</summary>
        <div class="disclosure-body">
          <div class="inline-row" style="justify-content: space-between;">
            <div class="inline-row">
              <label class="checkbox-row" title="Enable equidistant fisheye lens distortion modeling for wide-angle optics">
                <input type="checkbox" id="calib-fisheye" title="Toggle fisheye lens distortion model" />
                <span>Fisheye lens distortion model</span>
              </label>
              <label class="checkbox-row" title="Overwrite an existing calibration.toml and solve intrinsics and extrinsics from scratch (--force)">
                <input type="checkbox" id="calib-force" title="Toggle forced re-calibration" />
                <span>Re-calibrate from scratch</span>
              </label>
            </div>
            <div class="inline-row">
              <span id="calib-board-save-status" class="hig-pill pill-done" role="status" aria-live="polite" title="Shows whether board geometry settings match config.toml on disk">Board saved</span>
              <button id="btn-write-calib-toml" class="btn btn-secondary btn-sm" type="button" title="Write board parameters to <calibration_root>/config.toml without running calibration yet">Save Board Config Only</button>
            </div>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span id="calib-path-caption" class="subtle-caption">Solves camera intrinsics and extrinsics across all views.</span>
        <div class="inline-row">
          <button id="btn-use-saved-calibration" class="btn btn-primary hidden" type="button" data-goto-step="step-triangulate">Use Saved Calibration</button>
          <button id="btn-run-calibrate" class="btn btn-primary" type="button" title="Save board configuration and solve camera calibration">Calibrate Cameras</button>
        </div>
      </div>
    </div>

    ${renderStepFooter("step-track", "Track", "step-triangulate", "Triangulate")}
  `;
}

// -- Step Refreshers ----------------------------------------------------------

function renderResolvedFolderLayout(snap = state.configSnapshot) {
  const grid = document.getElementById("rig-resolved-layout-grid");
  if (!grid) return;
  const cfg = (snap && snap.config) || {};
  const paths = cfg.paths || {};
  const resolved = (snap && snap.resolved_paths) || {};
  const tag = (snap && snap.effective_model_tag) || "default_mv";

  const baseInput = document.getElementById("cfg-analysis-root")?.value.trim() || "";
  const baseDir = baseInput || resolved.workspace_dir || resolved.analysis_root || "";
  const sep = (baseDir || state.activeConfigPath || "").includes("\\") ? "\\" : "/";
  const joinSub = (base, sub) => (base ? `${base.replace(/[\\/]+$/, "")}${sep}${sub}` : sub);

  const cfgFile = state.activeConfigPath || (baseDir ? joinSub(baseDir, "config.yml") : "Select a Workspace / Base Run Folder above");
  let runDesc = baseDir
    ? `${baseDir} (new imports create ${joinSub(baseDir, "run_YYYYMMDD_HHMMSS")})`
    : "Select a Workspace / Base Run Folder above";
  if (
    paths.active_analysis_root &&
    resolved.analysis_root &&
    (!baseInput || baseInput === (paths.analysis_root || ""))
  ) {
    runDesc = `${resolved.analysis_root} (active dataset: ${paths.active_analysis_root})`;
  }

  const projDir =
    document.getElementById("cfg-projects-root")?.value.trim() ||
    resolved.projects_root ||
    (baseDir ? joinSub(baseDir, "projects") : "<workspace>/projects");
  const modelBase =
    document.getElementById("cfg-model-dir")?.value.trim() ||
    paths.model_dir ||
    resolved.model_dir ||
    (baseDir ? joinSub(baseDir, "outputs") : "<workspace>/outputs");
  const modelScoped = joinSub(modelBase, tag);
  const calibDir =
    document.getElementById("cfg-calib-root")?.value.trim() ||
    resolved.calibration_root ||
    (baseDir ? joinSub(baseDir, "calibration") : "<workspace>/calibration");

  const rows = [
    ["Workspace Config", cfgFile],
    ["Active / Base Run Folder", runDesc],
    ["Training Labels & Datasets", projDir],
    ["Trained Models Folder", `${modelScoped} (independent of Run Folders)`],
    ["Camera Calibration", calibDir],
  ];
  grid.innerHTML = rows
    .map(
      ([k, v]) =>
        `<span class="folder-layout-key">${escapeHtml(k)}</span><span class="folder-layout-val">${escapeHtml(v)}</span>`
    )
    .join("");
}

export async function refreshSetupStep() {
  if (!state.activeConfigPath) {
    setRigDirty(rigDirty);
    renderResolvedFolderLayout(null);
    return;
  }
  const configPath = state.activeConfigPath;
  try {
    const snap = await apiGet(`/api/config?config_path=${encodeURIComponent(configPath)}`);
    if (state.activeConfigPath !== configPath) return;
    state.configSnapshot = snap;
    if (rigDirty && rigConfigPath === configPath) {
      setRigDirty(true);
      renderResolvedFolderLayout(snap);
      return;
    }
    rigConfigPath = configPath;
    setRigDirty(false);
    const cfg = snap.config || {};
    const paths = cfg.paths || {};
    const resolved = snap.resolved_paths || {};

    document.getElementById("cfg-raw-root").value = paths.raw_root || resolved.raw_root || "";
    document.getElementById("cfg-analysis-root").value = paths.analysis_root || resolved.analysis_root || "";
    document.getElementById("rig-working-folder-hint").textContent = paths.active_analysis_root
      ? `Active trial folder: ${resolved.analysis_root} (${paths.active_analysis_root}). Saving a different Workspace / Base Run Folder switches back to that folder.`
      : "Home folder for config.yml and new run_YYYYMMDD_HHMMSS imports. The top Tag / Dataset selector switches between imported runs.";
    document.getElementById("cfg-projects-root").value = paths.projects_root || resolved.projects_root || "";
    const modelInput = document.getElementById("cfg-model-dir");
    modelInput.value = paths.model_dir || "";
    modelInput.placeholder = resolved.model_dir
      ? `Default: ${resolved.model_dir}`
      : "Defaults to <workspace>/outputs (separate from run folders)";
    document.getElementById("cfg-calib-root").value = paths.calibration_root || resolved.calibration_root || "";
    renderResolvedFolderLayout(snap);

    localCameras = Array.isArray(cfg.cameras) ? [...cfg.cameras] : [];
    localBodyparts = Array.isArray(cfg.bodyparts) ? [...cfg.bodyparts] : [];
    localSkeleton = Array.isArray(cfg.skeleton)
      ? cfg.skeleton.filter((p) => Array.isArray(p) && p.length === 2).map((p) => [String(p[0]), String(p[1])])
      : [];

    renderTaxonomyLists(cfg.reference_camera);
    document.getElementById("cfg-scorer").value = (cfg.annotation && cfg.annotation.scorer) || "researcher";

    const hasExplicitVirtual = Boolean(cfg.virtual_cameras && Object.keys(cfg.virtual_cameras).length > 0);
    const toggleEl = document.getElementById("toggle-virtual-cameras");
    if (toggleEl.dataset.userToggled !== "true") {
      toggleEl.checked = hasExplicitVirtual;
    }
    applyVirtualCameraToggleState();

    const trialsResp = await apiGet(`/api/trials?config_path=${encodeURIComponent(state.activeConfigPath)}`);
    if (state.activeConfigPath === configPath) {
      await syncCropDrawerFromConfig(snap, trialsResp.trials || []);
    }
  } catch (err) {
    showToast(`Could not load rig settings: ${err.message}`, true);
  }
}

function syncStandaloneIngestControls() {
  const field = document.getElementById("ingest-standalone-output-field");
  const outInput = document.getElementById("ingest-output-dir");
  if (!field || !outInput) return;
  const isStandalone = ingestMode === "convert";
  field.classList.toggle("hidden", !isStandalone);
  if (isStandalone && !outInput.value.trim()) {
    const workspaceRoot = state.configSnapshot?.config?.paths?.analysis_root;
    const step1Root = document.getElementById("cfg-analysis-root");
    outInput.value = workspaceRoot || step1Root?.value.trim() || "";
  }
}

export async function refreshIngestStep() {
  setIngestMode(ingestMode === "convert" && ["track", "train"].includes(state.workflow) ? "ingest" : ingestMode);
  if (!state.activeConfigPath) {
    renderIngestTrialsTable([]);
    return;
  }
  const configPath = state.activeConfigPath;
  try {
    const [snap, status] = await Promise.all([
      apiGet(`/api/config?config_path=${encodeURIComponent(configPath)}`),
      refreshPipelineStatus(),
    ]);
    if (state.activeConfigPath !== configPath) return;
    state.configSnapshot = snap;
    const cfg = snap.config || {};
    const paths = cfg.paths || {};
    const resolved = snap.resolved_paths || {};

    const rawInput = document.getElementById("ingest-source-dir");
    if (rawInput.dataset.editedFor !== configPath) {
      const source = paths.raw_root || resolved.raw_root || "";
      if (rawInput.value !== source) document.getElementById("raw-preview-summary").textContent = "";
      rawInput.value = source;
      delete rawInput.dataset.editedFor;
    }
    const adoptInput = document.getElementById("adopt-source-dir");
    if (adoptInput.dataset.editedFor !== configPath) {
      const source = resolved.analysis_root || paths.analysis_root || "";
      if (adoptInput.value !== source) document.getElementById("adopt-preview-summary").textContent = "";
      adoptInput.value = source;
      delete adoptInput.dataset.editedFor;
    }

    const sync = snap.sync || {};
    const rawSyncCfg = cfg.sync || {};
    let uiMode = "aol_tsv";
    if (sync.has_explicit_sync) {
      if (rawSyncCfg.ui_preset === "bonsai_csv" && sync.mode === "generic_table") {
        uiMode = "bonsai_csv";
      } else {
        uiMode = sync.mode || "aol_tsv";
      }
    }
    document.getElementById("cfg-sync-mode").value = uiMode;
    document.getElementById("cfg-external-sync").checked = sync.externally_synchronized === true;
    document.getElementById("cfg-sync-tolerance").value = sync.tolerance_ms ?? 2.0;
    document.getElementById("cfg-sync-pattern").value = sync.pattern || "";
    setDelimiterControlsFromConfig(sync.delimiter);
    populateSyncColumnPickers(syncInspectData?.detection?.columns || [], false);
    setFrameColUIFromSpec(sync.frame_col !== undefined ? sync.frame_col : 0);
    setTimestampColUIFromSpec(sync.timestamp_col ?? 2);
    document.getElementById("cfg-sync-unit").value = sync.time_unit || "s";
    manualSyncExpanded = false;
    toggleGenericSyncFields();

    const trials = (status && status.trials) || [];
    renderIngestTrialsTable(trials);

    const activeSource = activeIngestFolder();
    if (ingestMode !== "convert" && uiMode !== "video_only" && activeSource) {
      inspectSyncFolder(activeSource, {
        applyDetectedSettings: !sync.has_explicit_sync,
        useCurrentOverrides: Boolean(sync.has_explicit_sync),
      });
    } else {
      clearSyncDetectionPanel();
    }
  } catch (err) {
    showToast(`Could not refresh import step: ${err.message}`, true);
  }
}

export async function refreshCalibrateStep() {
  const configPath = state.activeConfigPath;
  if (!configPath) return;
  try {
    const [calibInfo] = await Promise.all([
      apiGet(`/api/calibration/config?config_path=${encodeURIComponent(configPath)}`),
      refreshPipelineStatus(),
    ]);
    if (configPath !== state.activeConfigPath) return;
    const isCalib = Boolean(calibInfo.calibrated);
    const pill = document.getElementById("calib-status-pill");
    pill.className = `hig-pill ${isCalib ? "pill-done" : "pill-neutral"}`;
    pill.textContent = isCalib ? "Calibrated" : "Not Yet Calibrated";
    document.getElementById("btn-use-saved-calibration").classList.toggle("hidden", !isCalib);
    const calibrateBtn = document.getElementById("btn-run-calibrate");
    calibrateBtn.classList.toggle("btn-secondary", isCalib);
    calibrateBtn.classList.toggle("btn-primary", !isCalib);
    calibrateBtn.textContent = isCalib ? "Recalibrate Cameras" : "Calibrate Cameras";

    const board = calibInfo.content || "";
    setCalibBoardType(board.match(/^\s*board_type\s*=\s*["']([^"']+)["']/m)?.[1]);
    const size = board.match(/^\s*board_size\s*=\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]/m);
    document.getElementById("calib-rows").value = size?.[1] ?? 6;
    document.getElementById("calib-cols").value = size?.[2] ?? 9;
    for (const [id, key, fallback] of [
      ["calib-square-mm", "board_square_side_length", 20],
      ["calib-marker-mm", "board_marker_length", 15],
      ["calib-marker-bits", "board_marker_bits", 4],
      ["calib-dict-num", "board_dict_number", 50],
    ]) {
      const value = board.match(new RegExp(`^\\s*${key}\\s*=\\s*([+\\d.eE-]+)`, "m"))?.[1];
      document.getElementById(id).value = value ?? fallback;
    }
    document.getElementById("calib-fisheye").checked = /^\s*fisheye\s*=\s*true/m.test(board);
    setInlineSaveBadge(
      "calib-board-save-status",
      calibInfo.exists === false ? "neutral" : "saved",
      calibInfo.exists === false ? "Not saved yet" : "Board saved"
    );

    const savedSuffix =
      lastCalibBoardSavedAt && lastCalibBoardConfigPath === configPath
        ? ` (saved at ${lastCalibBoardSavedAt})`
        : "";
    document.getElementById("calib-path-caption").textContent = calibInfo.calibration_root
      ? `Calibration folder: ${calibInfo.calibration_root}${savedSuffix}`
      : "Solves camera intrinsics and extrinsics across all views.";
    syncRigIngestCalibGates();
  } catch (err) {
    showToast(`Could not load calibration status: ${err.message}`, true);
  }
}

// -- Internal Renderers & Event Bindings --------------------------------------

function applyVirtualCameraToggleState() {
  const enabled = document.getElementById("toggle-virtual-cameras").checked;
  document.getElementById("crop-drawer-wrapper").classList.toggle("hidden", !enabled);
  setWideStudio("crop", enabled);
}

export function setIngestMode(mode) {
  ingestMode = state.activeConfigPath ? mode : "convert";
  const converting = ingestMode === "convert";
  const adopting = ingestMode === "adopt";
  document.querySelectorAll("[data-ingest-mode]").forEach((btn) => {
    const active = btn.dataset.ingestMode === ingestMode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
    btn.disabled = !state.activeConfigPath && btn.dataset.ingestMode !== "convert";
  });
  document.getElementById("ingest-raw-folder-field").classList.toggle("hidden", adopting);
  document.getElementById("ingest-adopt-folder-field").classList.toggle("hidden", !adopting);
  document.getElementById("ingest-sync-field").classList.toggle("hidden", converting);
  document.getElementById("ingest-drift-field").classList.toggle("hidden", converting);
  document.getElementById("ingest-smart-sync-field").classList.toggle("hidden", converting || adopting);
  document.getElementById("ingest-mode-hint").textContent = {
    ingest: "Convert recordings to MP4 and check camera synchronization.",
    adopt: "Check synchronization and use the MP4s in place.",
    convert: "Save MP4 copies to the destination folder. Synchronization checks are skipped.",
  }[ingestMode];
  document.getElementById("heading-step-ingest").textContent = converting ? "Convert Videos" : "Import & Verify Videos";
  document.getElementById("btn-launch-ingest").textContent = converting ? "Convert Videos"
    : adopting ? "Use These MP4s" : "Import & Verify Videos";
  syncStandaloneIngestControls();
  toggleGenericSyncFields();
  if (converting) {
    document.getElementById("ingest-trials-card").classList.add("hidden");
    document.getElementById("btn-verify-sync").classList.add("hidden");
    document.getElementById("ingest-empty-status").textContent = "";
    clearSyncDetectionPanel();
  } else {
    renderIngestTrialsTable(state.pipelineStatus?.trials || []);
    const activeSource = activeIngestFolder();
    if (activeSource && document.getElementById("cfg-sync-mode")?.value !== "video_only") {
      inspectSyncFolder(activeSource, {
        applyDetectedSettings: false,
        useCurrentOverrides: Boolean(state.configSnapshot?.sync?.has_explicit_sync),
      });
    } else {
      clearSyncDetectionPanel();
    }
  }
}

function setCalibBoardType(btype) {
  calibBoardType = btype === "charuco" ? "charuco" : "checkerboard";
  document.querySelectorAll("[data-calib-board]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.calibBoard === calibBoardType);
  });
  document.getElementById("charuco-extra-fields").classList.toggle("hidden", calibBoardType !== "charuco");
  const gridHint = document.getElementById("calib-grid-hint");
  if (gridHint) {
    gridHint.textContent = calibBoardType === "charuco"
      ? "Enter total rows and columns of squares on the ChArUco board."
      : "Enter inner corner intersections (e.g., a 7 x 10 square board has 6 x 9 inner corners).";
  }
}

function renderIngestTrialsTable(trials) {
  const card = document.getElementById("ingest-trials-card");
  const verifyBtn = document.getElementById("btn-verify-sync");
  const statusLine = document.getElementById("ingest-empty-status");
  const tbody = document.querySelector("#trials-matrix-table tbody");

  if (ingestMode === "convert" || !trials || trials.length === 0) {
    card.classList.add("hidden");
    verifyBtn.classList.add("hidden");
    statusLine.textContent = ingestMode === "convert" ? "" : "No imported trials in this workspace yet.";
    tbody.innerHTML = "";
    syncRigIngestCalibGates();
    return;
  }

  card.classList.remove("hidden");
  verifyBtn.classList.remove("hidden");
  statusLine.textContent = "";
  const selectedCount = trials.filter((trial) => trial.selected && !trial.preflight_failed).length;
  const verified = trials.filter((trial) => trial.selected && trial.matrix?.preflight === "ready").length;
  const excluded = trials.filter((trial) => trial.preflight_failed).length;
  document.getElementById("ingest-trials-summary").textContent =
    `${selectedCount} selected · ${verified} verified among selected · ${excluded} excluded by sync checks`;

  setInlineSaveBadge("trial-selection-status", "saved", "Selection saved");
  tbody.innerHTML = "";
  for (const t of trials) {
    const m = t.matrix || {};
    let syncPill = `<span class="hig-pill pill-neutral">Needs Verification</span>`;
    if (m.preflight === "failed") {
      syncPill = `<span class="hig-pill pill-failed" title="${escapeHtml(t.preflight_error || "")}">Sync Failed</span>`;
    } else if (t.preflight_verification?.status) {
      const verification = t.preflight_verification || {};
      const label = {
        frame_counts_verified: "Frame Counts Verified (Legacy)",
        presentation_timing_verified: verification.acquisition_sync === "externally_confirmed"
          ? "External Sync Confirmed" : "Playback Timing Only",
        timestamps_verified: "Timestamps Verified",
        timestamps_partial: "Partial Timestamp Check",
        repair_verified: "Repair Verified",
        drift_override: "Drift Override",
      }[verification.status] || "Sync Inputs Available";
      const missing = (verification.missing_timestamp_cameras || []).join(", ");
      const pillCls = m.preflight === "ready" ? "pill-done" : "pill-neutral";
      syncPill = `<span class="hig-pill ${pillCls}" title="${escapeHtml(missing ? `Missing timestamps for ${missing}` : "")}">${label}</span>`;
    }

    const cbTitle = t.preflight_failed
      ? "Excluded automatically because synchronization verification failed"
      : "Check to include this trial in downstream extraction, prediction, and 3D reconstruction";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>
        <input type="checkbox" class="trial-scope-cb" data-rel="${escapeHtml(t.relative_path)}"
          title="${escapeHtml(cbTitle)}"
          ${t.selected ? "checked" : ""} ${t.preflight_failed ? "disabled" : ""} />
      </td>
      <td><strong>${escapeHtml(t.name)}</strong></td>
      <td class="mono-caption">${escapeHtml(t.relative_path)}</td>
      <td>${(t.mp4_files || []).length} MP4</td>
      <td>${syncPill}</td>
    `;
    tr.querySelector(".trial-scope-cb")?.addEventListener("change", () => {
      setInlineSaveBadge("trial-selection-status", "dirty", "Unsaved changes");
      syncTrialScopeButtons();
    });
    tbody.appendChild(tr);
  }
  syncRigIngestCalibGates();
}

function syncTrialScopeButtons() {
  const busyJob = Boolean(activeWorkspaceJob());
  const busyReason = "Wait for the active background process to finish.";
  const hasConfig = Boolean(state.activeConfigPath);
  const eligibleCbs = Array.from(document.querySelectorAll(".trial-scope-cb:not(:disabled)"));
  const checkedCbs = eligibleCbs.filter((cb) => cb.checked);

  const canSelectAll = !busyJob && eligibleCbs.length > 0 && checkedCbs.length < eligibleCbs.length;
  const selectAllReason = busyJob
    ? busyReason
    : (eligibleCbs.length === 0
      ? "No eligible trials available to select."
      : "All eligible trials are already selected.");
  setButtonGate("btn-select-all-trials", canSelectAll, selectAllReason);

  let saveSelReason = "";
  if (!hasConfig) saveSelReason = "Open or save a workspace in Step 1 (Rig) first.";
  else if (checkedCbs.length === 0) saveSelReason = "Check at least one trial to include in the active run.";
  else if (busyJob) saveSelReason = busyReason;
  setButtonGate("btn-save-trial-selection", !saveSelReason, saveSelReason);
}

export function syncRigIngestCalibGates() {
  const busyJob = Boolean(activeWorkspaceJob());
  const busyReason = "Wait for the active background process to finish.";
  const hasConfig = Boolean(state.activeConfigPath);
  const status = state.pipelineStatus || {};
  const cfg = (state.configSnapshot && state.configSnapshot.config) || {};
  const savedCamsCount = status.cameras_count ?? (Array.isArray(cfg.cameras) ? cfg.cameras.length : 0);
  const totalTrials = status.total_trials ?? ((status.trials && status.trials.length) || 0);

  // Step 1
  setButtonGate("btn-save-full-config", !busyJob, busyReason);

  // Step 2
  let launchReason = "";
  if (ingestMode === "convert") {
    if (busyJob) launchReason = busyReason;
  } else if (!hasConfig) {
    launchReason = "Save your Step 1 (Rig) configuration before importing or adopting workspace trials.";
  } else if (savedCamsCount < 1) {
    launchReason = "Add and save at least one camera in Step 1 (Rig) first.";
  } else if (busyJob) {
    launchReason = busyReason;
  }
  setButtonGate("btn-launch-ingest", !launchReason, launchReason);

  let verifyReason = "";
  if (!hasConfig) verifyReason = "Open or save a workspace in Step 1 (Rig) first.";
  else if (savedCamsCount < 1) verifyReason = "Save at least one camera in Step 1 (Rig) first.";
  else if (totalTrials < 1) verifyReason = "Import or adopt trial videos before verifying synchronization.";
  else if (busyJob) verifyReason = busyReason;
  setButtonGate("btn-verify-sync", !verifyReason, verifyReason);

  let ingestSsimReason = "";
  if (!hasConfig) ingestSsimReason = "Open or save a workspace in Step 1 (Rig) first.";
  else if (totalTrials < 1) ingestSsimReason = "Import trial videos before running an SSIM conversion quality audit.";
  else if (busyJob) ingestSsimReason = busyReason;
  setButtonGate("btn-ingest-ssim", !ingestSsimReason, ingestSsimReason);

  syncTrialScopeButtons();

  // Step 6
  let boardSaveReason = "";
  if (!hasConfig) boardSaveReason = "Create or open a workspace in Step 1 (Rig) first.";
  else if (savedCamsCount < 1) boardSaveReason = "Save your camera names in Step 1 (Rig) before saving board settings.";
  else if (busyJob) boardSaveReason = busyReason;
  setButtonGate("btn-write-calib-toml", !boardSaveReason, boardSaveReason);
  setButtonGate(
    "btn-ingest-calib-videos",
    !boardSaveReason,
    !hasConfig
      ? "Create or open a workspace in Step 1 (Rig) first."
      : (savedCamsCount < 1
        ? "Save your camera names in Step 1 (Rig) before importing calibration videos."
        : busyReason)
  );

  const hasCalibVideos = Boolean(status.has_calibration_videos) || Boolean(status.calibrated);
  let runCalibReason = "";
  if (!hasConfig) runCalibReason = "Create or open a workspace in Step 1 (Rig) first.";
  else if (savedCamsCount < 2) {
    runCalibReason = "Multi-camera 3D calibration requires at least 2 cameras saved in Step 1 (Rig).";
  } else if (!hasCalibVideos) {
    runCalibReason = "Import calibration board recordings above before running Anipose calibration.";
  } else if (busyJob) {
    runCalibReason = busyReason;
  }
  setButtonGate("btn-run-calibrate", !runCalibReason, runCalibReason);
}

function renderTaxonomyLists(preferredRefCam = null) {
  const camChips = document.getElementById("rig-cameras-chips");
  camChips.innerHTML = "";
  localCameras.forEach((cam, idx) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `${escapeHtml(cam)} <button type="button" title="Remove camera" aria-label="Remove ${escapeHtml(cam)}">&times;</button>`;
    chip.querySelector("button").addEventListener("click", () => {
      localCameras.splice(idx, 1);
      setRigDirty(true);
      renderTaxonomyLists();
    });
    camChips.appendChild(chip);
  });

  const refSel = document.getElementById("cfg-ref-camera");
  const prevRef = preferredRefCam || refSel.value;
  refSel.innerHTML = "";
  for (const cam of localCameras) {
    const opt = document.createElement("option");
    opt.value = cam;
    opt.textContent = cam;
    refSel.appendChild(opt);
  }
  if (prevRef && localCameras.includes(prevRef)) refSel.value = prevRef;

  const bpChips = document.getElementById("rig-bodyparts-chips");
  bpChips.innerHTML = "";
  localBodyparts.forEach((bp, idx) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `${escapeHtml(bp)} <button type="button" title="Remove keypoint" aria-label="Remove ${escapeHtml(bp)}">&times;</button>`;
    chip.querySelector("button").addEventListener("click", () => {
      const removed = localBodyparts[idx];
      localBodyparts.splice(idx, 1);
      localSkeleton = localSkeleton.filter((pair) => pair[0] !== removed && pair[1] !== removed);
      setRigDirty(true);
      renderTaxonomyLists();
    });
    bpChips.appendChild(chip);
  });

  populateSkeletonLandmarks();
  renderSkeleton();
  syncCropDrawerCameras(localCameras, refSel.value);
}

function skeletonPairExists(a, b) {
  return localSkeleton.some(([left, right]) =>
    (left === a && right === b) || (left === b && right === a));
}

function populateSkeletonLandmarks() {
  const first = document.getElementById("rig-skel-a");
  const second = document.getElementById("rig-skel-b");
  const landmarks = [...new Set(localBodyparts)];
  function populate(select, fallback) {
    const previous = select.value;
    select.replaceChildren(...landmarks.map((name) => new Option(name, name)));
    select.value = landmarks.includes(previous) ? previous : (fallback || "");
    select.disabled = landmarks.length < 2;
  }
  populate(first, landmarks.find((a) =>
    landmarks.some((b) => a !== b && !skeletonPairExists(a, b))) || landmarks[0]);
  populate(second, landmarks.find((b) => b !== first.value && !skeletonPairExists(first.value, b))
    || landmarks.find((b) => b !== first.value));
}

function updateSkeletonControls() {
  const a = document.getElementById("rig-skel-a").value;
  const b = document.getElementById("rig-skel-b").value;
  const connect = document.getElementById("btn-rig-add-skel");
  const hint = document.getElementById("rig-skeleton-hint");
  connect.disabled = true;
  if (!a || !b) {
    hint.textContent = "Add at least two keypoints to create a connection.";
  } else if (a === b) {
    hint.textContent = "Choose two different landmarks.";
  } else if (skeletonPairExists(a, b)) {
    hint.textContent = `${a} and ${b} are connected.`;
  } else {
    connect.disabled = false;
    hint.textContent = `Connect ${a} to ${b}.`;
  }
}

function renderSkeleton() {
  const skelChips = document.getElementById("rig-skeleton-chips");
  skelChips.innerHTML = "";
  localSkeleton.forEach((pair, idx) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `${escapeHtml(pair[0])} — ${escapeHtml(pair[1])} <button type="button" title="Remove connection">&times;</button>`;
    chip.querySelector("button").addEventListener("click", () => {
      localSkeleton.splice(idx, 1);
      setRigDirty(true);
      renderSkeleton();
    });
    skelChips.appendChild(chip);
  });
  updateSkeletonControls();
}

function activeIngestFolder() {
  const id = ingestMode === "adopt" ? "adopt-source-dir" : "ingest-source-dir";
  return document.getElementById(id)?.value.trim() || "";
}

function truncateSampleValue(val, maxLen = 28) {
  const s = String(val ?? "").trim();
  if (!s) return "";
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}...` : s;
}

function populateSyncColumnPickers(columnsMeta = [], preserveValues = true) {
  const framePicker = document.getElementById("cfg-sync-framecol-picker");
  const tsPicker = document.getElementById("cfg-sync-tscol-picker");
  if (!framePicker || !tsPicker) return;

  const prevFrame = preserveValues ? framePicker.value : "1";
  const prevTs = preserveValues ? tsPicker.value : "3";
  const maxCols = Math.max(5, Array.isArray(columnsMeta) ? columnsMeta.length : 0);

  const buildColLabel = (colNum) => {
    const cm = Array.isArray(columnsMeta) ? columnsMeta.find((c) => Number(c.number_1) === colNum) : null;
    if (!cm) return `Column ${colNum}`;
    const hdr = cm.header ? ` (${cm.header})` : "";
    const sample = truncateSampleValue(cm.sample_value);
    return sample ? `Column ${colNum}${hdr} — ${sample}` : `Column ${colNum}${hdr}`;
  };

  framePicker.innerHTML = "";
  framePicker.appendChild(new Option("None — sequential 1..N", "none"));
  for (let c = 1; c <= maxCols; c++) {
    framePicker.appendChild(new Option(buildColLabel(c), String(c)));
  }
  framePicker.appendChild(new Option("Custom column # or header...", "custom"));

  tsPicker.innerHTML = "";
  for (let c = 1; c <= maxCols; c++) {
    tsPicker.appendChild(new Option(buildColLabel(c), String(c)));
  }
  tsPicker.appendChild(new Option("Custom column # or header...", "custom"));

  if (preserveValues) {
    if (Array.from(framePicker.options).some((o) => o.value === prevFrame)) framePicker.value = prevFrame;
    if (Array.from(tsPicker.options).some((o) => o.value === prevTs)) tsPicker.value = prevTs;
  }
}

function setDelimiterControlsFromConfig(delim) {
  const sel = document.getElementById("cfg-sync-delimiter-select");
  const inp = document.getElementById("cfg-sync-delimiter");
  if (!sel || !inp) return;
  if (delim === null || delim === undefined || delim === "") {
    sel.value = "";
    inp.value = "";
    inp.classList.add("hidden");
  } else if (delim === "\t" || delim === "\\t" || delim === "tab") {
    sel.value = "tab";
    inp.value = "\\t";
    inp.classList.add("hidden");
  } else if (delim === "," || delim === "comma") {
    sel.value = ",";
    inp.value = ",";
    inp.classList.add("hidden");
  } else if (delim === " " || delim === "\\s+" || delim === "space" || delim === "whitespace") {
    sel.value = "space";
    inp.value = " ";
    inp.classList.add("hidden");
  } else if (delim === ";" || delim === "semicolon") {
    sel.value = ";";
    inp.value = ";";
    inp.classList.add("hidden");
  } else {
    sel.value = "custom";
    inp.value = String(delim);
    inp.classList.remove("hidden");
  }
}

function getDelimiterForConfig() {
  const sel = document.getElementById("cfg-sync-delimiter-select");
  const inp = document.getElementById("cfg-sync-delimiter");
  if (!sel) return null;
  if (sel.value === "") return null;
  if (sel.value === "tab" || sel.value === "\\t") return "\t";
  if (sel.value === ",") return ",";
  if (sel.value === "space") return "\\s+";
  if (sel.value === ";") return ";";
  const custom = (inp?.value || "").trim();
  return custom || (inp?.value === " " ? "\\s+" : null);
}

function setFrameColUIFromSpec(specCol) {
  const picker = document.getElementById("cfg-sync-framecol-picker");
  const customInp = document.getElementById("cfg-sync-framecol");
  if (!picker || !customInp) return;
  if (specCol === null || specCol === undefined || specCol === "" || String(specCol).toLowerCase() === "none") {
    picker.value = "none";
    customInp.value = "";
    customInp.classList.add("hidden");
    return;
  }
  const str = String(specCol).trim();
  if (/^\d+$/.test(str)) {
    const col1 = String(Number(str) + 1);
    if (!Array.from(picker.options).some((o) => o.value === col1)) {
      picker.insertBefore(new Option(`Column ${col1}`, col1), picker.lastElementChild);
    }
    picker.value = col1;
    customInp.value = col1;
    customInp.classList.add("hidden");
  } else {
    picker.value = "custom";
    customInp.value = str;
    customInp.classList.remove("hidden");
  }
}

function setTimestampColUIFromSpec(specCol) {
  const picker = document.getElementById("cfg-sync-tscol-picker");
  const customInp = document.getElementById("cfg-sync-tscol");
  if (!picker || !customInp) return;
  const str = String(specCol ?? 2).trim();
  if (/^\d+$/.test(str)) {
    const col1 = String(Number(str) + 1);
    if (!Array.from(picker.options).some((o) => o.value === col1)) {
      picker.insertBefore(new Option(`Column ${col1}`, col1), picker.lastElementChild);
    }
    picker.value = col1;
    customInp.value = col1;
    customInp.classList.add("hidden");
  } else {
    picker.value = "custom";
    customInp.value = str;
    customInp.classList.remove("hidden");
  }
}

function getFrameColForSpec() {
  const picker = document.getElementById("cfg-sync-framecol-picker");
  const customInp = document.getElementById("cfg-sync-framecol");
  if (!picker || picker.value === "none") return null;
  const raw = (picker.value === "custom" ? customInp?.value || "" : picker.value).trim();
  if (!raw || raw.toLowerCase() === "none") return null;
  if (/^\d+$/.test(raw)) {
    const n = Number(raw);
    if (n < 1) {
      throw new Error("Frame Number Column starts at 1 (use Column 1 for the leftmost column, or select None).");
    }
    return n - 1;
  }
  return raw;
}

function getTimestampColForSpec() {
  const picker = document.getElementById("cfg-sync-tscol-picker");
  const customInp = document.getElementById("cfg-sync-tscol");
  if (!picker) return 2;
  const raw = (picker.value === "custom" ? customInp?.value || "" : picker.value).trim();
  if (!raw) return 2;
  if (/^\d+$/.test(raw)) {
    const n = Number(raw);
    if (n < 1) {
      throw new Error("Timestamp Column starts at 1 (use Column 1 for the leftmost column).");
    }
    return n - 1;
  }
  return raw;
}

function clearSyncDetectionPanel() {
  syncInspectData = null;
  const panel = document.getElementById("sync-detection-panel");
  if (panel) {
    panel.innerHTML = "";
    panel.classList.add("hidden");
  }
}

function applyDetectionToSyncControls(det) {
  if (!det) return;
  const modeSel = document.getElementById("cfg-sync-mode");
  if (modeSel && modeSel.value !== "video_only") {
    const targetPreset = det.recommended_ui_preset || det.recommended_mode || "aol_tsv";
    if (Array.from(modeSel.options).some((o) => o.value === targetPreset)) {
      modeSel.value = targetPreset;
    }
  }
  document.getElementById("cfg-sync-pattern").value = det.pattern || "";
  if (det.recommended_mode === "aol_tsv") {
    setDelimiterControlsFromConfig(null);
  } else {
    setDelimiterControlsFromConfig(det.delimiter_key === "space" ? "space" : det.delimiter || null);
  }
  populateSyncColumnPickers(det.columns || [], false);
  setFrameColUIFromSpec(det.frame_col_index_0 !== undefined ? det.frame_col_index_0 : det.frame_col);
  setTimestampColUIFromSpec(det.timestamp_col_index_0 !== undefined ? det.timestamp_col_index_0 : (det.timestamp_col ?? 2));
  if (det.time_unit) {
    document.getElementById("cfg-sync-unit").value = det.time_unit;
  }
  const unitHint = document.getElementById("cfg-sync-unit-hint");
  if (unitHint) unitHint.classList.toggle("hidden", !det.is_datetime);
  if (det.parse_ok === false) {
    manualSyncExpanded = true;
  }
  toggleGenericSyncFields();
}

function renderSyncDetectionPanel(data) {
  const panel = document.getElementById("sync-detection-panel");
  if (!panel) return;
  const mode = document.getElementById("cfg-sync-mode")?.value;
  if (!data || ingestMode === "convert" || mode === "video_only") {
    panel.classList.add("hidden");
    panel.innerHTML = "";
    return;
  }

  const candidates = data.candidates || [];
  const selected = data.selected_candidate || null;
  const det = data.detection || null;
  panel.classList.remove("hidden");

  if (candidates.length === 0) {
    panel.innerHTML = `
      <div class="sync-detect-header">
        <strong style="font-size: 13px;">No <code>.txt</code>, <code>.csv</code>, or <code>.tsv</code> files found in scanned trial folders</strong>
        <button type="button" id="btn-toggle-manual-sync" class="btn btn-secondary btn-sm" title="Configure manual filename pattern, column separator, and 1-based column numbers">${
          manualSyncExpanded ? "Hide Manual Options" : "Manual Pattern & Columns"
        }</button>
      </div>
      <div class="field-hint">If these recordings were hardware-synchronized without timestamp sidecar files, choose <strong>Externally Synchronized Videos</strong> above.</div>
    `;
    panel.querySelector("#btn-toggle-manual-sync")?.addEventListener("click", () => {
      manualSyncExpanded = !manualSyncExpanded;
      toggleGenericSyncFields();
      renderSyncDetectionPanel(syncInspectData);
    });
    return;
  }

  const statusPill = det?.parse_ok
    ? `<span class="hig-pill pill-done" title="Sample timestamp file parsed cleanly">Format Detected</span>`
    : `<span class="hig-pill pill-failed" title="${escapeHtml(det?.parse_error || "Adjust separator or column numbers below")}">Needs Column Check</span>`;

  const candButtons = candidates
    .map((c) => {
      const isSelected = selected && c.id === selected.id;
      const meta = c.is_camera_sidecar
        ? `${c.matched_camera_count} camera${c.matched_camera_count === 1 ? "" : "s"} (${c.matched_cameras.join(", ")})`
        : "non-camera file";
      const tip = c.is_camera_sidecar
        ? `Use ${c.pattern} across cameras (sample: ${c.sample_file_name})`
        : `Inspect ${c.sample_file_name} (does not match a camera name; use a {camera} sidecar for multi-camera sync)`;
      return `
        <button type="button" class="sync-candidate-btn ${isSelected ? "active" : ""}"
          data-cand-pattern="${escapeHtml(c.pattern)}"
          data-cand-file="${escapeHtml(c.sample_file)}"
          title="${escapeHtml(tip)}">
          <span>${escapeHtml(c.pattern)}</span>
          <span class="sync-candidate-meta">· ${escapeHtml(meta)}</span>
        </button>
      `;
    })
    .join("");

  let formatSummaryHtml = "";
  let previewTableHtml = "";
  if (det) {
    const fcLabel = det.frame_col_1based ? `Column ${det.frame_col_1based}` : "Sequential (1..N)";
    const tsLabel = det.timestamp_col_1based ? `Column ${det.timestamp_col_1based}` : String(det.timestamp_col);
    const fpsPart = det.estimated_fps ? `<span>Rate: <strong>~${escapeHtml(det.estimated_fps)} Hz</strong></span>` : "";
    formatSummaryHtml = `
      <div class="sync-format-meta">
        <span>Sample: <strong>${escapeHtml(det.file_name)}</strong></span>
        <span>Time format: <strong>${escapeHtml(det.timestamp_format || "Unknown")}</strong></span>
        <span>Separator: <strong>${escapeHtml(det.delimiter_label || "Auto")}</strong></span>
        <span>Header: <strong>${det.has_header ? "Yes" : "No"}</strong></span>
        <span>Frame: <strong>${escapeHtml(fcLabel)}</strong></span>
        <span>Timestamp: <strong>${escapeHtml(tsLabel)}</strong></span>
        ${fpsPart}
      </div>
      ${det.parse_error ? `<p class="field-hint" style="color: #c91b12; margin: 0 0 8px;">Parse check: ${escapeHtml(det.parse_error)}</p>` : ""}
    `;

    const cols = det.columns || [];
    const rows = det.preview_rows || [];
    if (cols.length > 0 && rows.length > 0) {
      const ths = cols
        .map((cm) => {
          const isFc = det.frame_col_1based === cm.number_1;
          const isTs = det.timestamp_col_1based === cm.number_1;
          const cls = isTs ? "is-ts-col" : isFc ? "is-frame-col" : "";
          const badge = isTs
            ? `<span class="sync-col-role role-ts">Timestamp</span>`
            : isFc
            ? `<span class="sync-col-role role-frame">Frame</span>`
            : "";
          return `<th class="${cls}">${escapeHtml(cm.label)}${badge}</th>`;
        })
        .join("");
      const trs = rows
        .slice(0, 3)
        .map((r) => {
          const tds = cols
            .map((cm, idx) => {
              const isFc = det.frame_col_1based === cm.number_1;
              const isTs = det.timestamp_col_1based === cm.number_1;
              const cls = isTs ? "is-ts-col" : isFc ? "is-frame-col" : "";
              return `<td class="${cls}">${escapeHtml(r.cells?.[idx] ?? "")}</td>`;
            })
            .join("");
          const dtCell =
            r.parsed_offset_ms !== null && r.parsed_offset_ms !== undefined
              ? `${r.parsed_offset_ms} ms`
              : "—";
          return `<tr>${tds}<td>${escapeHtml(dtCell)}</td></tr>`;
        })
        .join("");
      previewTableHtml = `
        <div class="sync-preview-wrap" title="Live parsed preview of the first 3 rows using 1-based column numbering">
          <table class="sync-preview-table">
            <thead><tr>${ths}<th>Parsed Offset</th></tr></thead>
            <tbody>${trs}</tbody>
          </table>
        </div>
      `;
    }
  }

  const showToggleBtn = mode === "aol_tsv" || mode === "bonsai_tsv";
  panel.innerHTML = `
    <div class="sync-detect-header">
      <div class="inline-row">
        <strong style="font-size: 13px;">Discovered Timing Files in Folder</strong>
        ${statusPill}
      </div>
      ${
        showToggleBtn
          ? `<button type="button" id="btn-toggle-manual-sync" class="btn btn-secondary btn-sm" title="Manually choose comma/tab/space/semicolon separator or 1-based frame and timestamp column numbers">${
              manualSyncExpanded ? "Hide Separator & Columns" : "Customize Separator & Columns"
            }</button>`
          : ""
      }
    </div>
    <div class="sync-candidate-list" role="group" aria-label="Discovered timing files">${candButtons}</div>
    ${formatSummaryHtml}
    ${previewTableHtml}
  `;

  panel.querySelector("#btn-toggle-manual-sync")?.addEventListener("click", () => {
    manualSyncExpanded = !manualSyncExpanded;
    toggleGenericSyncFields();
    renderSyncDetectionPanel(syncInspectData);
  });

  panel.querySelectorAll(".sync-candidate-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const folder = activeIngestFolder();
      if (!folder) return;
      inspectSyncFolder(folder, {
        selectedPattern: btn.dataset.candPattern,
        selectedFile: btn.dataset.candFile,
        applyDetectedSettings: true,
      });
    });
  });
}

async function inspectSyncFolder(
  folder,
  { selectedPattern = null, selectedFile = null, applyDetectedSettings = false, useCurrentOverrides = false } = {}
) {
  const cleanFolder = String(folder || "").trim();
  const mode = document.getElementById("cfg-sync-mode")?.value;
  if (!cleanFolder || ingestMode === "convert" || mode === "video_only") {
    clearSyncDetectionPanel();
    return;
  }
  const reqId = ++syncInspectId;
  const cfgPath = state.activeConfigPath;
  try {
    const params = new URLSearchParams({ source_root: cleanFolder });
    if (cfgPath) params.set("config_path", cfgPath);
    if (localCameras.length > 0) params.set("cameras", localCameras.join(","));
    const pat = selectedPattern || (useCurrentOverrides ? document.getElementById("cfg-sync-pattern").value.trim() : "");
    if (pat) params.set("pattern", pat);
    if (selectedFile) params.set("sample_file", selectedFile);

    if (useCurrentOverrides) {
      const delim = getDelimiterForConfig();
      if (delim) params.set("delimiter", delim === "\t" ? "\\t" : delim);
      try {
        const fc = getFrameColForSpec();
        params.set("frame_col", fc === null ? "none" : String(fc));
      } catch (_e) {
        // ignore transient invalid input during typing
      }
      try {
        const tc = getTimestampColForSpec();
        params.set("timestamp_col", String(tc));
      } catch (_e) {
        // ignore transient invalid input during typing
      }
      const unit = document.getElementById("cfg-sync-unit")?.value;
      if (unit) params.set("time_unit", unit);
    }

    const data = await apiGet(`/api/sync/inspect?${params}`);
    if (reqId !== syncInspectId || cfgPath !== state.activeConfigPath) return;
    syncInspectData = data;

    if (data.detection) {
      if (applyDetectedSettings) {
        applyDetectionToSyncControls(data.detection);
      } else {
        const curFc = (() => {
          try { return getFrameColForSpec(); } catch (_e) { return 0; }
        })();
        const curTc = (() => {
          try { return getTimestampColForSpec(); } catch (_e) { return 2; }
        })();
        populateSyncColumnPickers(data.detection.columns || [], false);
        setFrameColUIFromSpec(curFc);
        setTimestampColUIFromSpec(curTc);
        const unitHint = document.getElementById("cfg-sync-unit-hint");
        if (unitHint) unitHint.classList.toggle("hidden", !data.detection.is_datetime);
      }
    }
    renderSyncDetectionPanel(data);
  } catch (_err) {
    if (reqId === syncInspectId) {
      clearSyncDetectionPanel();
    }
  }
}

function toggleGenericSyncFields() {
  const mode = document.getElementById("cfg-sync-mode").value;
  const converting = ingestMode === "convert";
  document.getElementById("external-sync-field").classList.toggle("hidden", mode !== "video_only" || converting);
  const showManual =
    !converting &&
    mode !== "video_only" &&
    (mode === "generic_table" || mode === "bonsai_csv" || manualSyncExpanded);
  document.getElementById("generic-sync-fields").classList.toggle("hidden", !showManual);

  const detPanel = document.getElementById("sync-detection-panel");
  if (detPanel && (converting || mode === "video_only" || !syncInspectData)) {
    detPanel.classList.add("hidden");
  } else if (detPanel && syncInspectData) {
    detPanel.classList.remove("hidden");
  }

  const hintEl = document.getElementById("sync-mode-hint");
  if (!hintEl) return;
  if (mode === "aol_tsv") {
    hintEl.innerHTML =
      "Default AOL preset: reads per-camera <code>{camera}-relative times.txt</code> logs (Tab-separated: Column 1 = frame, Column 2 = relative ms, Column 3 = <code>DD-MM-YYYY;HH:MM:SS.ffff</code>) and enforces &lt;= 2.0 ms inter-camera drift.";
  } else if (mode === "bonsai_csv") {
    hintEl.innerHTML =
      "Reads per-camera Bonsai CSV timestamp logs (comma-separated ISO-8601 or numeric timestamps) using the filename pattern and 1-based columns below.";
  } else if (mode === "generic_table") {
    hintEl.textContent =
      "Reads per-camera .txt, .csv, or .tsv timestamp tables using the filename pattern, column separator, 1-based column numbers, and time unit below.";
  } else if (mode === "video_only") {
    hintEl.textContent =
      "Compares MP4 playback timing without timestamp files. Triangulation requires confirming independent hardware synchronization.";
  } else {
    hintEl.innerHTML =
      "Reads per-camera <code>*-relative times.txt</code> logs to repair dropped frames and enforce &lt;= 2.0 ms inter-camera drift.";
  }
}

async function saveSyncSettingsToConfig() {
  if (!state.activeConfigPath) return;
  const configPath = state.activeConfigPath;
  const { config: existing } = await getWorkspaceConfig(configPath);
  const uiMode = document.getElementById("cfg-sync-mode").value;
  const backendMode = uiMode === "bonsai_csv" ? "generic_table" : uiMode;
  const frameCol = uiMode === "video_only" ? 0 : getFrameColForSpec();
  const tsCol = uiMode === "video_only" ? 2 : getTimestampColForSpec();
  const tolerance = document.getElementById("cfg-sync-tolerance").valueAsNumber;
  const paths = Object.assign({}, existing.paths || {});
  const rawDir = document.getElementById("ingest-source-dir").value.trim();
  if (rawDir && ingestMode === "ingest") {
    paths.raw_root = rawDir;
  }
  const nextSync = Object.assign({}, existing.sync || {}, {
    mode: backendMode,
    externally_synchronized: uiMode === "video_only" && document.getElementById("cfg-external-sync").checked,
    tolerance_ms: Number.isFinite(tolerance) ? tolerance : 2.0,
    pattern: document.getElementById("cfg-sync-pattern").value.trim() || null,
    delimiter: getDelimiterForConfig(),
    frame_col: frameCol,
    timestamp_col: tsCol,
    time_unit: document.getElementById("cfg-sync-unit").value,
  });
  if (uiMode === "bonsai_csv") {
    nextSync.ui_preset = "bonsai_csv";
  } else {
    delete nextSync.ui_preset;
  }
  await apiPut("/api/config", {
    config_path: configPath,
    baseline: existing,
    config: {
      paths,
      sync: nextSync,
    },
  });
}

async function saveCalibrationBoardConfig() {
  const configPath = state.activeConfigPath;
  const { config: cfg, resolved_paths: resolved } = await getWorkspaceConfig(configPath);
  return apiPost("/api/calibration/config", {
    config_path: configPath,
    calibration_root: cfg.paths?.calibration_root ? resolved.calibration_root : null,
    board_type: calibBoardType,
    board_size: [
      Number(document.getElementById("calib-rows").value) || 6,
      Number(document.getElementById("calib-cols").value) || 9,
    ],
    board_square_side_length: Number(document.getElementById("calib-square-mm").value) || 20.0,
    board_marker_length: Number(document.getElementById("calib-marker-mm").value) || 15.0,
    board_marker_bits: Number(document.getElementById("calib-marker-bits").value) || 4,
    board_dict_number: Number(document.getElementById("calib-dict-num").value) || 50,
    fisheye: document.getElementById("calib-fisheye").checked,
    cameras: cfg.cameras || null,
  });
}

async function previewIngestFolder(input, summary) {
  const folder = input.value.trim();
  const configPath = state.activeConfigPath;
  const request = ++folderPreviewId;
  if (!folder) {
    summary.textContent = "";
    clearSyncDetectionPanel();
    return;
  }
  summary.textContent = "Scanning for trial folders…";
  const isCurrent = () => request === folderPreviewId && input.value.trim() === folder && configPath === state.activeConfigPath;
  if (ingestMode !== "convert" && document.getElementById("cfg-sync-mode")?.value !== "video_only") {
    inspectSyncFolder(folder, { applyDetectedSettings: true });
  }
  try {
    const params = new URLSearchParams({ source_root: folder });
    if (configPath) params.set("config_path", configPath);
    const data = await apiGet(`/api/trials?${params}`);
    if (!isCurrent()) return;
    const adopting = input.id === "adopt-source-dir";
    const count = adopting ? data.trials.filter((trial) => trial.videos.some((name) => /\.mp4$/i.test(name))).length : data.total_trials;
    const kind = adopting ? "MP4 trial" : "candidate trial";
    summary.textContent = `Found ${count} ${kind} folder${count === 1 ? "" : "s"}.`;
  } catch (err) {
    if (isCurrent()) summary.textContent = `Could not scan this folder. ${err.message}`;
  }
}

function bindRigWizardEvents() {
  // Shared Browse triggers across Steps 1, 2, 6
  document.querySelectorAll("#step-setup [data-browse-target], #step-ingest [data-browse-target], #step-calibrate [data-browse-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById(btn.dataset.browseTarget);
      openFolderBrowser(input.value, (chosen) => {
        input.value = chosen;
        input.dispatchEvent(new Event("input", { bubbles: true }));
        if (input.matches("#ingest-source-dir, #adopt-source-dir")) input.dispatchEvent(new Event("change"));
      });
    });
  });

  // Step 1: Cameras, Keypoints, Skeleton, Folder Layout & Virtual Mirror Toggle
  document.getElementById("rig-config-card").addEventListener("input", (ev) => {
    if (ev.target && ev.target.matches("#rig-new-camera, #rig-new-bodypart")) return;
    setRigDirty(true);
    if (ev.target && ev.target.matches("#cfg-analysis-root, #cfg-raw-root, #cfg-projects-root, #cfg-model-dir, #cfg-calib-root")) {
      renderResolvedFolderLayout();
    }
  });

  const commitListInput = (inputId, targetList, { trailingOnly = false } = {}) => {
    const inp = document.getElementById(inputId);
    if (!inp) return 0;
    let toParse = inp.value;
    let remainder = "";
    if (trailingOnly) {
      if (!/[,;\r\n]/.test(toParse)) return 0;
      const m = toParse.match(/^([\s\S]*[,;\r\n])([\s\S]*)$/);
      if (!m) return 0;
      toParse = m[1];
      remainder = m[2].replace(/^\s+/, "");
    }
    const tokens = splitMultiTokens(toParse);
    inp.value = remainder;
    let added = 0;
    for (const tok of tokens) {
      if (!targetList.includes(tok)) {
        targetList.push(tok);
        added++;
      }
    }
    if (added > 0) {
      setRigDirty(true);
      renderTaxonomyLists();
    }
    return added;
  };

  const bindMultiTokenInput = (inputId, targetList) => {
    const inp = document.getElementById(inputId);
    inp.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        commitListInput(inputId, targetList);
      }
    });
    inp.addEventListener("input", () => {
      commitListInput(inputId, targetList, { trailingOnly: true });
    });
    inp.addEventListener("paste", (ev) => {
      const text = ev.clipboardData?.getData("text") || "";
      if (/[,;\r\n]/.test(text)) {
        ev.preventDefault();
        const start = inp.selectionStart ?? inp.value.length;
        const end = inp.selectionEnd ?? inp.value.length;
        inp.value = `${inp.value.slice(0, start)}${text}${inp.value.slice(end)}`;
        commitListInput(inputId, targetList);
      }
    });
  };

  const addCamera = () => commitListInput("rig-new-camera", localCameras);
  const addBodypart = () => commitListInput("rig-new-bodypart", localBodyparts);

  document.getElementById("btn-rig-add-camera").addEventListener("click", addCamera);
  bindMultiTokenInput("rig-new-camera", localCameras);
  document.getElementById("cfg-ref-camera").addEventListener("change", (ev) => {
    setRigDirty(true);
    syncCropDrawerCameras(localCameras, ev.target.value);
  });

  document.getElementById("btn-rig-add-bodypart").addEventListener("click", addBodypart);
  bindMultiTokenInput("rig-new-bodypart", localBodyparts);

  for (const id of ["rig-skel-a", "rig-skel-b"]) {
    document.getElementById(id).addEventListener("change", updateSkeletonControls);
  }
  document.getElementById("btn-rig-add-skel").addEventListener("click", () => {
    const a = document.getElementById("rig-skel-a").value;
    const b = document.getElementById("rig-skel-b").value;
    if (a && b && a !== b && !skeletonPairExists(a, b)) {
      localSkeleton.push([a, b]);
      setRigDirty(true);
      renderSkeleton();
    }
  });

  document.getElementById("toggle-virtual-cameras").addEventListener("change", (ev) => {
    ev.target.dataset.userToggled = "true";
    applyVirtualCameraToggleState();
  });

  document.getElementById("btn-save-full-config").addEventListener("click", async () => {
    addCamera();
    addBodypart();
    const analysisRoot = document.getElementById("cfg-analysis-root").value.trim();
    let configPath = state.activeConfigPath;
    if (!configPath && !analysisRoot) {
      showToast("Choose a Workspace / Base Run Folder first.", true);
      return;
    }

    await runButtonAction(
      "btn-save-full-config",
      async () => {
        let existing = state.configSnapshot?.config || {};
        let cameras = [...localCameras];
        let bodyparts = [...localBodyparts];
        let skeleton = [...localSkeleton];
        const refCam = document.getElementById("cfg-ref-camera").value;
        if (!configPath && analysisRoot) {
          try {
            const opened = await apiPost("/api/projects/open", {
              config_path: analysisRoot,
              create_if_missing: true,
            });
            configPath = opened.config_path;
            existing = opened.config || {};
            if (cameras.length === 0) cameras = existing.cameras || [];
            if (bodyparts.length === 0) {
              bodyparts = existing.bodyparts || [];
              skeleton = existing.skeleton || [];
            }
          } catch (err) {
            showToast(err.message, true);
            return false;
          }
        }

        try {
          ({ config: existing } = await getWorkspaceConfig(configPath));
        } catch (err) {
          showToast(err.message, true);
          return false;
        }
        const paths = { ...existing.paths };
        const rawRoot = document.getElementById("cfg-raw-root").value.trim();
        const projRoot = document.getElementById("cfg-projects-root").value.trim();
        const modelDir = document.getElementById("cfg-model-dir").value.trim();
        const calibRoot = document.getElementById("cfg-calib-root").value.trim();
        if (rawRoot) paths.raw_root = rawRoot;
        if (analysisRoot) {
          if (paths.analysis_root && paths.analysis_root !== analysisRoot) {
            delete paths.active_analysis_root;
            delete paths.selected_trials;
            delete paths.trial_scope;
          }
          paths.analysis_root = analysisRoot;
        }
        if (projRoot) paths.projects_root = projRoot;
        if (modelDir) paths.model_dir = modelDir;
        else delete paths.model_dir;
        if (calibRoot) paths.calibration_root = calibRoot;

        const updated = {
          paths,
          cameras,
          reference_camera:
            refCam || (cameras.includes(existing.reference_camera) ? existing.reference_camera : cameras[0]),
          bodyparts,
          skeleton,
          annotation: Object.assign({}, existing.annotation || {}, {
            scorer:
              document.getElementById("cfg-scorer").value.trim() ||
              existing.annotation?.scorer ||
              "researcher",
          }),
        };

        try {
          await apiPut("/api/config", { config_path: configPath, baseline: existing, config: updated });
          lastRigSavedAt = formatActionTimestamp();
          lastRigSavedConfigPath = configPath;
          rigDirty = false;
          showToast("Rig configuration saved.");
          await reloadWorkspace();
          setRigDirty(false);
          return true;
        } catch (err) {
          showToast(`Could not save rig configuration: ${err.message}`, true);
          return false;
        }
      },
      {
        busyLabel: "Saving...",
        doneLabel: "Saved",
        badgeId: "rig-save-status",
        savedBadgeText: "Saved",
      }
    );
  });

  // Step 2: Ingest / Adopt & Sync
  for (const [inputId, summaryId] of [["ingest-source-dir", "raw-preview-summary"], ["adopt-source-dir", "adopt-preview-summary"]]) {
    const input = document.getElementById(inputId);
    const summary = document.getElementById(summaryId);
    input.addEventListener("input", () => {
      input.dataset.editedFor = state.activeConfigPath || "";
      ++folderPreviewId;
      summary.textContent = "";
    });
    input.addEventListener("change", () => previewIngestFolder(input, summary));
  }
  document.querySelectorAll("[data-ingest-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setIngestMode(btn.dataset.ingestMode);
      if (ingestMode === "convert") state.workflow = "convert";
      else if (state.workflow === "convert") state.workflow = null;
      updateStepperAndProgress();
    });
  });

  document.getElementById("cfg-sync-mode").addEventListener("change", () => {
    const mode = document.getElementById("cfg-sync-mode").value;
    manualSyncExpanded = false;
    if (mode === "bonsai_csv") {
      const patInp = document.getElementById("cfg-sync-pattern");
      if (!patInp.value.trim() || patInp.value.trim() === "{camera}-relative times.txt") {
        patInp.value = "{camera}_timestamps.csv";
      }
      if (!getDelimiterForConfig()) {
        setDelimiterControlsFromConfig(",");
      }
    } else if (mode === "aol_tsv" || mode === "bonsai_tsv") {
      const patInp = document.getElementById("cfg-sync-pattern");
      if (patInp.value.trim() === "{camera}_timestamps.csv") {
        patInp.value = "";
      }
      setDelimiterControlsFromConfig(null);
      setFrameColUIFromSpec(0);
      setTimestampColUIFromSpec(2);
    }
    toggleGenericSyncFields();
    const activeSource = activeIngestFolder();
    if (mode !== "video_only" && activeSource && ingestMode !== "convert") {
      inspectSyncFolder(activeSource, { applyDetectedSettings: false, useCurrentOverrides: true });
    } else if (mode === "video_only") {
      clearSyncDetectionPanel();
    }
  });

  const refreshLiveManualPreview = () => {
    const folder = activeIngestFolder();
    if (!folder || ingestMode === "convert" || document.getElementById("cfg-sync-mode").value === "video_only") return;
    inspectSyncFolder(folder, {
      selectedFile: syncInspectData?.selected_candidate?.sample_file || null,
      applyDetectedSettings: false,
      useCurrentOverrides: true,
    });
  };

  document.getElementById("cfg-sync-delimiter-select").addEventListener("change", (ev) => {
    const customInp = document.getElementById("cfg-sync-delimiter");
    const isCustom = ev.target.value === "custom";
    customInp.classList.toggle("hidden", !isCustom);
    if (!isCustom) {
      customInp.value = ev.target.value === "space" ? " " : ev.target.value;
    } else if (!customInp.value) {
      customInp.focus();
    }
    refreshLiveManualPreview();
  });
  document.getElementById("cfg-sync-delimiter").addEventListener("change", refreshLiveManualPreview);

  document.getElementById("cfg-sync-framecol-picker").addEventListener("change", (ev) => {
    const customInp = document.getElementById("cfg-sync-framecol");
    const isCustom = ev.target.value === "custom";
    customInp.classList.toggle("hidden", !isCustom);
    if (!isCustom) {
      customInp.value = ev.target.value === "none" ? "" : ev.target.value;
    } else {
      customInp.focus();
    }
    refreshLiveManualPreview();
  });
  document.getElementById("cfg-sync-framecol").addEventListener("change", refreshLiveManualPreview);

  document.getElementById("cfg-sync-tscol-picker").addEventListener("change", (ev) => {
    const customInp = document.getElementById("cfg-sync-tscol");
    const isCustom = ev.target.value === "custom";
    customInp.classList.toggle("hidden", !isCustom);
    if (!isCustom) {
      customInp.value = ev.target.value;
    } else {
      customInp.focus();
    }
    refreshLiveManualPreview();
  });
  document.getElementById("cfg-sync-tscol").addEventListener("change", refreshLiveManualPreview);
  document.getElementById("cfg-sync-unit").addEventListener("change", refreshLiveManualPreview);
  document.getElementById("cfg-sync-pattern").addEventListener("change", refreshLiveManualPreview);

  document.getElementById("btn-preview-raw-trials").addEventListener("click", async () => {
    const input = document.getElementById("ingest-source-dir");
    if (!input.value.trim()) {
      showToast("Choose a Raw Recordings Folder first.", true);
      return;
    }
    await runButtonAction(
      "btn-preview-raw-trials",
      () => previewIngestFolder(input, document.getElementById("raw-preview-summary")),
      { busyLabel: "Scanning...", doneLabel: "Scanned", doneMs: 1200 }
    );
  });

  document.getElementById("btn-preview-adopt-trials").addEventListener("click", async () => {
    const input = document.getElementById("adopt-source-dir");
    if (!input.value.trim()) {
      showToast("Choose an Existing MP4 Trials Folder first.", true);
      return;
    }
    await runButtonAction(
      "btn-preview-adopt-trials",
      () => previewIngestFolder(input, document.getElementById("adopt-preview-summary")),
      { busyLabel: "Scanning...", doneLabel: "Scanned", doneMs: 1200 }
    );
  });

  document.getElementById("btn-launch-ingest").addEventListener("click", async () => {
    const button = document.getElementById("btn-launch-ingest");
    const configPath = state.activeConfigPath;
    button.disabled = true;
    try {
      if (ingestMode === "adopt") {
        if (!configPath) {
          showToast("Configure and save Step 1 (Rig) before adopting workspace trials.", true);
          return;
        }
        const adoptDir = document.getElementById("adopt-source-dir").value.trim();
        if (!adoptDir) {
          showToast("Choose the folder containing the existing MP4 trials.", true);
          return;
        }
        const previewParams = new URLSearchParams({ config_path: configPath, source_root: adoptDir });
        const preview = await apiGet(`/api/trials?${previewParams}`);
        if (!preview.trials.some((trial) => trial.videos.some((name) => /\.mp4$/i.test(name)))) {
          showToast("No matching MP4 trials were found in the selected folder.", true);
          return;
        }
        const force = document.getElementById("ingest-force").checked;
        const configFolder = configPath.replace(/[/\\][^/\\]+$/, "");
        if (force && sameFolder(preview.root, configFolder)) {
          showToast("Use Verify Sync for this folder. Forced adoption would replace the open workspace config.", true);
          return;
        }
        await saveSyncSettingsToConfig();
        const res = await apiPost("/api/pipeline/run-sequence", {
          config_path: configPath,
          steps: ["adopt", "preflight"],
          analysis_root: preview.root,
          force,
        });
        showToast("Adopting and verifying existing MP4 trials...");
        await focusJobInTerminal(res.job);
        const job = await waitForJob(res.job);
        if (job.status !== "completed") {
          showToast(`Adoption ${job.status}. The active run has not changed.`, true);
          return;
        }
        if (state.activeConfigPath !== configPath) {
          showToast("Adoption finished. Open its original workspace to select the imported folder.");
          return;
        }
        const { config } = await getWorkspaceConfig(configPath);
        const paths = { ...config.paths };
        const roots = { ...paths.analysis_roots };
        let run = Object.keys(roots).find((key) => sameFolder(roots[key], preview.root));
        if (!run) {
          const base = preview.root.split(/[/\\]/).filter(Boolean).at(-1) || "Adopted trials";
          run = base;
          let suffix = 2;
          while (Object.hasOwn(roots, run)) run = `${base} (${suffix++})`;
          paths.analysis_roots = { ...roots, [run]: preview.root };
        }
        if (paths.active_analysis_root !== run) {
          delete paths.selected_trials;
          delete paths.trial_scope;
        }
        paths.active_analysis_root = run;
        await apiPut("/api/config", { config_path: configPath, baseline: config, config: { paths } });
        await reloadWorkspace();
        showToast(`Opened adopted run: ${run}.`);
      } else {
        const rawRoot = document.getElementById("ingest-source-dir").value.trim();
        if (!rawRoot) {
          showToast("Choose the Raw Recordings Folder to import.", true);
          return;
        }
        const convertOnly = ingestMode === "convert" || !configPath;
        const workspace = convertOnly ? null : await getWorkspaceConfig(configPath);
        const outRoot = convertOnly
          ? document.getElementById("ingest-output-dir").value.trim()
          : workspace.config.paths?.analysis_root || configPath.replace(/[/\\][^/\\]+$/, "");
        if (!outRoot) {
          showToast("Choose a destination folder first.", true);
          return;
        }
        if (configPath && !convertOnly) {
          await saveSyncSettingsToConfig();
        }
        const syncMode = document.getElementById("cfg-sync-mode").value;
        const smartSync = !convertOnly && syncMode !== "video_only" && document.getElementById("ingest-smart-sync").checked;
        const crfField = document.getElementById("ingest-crf");
        if (!crfField.reportValidity()) return;
        const res = await apiPost("/api/ingest", {
          config_path: configPath || null,
          dropzones: [rawRoot],
          output_dir: outRoot || null,
          workers: Number(document.getElementById("ingest-workers").value) || 3,
          crf: crfField.value === "" ? 15 : crfField.valueAsNumber,
          gop: Number(document.getElementById("ingest-gop").value) || 1,
          smart_sync: smartSync,
          force: document.getElementById("ingest-force").checked,
          flexible_layout: true,
          convert_only: convertOnly,
        });
        showToast(
          convertOnly
            ? "Started standalone video conversion."
            : "Started video import and synchronization check."
        );
        await focusJobInTerminal(res.job);
      }
    } catch (err) {
      showToast(`Import failed: ${err.message}`, true);
    } finally {
      syncRigIngestCalibGates();
    }
  });

  document.getElementById("btn-verify-sync").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    await runButtonAction(
      "btn-verify-sync",
      async () => {
        try {
          await saveSyncSettingsToConfig();
          const res = await apiPost("/api/pipeline/run", {
            config_path: state.activeConfigPath,
            target_type: "step",
            target_name: "preflight",
            force: true,
          });
          showToast("Verifying synchronization across trials...");
          await focusJobInTerminal(res.job);
          return true;
        } catch (err) {
          showToast(err.message, true);
          return false;
        }
      },
      { busyLabel: "Starting..." }
    );
  });

  document.getElementById("btn-ingest-ssim").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    await runButtonAction(
      "btn-ingest-ssim",
      async () => {
        try {
          const rawDir = document.getElementById("ingest-source-dir").value.trim() || null;
          const res = await apiPost("/api/pipeline/run", {
            config_path: state.activeConfigPath,
            target_type: "ssim-audit",
            raw_root: rawDir,
          });
          showToast("Running SSIM video quality audit...");
          await focusJobInTerminal(res.job);
          return true;
        } catch (err) {
          showToast(err.message, true);
          return false;
        }
      },
      { busyLabel: "Starting..." }
    );
  });

  document.getElementById("btn-select-all-trials").addEventListener("click", () => {
    let changed = false;
    document.querySelectorAll(".trial-scope-cb:not(:disabled)").forEach((cb) => {
      if (!cb.checked) changed = true;
      cb.checked = true;
    });
    if (changed) {
      setInlineSaveBadge("trial-selection-status", "dirty", "Unsaved changes");
    }
    syncTrialScopeButtons();
  });

  document.getElementById("btn-save-trial-selection").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    const allCbs = Array.from(document.querySelectorAll(".trial-scope-cb:not(:disabled)"));
    const checked = allCbs.filter((cb) => cb.checked).map((cb) => cb.dataset.rel);
    if (checked.length === 0) {
      showToast("Select at least one trial. An empty selection would include all trials.", true);
      return;
    }
    const selected = checked.length === allCbs.length ? [] : checked;
    await runButtonAction(
      "btn-save-trial-selection",
      async () => {
        try {
          await apiPost("/api/config/active-run", {
            config_path: state.activeConfigPath,
            selected_trials: selected,
          });
          showToast(
            selected.length === 0
              ? "All verified trials included."
              : `Saved selection (${selected.length} trial(s) active).`
          );
          await refreshIngestStep();
          return true;
        } catch (err) {
          showToast(err.message, true);
          return false;
        }
      },
      {
        busyLabel: "Saving...",
        doneLabel: "Saved",
        badgeId: "trial-selection-status",
        savedBadgeText: "Selection saved",
      }
    );
  });

  // Step 6: Calibrate
  const markCalibBoardDirty = () => {
    setInlineSaveBadge("calib-board-save-status", "dirty", "Unsaved board edits");
  };
  document.querySelectorAll("[data-calib-board]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setCalibBoardType(btn.dataset.calibBoard);
      markCalibBoardDirty();
    });
  });
  for (const calibFieldId of [
    "calib-rows",
    "calib-cols",
    "calib-square-mm",
    "calib-marker-mm",
    "calib-marker-bits",
    "calib-dict-num",
    "calib-fisheye",
  ]) {
    document.getElementById(calibFieldId)?.addEventListener("input", markCalibBoardDirty);
    document.getElementById(calibFieldId)?.addEventListener("change", markCalibBoardDirty);
  }

  document.getElementById("btn-write-calib-toml").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    await runButtonAction(
      "btn-write-calib-toml",
      async () => {
        try {
          const res = await saveCalibrationBoardConfig();
          lastCalibBoardSavedAt = formatActionTimestamp();
          lastCalibBoardConfigPath = state.activeConfigPath;
          document.getElementById("cfg-calib-root").value = res.calibration_root;
          showToast("Saved calibration board configuration.");
          await refreshCalibrateStep();
          return true;
        } catch (err) {
          showToast(`Could not save board configuration: ${err.message}`, true);
          return false;
        }
      },
      {
        busyLabel: "Saving...",
        doneLabel: "Saved",
        badgeId: "calib-board-save-status",
        savedBadgeText: "Board saved",
      }
    );
  });

  document.getElementById("btn-run-calibrate").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    await runButtonAction(
      "btn-run-calibrate",
      async () => {
        try {
          const saved = await saveCalibrationBoardConfig();
          lastCalibBoardSavedAt = formatActionTimestamp();
          lastCalibBoardConfigPath = state.activeConfigPath;
          setInlineSaveBadge("calib-board-save-status", "saved", "Board saved");
          document.getElementById("cfg-calib-root").value = saved.calibration_root;
          const res = await apiPost("/api/pipeline/run", {
            config_path: state.activeConfigPath,
            target_type: "step",
            target_name: "calibrate",
            force: document.getElementById("calib-force").checked,
          });
          showToast("Started camera calibration.");
          await focusJobInTerminal(res.job);
          return true;
        } catch (err) {
          showToast(`Calibration failed to start: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Starting..." }
    );
  });

  document.getElementById("btn-ingest-calib-videos").addEventListener("click", async () => {
    const calibSrc = document.getElementById("calib-source-dir").value.trim();
    const configPath = state.activeConfigPath;
    if (!configPath) {
      showToast("Open a workspace before importing calibration videos.", true);
      return;
    }
    if (!calibSrc) {
      showToast("Choose the Calibration Recordings Folder first.", true);
      return;
    }
    await runButtonAction(
      "btn-ingest-calib-videos",
      async () => {
        try {
          const [{ config }, calibration] = await Promise.all([
            getWorkspaceConfig(configPath),
            apiGet(`/api/calibration/config?config_path=${encodeURIComponent(configPath)}`),
          ]);
          if (!config.cameras?.length) {
            showToast("Save the camera rig before importing calibration videos.", true);
            return false;
          }
          const res = await apiPost("/api/ingest", {
            config_path: configPath,
            calibration_source: calibSrc,
            calibration_root: calibration.calibration_root,
            force: document.getElementById("calib-force").checked,
          });
          showToast("Importing calibration videos...");
          await focusJobInTerminal(res.job);
          return true;
        } catch (err) {
          showToast(err.message, true);
          return false;
        }
      },
      { busyLabel: "Importing..." }
    );
  });
}

function sameFolder(first, second) {
  const normalize = (path) => {
    const clean = path.replace(/\\/g, "/").replace(/\/+$/, "");
    return /^[a-z]:|^\/\//i.test(clean) ? clean.toLowerCase() : clean;
  };
  return normalize(first) === normalize(second);
}
