import {
  apiGet,
  apiPost,
  apiPut,
  escapeHtml,
  focusJobInTerminal,
  getWorkspaceConfig,
  openFolderBrowser,
  refreshPipelineStatus,
  reloadWorkspace,
  renderStepFooter,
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
let ingestMode = "ingest";
let folderPreviewId = 0;
let calibBoardType = "checkerboard"; // "checkerboard" | "charuco"

export function initRigWizard() {
  mountStep1Rig();
  mountStep2Ingest();
  mountStep6Calibrate();
  bindRigWizardEvents();
  populateSkeletonLandmarks();
  renderSkeleton();
  syncCropDrawerCameras(localCameras);
  syncStandaloneIngestControls();
}

function mountStep1Rig() {
  const mount = document.getElementById("step-setup-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <div class="step-eyebrow">Step 1 of 8</div>
        <h1 id="heading-step-setup">Configure Camera Rig &amp; Keypoints</h1>
        <p class="step-subtitle">Define your working folder, synchronized camera views, and the anatomical landmarks tracked across every view.</p>
      </div>
    </div>

    <div class="hig-card" id="rig-config-card">
      <div class="form-field">
        <label for="cfg-analysis-root">Working Folder</label>
        <div class="input-action-row">
          <input id="cfg-analysis-root" type="text" placeholder="/path/to/experiment_workspace" title="Root workspace directory storing config.yml, imported trial runs, and exported 3D trajectories" />
          <button class="btn btn-secondary" data-browse-target="cfg-analysis-root" type="button" title="Browse for the workspace working folder">Browse</button>
        </div>
        <p id="rig-working-folder-hint" class="field-hint">Base folder for new imports. The run selector controls the active trial folder.</p>
      </div>

      <div class="form-grid-2" style="align-items: start;">
        <div class="form-field">
          <label for="rig-new-camera">Cameras</label>
          <div id="rig-cameras-chips" class="chip-list"></div>
          <div class="input-action-row">
            <input id="rig-new-camera" type="text" placeholder="Add camera name (e.g. SideCam)" title="Type a camera view identifier matching your recording filenames and press Enter or click Add" />
            <button id="btn-rig-add-camera" class="btn btn-secondary btn-sm" type="button" title="Add camera view identifier to the rig configuration">Add</button>
          </div>
          <p class="field-hint">Match camera names in recording filenames (e.g., <code>SideCam</code>, <code>FrontCam</code>).</p>
        </div>

        <div class="form-field">
          <label for="cfg-ref-camera">Reference Camera</label>
          <select id="cfg-ref-camera" title="Primary camera whose timestamps anchor multi-camera synchronization and synchronized frame sampling"></select>
          <p class="field-hint">Primary camera used as the temporal synchronization anchor.</p>
        </div>
      </div>

      <div class="form-field">
        <label for="rig-new-bodypart">Keypoints</label>
        <div id="rig-bodyparts-chips" class="chip-list"></div>
        <div class="input-action-row">
          <input id="rig-new-bodypart" type="text" placeholder="Add landmark (e.g. head_bar, left_paw)" title="Type an anatomical landmark name (case-sensitive across all camera views) and press Enter or click Add" />
          <button id="btn-rig-add-bodypart" class="btn btn-secondary btn-sm" type="button" title="Add anatomical landmark to the canonical keypoint list">Add</button>
        </div>
        <p class="field-hint">Case-sensitive landmark names shared identically across every camera view.</p>
      </div>

      <div class="switch-row" style="margin-top: 18px;">
        <div>
          <div class="switch-row-title">Split a camera into virtual or mirror views</div>
          <div class="switch-row-desc">Enable when one physical sensor records both a direct view and a reflected mirror view.</div>
        </div>
        <label class="hig-switch" aria-label="Split a camera into virtual or mirror views" title="Open the interactive crop drawer to configure bounding boxes and mirror flips for derived camera views">
          <input type="checkbox" id="toggle-virtual-cameras" title="Toggle Virtual &amp; Mirror Camera Regions crop drawer" />
          <span class="hig-switch-slider"></span>
        </label>
      </div>

      <details class="hig-disclosure">
        <summary title="Expand to connect pairs of keypoints into skeletal edges for labeling and 3D plots">Skeleton Connections</summary>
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

      <details class="hig-disclosure">
        <summary title="Expand to customize default directories for raw recordings, training projects, calibration, or scorer name">Custom Folder Overrides</summary>
        <div class="disclosure-body">
          <div class="form-grid-2">
            <div class="form-field">
              <label for="cfg-raw-root">Raw Video Source Folder</label>
              <div class="input-action-row">
                <input id="cfg-raw-root" type="text" placeholder="Optional default source folder" title="Optional default source directory pre-filled in Step 2 (Ingest)" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-raw-root" type="button" title="Browse for default raw video source folder">Browse</button>
              </div>
            </div>
            <div class="form-field">
              <label for="cfg-projects-root">Training Projects Folder</label>
              <div class="input-action-row">
                <input id="cfg-projects-root" type="text" placeholder="Defaults to projects/" title="Directory storing extracted annotation frames, CollectedData CSVs, and Lightning Pose datasets" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-projects-root" type="button" title="Browse for training projects folder">Browse</button>
              </div>
            </div>
            <div class="form-field">
              <label for="cfg-calib-root">Calibration Folder</label>
              <div class="input-action-row">
                <input id="cfg-calib-root" type="text" placeholder="Defaults to calibration/" title="Directory storing calibration videos, board config.toml, and solved calibration.toml" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-calib-root" type="button" title="Browse for camera calibration folder">Browse</button>
              </div>
            </div>
            <div class="form-field">
              <label for="cfg-scorer">Annotator Name</label>
              <input id="cfg-scorer" type="text" placeholder="researcher" title="Scorer label written into CollectedData_<scorer>.csv annotation headers" />
            </div>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span class="subtle-caption" id="rig-save-caption">Saves camera and landmark definitions to your workspace configuration.</span>
        <button id="btn-save-full-config" class="btn btn-primary" type="button" title="Save workspace folders, camera list, reference camera, keypoints, and skeleton edges to config.yml">Save Rig Configuration</button>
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

    <div class="hig-card">
      <div class="form-field">
        <span class="field-title">What do you want to do with these videos?</span>
        <div>
          <div class="segmented-control" role="group" aria-label="Video import mode">
            <button type="button" class="seg-btn active" data-ingest-mode="ingest">Import raw recordings</button>
            <button type="button" class="seg-btn" data-ingest-mode="adopt">Use existing MP4s</button>
            <button type="button" class="seg-btn" data-ingest-mode="convert">Convert videos only</button>
          </div>
        </div>
        <p id="ingest-mode-hint" class="field-hint"></p>
      </div>

      <div id="ingest-raw-folder-field" class="form-field">
        <label for="ingest-source-dir">Raw Recordings Folder</label>
        <div class="input-action-row">
          <input id="ingest-source-dir" type="text" placeholder="/path/to/raw_recordings" title="Directory containing raw session recordings (.avi, .mp4, .mkv, or .mov at any folder depth)" />
          <button class="btn btn-secondary" data-browse-target="ingest-source-dir" type="button" title="Browse for raw session recordings folder">Browse</button>
          <button id="btn-preview-raw-trials" class="btn btn-secondary" type="button" title="Scan the selected folder and count candidate trial directories before converting">Scan</button>
        </div>
        <div id="raw-preview-summary" class="field-hint" role="status"></div>
      </div>

      <div id="ingest-standalone-output-field" class="form-field hidden">
        <label for="ingest-output-dir">Destination Output Folder</label>
        <div class="input-action-row">
          <input id="ingest-output-dir" type="text" placeholder="/path/to/converted_output" title="Target folder where converted H.264 MP4 trials and conversion_ledger.csv will be written" />
          <button class="btn btn-secondary" data-browse-target="ingest-output-dir" type="button" title="Browse for destination output folder">Browse</button>
        </div>
        <div class="field-hint">Converted videos go into a new run folder here.</div>
      </div>

      <div id="ingest-adopt-folder-field" class="form-field hidden">
        <label for="adopt-source-dir">Existing MP4 Trials Folder</label>
        <div class="input-action-row">
          <input id="adopt-source-dir" type="text" placeholder="/path/to/preconverted_trials" title="Directory containing pre-converted per-trial MP4 files" />
          <button class="btn btn-secondary" data-browse-target="adopt-source-dir" type="button" title="Browse for pre-converted MP4 trials folder">Browse</button>
        </div>
        <div id="adopt-preview-summary" class="field-hint" role="status"></div>
      </div>

      <div id="ingest-sync-field" class="form-field">
        <label for="cfg-sync-mode">Synchronization Method</label>
        <select id="cfg-sync-mode" title="Choose how inter-camera frame alignment and temporal drift are validated">
          <option value="bonsai_tsv">Bonsai Timestamp File</option>
          <option value="generic_table">Custom CSV / TSV</option>
          <option value="video_only">Externally Synchronized Videos</option>
        </select>
        <p id="sync-mode-hint" class="field-hint">Reads per-camera <code>*-relative times.txt</code> logs to repair dropped frames and enforce &lt;= 2.0 ms inter-camera drift.</p>
        <label id="external-sync-field" class="checkbox-row hidden">
          <input type="checkbox" id="cfg-external-sync"> I have independently verified that these recordings are synchronized.
        </label>
      </div>

      <div id="generic-sync-fields" class="form-grid-4 hidden" style="margin-top: 12px;">
        <div class="form-field">
          <label for="cfg-sync-pattern">Filename Pattern</label>
          <input id="cfg-sync-pattern" type="text" placeholder="{camera}_timestamps.csv" title="Timestamp sidecar filename template using {camera} for the camera name" />
        </div>
        <div class="form-field">
          <label for="cfg-sync-delimiter">Column Separator</label>
          <input id="cfg-sync-delimiter" type="text" placeholder="," title="Column delimiter character in the timestamp file (for example ',' or '\\t')" />
        </div>
        <div class="form-field">
          <label for="cfg-sync-tscol">Timestamp Column</label>
          <input id="cfg-sync-tscol" type="text" value="2" title="Zero-based column index or column header name containing frame timestamps" />
        </div>
        <div class="form-field">
          <label for="cfg-sync-unit">Time Unit</label>
          <select id="cfg-sync-unit" title="Physical time unit of values recorded in the timestamp column">
            <option value="s">Seconds</option>
            <option value="ms">Milliseconds</option>
            <option value="us">Microseconds</option>
            <option value="ns">Nanoseconds</option>
          </select>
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
        <button id="btn-copy-ingest-path" type="button" class="btn btn-secondary btn-sm">Copy Output Path</button>
        <button id="btn-view-ingest-logs" type="button" class="btn btn-secondary btn-sm">View Job Log</button>
        <button id="btn-ingest-result-next" type="button" class="btn btn-primary btn-sm hidden" data-goto-step="step-track">Continue to Tracking</button>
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
            <button id="btn-write-calib-toml" class="btn btn-secondary btn-sm" type="button" title="Write board parameters to <calibration_root>/config.toml without running calibration yet">Save Board Config Only</button>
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

export async function refreshSetupStep() {
  if (!state.activeConfigPath) return;
  const configPath = state.activeConfigPath;
  try {
    const snap = await apiGet(`/api/config?config_path=${encodeURIComponent(configPath)}`);
    if (state.activeConfigPath !== configPath) return;
    state.configSnapshot = snap;
    if (rigDirty && rigConfigPath === configPath) return;
    rigConfigPath = configPath;
    rigDirty = false;
    const cfg = snap.config || {};
    const paths = cfg.paths || {};
    const resolved = snap.resolved_paths || {};

    document.getElementById("cfg-raw-root").value = paths.raw_root || resolved.raw_root || "";
    document.getElementById("cfg-analysis-root").value = paths.analysis_root || resolved.analysis_root || "";
    document.getElementById("rig-working-folder-hint").textContent = paths.active_analysis_root
      ? `Active trial folder: ${resolved.analysis_root}. Saving a different Working Folder switches to that folder.`
      : "Base folder for new imports. The run selector controls the active trial folder.";
    document.getElementById("cfg-projects-root").value = paths.projects_root || resolved.projects_root || "";
    document.getElementById("cfg-calib-root").value = paths.calibration_root || resolved.calibration_root || "";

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
    document.getElementById("cfg-sync-mode").value = sync.mode || "bonsai_tsv";
    document.getElementById("cfg-external-sync").checked = sync.externally_synchronized === true;
    document.getElementById("cfg-sync-tolerance").value = sync.tolerance_ms ?? 2.0;
    document.getElementById("cfg-sync-pattern").value = sync.pattern || "";
    document.getElementById("cfg-sync-delimiter").value = sync.delimiter || "";
    document.getElementById("cfg-sync-tscol").value = sync.timestamp_col ?? 2;
    document.getElementById("cfg-sync-unit").value = sync.time_unit || "s";
    toggleGenericSyncFields();

    const trials = (status && status.trials) || [];
    renderIngestTrialsTable(trials);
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

    document.getElementById("calib-path-caption").textContent = calibInfo.calibration_root
      ? `Calibration folder: ${calibInfo.calibration_root}`
      : "Solves camera intrinsics and extrinsics across all views.";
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
  } else {
    renderIngestTrialsTable(state.pipelineStatus?.trials || []);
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
      syncPill = `<span class="hig-pill pill-neutral" title="${escapeHtml(missing ? `Missing timestamps for ${missing}` : "")}">${label}</span>`;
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
    tbody.appendChild(tr);
  }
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
      rigDirty = true;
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
      rigDirty = true;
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
      rigDirty = true;
      renderSkeleton();
    });
    skelChips.appendChild(chip);
  });
  updateSkeletonControls();
}

function toggleGenericSyncFields() {
  const mode = document.getElementById("cfg-sync-mode").value;
  document.getElementById("external-sync-field").classList.toggle("hidden", mode !== "video_only" || ingestMode === "convert");
  document.getElementById("generic-sync-fields").classList.toggle("hidden", mode !== "generic_table" || ingestMode === "convert");
  const hintEl = document.getElementById("sync-mode-hint");
  if (!hintEl) return;
  if (mode === "generic_table") {
    hintEl.textContent = "Reads per-camera CSV or TSV timestamp files matching the filename pattern, column, and time unit below.";
  } else if (mode === "video_only") {
    hintEl.textContent = "Compares playback timing. Triangulation requires independent confirmation of synchronization.";
  } else {
    hintEl.innerHTML = "Reads per-camera <code>*-relative times.txt</code> logs to repair dropped frames and enforce &lt;= 2.0 ms inter-camera drift.";
  }
}

async function saveSyncSettingsToConfig() {
  if (!state.activeConfigPath) return;
  const configPath = state.activeConfigPath;
  const { config: existing } = await getWorkspaceConfig(configPath);
  const tsColRaw = document.getElementById("cfg-sync-tscol").value.trim();
  const tsCol = /^\d+$/.test(tsColRaw) ? Number(tsColRaw) : tsColRaw;
  const tolerance = document.getElementById("cfg-sync-tolerance").valueAsNumber;
  const paths = Object.assign({}, existing.paths || {});
  const rawDir = document.getElementById("ingest-source-dir").value.trim();
  if (rawDir && ingestMode === "ingest") {
    paths.raw_root = rawDir;
  }
  await apiPut("/api/config", {
    config_path: configPath,
    baseline: existing,
    config: {
      paths,
      sync: Object.assign({}, existing.sync || {}, {
        mode: document.getElementById("cfg-sync-mode").value,
        externally_synchronized: document.getElementById("cfg-sync-mode").value === "video_only" &&
          document.getElementById("cfg-external-sync").checked,
        tolerance_ms: Number.isFinite(tolerance) ? tolerance : 2.0,
        pattern: document.getElementById("cfg-sync-pattern").value.trim() || null,
        delimiter: document.getElementById("cfg-sync-delimiter").value || null,
        timestamp_col: tsCol,
        time_unit: document.getElementById("cfg-sync-unit").value,
      }),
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
    return;
  }
  summary.textContent = "Scanning for trial folders…";
  const isCurrent = () => request === folderPreviewId && input.value.trim() === folder && configPath === state.activeConfigPath;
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

  // Step 1: Cameras, Keypoints, Skeleton & Virtual Mirror Toggle
  document.getElementById("rig-config-card").addEventListener("input", () => {
    rigDirty = true;
  });
  const addCamera = () => {
    const inp = document.getElementById("rig-new-camera");
    const v = inp.value.trim();
    if (v && !localCameras.includes(v)) {
      localCameras.push(v);
      rigDirty = true;
      inp.value = "";
      renderTaxonomyLists();
    }
  };
  document.getElementById("btn-rig-add-camera").addEventListener("click", addCamera);
  document.getElementById("cfg-ref-camera").addEventListener("change", (ev) => {
    rigDirty = true;
    syncCropDrawerCameras(localCameras, ev.target.value);
  });
  document.getElementById("rig-new-camera").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      addCamera();
    }
  });

  const addBodypart = () => {
    const inp = document.getElementById("rig-new-bodypart");
    const v = inp.value.trim();
    if (v && !localBodyparts.includes(v)) {
      localBodyparts.push(v);
      rigDirty = true;
      inp.value = "";
      renderTaxonomyLists();
    }
  };
  document.getElementById("btn-rig-add-bodypart").addEventListener("click", addBodypart);
  document.getElementById("rig-new-bodypart").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      addBodypart();
    }
  });

  for (const id of ["rig-skel-a", "rig-skel-b"]) {
    document.getElementById(id).addEventListener("change", updateSkeletonControls);
  }
  document.getElementById("btn-rig-add-skel").addEventListener("click", () => {
    const a = document.getElementById("rig-skel-a").value;
    const b = document.getElementById("rig-skel-b").value;
    if (a && b && a !== b && !skeletonPairExists(a, b)) {
      localSkeleton.push([a, b]);
      rigDirty = true;
      renderSkeleton();
    }
  });

  document.getElementById("toggle-virtual-cameras").addEventListener("change", (ev) => {
    ev.target.dataset.userToggled = "true";
    applyVirtualCameraToggleState();
  });

  document.getElementById("btn-save-full-config").addEventListener("click", async () => {
    const analysisRoot = document.getElementById("cfg-analysis-root").value.trim();
    let configPath = state.activeConfigPath;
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
        return;
      }
    }
    if (!configPath) {
      showToast("Choose a Working Folder first.", true);
      return;
    }

    try {
      ({ config: existing } = await getWorkspaceConfig(configPath));
    } catch (err) {
      showToast(err.message, true);
      return;
    }
    const paths = { ...existing.paths };
    const rawRoot = document.getElementById("cfg-raw-root").value.trim();
    const projRoot = document.getElementById("cfg-projects-root").value.trim();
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
    if (calibRoot) paths.calibration_root = calibRoot;

    const updated = {
      paths,
      cameras,
      reference_camera: refCam || (cameras.includes(existing.reference_camera) ? existing.reference_camera : cameras[0]),
      bodyparts,
      skeleton,
      annotation: Object.assign({}, existing.annotation || {}, {
        scorer: document.getElementById("cfg-scorer").value.trim() || existing.annotation?.scorer || "researcher",
      }),
    };

    try {
      await apiPut("/api/config", { config_path: configPath, baseline: existing, config: updated });
      rigDirty = false;
      showToast("Rig configuration saved.");
      await reloadWorkspace();
    } catch (err) {
      showToast(`Could not save rig configuration: ${err.message}`, true);
    }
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

  document.getElementById("cfg-sync-mode").addEventListener("change", toggleGenericSyncFields);

  document.getElementById("btn-preview-raw-trials").addEventListener("click", () => {
    const input = document.getElementById("ingest-source-dir");
    if (!input.value.trim()) {
      showToast("Choose a Raw Recordings Folder first.", true);
      return;
    }
    previewIngestFolder(input, document.getElementById("raw-preview-summary"));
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
      button.disabled = false;
    }
  });

  document.getElementById("btn-verify-sync").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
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
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-ingest-ssim").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const rawDir = document.getElementById("ingest-source-dir").value.trim() || null;
      const res = await apiPost("/api/pipeline/run", {
        config_path: state.activeConfigPath,
        target_type: "ssim-audit",
        raw_root: rawDir,
      });
      showToast("Running SSIM video quality audit...");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-select-all-trials").addEventListener("click", () => {
    document.querySelectorAll(".trial-scope-cb:not(:disabled)").forEach((cb) => {
      cb.checked = true;
    });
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
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Step 6: Calibrate
  document.querySelectorAll("[data-calib-board]").forEach((btn) => {
    btn.addEventListener("click", () => setCalibBoardType(btn.dataset.calibBoard));
  });

  document.getElementById("btn-write-calib-toml").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await saveCalibrationBoardConfig();
      document.getElementById("cfg-calib-root").value = res.calibration_root;
      showToast("Saved calibration board configuration.");
      await refreshCalibrateStep();
    } catch (err) {
      showToast(`Could not save board configuration: ${err.message}`, true);
    }
  });

  document.getElementById("btn-run-calibrate").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    try {
      const saved = await saveCalibrationBoardConfig();
      document.getElementById("cfg-calib-root").value = saved.calibration_root;
      const res = await apiPost("/api/pipeline/run", {
        config_path: state.activeConfigPath,
        target_type: "step",
        target_name: "calibrate",
        force: document.getElementById("calib-force").checked,
      });
      showToast("Started camera calibration.");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(`Calibration failed to start: ${err.message}`, true);
    }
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
    try {
      const [{ config }, calibration] = await Promise.all([
        getWorkspaceConfig(configPath),
        apiGet(`/api/calibration/config?config_path=${encodeURIComponent(configPath)}`),
      ]);
      if (!config.cameras?.length) {
        showToast("Save the camera rig before importing calibration videos.", true);
        return;
      }
      const res = await apiPost("/api/ingest", {
        config_path: configPath,
        calibration_source: calibSrc,
        calibration_root: calibration.calibration_root,
        force: document.getElementById("calib-force").checked,
      });
      showToast("Importing calibration videos...");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });
}

function sameFolder(first, second) {
  const normalize = (path) => {
    const clean = path.replace(/\\/g, "/").replace(/\/+$/, "");
    return /^[a-z]:|^\/\//i.test(clean) ? clean.toLowerCase() : clean;
  };
  return normalize(first) === normalize(second);
}
