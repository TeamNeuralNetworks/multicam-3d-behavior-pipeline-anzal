import {
  apiGet,
  apiPost,
  apiPut,
  escapeHtml,
  focusJobInTerminal,
  getStepStatus,
  openFolderBrowser,
  refreshPipelineStatus,
  reloadWorkspace,
  renderStepFooter,
  setWideStudio,
  showToast,
  state,
} from "./app.js";
import { mountCropDrawer, syncCropDrawerCameras, syncCropDrawerFromConfig } from "./crop_drawer.js";

let localCameras = [];
let localBodyparts = [];
let localSkeleton = [];
let rigConfigPath = null;
let rigDirty = false;
let ingestMode = "ingest"; // "ingest" | "adopt"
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
          <input id="cfg-analysis-root" type="text" placeholder="/path/to/experiment_workspace" />
          <button class="btn btn-secondary" data-browse-target="cfg-analysis-root" type="button">Browse</button>
        </div>
      </div>

      <div class="form-grid-2" style="align-items: start;">
        <div class="form-field">
          <label for="rig-new-camera">Cameras</label>
          <div id="rig-cameras-chips" class="chip-list"></div>
          <div class="input-action-row">
            <input id="rig-new-camera" type="text" placeholder="Add camera name (e.g. SideCam)" />
            <button id="btn-rig-add-camera" class="btn btn-secondary btn-sm" type="button">Add</button>
          </div>
        </div>

        <div class="form-field">
          <label for="cfg-ref-camera">Reference Camera</label>
          <select id="cfg-ref-camera"></select>
          <p class="field-hint">Primary camera used as the temporal synchronization anchor.</p>
        </div>
      </div>

      <div class="form-field">
        <label for="rig-new-bodypart">Keypoints</label>
        <div id="rig-bodyparts-chips" class="chip-list"></div>
        <div class="input-action-row">
          <input id="rig-new-bodypart" type="text" placeholder="Add landmark (e.g. head_bar, left_paw)" />
          <button id="btn-rig-add-bodypart" class="btn btn-secondary btn-sm" type="button">Add</button>
        </div>
      </div>

      <div class="switch-row" style="margin-top: 18px;">
        <div>
          <div class="switch-row-title">Split a camera into virtual or mirror views</div>
          <div class="switch-row-desc">Enable when one physical sensor records both a direct view and a reflected mirror view.</div>
        </div>
        <label class="hig-switch" aria-label="Split a camera into virtual or mirror views">
          <input type="checkbox" id="toggle-virtual-cameras" />
          <span class="hig-switch-slider"></span>
        </label>
      </div>

      <details class="hig-disclosure">
        <summary>Skeleton Connections</summary>
        <div class="disclosure-body">
          <div id="rig-skeleton-chips" class="chip-list"></div>
          <div class="input-action-row">
            <select id="rig-skel-a" aria-label="First landmark"></select>
            <select id="rig-skel-b" aria-label="Second landmark"></select>
            <button id="btn-rig-add-skel" class="btn btn-secondary btn-sm" type="button">Connect Landmarks</button>
          </div>
          <div id="rig-skeleton-hint" class="field-hint" role="status"></div>
        </div>
      </details>

      <details class="hig-disclosure">
        <summary>Custom Folder Overrides</summary>
        <div class="disclosure-body">
          <div class="form-grid-2">
            <div class="form-field">
              <label for="cfg-raw-root">Raw Video Source Folder</label>
              <div class="input-action-row">
                <input id="cfg-raw-root" type="text" placeholder="Optional default source folder" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-raw-root" type="button">Browse</button>
              </div>
            </div>
            <div class="form-field">
              <label for="cfg-projects-root">Training Projects Folder</label>
              <div class="input-action-row">
                <input id="cfg-projects-root" type="text" placeholder="Defaults to projects/" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-projects-root" type="button">Browse</button>
              </div>
            </div>
            <div class="form-field">
              <label for="cfg-calib-root">Calibration Folder</label>
              <div class="input-action-row">
                <input id="cfg-calib-root" type="text" placeholder="Defaults to calibration/" />
                <button class="btn btn-secondary btn-sm" data-browse-target="cfg-calib-root" type="button">Browse</button>
              </div>
            </div>
            <div class="form-field">
              <label for="cfg-scorer">Annotator Name</label>
              <input id="cfg-scorer" type="text" placeholder="researcher" />
            </div>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span class="subtle-caption" id="rig-save-caption">Saves camera and landmark definitions to your workspace configuration.</span>
        <button id="btn-save-full-config" class="btn btn-primary" type="button">Save Rig Configuration</button>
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
        <div class="step-eyebrow">Step 2 of 8</div>
        <h1 id="heading-step-ingest">Import &amp; Verify Videos</h1>
        <p class="step-subtitle">Import raw session recordings or adopt existing MP4 trials and verify inter-camera synchronization.</p>
      </div>
    </div>

    <div class="hig-card">
      <div class="form-field">
        <span class="field-title">Import Source</span>
        <div>
          <div class="segmented-control" role="tablist" aria-label="Video import mode">
            <button type="button" class="seg-btn active" data-ingest-mode="ingest">Import Raw Videos</button>
            <button type="button" class="seg-btn" data-ingest-mode="adopt">Adopt Existing MP4s</button>
          </div>
        </div>
      </div>

      <div id="ingest-raw-folder-field" class="form-field">
        <label for="ingest-source-dir">Raw Recordings Folder</label>
        <div class="input-action-row">
          <input id="ingest-source-dir" type="text" placeholder="/path/to/raw_recordings" />
          <button class="btn btn-secondary" data-browse-target="ingest-source-dir" type="button">Browse</button>
          <button id="btn-preview-raw-trials" class="btn btn-secondary" type="button">Scan</button>
        </div>
        <div id="raw-preview-summary" class="field-hint"></div>
      </div>

      <div id="ingest-standalone-output-field" class="form-field hidden">
        <label for="ingest-output-dir">Destination Output Folder</label>
        <div class="input-action-row">
          <input id="ingest-output-dir" type="text" placeholder="/path/to/converted_output" />
          <button class="btn btn-secondary" data-browse-target="ingest-output-dir" type="button">Browse</button>
        </div>
        <div class="field-hint">Used for standalone batch conversion when no Step 1 workspace has been saved yet.</div>
      </div>

      <div id="ingest-adopt-folder-field" class="form-field hidden">
        <label for="adopt-source-dir">Existing MP4 Trials Folder</label>
        <div class="input-action-row">
          <input id="adopt-source-dir" type="text" placeholder="/path/to/preconverted_trials" />
          <button class="btn btn-secondary" data-browse-target="adopt-source-dir" type="button">Browse</button>
        </div>
      </div>

      <div class="form-field">
        <label for="cfg-sync-mode">Synchronization Method</label>
        <select id="cfg-sync-mode">
          <option value="bonsai_tsv">Bonsai Timestamp File</option>
          <option value="generic_table">Custom CSV / TSV</option>
          <option value="video_only">Video Frame Count Only</option>
        </select>
      </div>

      <div id="generic-sync-fields" class="form-grid-4 hidden" style="margin-top: 12px;">
        <div class="form-field">
          <label for="cfg-sync-pattern">Filename Pattern</label>
          <input id="cfg-sync-pattern" type="text" placeholder="{camera}_timestamps.csv" />
        </div>
        <div class="form-field">
          <label for="cfg-sync-delimiter">Column Separator</label>
          <input id="cfg-sync-delimiter" type="text" placeholder="," />
        </div>
        <div class="form-field">
          <label for="cfg-sync-tscol">Timestamp Column</label>
          <input id="cfg-sync-tscol" type="text" value="2" />
        </div>
        <div class="form-field">
          <label for="cfg-sync-unit">Time Unit</label>
          <select id="cfg-sync-unit">
            <option value="s">Seconds</option>
            <option value="ms">Milliseconds</option>
            <option value="us">Microseconds</option>
            <option value="ns">Nanoseconds</option>
          </select>
        </div>
      </div>

      <details class="hig-disclosure">
        <summary>Encoding &amp; Sync Options</summary>
        <div class="disclosure-body">
          <div class="form-grid-4">
            <div class="form-field">
              <label for="ingest-crf">Video Quality (CRF)</label>
              <input id="ingest-crf" type="number" min="0" max="51" value="15" />
            </div>
            <div class="form-field">
              <label for="ingest-gop">Keyframe Interval</label>
              <input id="ingest-gop" type="number" min="1" value="1" />
            </div>
            <div class="form-field">
              <label for="ingest-workers">Parallel Workers</label>
              <input id="ingest-workers" type="number" min="1" max="16" value="3" />
            </div>
            <div class="form-field">
              <label for="cfg-sync-tolerance">Drift Tolerance (ms)</label>
              <input id="cfg-sync-tolerance" type="number" step="0.1" min="0.1" value="2.0" />
            </div>
          </div>

          <div class="inline-row" style="margin-top: 12px; justify-content: space-between;">
            <div class="inline-row">
              <label class="checkbox-row">
                <input type="checkbox" id="ingest-smart-sync" checked />
                <span>Repair dropped frames from hardware timestamps</span>
              </label>
              <label class="checkbox-row">
                <input type="checkbox" id="ingest-force" />
                <span>Re-import existing videos</span>
              </label>
              <label class="checkbox-row">
                <input type="checkbox" id="ingest-convert-only" />
                <span>Convert videos only (skip sync check)</span>
              </label>
            </div>
            <button id="btn-ingest-ssim" class="btn btn-secondary btn-sm" type="button">Run SSIM Quality Audit</button>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span id="ingest-empty-status" class="subtle-caption">No imported trials in this workspace yet.</span>
        <div class="inline-row">
          <button id="btn-verify-sync" class="btn btn-secondary hidden" type="button">Verify Sync</button>
          <button id="btn-launch-ingest" class="btn btn-primary" type="button">Import &amp; Verify Videos</button>
        </div>
      </div>
    </div>

    <!-- Trial Scope & Sync Status Table (Only shown when trials exist) -->
    <div id="ingest-trials-card" class="hig-card hidden">
      <div class="card-header-row">
        <div>
          <h3>Imported Trials</h3>
          <p class="field-hint">Uncheck trials to exclude them from downstream processing. Failed synchronization checks are excluded automatically.</p>
        </div>
        <div class="inline-row">
          <button id="btn-select-all-trials" class="btn btn-secondary btn-sm" type="button">Select All</button>
          <button id="btn-save-trial-selection" class="btn btn-secondary btn-sm" type="button">Save Selection</button>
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
        <span id="calib-status-pill" class="hig-pill pill-neutral">Not Yet Calibrated</span>
      </div>

      <div class="form-field">
        <span class="field-title">Board Type</span>
        <div>
          <div class="segmented-control" role="tablist" aria-label="Calibration board type">
            <button type="button" class="seg-btn active" data-calib-board="checkerboard">Checkerboard</button>
            <button type="button" class="seg-btn" data-calib-board="charuco">ChArUco</button>
          </div>
        </div>
      </div>

      <div class="form-grid-2">
        <div class="form-field">
          <label for="calib-rows">Grid Dimensions (Rows x Columns)</label>
          <div class="input-action-row">
            <input id="calib-rows" type="number" min="2" value="6" aria-label="Board rows" />
            <span class="subtle-caption">x</span>
            <input id="calib-cols" type="number" min="2" value="9" aria-label="Board columns" />
          </div>
        </div>

        <div class="form-field">
          <label for="calib-square-mm">Square Size (mm)</label>
          <input id="calib-square-mm" type="number" step="0.1" min="0.5" value="20.0" />
        </div>
      </div>

      <div id="charuco-extra-fields" class="form-grid-2 hidden" style="margin-top: 12px;">
        <div class="form-field">
          <label for="calib-marker-mm">Marker Size (mm)</label>
          <input id="calib-marker-mm" type="number" step="0.1" value="15.0" />
        </div>
        <div class="form-field">
          <label for="calib-marker-bits">ArUco Bits &amp; Dictionary Size</label>
          <div class="input-action-row">
            <input id="calib-marker-bits" type="number" min="4" max="7" value="4" />
            <input id="calib-dict-num" type="number" min="50" max="1000" value="50" />
          </div>
        </div>
      </div>

      <details class="hig-disclosure">
        <summary>Import Raw Calibration Videos...</summary>
        <div class="disclosure-body">
          <div class="form-field">
            <label for="calib-source-dir">Calibration Recordings Folder</label>
            <div class="input-action-row">
              <input id="calib-source-dir" type="text" placeholder="/path/to/calibration_recordings" />
              <button class="btn btn-secondary btn-sm" data-browse-target="calib-source-dir" type="button">Browse</button>
              <button id="btn-ingest-calib-videos" class="btn btn-secondary btn-sm" type="button">Import Videos</button>
            </div>
          </div>
        </div>
      </details>

      <details class="hig-disclosure">
        <summary>Lens &amp; Board File Options</summary>
        <div class="disclosure-body">
          <div class="inline-row" style="justify-content: space-between;">
            <div class="inline-row">
              <label class="checkbox-row">
                <input type="checkbox" id="calib-fisheye" />
                <span>Fisheye lens distortion model</span>
              </label>
              <label class="checkbox-row">
                <input type="checkbox" id="calib-force" />
                <span>Re-calibrate from scratch</span>
              </label>
            </div>
            <button id="btn-write-calib-toml" class="btn btn-secondary btn-sm" type="button">Save Board Config Only</button>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span id="calib-path-caption" class="subtle-caption">Solves camera intrinsics and extrinsics across all views.</span>
        <button id="btn-run-calibrate" class="btn btn-primary" type="button">Calibrate Cameras</button>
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
  const isStandalone = !state.activeConfigPath && ingestMode === "ingest";
  field.classList.toggle("hidden", !isStandalone);
  if (isStandalone && !outInput.value.trim()) {
    const step1Root = document.getElementById("cfg-analysis-root");
    if (step1Root && step1Root.value.trim()) {
      outInput.value = step1Root.value.trim();
    }
  }
}

export async function refreshIngestStep() {
  syncStandaloneIngestControls();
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
      rawInput.value = paths.raw_root || resolved.raw_root || "";
      delete rawInput.dataset.editedFor;
    }
    const adoptInput = document.getElementById("adopt-source-dir");
    if (adoptInput.dataset.editedFor !== configPath) {
      adoptInput.value = paths.analysis_root || resolved.analysis_root || "";
      delete adoptInput.dataset.editedFor;
    }

    const sync = snap.sync || {};
    document.getElementById("cfg-sync-mode").value = sync.mode || "bonsai_tsv";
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
  if (!state.activeConfigPath) return;
  try {
    const [calibInfo] = await Promise.all([
      apiGet(`/api/calibration/config?config_path=${encodeURIComponent(state.activeConfigPath)}`),
      refreshPipelineStatus(),
    ]);
    const isCalib = Boolean(calibInfo.calibrated) || getStepStatus("calibrate") === "done";
    const pill = document.getElementById("calib-status-pill");
    pill.className = `hig-pill ${isCalib ? "pill-done" : "pill-neutral"}`;
    pill.textContent = isCalib ? "Calibrated" : "Not Yet Calibrated";

    if (calibInfo.content) {
      const mType = calibInfo.content.match(/board_type\s*=\s*"([^"]+)"/);
      if (mType && (mType[1] === "checkerboard" || mType[1] === "charuco")) {
        setCalibBoardType(mType[1]);
      }
      const mSize = calibInfo.content.match(/board_size\s*=\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]/);
      if (mSize) {
        document.getElementById("calib-rows").value = mSize[1];
        document.getElementById("calib-cols").value = mSize[2];
      }
      const mSq = calibInfo.content.match(/board_square_side_length\s*=\s*([0-9.]+)/);
      if (mSq) document.getElementById("calib-square-mm").value = mSq[1];
      document.getElementById("calib-fisheye").checked = /fisheye\s*=\s*true/.test(calibInfo.content);
    }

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

function setIngestMode(mode) {
  ingestMode = mode === "adopt" ? "adopt" : "ingest";
  document.querySelectorAll("[data-ingest-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.ingestMode === ingestMode);
  });
  document.getElementById("ingest-raw-folder-field").classList.toggle("hidden", ingestMode !== "ingest");
  document.getElementById("ingest-adopt-folder-field").classList.toggle("hidden", ingestMode !== "adopt");
  syncStandaloneIngestControls();
}

function setCalibBoardType(btype) {
  calibBoardType = btype === "charuco" ? "charuco" : "checkerboard";
  document.querySelectorAll("[data-calib-board]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.calibBoard === calibBoardType);
  });
  document.getElementById("charuco-extra-fields").classList.toggle("hidden", calibBoardType !== "charuco");
}

function renderIngestTrialsTable(trials) {
  const card = document.getElementById("ingest-trials-card");
  const verifyBtn = document.getElementById("btn-verify-sync");
  const statusLine = document.getElementById("ingest-empty-status");
  const tbody = document.querySelector("#trials-matrix-table tbody");

  if (!trials || trials.length === 0) {
    card.classList.add("hidden");
    verifyBtn.classList.add("hidden");
    statusLine.textContent = "No imported trials in this workspace yet.";
    tbody.innerHTML = "";
    return;
  }

  card.classList.remove("hidden");
  verifyBtn.classList.remove("hidden");
  const readyCount = trials.filter((t) => t.matrix && t.matrix.preflight === "ready").length;
  statusLine.textContent = `${trials.length} trial(s) discovered · ${readyCount} verified`;

  tbody.innerHTML = "";
  for (const t of trials) {
    const m = t.matrix || {};
    let syncPill = `<span class="hig-pill pill-neutral">Needs Verification</span>`;
    if (m.preflight === "ready") {
      syncPill = `<span class="hig-pill pill-done">Verified</span>`;
    } else if (m.preflight === "failed") {
      syncPill = `<span class="hig-pill pill-failed" title="${escapeHtml(t.preflight_error || "")}">Sync Failed</span>`;
    }

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>
        <input type="checkbox" class="trial-scope-cb" data-rel="${escapeHtml(t.relative_path)}"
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
  document.getElementById("generic-sync-fields").classList.toggle("hidden", mode !== "generic_table");
}

async function saveSyncSettingsToConfig() {
  if (!state.activeConfigPath) return;
  const existing = (state.configSnapshot && state.configSnapshot.config) || {};
  const tsColRaw = document.getElementById("cfg-sync-tscol").value.trim();
  const tsCol = /^\d+$/.test(tsColRaw) ? Number(tsColRaw) : tsColRaw;
  const paths = Object.assign({}, existing.paths || {});
  const rawDir = document.getElementById("ingest-source-dir").value.trim();
  if (rawDir && ingestMode === "ingest") {
    paths.raw_root = rawDir;
  }
  await apiPut("/api/config", {
    config_path: state.activeConfigPath,
    config: {
      paths,
      sync: Object.assign({}, existing.sync || {}, {
        mode: document.getElementById("cfg-sync-mode").value,
        tolerance_ms: Number(document.getElementById("cfg-sync-tolerance").value) || 2.0,
        pattern: document.getElementById("cfg-sync-pattern").value.trim() || null,
        delimiter: document.getElementById("cfg-sync-delimiter").value || null,
        timestamp_col: tsCol,
        time_unit: document.getElementById("cfg-sync-unit").value,
      }),
    },
  });
}

async function saveCalibrationBoardConfig() {
  const cfg = (state.configSnapshot && state.configSnapshot.config) || {};
  return apiPost("/api/calibration/config", {
    config_path: state.activeConfigPath,
    calibration_root: document.getElementById("cfg-calib-root").value.trim() || null,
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
    cameras: localCameras.length > 0 ? localCameras : cfg.cameras || null,
  });
}

function bindRigWizardEvents() {
  // Shared Browse triggers across Steps 1, 2, 6
  document.querySelectorAll("#step-setup [data-browse-target], #step-ingest [data-browse-target], #step-calibrate [data-browse-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById(btn.dataset.browseTarget);
      openFolderBrowser(input.value, (chosen) => {
        input.value = chosen;
        input.dispatchEvent(new Event("input", { bubbles: true }));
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

    const paths = Object.assign({}, existing.paths || {});
    const rawRoot = document.getElementById("cfg-raw-root").value.trim();
    const projRoot = document.getElementById("cfg-projects-root").value.trim();
    const calibRoot = document.getElementById("cfg-calib-root").value.trim();
    if (rawRoot) paths.raw_root = rawRoot;
    if (analysisRoot) paths.analysis_root = analysisRoot;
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
      await apiPut("/api/config", { config_path: configPath, config: updated });
      rigDirty = false;
      showToast("Rig configuration saved.");
      await reloadWorkspace();
    } catch (err) {
      showToast(`Could not save rig configuration: ${err.message}`, true);
    }
  });

  // Step 2: Ingest / Adopt & Sync
  for (const id of ["ingest-source-dir", "adopt-source-dir"]) {
    document.getElementById(id).addEventListener("input", (ev) => {
      ev.target.dataset.editedFor = state.activeConfigPath || "";
    });
  }
  document.querySelectorAll("[data-ingest-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setIngestMode(btn.dataset.ingestMode));
  });

  document.getElementById("cfg-sync-mode").addEventListener("change", toggleGenericSyncFields);

  document.getElementById("btn-preview-raw-trials").addEventListener("click", async () => {
    const rawRoot = document.getElementById("ingest-source-dir").value.trim();
    if (!rawRoot) {
      showToast("Choose a Raw Recordings Folder first.", true);
      return;
    }
    try {
      const qs = new URLSearchParams({ source_root: rawRoot });
      if (state.activeConfigPath) {
        qs.set("config_path", state.activeConfigPath);
      }
      const data = await apiGet(`/api/trials?${qs.toString()}`);
      document.getElementById("raw-preview-summary").textContent =
        `Found ${data.total_trials} candidate trial folder(s) in ${data.root}.`;
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-launch-ingest").addEventListener("click", async () => {
    try {
      if (ingestMode === "adopt") {
        if (!state.activeConfigPath) {
          showToast("Configure and save Step 1 (Rig) before adopting workspace trials.", true);
          return;
        }
        await saveSyncSettingsToConfig();
        const adoptDir = document.getElementById("adopt-source-dir").value.trim();
        const res = await apiPost("/api/pipeline/run-sequence", {
          config_path: state.activeConfigPath,
          steps: ["adopt", "preflight"],
          analysis_root: adoptDir || null,
          force: document.getElementById("ingest-force").checked,
        });
        showToast("Adopting and verifying existing MP4 trials...");
        await focusJobInTerminal(res.job);
      } else {
        const rawRoot = document.getElementById("ingest-source-dir").value.trim();
        if (!rawRoot) {
          showToast("Choose the Raw Recordings Folder to import.", true);
          return;
        }
        const convertOnly =
          document.getElementById("ingest-convert-only").checked || !state.activeConfigPath;
        const outRoot = state.activeConfigPath
          ? document.getElementById("cfg-analysis-root").value.trim()
          : (document.getElementById("ingest-output-dir").value.trim() ||
             document.getElementById("cfg-analysis-root").value.trim());
        if (!state.activeConfigPath && !outRoot) {
          showToast("Choose a Destination Output Folder (or save Step 1 Rig) first.", true);
          return;
        }
        if (state.activeConfigPath && !convertOnly) {
          await saveSyncSettingsToConfig();
        }
        const syncMode = document.getElementById("cfg-sync-mode").value;
        const smartSync =
          syncMode === "video_only" ? false : document.getElementById("ingest-smart-sync").checked;
        const res = await apiPost("/api/ingest", {
          config_path: state.activeConfigPath || null,
          dropzones: [rawRoot],
          output_dir: outRoot || null,
          workers: Number(document.getElementById("ingest-workers").value) || 3,
          crf: Number(document.getElementById("ingest-crf").value) || 15,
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
    const outRoot = document.getElementById("cfg-analysis-root").value.trim();
    if (!calibSrc) {
      showToast("Choose the Calibration Recordings Folder first.", true);
      return;
    }
    try {
      const res = await apiPost("/api/ingest", {
        config_path: state.activeConfigPath,
        calibration_source: calibSrc,
        output_dir: outRoot || null,
        force: document.getElementById("calib-force").checked,
      });
      showToast("Importing calibration videos...");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });
}
