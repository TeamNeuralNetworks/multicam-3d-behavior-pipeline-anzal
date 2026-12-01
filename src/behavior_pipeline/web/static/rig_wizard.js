import {
  apiGet,
  apiPost,
  apiPut,
  escapeHtml,
  focusJobInTerminal,
  openFolderBrowser,
  reloadWorkspace,
  showToast,
  state,
} from "./app.js";
import { mountCropDrawer, syncCropDrawerFromConfig } from "./crop_drawer.js";

let localCameras = [];
let localBodyparts = [];
let localSkeleton = [];

export function initRigWizard() {
  const mount = document.getElementById("rig-wizard-mount");
  mount.innerHTML = `
    <div class="view-header">
      <div>
        <h1>Rig Geometry, Synchronization &amp; Virtual Camera Configuration</h1>
        <p class="view-desc">Configure workspace directories, physical and virtual cameras, canonical bodypart taxonomy, hardware timestamp synchronization, and Anipose calibration targets.</p>
      </div>
      <div class="header-actions">
        <button id="btn-save-full-config" class="btn btn-primary" type="button">Save Configuration (config.yml)</button>
      </div>
    </div>

    <div class="two-col-grid">
      <!-- Workspace Paths -->
      <div class="card">
        <div class="card-title-row">
          <h3>Workspace Directory Routing</h3>
        </div>
        <div class="form-row">
          <label>Raw Recording Dropzone (<code>paths.raw_root</code>)</label>
          <div class="input-with-btn">
            <input id="cfg-raw-root" type="text" placeholder="/path/to/raw_avi_recordings" />
            <button class="btn btn-secondary btn-sm" data-browse-target="cfg-raw-root" type="button">Browse</button>
          </div>
        </div>
        <div class="form-row">
          <label>Converted Analysis Root (<code>paths.analysis_root</code>)</label>
          <div class="input-with-btn">
            <input id="cfg-analysis-root" type="text" placeholder="/path/to/analysis_root" />
            <button class="btn btn-secondary btn-sm" data-browse-target="cfg-analysis-root" type="button">Browse</button>
          </div>
        </div>
        <div class="form-row">
          <label>Training Projects Root (<code>paths.projects_root</code>)</label>
          <div class="input-with-btn">
            <input id="cfg-projects-root" type="text" placeholder="/path/to/projects" />
            <button class="btn btn-secondary btn-sm" data-browse-target="cfg-projects-root" type="button">Browse</button>
          </div>
        </div>
        <div class="form-row">
          <label>Anipose Calibration Root (<code>paths.calibration_root</code>)</label>
          <div class="input-with-btn">
            <input id="cfg-calib-root" type="text" placeholder="/path/to/analysis_root/calibration" />
            <button class="btn btn-secondary btn-sm" data-browse-target="cfg-calib-root" type="button">Browse</button>
          </div>
        </div>
      </div>

      <!-- Cameras, Bodyparts & Skeleton -->
      <div class="card">
        <div class="card-title-row">
          <h3>Camera Array &amp; Bodypart Taxonomy</h3>
          <span class="badge-subtle">Case-Sensitive PCA Schema</span>
        </div>

        <div class="form-row">
          <label>Configured Cameras</label>
          <div id="rig-cameras-chips" class="chip-list"></div>
          <div class="input-with-btn">
            <input id="rig-new-camera" type="text" placeholder="e.g. TopCam" />
            <button id="btn-rig-add-camera" class="btn btn-secondary btn-sm" type="button">Add Camera</button>
          </div>
        </div>

        <div class="form-grid">
          <div class="form-row">
            <label>Reference Camera</label>
            <select id="cfg-ref-camera"></select>
          </div>
          <div class="form-row">
            <label>Annotator / Scorer Identifier</label>
            <input id="cfg-scorer" type="text" placeholder="researcher" />
          </div>
        </div>

        <div class="form-row">
          <label>Canonical Bodyparts (Identical Across All Views)</label>
          <div id="rig-bodyparts-chips" class="chip-list"></div>
          <div class="input-with-btn">
            <input id="rig-new-bodypart" type="text" placeholder="e.g. snout" />
            <button id="btn-rig-add-bodypart" class="btn btn-secondary btn-sm" type="button">Add Bodypart</button>
          </div>
        </div>

        <div class="form-row">
          <label>Skeleton Edge Pairs</label>
          <div id="rig-skeleton-chips" class="chip-list"></div>
          <div class="input-with-btn">
            <select id="rig-skel-a"></select>
            <select id="rig-skel-b"></select>
            <button id="btn-rig-add-skel" class="btn btn-secondary btn-sm" type="button">Link Pair</button>
          </div>
        </div>
      </div>
    </div>

    <div class="two-col-grid">
      <!-- Sync Adapter & Batch Ingestion -->
      <div class="card">
        <div class="card-title-row">
          <h3>Synchronization Adapter &amp; Video Ingestion</h3>
        </div>
        <div class="form-grid">
          <div class="form-row">
            <label>Timestamp Sync Mode (<code>sync.mode</code>)</label>
            <select id="cfg-sync-mode">
              <option value="bonsai_tsv">Bonsai Hardware TSV (*-relative times.txt)</option>
              <option value="generic_table">Generic CSV / TSV Timestamp Table</option>
              <option value="video_only">Video-Only (Frame Count Verification)</option>
            </select>
          </div>
          <div class="form-row">
            <label>Drift Tolerance (ms)</label>
            <input id="cfg-sync-tolerance" type="number" step="0.1" min="0.1" value="2.0" />
          </div>
        </div>

        <div id="generic-sync-fields" class="form-grid hidden">
          <div class="form-row">
            <label>Filename Glob Pattern</label>
            <input id="cfg-sync-pattern" type="text" placeholder="{cam}_timestamps.csv" />
          </div>
          <div class="form-row">
            <label>Delimiter</label>
            <input id="cfg-sync-delimiter" type="text" placeholder="," />
          </div>
          <div class="form-row">
            <label>Timestamp Column (Index or Header)</label>
            <input id="cfg-sync-tscol" type="text" value="2" />
          </div>
          <div class="form-row">
            <label>Time Unit</label>
            <select id="cfg-sync-unit">
              <option value="s">Seconds (s)</option>
              <option value="ms">Milliseconds (ms)</option>
              <option value="us">Microseconds (us)</option>
              <option value="ns">Nanoseconds (ns)</option>
            </select>
          </div>
        </div>

        <hr style="border: 0; border-top: 1px solid var(--border-color); margin: 12px 0;" />

        <div class="form-grid">
          <div class="form-row">
            <label>H.264 Archive CRF</label>
            <input id="ingest-crf" type="number" min="0" max="51" value="15" />
          </div>
          <div class="form-row">
            <label>Keyframe Interval (GOP)</label>
            <input id="ingest-gop" type="number" min="1" value="1" />
          </div>
          <div class="form-row">
            <label>FFmpeg Workers</label>
            <input id="ingest-workers" type="number" min="1" max="16" value="3" />
          </div>
        </div>

        <div class="inline-controls" style="margin-top: 8px;">
          <label class="checkbox-inline">
            <input type="checkbox" id="ingest-smart-sync" checked />
            <span>Hardware Smart-Sync Frame Duplication</span>
          </label>
          <label class="checkbox-inline">
            <input type="checkbox" id="ingest-force" />
            <span>Force Re-encode</span>
          </label>
        </div>

        <div class="inline-controls" style="margin-top: 10px;">
          <button id="btn-preview-raw-trials" class="btn btn-secondary btn-sm" type="button">Preview Dropzone Trials</button>
          <button id="btn-launch-ingest" class="btn btn-primary btn-sm" type="button">Run Batch Ingestion</button>
        </div>
        <div id="raw-preview-summary" class="muted-note" style="margin-top: 8px;"></div>
      </div>

      <!-- Calibration & Lightning Pose Hyperparameters -->
      <div class="card">
        <div class="card-title-row">
          <h3>Anipose Calibration Target &amp; Model Settings</h3>
        </div>
        <div class="form-grid">
          <div class="form-row">
            <label>Calibration Board Type</label>
            <select id="calib-board-type">
              <option value="checkerboard">Checkerboard (Inner Corners)</option>
              <option value="charuco">ChArUcoFiducial Board</option>
            </select>
          </div>
          <div class="form-row">
            <label>Board Grid [Rows, Cols]</label>
            <div class="input-with-btn">
              <input id="calib-rows" type="number" min="2" value="6" />
              <input id="calib-cols" type="number" min="2" value="9" />
            </div>
          </div>
          <div class="form-row">
            <label>Square Side Length (mm)</label>
            <input id="calib-square-mm" type="number" step="0.1" min="0.5" value="20.0" />
          </div>
        </div>

        <div id="charuco-extra-fields" class="form-grid hidden">
          <div class="form-row">
            <label>Marker Length (mm)</label>
            <input id="calib-marker-mm" type="number" step="0.1" value="15.0" />
          </div>
          <div class="form-row">
            <label>ArUco Bits / Dict Size</label>
            <div class="input-with-btn">
              <input id="calib-marker-bits" type="number" min="4" max="7" value="4" />
              <input id="calib-dict-num" type="number" min="50" max="1000" value="50" />
            </div>
          </div>
        </div>

        <div class="inline-controls" style="margin: 6px 0 10px;">
          <label class="checkbox-inline">
            <input type="checkbox" id="calib-fisheye" />
            <span>Fisheye Lens Model</span>
          </label>
          <button id="btn-write-calib-toml" class="btn btn-secondary btn-sm" type="button">Generate calibration/config.toml</button>
        </div>

        <div class="form-row">
          <label>Ingest Raw Calibration Videos (<code>--calibration-source</code>)</label>
          <div class="input-with-btn">
            <input id="calib-source-dir" type="text" placeholder="/path/to/raw_calibration_videos" />
            <button class="btn btn-secondary btn-sm" data-browse-target="calib-source-dir" type="button">Browse</button>
            <button id="btn-ingest-calib-videos" class="btn btn-primary btn-sm" type="button">Ingest Calibration</button>
          </div>
        </div>

        <hr style="border: 0; border-top: 1px solid var(--border-color); margin: 12px 0;" />

        <div class="form-grid">
          <div class="form-row">
            <label>LP Backbone</label>
            <input id="cfg-lp-backbone" type="text" value="resnet50_animal_ap10k" />
          </div>
          <div class="form-row">
            <label>Max Epochs</label>
            <input id="cfg-lp-epochs" type="number" min="1" value="300" />
          </div>
          <div class="form-row">
            <label>Resize [H x W]</label>
            <div class="input-with-btn">
              <input id="cfg-lp-h" type="number" min="64" step="32" value="256" />
              <input id="cfg-lp-w" type="number" min="64" step="32" value="256" />
            </div>
          </div>
          <div class="form-row">
            <label>EKS Smooth / Ensemble</label>
            <div class="input-with-btn">
              <input id="cfg-lp-smooth" type="number" step="0.5" value="10.0" />
              <input id="cfg-ensemble-size" type="number" min="1" max="5" value="5" />
            </div>
          </div>
        </div>
      </div>
    </div>

    <div id="crop-drawer-container"></div>
  `;

  mountCropDrawer(document.getElementById("crop-drawer-container"));
  bindRigWizardEvents();
}

export async function refreshRigWizard() {
  if (!state.activeConfigPath) return;
  try {
    const snap = await apiGet(`/api/config?config_path=${encodeURIComponent(state.activeConfigPath)}`);
    state.configSnapshot = snap;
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

    const sync = snap.sync || {};
    document.getElementById("cfg-sync-mode").value = sync.mode || "bonsai_tsv";
    document.getElementById("cfg-sync-tolerance").value = sync.tolerance_ms ?? 2.0;
    document.getElementById("cfg-sync-pattern").value = sync.pattern || "";
    document.getElementById("cfg-sync-delimiter").value = sync.delimiter || "";
    document.getElementById("cfg-sync-tscol").value = sync.timestamp_col ?? 2;
    document.getElementById("cfg-sync-unit").value = sync.time_unit || "s";
    toggleGenericSyncFields();

    const lp = cfg.lightning_pose || {};
    document.getElementById("cfg-lp-backbone").value = lp.backbone || "resnet50_animal_ap10k";
    document.getElementById("cfg-lp-epochs").value = lp.max_epochs ?? 300;
    document.getElementById("cfg-lp-h").value = lp.image_height ?? 256;
    document.getElementById("cfg-lp-w").value = lp.image_width ?? 256;
    document.getElementById("cfg-lp-smooth").value = lp.smooth_param ?? 10.0;
    document.getElementById("cfg-ensemble-size").value = cfg.ensemble_size ?? 5;

    const trialsResp = await apiGet(`/api/trials?config_path=${encodeURIComponent(state.activeConfigPath)}`);
    await syncCropDrawerFromConfig(snap, trialsResp.trials || []);
  } catch (err) {
    showToast(`Failed to populate rig configuration: ${err.message}`, true);
  }
}

function renderTaxonomyLists(preferredRefCam = null) {
  const camChips = document.getElementById("rig-cameras-chips");
  camChips.innerHTML = "";
  localCameras.forEach((cam, idx) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `${escapeHtml(cam)} <button type="button" title="Remove">&times;</button>`;
    chip.querySelector("button").addEventListener("click", () => {
      localCameras.splice(idx, 1);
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
    chip.innerHTML = `${escapeHtml(bp)} <button type="button" title="Remove">&times;</button>`;
    chip.querySelector("button").addEventListener("click", () => {
      const removed = localBodyparts[idx];
      localBodyparts.splice(idx, 1);
      localSkeleton = localSkeleton.filter((pair) => pair[0] !== removed && pair[1] !== removed);
      renderTaxonomyLists();
    });
    bpChips.appendChild(chip);
  });

  for (const selId of ["rig-skel-a", "rig-skel-b"]) {
    const sel = document.getElementById(selId);
    sel.innerHTML = "";
    for (const bp of localBodyparts) {
      const opt = document.createElement("option");
      opt.value = bp;
      opt.textContent = bp;
      sel.appendChild(opt);
    }
  }

  const skelChips = document.getElementById("rig-skeleton-chips");
  skelChips.innerHTML = "";
  localSkeleton.forEach((pair, idx) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `${escapeHtml(pair[0])} -- ${escapeHtml(pair[1])} <button type="button">&times;</button>`;
    chip.querySelector("button").addEventListener("click", () => {
      localSkeleton.splice(idx, 1);
      renderTaxonomyLists();
    });
    skelChips.appendChild(chip);
  });
}

function toggleGenericSyncFields() {
  const mode = document.getElementById("cfg-sync-mode").value;
  document.getElementById("generic-sync-fields").classList.toggle("hidden", mode !== "generic_table");
}

function bindRigWizardEvents() {
  document.querySelectorAll("[data-browse-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById(btn.dataset.browseTarget);
      openFolderBrowser(input.value, (chosen) => {
        input.value = chosen;
      });
    });
  });

  document.getElementById("btn-rig-add-camera").addEventListener("click", () => {
    const inp = document.getElementById("rig-new-camera");
    const v = inp.value.trim();
    if (v && !localCameras.includes(v)) {
      localCameras.push(v);
      inp.value = "";
      renderTaxonomyLists();
    }
  });

  document.getElementById("btn-rig-add-bodypart").addEventListener("click", () => {
    const inp = document.getElementById("rig-new-bodypart");
    const v = inp.value.trim();
    if (v && !localBodyparts.includes(v)) {
      localBodyparts.push(v);
      inp.value = "";
      renderTaxonomyLists();
    }
  });

  document.getElementById("btn-rig-add-skel").addEventListener("click", () => {
    const a = document.getElementById("rig-skel-a").value;
    const b = document.getElementById("rig-skel-b").value;
    if (a && b && a !== b) {
      const exists = localSkeleton.some((p) => (p[0] === a && p[1] === b) || (p[0] === b && p[1] === a));
      if (!exists) {
        localSkeleton.push([a, b]);
        renderTaxonomyLists();
      }
    }
  });

  document.getElementById("cfg-sync-mode").addEventListener("change", toggleGenericSyncFields);

  document.getElementById("calib-board-type").addEventListener("change", (ev) => {
    document.getElementById("charuco-extra-fields").classList.toggle("hidden", ev.target.value !== "charuco");
  });

  document.getElementById("btn-save-full-config").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open or initialize a workspace config.yml first.", true);
      return;
    }
    const existing = (state.configSnapshot && state.configSnapshot.config) || {};
    const paths = Object.assign({}, existing.paths || {});
    const rawRoot = document.getElementById("cfg-raw-root").value.trim();
    const analysisRoot = document.getElementById("cfg-analysis-root").value.trim();
    const projRoot = document.getElementById("cfg-projects-root").value.trim();
    const calibRoot = document.getElementById("cfg-calib-root").value.trim();
    if (rawRoot) paths.raw_root = rawRoot;
    if (analysisRoot) paths.analysis_root = analysisRoot;
    if (projRoot) paths.projects_root = projRoot;
    if (calibRoot) paths.calibration_root = calibRoot;

    const tsColRaw = document.getElementById("cfg-sync-tscol").value.trim();
    const tsCol = /^\d+$/.test(tsColRaw) ? Number(tsColRaw) : tsColRaw;

    const updated = {
      paths,
      cameras: localCameras,
      reference_camera: document.getElementById("cfg-ref-camera").value || localCameras[0],
      bodyparts: localBodyparts,
      skeleton: localSkeleton,
      annotation: Object.assign({}, existing.annotation || {}, {
        scorer: document.getElementById("cfg-scorer").value.trim() || "researcher",
      }),
      sync: Object.assign({}, existing.sync || {}, {
        mode: document.getElementById("cfg-sync-mode").value,
        tolerance_ms: Number(document.getElementById("cfg-sync-tolerance").value) || 2.0,
        pattern: document.getElementById("cfg-sync-pattern").value.trim() || null,
        delimiter: document.getElementById("cfg-sync-delimiter").value || null,
        timestamp_col: tsCol,
        time_unit: document.getElementById("cfg-sync-unit").value,
      }),
      lightning_pose: Object.assign({}, existing.lightning_pose || {}, {
        backbone: document.getElementById("cfg-lp-backbone").value.trim() || "resnet50_animal_ap10k",
        max_epochs: Number(document.getElementById("cfg-lp-epochs").value) || 300,
        image_height: Number(document.getElementById("cfg-lp-h").value) || 256,
        image_width: Number(document.getElementById("cfg-lp-w").value) || 256,
        smooth_param: Number(document.getElementById("cfg-lp-smooth").value) || 10.0,
      }),
      ensemble_size: Number(document.getElementById("cfg-ensemble-size").value) || 5,
    };

    try {
      await apiPut("/api/config", { config_path: state.activeConfigPath, config: updated });
      showToast("Saved configuration updates to config.yml.");
      await reloadWorkspace();
    } catch (err) {
      showToast(`Configuration validation error: ${err.message}`, true);
    }
  });

  document.getElementById("btn-preview-raw-trials").addEventListener("click", async () => {
    const rawRoot = document.getElementById("cfg-raw-root").value.trim();
    if (!rawRoot || !state.activeConfigPath) {
      showToast("Set Raw Recording Dropzone and save/open workspace first.", true);
      return;
    }
    try {
      const data = await apiGet(
        `/api/trials?config_path=${encodeURIComponent(state.activeConfigPath)}&source_root=${encodeURIComponent(rawRoot)}`
      );
      document.getElementById("raw-preview-summary").textContent =
        `Discovered ${data.total_trials} candidate recording folder(s) under ${data.root}.`;
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-launch-ingest").addEventListener("click", async () => {
    const rawRoot = document.getElementById("cfg-raw-root").value.trim();
    const outRoot = document.getElementById("cfg-analysis-root").value.trim();
    if (!rawRoot) {
      showToast("Specify Raw Recording Dropzone path before launching ingestion.", true);
      return;
    }
    try {
      const res = await apiPost("/api/ingest", {
        config_path: state.activeConfigPath,
        dropzones: [rawRoot],
        output_dir: outRoot || null,
        workers: Number(document.getElementById("ingest-workers").value) || 3,
        crf: Number(document.getElementById("ingest-crf").value) || 15,
        gop: Number(document.getElementById("ingest-gop").value) || 1,
        smart_sync: document.getElementById("ingest-smart-sync").checked,
        force: document.getElementById("ingest-force").checked,
      });
      showToast(`Started batch ingestion job ${res.job.id.slice(0, 8)}.`);
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(`Ingestion launch failed: ${err.message}`, true);
    }
  });

  document.getElementById("btn-write-calib-toml").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open or initialize a workspace config.yml first.", true);
      return;
    }
    try {
      const res = await apiPost("/api/calibration/config", {
        config_path: state.activeConfigPath,
        calibration_root: document.getElementById("cfg-calib-root").value.trim() || null,
        board_type: document.getElementById("calib-board-type").value,
        board_size: [
          Number(document.getElementById("calib-rows").value) || 6,
          Number(document.getElementById("calib-cols").value) || 9,
        ],
        board_square_side_length: Number(document.getElementById("calib-square-mm").value) || 20.0,
        board_marker_length: Number(document.getElementById("calib-marker-mm").value) || 15.0,
        board_marker_bits: Number(document.getElementById("calib-marker-bits").value) || 4,
        board_dict_number: Number(document.getElementById("calib-dict-num").value) || 50,
        fisheye: document.getElementById("calib-fisheye").checked,
        cameras: localCameras,
      });
      document.getElementById("cfg-calib-root").value = res.calibration_root;
      showToast(`Generated ${res.config_toml_path}`);
    } catch (err) {
      showToast(`Calibration TOML error: ${err.message}`, true);
    }
  });

  document.getElementById("btn-ingest-calib-videos").addEventListener("click", async () => {
    const calibSrc = document.getElementById("calib-source-dir").value.trim();
    const outRoot = document.getElementById("cfg-analysis-root").value.trim();
    if (!calibSrc) {
      showToast("Select the source folder containing raw calibration videos.", true);
      return;
    }
    try {
      const res = await apiPost("/api/ingest", {
        config_path: state.activeConfigPath,
        calibration_source: calibSrc,
        output_dir: outRoot || null,
        force: document.getElementById("ingest-force").checked,
      });
      showToast(`Started calibration video ingestion job ${res.job.id.slice(0, 8)}.`);
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });
}
