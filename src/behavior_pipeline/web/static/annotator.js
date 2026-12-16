import {
  apiGet,
  apiPost,
  escapeHtml,
  focusJobInTerminal,
  refreshPipelineStatus,
  renderStepFooter,
  runButtonAction,
  setInlineSaveBadge,
  setWideStudio,
  showToast,
  state,
} from "./app.js";

const BODYPART_PALETTE = [
  "#0071e3",
  "#ff9f0a",
  "#34c759",
  "#ff2d55",
  "#af52de",
  "#5ac8fa",
  "#ff6b35",
  "#30b0c7",
  "#5856d6",
  "#32ade6",
];

const MAX_CACHED_IMAGES = 180;

const annState = {
  sessions: [],
  filteredSessions: [],
  activeSessionId: "",
  frames: [],
  frameIndex: 0,
  bodyparts: [],
  skeleton: [],
  activeBpIndex: 0,
  activeCamera: "",
  cameraViewFilter: "__all__",
  dirty: false,
  configPath: null,
  saving: null,
  navigating: false,
  brightness: 100,
  contrast: 100,
  showSkeleton: true,
  clickMode: "next_label",
  undoStack: [],
  redoStack: [],
  camerasData: {},
  mountedCamNames: [],
  renderedFrameOptionsKey: "",
  renderedCamViewOptionsKey: "",
  sessionFramesCache: new Map(),
  sessionLoadPromises: new Map(),
  imageCache: new Map(),
  imageLoadPromises: new Map(),
};

export function initAnnotator() {
  const mount = document.getElementById("step-label-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <div class="step-eyebrow">Step 3 of 8</div>
        <h1 id="heading-step-label">Label Synchronized Frames</h1>
        <p class="step-subtitle">Extract matched frames across all cameras, mark anatomical landmarks, and prepare the training dataset.</p>
      </div>
    </div>

    <!-- Progressive Empty State (Shown when sessions.length === 0) -->
    <div id="ann-empty-state" class="hig-card">
      <div class="card-header-row">
        <div>
          <h2>Extract Synchronized Frames</h2>
          <p class="field-hint">Samples matched video frames across every camera view so you can label landmarks directly in the browser.</p>
        </div>
      </div>

      <div class="form-field" style="max-width: 240px;">
        <label for="ann-empty-num-frames">
          Number of Frames
          <span class="help-tip" tabindex="0" data-tip="Total synchronized frame sets sampled across your active trials. Each frame set extracts the exact same timepoint from every camera view.">?</span>
        </label>
        <input id="ann-empty-num-frames" type="number" min="2" value="40" title="Total number of synchronized multi-camera frame sets to extract for manual labeling" />
      </div>

      <details class="hig-disclosure">
        <summary title="Expand to select K-Means diversity, uniform temporal sampling, or forced re-extraction">Sampling Options</summary>
        <div class="disclosure-body">
          <div class="form-grid-2">
            <div class="form-field">
              <label for="ann-empty-mode">
                Sampling Strategy
                <span class="help-tip" tabindex="0" data-tip="Mixed combines K-Means visual posture diversity with uniform timeline coverage so rare postures and full session dynamics are both represented.">?</span>
              </label>
              <select id="ann-empty-mode" title="Choose how candidate frames are sampled across trial timelines">
                <option value="mixed">Mixed K-Means + Uniform</option>
                <option value="kmean">K-Means Diversity</option>
                <option value="uniform">Uniform Temporal</option>
              </select>
            </div>
            <div class="form-field" style="justify-content: flex-end;">
              <label class="checkbox-row" title="Overwrite previously extracted PNG frames in existing annotation sessions">
                <input type="checkbox" id="ann-empty-force" title="Toggle forced frame re-extraction" />
                <span>Re-extract existing frames</span>
              </label>
            </div>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span class="subtle-caption">Frames are extracted natively without requiring an external desktop GUI.</span>
        <button id="btn-ann-empty-extract" class="btn btn-primary" type="button" title="Sample synchronized frames across all camera views into the Training Datasets &amp; Labels folder">Extract Frames</button>
      </div>
    </div>

    <!-- Active Multi-Camera Labeling Studio (Shown when sessions.length > 0) -->
    <div id="ann-studio-state" class="hidden">
      <div class="hig-card studio-toolbar">
        <div class="inline-row">
          <label for="ann-session-select" class="field-title">Session</label>
          <select id="ann-session-select" style="min-width: 210px;" title="Select a trial annotation session to inspect or label"></select>

          <button id="btn-ann-first" class="btn btn-secondary btn-sm" type="button" aria-label="First frame" title="Jump directly to the first frame in this session">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="11 17 6 12 11 7"></polyline><polyline points="18 17 13 12 18 7"></polyline></svg>
          </button>
          <button id="btn-ann-prev" class="btn btn-secondary btn-sm" type="button" aria-label="Previous frame" title="Previous frame (Left Arrow or [); loops from first frame to last">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 18 9 12 15 6"></polyline></svg>
          </button>
          <select id="ann-frame-select" style="min-width: 120px;" aria-label="Active frame" title="Jump directly to a specific extracted frame in this session"></select>
          <span id="ann-frame-counter" class="hig-pill pill-neutral" title="Current frame position within the active session">0 / 0</span>
          <button id="btn-ann-next" class="btn btn-secondary btn-sm" type="button" aria-label="Next frame" title="Next frame (Right Arrow or ]); loops from last frame to first">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"></polyline></svg>
          </button>
          <button id="btn-ann-last" class="btn btn-secondary btn-sm" type="button" aria-label="Last frame" title="Jump directly to the last frame in this session">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="13 17 18 12 13 7"></polyline><polyline points="6 17 11 12 6 7"></polyline></svg>
          </button>

          <label for="ann-camera-view-select" class="field-title" style="margin-left: 4px;">View</label>
          <select id="ann-camera-view-select" style="min-width: 140px;" aria-label="Camera view filter" title="Display all synchronized camera views side by side or focus on a single camera">
            <option value="__all__">All Cameras</option>
          </select>
        </div>

        <div class="inline-row">
          <span id="ann-dirty-badge" class="hig-pill pill-done" title="Indicates whether all placed keypoints on the current frame have been written to CollectedData CSV">Saved</span>
          <button id="btn-ann-undo" class="btn btn-secondary btn-sm" type="button" disabled title="Undo last keypoint placement or occlusion (Ctrl+Z)">Undo</button>
          <button id="btn-ann-save" class="btn btn-secondary btn-sm" type="button" title="Save annotations on the current frame to CollectedData CSV (Ctrl+S)">Save</button>
          <button id="btn-ann-build-lp" class="btn btn-primary btn-sm" type="button" title="Compile all labeled frames across sessions into a Lightning Pose training dataset ready for Step 4 (Train)">Prepare Training Dataset</button>
        </div>
      </div>

      <div class="annotator-layout">
        <div class="hig-card compact-card">
          <div class="card-header-row" style="margin-bottom: 10px;">
            <h3>Keypoints</h3>
            <button id="btn-ann-occlude" class="btn btn-secondary btn-sm" type="button" title="Mark the selected keypoint as occluded (NaN) in the active camera view (Right-click or Delete)">Occlude</button>
          </div>

          <div class="ann-mode-box">
            <label for="ann-click-mode">
              <span>Click Mode</span>
              <span class="help-tip" tabindex="0" data-tip="Next Label (default) moves to the next unlabeled landmark after each click. Next Frame keeps the same landmark selected and jumps to the next frame on every click (DLC rapid single-keypoint sweep). Stay on Label keeps both the current landmark and frame selected for fine-tuning.">?</span>
            </label>
            <select id="ann-click-mode" title="Choose whether clicking a landmark advances to the next label, advances to the next frame, or stays on the current label">
              <option value="next_label" selected>Next Label on Click</option>
              <option value="next_frame">Next Frame on Click</option>
              <option value="stay">Stay on Current Label</option>
            </select>
            <p id="ann-click-mode-hint" class="ann-mode-hint">Advances to the next unlabeled landmark in the clicked camera.</p>
          </div>

          <div id="ann-bp-palette" class="bp-palette"></div>

          <details class="hig-disclosure">
            <summary title="Expand to adjust display brightness, contrast, skeleton overlay, or session filter">Image Adjustments</summary>
            <div class="disclosure-body">
              <div class="form-field">
                <label for="ann-brightness">Brightness</label>
                <input id="ann-brightness" type="range" min="50" max="300" value="100" title="Adjust canvas preview brightness (display only; does not alter stored PNGs)" />
              </div>
              <div class="form-field">
                <label for="ann-contrast">Contrast</label>
                <input id="ann-contrast" type="range" min="50" max="300" value="100" title="Adjust canvas preview contrast (display only; does not alter stored PNGs)" />
              </div>
              <div class="form-field">
                <label for="ann-session-filter">Session Filter</label>
                <select id="ann-session-filter" title="Show all annotation sessions or filter to active-learning outlier sessions only">
                  <option value="all">All Sessions</option>
                  <option value="outliers">Outlier Sessions Only</option>
                </select>
              </div>
              <div class="form-field">
                <label class="checkbox-row" title="Draw skeleton connection edges defined in Step 1 (Rig) between placed keypoints">
                  <input type="checkbox" id="ann-show-skeleton" checked title="Toggle skeleton edge overlay" />
                  <span>Show skeleton lines</span>
                </label>
              </div>
              <button id="btn-ann-reset-view" class="btn btn-secondary btn-sm" type="button" style="width: 100%;" title="Reset zoom and pan across all camera canvases to fit frame bounds">Reset Zoom &amp; Pan</button>
            </div>
          </details>

          <details class="hig-disclosure">
            <summary title="Expand to sample additional frames or run active-learning outlier extraction from model predictions">Extract More / Outlier Frames</summary>
            <div class="disclosure-body">
              <div class="form-field">
                <label for="ann-add-frames">Add Frames per Trial</label>
                <div class="input-action-row">
                  <input id="ann-add-frames" type="number" min="1" value="10" title="Number of additional synchronized frame sets to append per trial" />
                  <button id="btn-ann-extract" class="btn btn-secondary btn-sm" type="button" title="Extract additional synchronized frames into the current labeling workspace">Add</button>
                </div>
              </div>
              <div class="form-field">
                <label for="ann-extract-mode">Sampling</label>
                <select id="ann-extract-mode" title="Frame sampling strategy for newly added frames">
                  <option value="mixed">Mixed K-Means + Uniform</option>
                  <option value="kmean">K-Means Diversity</option>
                  <option value="uniform">Uniform Temporal</option>
                </select>
              </div>
              <hr class="card-section-divider" />
              <div class="form-grid-2">
                <div class="form-field">
                  <label for="ann-outlier-thresh">
                    Confidence &lt;
                    <span class="help-tip" tabindex="0" data-tip="Flags frames where 2D prediction confidence falls below this threshold for active-learning relabeling.">?</span>
                  </label>
                  <input id="ann-outlier-thresh" type="number" step="0.05" min="0.05" max="0.99" value="0.60" title="Likelihood threshold below which predicted frames are flagged as low-confidence outliers" />
                </div>
                <div class="form-field">
                  <label for="ann-outlier-jump">
                    Jump (px) &gt;
                    <span class="help-tip" tabindex="0" data-tip="Flags frames with sudden frame-to-frame pixel jumps exceeding this displacement, catching high-confidence tracking glitches.">?</span>
                  </label>
                  <input id="ann-outlier-jump" type="number" min="5" value="50" title="Frame-to-frame pixel displacement threshold above which kinematic jumps are flagged as outliers" />
                </div>
              </div>
              <button id="btn-ann-outliers" class="btn btn-secondary btn-sm" type="button" style="width: 100%; margin-top: 8px;" title="Scan existing 2D predictions using low-confidence, kinematic-jump, and K-Means diversity criteria to extract outlier frames">Extract Outlier Frames</button>
            </div>
          </details>

          <details class="hig-disclosure">
            <summary title="Expand to view mouse and keyboard shortcuts for faster multi-camera labeling">Keyboard Shortcuts</summary>
            <div class="disclosure-body" style="font-size: 12px; color: var(--text-secondary); line-height: 1.6;">
              <div><strong>Click</strong>: Place selected keypoint</div>
              <div><strong>Right-click / Delete</strong>: Mark occluded</div>
              <div><strong>Scroll wheel</strong>: Zoom at cursor</div>
              <div><strong>Middle-drag / Shift + Drag</strong>: Pan canvas</div>
              <div><strong>Left / Right Arrow</strong> (or <strong>[ / ]</strong>): Previous / next frame (loops at ends)</div>
              <div><strong>&lt;&lt; / &gt;&gt;</strong> toolbar buttons: Jump to first / last frame</div>
              <div><strong>Up / Down Arrow</strong> (or <strong>1 – 9</strong>): Select keypoint</div>
              <div><strong>Ctrl + Z</strong> (<strong>Ctrl + Y</strong>): Undo / redo last action</div>
              <div><strong>Ctrl + S</strong>: Save annotations</div>
            </div>
          </details>
        </div>

        <div id="ann-multicam-grid" class="multicam-grid"></div>
      </div>
    </div>

    ${renderStepFooter("step-ingest", "Ingest", "step-train", "Train")}
  `;

  bindAnnotatorEvents();
}

export async function refreshAnnotator() {
  if (!state.activeConfigPath) {
    setStudioMode(false);
    return;
  }
  if (annState.dirty || annState.saving || annState.navigating) return;
  const configPath = state.activeConfigPath;
  try {
    const data = await apiGet(`/api/annotator/sessions?config_path=${encodeURIComponent(configPath)}`);
    if (configPath !== state.activeConfigPath || annState.dirty || annState.navigating) return;
    const sameWorkspace = annState.configPath === configPath;
    if (!sameWorkspace) {
      annState.activeSessionId = "";
      annState.cameraViewFilter = "__all__";
      annState.undoStack = [];
      annState.redoStack = [];
      updateUndoUI();
      clearSessionCaches({ clearImages: true });
    } else {
      clearSessionCaches({ clearImages: false });
    }
    annState.configPath = configPath;
    annState.sessions = data.sessions || [];
    annState.bodyparts = data.bodyparts || [];
    setStudioMode(annState.sessions.length > 0);
    if (annState.sessions.length > 0) {
      await navigateAnnotation(() => applySessionFilter(sameWorkspace ? annState.frameIndex : 0));
    }
    await refreshPipelineStatus();
  } catch (err) {
    showToast(`Could not load annotation sessions: ${err.message}`, true);
  }
}

function setStudioMode(hasSessions) {
  const isStudio = Boolean(hasSessions);
  document.getElementById("ann-empty-state").classList.toggle("hidden", isStudio);
  document.getElementById("ann-studio-state").classList.toggle("hidden", !isStudio);
  setWideStudio("label", isStudio);
}

function formatSessionOptionText(s) {
  const prefix = s.is_outlier ? "Outliers · " : "";
  const camSummary = Object.entries(s.labeled_frames_by_camera || {})
    .map(([c, n]) => `${c} ${n}/${s.total_frames}`)
    .join(" · ");
  return `${prefix}${s.session_id} (${camSummary || `${s.total_frames} frames`})`;
}

function rebuildSessionSelectOptions() {
  const sel = document.getElementById("ann-session-select");
  if (!sel) return;
  sel.innerHTML = "";
  for (const s of annState.filteredSessions) {
    const opt = document.createElement("option");
    opt.value = s.session_id;
    opt.textContent = formatSessionOptionText(s);
    sel.appendChild(opt);
  }
}

async function applySessionFilter(frameIndex = 0) {
  const mode = document.getElementById("ann-session-filter").value;
  annState.filteredSessions = annState.sessions.filter((s) => (mode === "outliers" ? Boolean(s.is_outlier) : true));

  const sel = document.getElementById("ann-session-select");
  sel.innerHTML = "";
  if (annState.filteredSessions.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No matching sessions";
    sel.appendChild(opt);
    annState.activeSessionId = "";
    annState.frames = [];
    annState.camerasData = {};
    annState.mountedCamNames = [];
    annState.renderedFrameOptionsKey = "";
    updateFrameNavButtons();
    document.getElementById("ann-multicam-grid").innerHTML = `
      <div class="hig-card compact-card"><p class="subtle-caption">No sessions match the selected filter.</p></div>
    `;
    renderBodypartPalette();
    return;
  }

  rebuildSessionSelectOptions();

  const active = annState.filteredSessions.find((session) => session.session_id === annState.activeSessionId);
  const sessionId = active?.session_id || annState.filteredSessions[0].session_id;
  sel.value = sessionId;
  return selectSession(sessionId, active ? frameIndex : 0);
}

async function selectSession(sessionId, frameIdx = 0, targetFrameName = "") {
  let sess = annState.filteredSessions.find((s) => s.session_id === sessionId);
  if (!sess) {
    const unfiltered = annState.sessions.find((s) => s.session_id === sessionId);
    if (!unfiltered) {
      const selEl = document.getElementById("ann-session-select");
      const frameEl = document.getElementById("ann-frame-select");
      if (selEl) selEl.value = annState.activeSessionId;
      if (frameEl) frameEl.value = String(annState.frameIndex);
      return false;
    }
    const filterEl = document.getElementById("ann-session-filter");
    if (filterEl) {
      filterEl.value = "all";
      filterEl.dataset.applied = "all";
    }
    annState.filteredSessions = [...annState.sessions];
    rebuildSessionSelectOptions();
    sess = unfiltered;
  }
  const frames = sess?.frames || [];
  let resolvedIdx = frameIdx;
  if (targetFrameName) {
    const namedIdx = frames.indexOf(targetFrameName);
    if (namedIdx >= 0) resolvedIdx = namedIdx;
  }
  const index = frames.length > 0 ? Math.max(0, Math.min(resolvedIdx, frames.length - 1)) : 0;
  if (frames.length && !await loadSynchronizedFrame(sessionId, frames[index])) {
    document.getElementById("ann-session-select").value = annState.activeSessionId;
    document.getElementById("ann-frame-select").value = String(annState.frameIndex);
    return false;
  }
  annState.activeSessionId = sessionId;
  annState.frames = frames;
  annState.frameIndex = index;
  const sessSel = document.getElementById("ann-session-select");
  if (sessSel) sessSel.value = sessionId;

  syncFrameSelectOptions(sessionId, annState.frames);
  updateFrameNavButtons();
  const frameSel = document.getElementById("ann-frame-select");
  if (annState.frames.length > 0) {
    if (frameSel) frameSel.value = String(annState.frameIndex);
    document.getElementById("ann-frame-counter").textContent = `${index + 1} / ${frames.length}`;
    prefetchNeighborFrames(state.activeConfigPath, sessionId, annState.frames, index);
  } else {
    document.getElementById("ann-frame-counter").textContent = "0 / 0";
  }
  return true;
}

function clearSessionCaches({ clearImages = false } = {}) {
  annState.sessionFramesCache.clear();
  annState.sessionLoadPromises.clear();
  if (clearImages) {
    annState.imageCache.clear();
    annState.imageLoadPromises.clear();
  }
}

function cloneKeypointsMap(kpObj) {
  const out = {};
  if (!kpObj || typeof kpObj !== "object") return out;
  for (const [bp, pt] of Object.entries(kpObj)) {
    out[bp] = pt && pt.x != null && pt.y != null ? { x: pt.x, y: pt.y } : { x: null, y: null };
  }
  return out;
}

function syncFrameSelectOptions(sessionId, frames) {
  const frameSel = document.getElementById("ann-frame-select");
  if (!frameSel) return;
  const first = frames[0] || "";
  const last = frames[frames.length - 1] || "";
  const nextKey = `${sessionId}::${frames.length}::${first}::${last}`;
  if (annState.renderedFrameOptionsKey === nextKey && frameSel.options.length === frames.length) {
    return;
  }
  annState.renderedFrameOptionsKey = nextKey;
  const frag = document.createDocumentFragment();
  frames.forEach((fname, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = fname;
    frag.appendChild(opt);
  });
  frameSel.replaceChildren(frag);
}

function updateFrameNavButtons() {
  const disabled = annState.frames.length === 0;
  for (const id of ["btn-ann-first", "btn-ann-prev", "btn-ann-next", "btn-ann-last"]) {
    const btn = document.getElementById(id);
    if (btn) btn.disabled = disabled;
  }
}

function syncCameraViewSelectOptions(camNames) {
  const sel = document.getElementById("ann-camera-view-select");
  if (!sel) return;
  if (annState.cameraViewFilter !== "__all__" && !camNames.includes(annState.cameraViewFilter)) {
    annState.cameraViewFilter = "__all__";
  }
  const nextKey = camNames.join("\0");
  if (annState.renderedCamViewOptionsKey !== nextKey) {
    annState.renderedCamViewOptionsKey = nextKey;
    const frag = document.createDocumentFragment();
    const allOpt = document.createElement("option");
    allOpt.value = "__all__";
    allOpt.textContent = camNames.length > 1 ? `All Cameras (${camNames.length})` : "All Cameras";
    frag.appendChild(allOpt);
    for (const cam of camNames) {
      const opt = document.createElement("option");
      opt.value = cam;
      opt.textContent = cam;
      frag.appendChild(opt);
    }
    sel.replaceChildren(frag);
  }
  sel.value = annState.cameraViewFilter;
}

function applyCameraViewFilter() {
  const grid = document.getElementById("ann-multicam-grid");
  const isSingle = annState.cameraViewFilter !== "__all__";
  if (grid) {
    grid.classList.toggle("single-camera-view", isSingle);
  }
  if (isSingle && annState.camerasData[annState.cameraViewFilter]) {
    annState.activeCamera = annState.cameraViewFilter;
  }
  for (const [cam, viewEntry] of Object.entries(annState.camerasData)) {
    const visible = !isSingle || cam === annState.cameraViewFilter;
    if (viewEntry.card) {
      viewEntry.card.classList.toggle("hidden", !visible);
    }
  }
  redrawAllCanvases();
  renderBodypartPalette();
}

function getCachedImageSync(url) {
  if (!url) return null;
  const cached = annState.imageCache.get(url);
  if (cached && cached.complete && cached.naturalWidth > 0) {
    annState.imageCache.delete(url);
    annState.imageCache.set(url, cached);
    return cached;
  }
  return null;
}

function loadImageCached(url) {
  const syncHit = getCachedImageSync(url);
  if (syncHit) return Promise.resolve(syncHit);
  const existing = annState.imageLoadPromises.get(url);
  if (existing) return existing;

  const promise = new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      annState.imageLoadPromises.delete(url);
      if (annState.imageCache.has(url)) {
        annState.imageCache.delete(url);
      }
      annState.imageCache.set(url, img);
      while (annState.imageCache.size > MAX_CACHED_IMAGES) {
        const oldestKey = annState.imageCache.keys().next().value;
        if (!oldestKey) break;
        annState.imageCache.delete(oldestKey);
      }
      resolve(img);
    };
    img.onerror = (err) => {
      annState.imageLoadPromises.delete(url);
      reject(err);
    };
    img.src = url;
  });
  annState.imageLoadPromises.set(url, promise);
  return promise;
}

async function preloadSessionPayload(configPath, sessionId) {
  const cacheKey = `${configPath}::${sessionId}`;
  const cached = annState.sessionFramesCache.get(cacheKey);
  if (cached) return cached;
  const inflight = annState.sessionLoadPromises.get(cacheKey);
  if (inflight) return inflight;

  const params = new URLSearchParams({
    config_path: configPath,
    session_id: sessionId,
  });
  const req = apiGet(`/api/annotator/session?${params.toString()}`)
    .then((bulk) => {
      annState.sessionLoadPromises.delete(cacheKey);
      if (!bulk || typeof bulk.frames !== "object") return null;
      const frameMap = new Map();
      const bps = bulk.bodyparts || annState.bodyparts;
      const skel = bulk.skeleton || [];
      for (const [fname, fentry] of Object.entries(bulk.frames)) {
        frameMap.set(fname, {
          bodyparts: bps,
          skeleton: skel,
          cameras: (fentry && fentry.cameras) || {},
        });
      }
      annState.sessionFramesCache.set(cacheKey, frameMap);
      return frameMap;
    })
    .catch(() => {
      annState.sessionLoadPromises.delete(cacheKey);
      return null;
    });

  annState.sessionLoadPromises.set(cacheKey, req);
  return req;
}

async function getOrFetchFramePayload(configPath, sessionId, frameName) {
  const cacheKey = `${configPath}::${sessionId}`;
  const existingMap = annState.sessionFramesCache.get(cacheKey);
  if (existingMap && existingMap.has(frameName)) {
    return existingMap.get(frameName);
  }
  const loadedMap = await preloadSessionPayload(configPath, sessionId);
  if (loadedMap && loadedMap.has(frameName)) {
    return loadedMap.get(frameName);
  }
  const params = new URLSearchParams({
    config_path: configPath,
    session_id: sessionId,
    frame_name: frameName,
  });
  return apiGet(`/api/annotator/frame?${params.toString()}`);
}

function prefetchNeighborFrames(configPath, sessionId, frames, centerIdx) {
  const len = frames.length;
  if (!configPath || !sessionId || len === 0) return;
  const frameMap = annState.sessionFramesCache.get(`${configPath}::${sessionId}`);
  if (!frameMap) return;

  const rawOffsets = [1, -1, 2, -2, 3, -centerIdx, len - 1 - centerIdx];
  const candidateIndices = [];
  const seen = new Set([centerIdx]);
  for (const off of rawOffsets) {
    const idx = ((centerIdx + off) % len + len) % len;
    if (!seen.has(idx)) {
      seen.add(idx);
      candidateIndices.push(idx);
    }
  }

  const singleCam = annState.cameraViewFilter !== "__all__" ? annState.cameraViewFilter : "";
  for (const idx of candidateIndices) {
    const entry = frameMap.get(frames[idx]);
    if (!entry || !entry.cameras) continue;
    const cams = Object.keys(entry.cameras);
    const orderedCams = singleCam && cams.includes(singleCam)
      ? [singleCam, ...cams.filter((c) => c !== singleCam)]
      : cams;
    for (const cam of orderedCams) {
      const cinfo = entry.cameras[cam];
      if (cinfo && cinfo.exists && cinfo.image_url && !annState.imageCache.has(cinfo.image_url)) {
        loadImageCached(cinfo.image_url).catch(() => {});
      }
    }
  }
}

function setDirty(flag) {
  annState.dirty = Boolean(flag);
  const badge = document.getElementById("ann-dirty-badge");
  if (!badge) return;
  badge.className = `hig-pill ${annState.dirty ? "pill-pending" : "pill-done"}`;
  badge.textContent = annState.dirty ? "Unsaved" : "Saved";
}

async function loadSynchronizedFrame(sessionId, frameName) {
  const configPath = state.activeConfigPath;
  try {
    const payload = await getOrFetchFramePayload(configPath, sessionId, frameName);
    if (configPath !== state.activeConfigPath || annState.dirty) return false;
    annState.bodyparts = payload.bodyparts || annState.bodyparts;
    annState.skeleton = payload.skeleton || [];
    if (annState.activeBpIndex >= annState.bodyparts.length) {
      annState.activeBpIndex = 0;
    }

    const camsObj = payload.cameras || {};
    const camNames = Object.keys(camsObj);
    syncCameraViewSelectOptions(camNames);
    if (annState.cameraViewFilter !== "__all__" && camsObj[annState.cameraViewFilter]) {
      annState.activeCamera = annState.cameraViewFilter;
    } else if (!annState.activeCamera || !camsObj[annState.activeCamera]) {
      annState.activeCamera = camNames[0] || "";
    }

    updateMulticamCanvases(camNames, camsObj);
    renderBodypartPalette();
    setDirty(false);
    return true;
  } catch (err) {
    showToast(`Could not load frame ${frameName}: ${err.message}`, true);
    return false;
  }
}

function ensureMulticamCardsMounted(camNames, prevViews) {
  const grid = document.getElementById("ann-multicam-grid");
  const sameStructure =
    annState.mountedCamNames.length === camNames.length &&
    annState.mountedCamNames.every((cam, idx) => cam === camNames[idx]) &&
    camNames.every((cam) => annState.camerasData[cam] && annState.camerasData[cam].canvas && annState.camerasData[cam].canvas.isConnected);

  if (sameStructure) return;

  grid.innerHTML = "";
  annState.camerasData = {};
  annState.mountedCamNames = [...camNames];

  for (const cam of camNames) {
    const prev = prevViews[cam];
    const card = document.createElement("div");
    card.className = "cam-canvas-card";
    card.innerHTML = `
      <div class="cam-canvas-header">
        <span>${escapeHtml(cam)}</span>
        <span id="cam-coords-${escapeHtml(cam)}" class="mono-caption"></span>
      </div>
      <div class="cam-canvas-wrap">
        <canvas data-cam="${escapeHtml(cam)}"></canvas>
      </div>
    `;
    grid.appendChild(card);

    const canvas = card.querySelector("canvas");
    const coordsEl = card.querySelector(`#cam-coords-${CSS.escape ? CSS.escape(cam) : cam}`) || document.getElementById(`cam-coords-${cam}`);
    const viewEntry = {
      camera: cam,
      card,
      canvas,
      coordsEl,
      exists: false,
      width: 640,
      height: 480,
      keypoints: {},
      imageObj: null,
      imageUrl: "",
      loadToken: 0,
      zoom: prev ? prev.zoom : 1.0,
      panX: prev ? prev.panX : 0,
      panY: prev ? prev.panY : 0,
      panning: false,
      panOrigin: null,
    };
    annState.camerasData[cam] = viewEntry;
    attachCanvasInteractions(canvas, viewEntry);
  }
}

function updateMulticamCanvases(camNames, camsObj) {
  const prevViews = annState.camerasData;
  ensureMulticamCardsMounted(camNames, prevViews);

  const grid = document.getElementById("ann-multicam-grid");
  const isSingle = annState.cameraViewFilter !== "__all__";
  if (grid) {
    grid.classList.toggle("single-camera-view", isSingle);
  }

  for (const cam of camNames) {
    const info = camsObj[cam] || {};
    const viewEntry = annState.camerasData[cam];
    const visible = !isSingle || cam === annState.cameraViewFilter;
    if (viewEntry.card) {
      viewEntry.card.classList.toggle("hidden", !visible);
    }

    viewEntry.exists = Boolean(info.exists);
    viewEntry.width = info.width || viewEntry.width || 640;
    viewEntry.height = info.height || viewEntry.height || 480;
    viewEntry.keypoints = cloneKeypointsMap(info.keypoints);
    const nextUrl = info.exists && info.image_url ? info.image_url : "";
    viewEntry.imageUrl = nextUrl;

    const labelEl = viewEntry.coordsEl || document.getElementById(`cam-coords-${cam}`);
    if (labelEl) {
      labelEl.textContent = `${info.width || 0} x ${info.height || 0}`;
    }

    const token = ++viewEntry.loadToken;
    if (nextUrl) {
      const syncImg = getCachedImageSync(nextUrl);
      if (syncImg) {
        viewEntry.imageObj = syncImg;
        viewEntry.width = syncImg.naturalWidth || viewEntry.width;
        viewEntry.height = syncImg.naturalHeight || viewEntry.height;
        drawCameraCanvas(viewEntry);
      } else {
        viewEntry.imageObj = null;
        drawCameraCanvas(viewEntry);
        loadImageCached(nextUrl)
          .then((img) => {
            if (viewEntry.loadToken !== token) return;
            viewEntry.imageObj = img;
            viewEntry.width = img.naturalWidth || viewEntry.width;
            viewEntry.height = img.naturalHeight || viewEntry.height;
            drawCameraCanvas(viewEntry);
          })
          .catch(() => {
            if (viewEntry.loadToken !== token) return;
            viewEntry.imageObj = null;
            drawCameraCanvas(viewEntry);
          });
      }
    } else {
      viewEntry.imageObj = null;
      drawCameraCanvas(viewEntry);
    }
  }
}

function getBaseFitTransform(canvas, viewEntry) {
  const rect = canvas.getBoundingClientRect();
  const cw = Math.max(100, Math.round(rect.width || 400));
  const ch = Math.max(100, Math.round(rect.height || 300));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }
  const baseScale = Math.min(cw / viewEntry.width, ch / viewEntry.height);
  const effScale = baseScale * viewEntry.zoom;
  const offsetX = (cw - viewEntry.width * effScale) / 2 + viewEntry.panX;
  const offsetY = (ch - viewEntry.height * effScale) / 2 + viewEntry.panY;
  return { cw, ch, effScale, offsetX, offsetY };
}

function drawCameraCanvas(viewEntry) {
  const canvas = viewEntry.canvas;
  if (!canvas) return;
  if (viewEntry.card && viewEntry.card.classList.contains("hidden")) return;
  const ctx = canvas.getContext("2d");
  const { cw, ch, effScale, offsetX, offsetY } = getBaseFitTransform(canvas, viewEntry);

  ctx.clearRect(0, 0, cw, ch);
  ctx.fillStyle = "#1c1c1e";
  ctx.fillRect(0, 0, cw, ch);

  if (!viewEntry.imageObj) {
    ctx.fillStyle = "#8e8e93";
    ctx.font = "12.5px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillText(viewEntry.exists ? "Loading frame..." : "Frame unavailable for this camera", 16, ch / 2);
    return;
  }

  ctx.save();
  ctx.filter = `brightness(${annState.brightness}%) contrast(${annState.contrast}%)`;
  ctx.drawImage(
    viewEntry.imageObj,
    offsetX,
    offsetY,
    viewEntry.width * effScale,
    viewEntry.height * effScale
  );
  ctx.restore();

  if (annState.showSkeleton && Array.isArray(annState.skeleton)) {
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
    ctx.lineWidth = 1.6;
    for (const [bpA, bpB] of annState.skeleton) {
      const ptA = viewEntry.keypoints[bpA];
      const ptB = viewEntry.keypoints[bpB];
      if (ptA && ptA.x != null && ptA.y != null && ptB && ptB.x != null && ptB.y != null) {
        ctx.beginPath();
        ctx.moveTo(offsetX + ptA.x * effScale, offsetY + ptA.y * effScale);
        ctx.lineTo(offsetX + ptB.x * effScale, offsetY + ptB.y * effScale);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  const activeBp = annState.bodyparts[annState.activeBpIndex];
  annState.bodyparts.forEach((bp, idx) => {
    const pt = viewEntry.keypoints[bp];
    if (!pt || pt.x == null || pt.y == null) return;
    const sx = offsetX + pt.x * effScale;
    const sy = offsetY + pt.y * effScale;
    const color = BODYPART_PALETTE[idx % BODYPART_PALETTE.length];
    const isSel = bp === activeBp;

    ctx.save();
    ctx.fillStyle = color;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = isSel ? 2.0 : 1.4;
    ctx.beginPath();
    ctx.arc(sx, sy, isSel ? 6.5 : 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    if (isSel) {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(sx - 10, sy);
      ctx.lineTo(sx + 10, sy);
      ctx.moveTo(sx, sy - 10);
      ctx.lineTo(sx, sy + 10);
      ctx.stroke();
    }

    ctx.fillStyle = "#ffffff";
    ctx.font = "500 11px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillText(bp, sx + 8, sy - 6);
    ctx.restore();
  });
}

function redrawAllCanvases() {
  for (const v of Object.values(annState.camerasData)) {
    drawCameraCanvas(v);
  }
}

function clonePoint(pt) {
  if (!pt || pt.x == null || pt.y == null) return { x: null, y: null };
  return { x: pt.x, y: pt.y };
}

function pointsEqual(a, b) {
  const ax = a && a.x != null ? a.x : null;
  const ay = a && a.y != null ? a.y : null;
  const bx = b && b.x != null ? b.x : null;
  const by = b && b.y != null ? b.y : null;
  return ax === bx && ay === by;
}

function updateUndoUI() {
  const btn = document.getElementById("btn-ann-undo");
  if (!btn) return;
  const count = annState.undoStack.length;
  btn.disabled = count === 0;
  btn.title = count > 0
    ? `Undo last keypoint action (${count} available, Ctrl+Z)`
    : "Undo last keypoint placement or occlusion (Ctrl+Z)";
}

function recordKeypointMutation(changes, prevBpIndex, prevCamera) {
  if (!changes || changes.length === 0) return;
  annState.undoStack.push({
    sessionId: annState.activeSessionId,
    frameIndex: annState.frameIndex,
    frameName: annState.frames[annState.frameIndex] || "",
    prevBpIndex,
    nextBpIndex: annState.activeBpIndex,
    prevCamera,
    nextCamera: annState.activeCamera,
    changes,
  });
  if (annState.undoStack.length > 100) {
    annState.undoStack.shift();
  }
  annState.redoStack = [];
  updateUndoUI();
}

function selectNextLabelForCamera(cameraName) {
  const total = annState.bodyparts.length;
  if (total <= 1) return;
  const camView = annState.camerasData[cameraName];
  if (camView && camView.keypoints) {
    for (let offset = 1; offset < total; offset += 1) {
      const candidateIdx = (annState.activeBpIndex + offset) % total;
      const bp = annState.bodyparts[candidateIdx];
      const pt = camView.keypoints[bp];
      if (!pt || pt.x == null || pt.y == null) {
        annState.activeBpIndex = candidateIdx;
        return;
      }
    }
  }
  annState.activeBpIndex = (annState.activeBpIndex + 1) % total;
}

function handlePostPlacementAdvance(cameraName) {
  if (annState.clickMode === "next_label") {
    selectNextLabelForCamera(cameraName);
    redrawAllCanvases();
    renderBodypartPalette();
    return;
  }
  if (annState.clickMode === "next_frame") {
    renderBodypartPalette();
    stepFrame(1);
    return;
  }
  renderBodypartPalette();
}

export async function undoLastAnnotation() {
  if (annState.navigating || annState.saving || annState.undoStack.length === 0) return false;
  const entry = annState.undoStack.pop();
  updateUndoUI();

  const currentFrameName = annState.frames[annState.frameIndex] || "";
  const onTargetFrame =
    entry.sessionId === annState.activeSessionId &&
    (entry.frameName ? entry.frameName === currentFrameName : entry.frameIndex === annState.frameIndex);
  if (!onTargetFrame) {
    const ok = await navigateAnnotation(() => selectSession(entry.sessionId, entry.frameIndex, entry.frameName));
    if (!ok) {
      annState.undoStack.push(entry);
      updateUndoUI();
      return false;
    }
  }

  for (const ch of entry.changes) {
    const view = annState.camerasData[ch.camera];
    if (view) {
      view.keypoints[ch.bodypart] = clonePoint(ch.prevPoint);
    }
  }
  if (entry.prevBpIndex >= 0 && entry.prevBpIndex < annState.bodyparts.length) {
    annState.activeBpIndex = entry.prevBpIndex;
  }
  if (entry.prevCamera && annState.camerasData[entry.prevCamera]) {
    annState.activeCamera = entry.prevCamera;
  }
  setDirty(true);
  redrawAllCanvases();
  renderBodypartPalette();
  annState.redoStack.push(entry);
  if (!onTargetFrame) {
    await saveCurrentFrameAnnotations(true);
  }
  return true;
}

export async function redoLastAnnotation() {
  if (annState.navigating || annState.saving || annState.redoStack.length === 0) return false;
  const entry = annState.redoStack.pop();

  const currentFrameName = annState.frames[annState.frameIndex] || "";
  const onTargetFrame =
    entry.sessionId === annState.activeSessionId &&
    (entry.frameName ? entry.frameName === currentFrameName : entry.frameIndex === annState.frameIndex);
  if (!onTargetFrame) {
    const ok = await navigateAnnotation(() => selectSession(entry.sessionId, entry.frameIndex, entry.frameName));
    if (!ok) {
      annState.redoStack.push(entry);
      return false;
    }
  }

  for (const ch of entry.changes) {
    const view = annState.camerasData[ch.camera];
    if (view) {
      view.keypoints[ch.bodypart] = clonePoint(ch.nextPoint);
    }
  }
  if (entry.nextBpIndex >= 0 && entry.nextBpIndex < annState.bodyparts.length) {
    annState.activeBpIndex = entry.nextBpIndex;
  }
  if (entry.nextCamera && annState.camerasData[entry.nextCamera]) {
    annState.activeCamera = entry.nextCamera;
  }
  setDirty(true);
  redrawAllCanvases();
  renderBodypartPalette();
  annState.undoStack.push(entry);
  updateUndoUI();
  if (!onTargetFrame) {
    await saveCurrentFrameAnnotations(true);
  }
  return true;
}

function attachCanvasInteractions(canvas, viewEntry) {
  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
  canvas.addEventListener("auxclick", (ev) => {
    if (ev.button === 1) ev.preventDefault();
  });

  const screenToImage = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const cx = ev.clientX - rect.left;
    const cy = ev.clientY - rect.top;
    const { effScale, offsetX, offsetY } = getBaseFitTransform(canvas, viewEntry);
    const ix = (cx - offsetX) / effScale;
    const iy = (cy - offsetY) / effScale;
    return { ix, iy };
  };

  canvas.addEventListener("mousedown", (ev) => {
    if (ev.button === 1) {
      ev.preventDefault();
    }
    if (annState.navigating || annState.saving) return;
    const prevCamera = annState.activeCamera;
    const prevBpIndex = annState.activeBpIndex;
    annState.activeCamera = viewEntry.camera;
    if (ev.button === 1 || (ev.button === 0 && (ev.shiftKey || ev.altKey))) {
      ev.preventDefault();
      viewEntry.panning = true;
      viewEntry.panOrigin = { x: ev.clientX - viewEntry.panX, y: ev.clientY - viewEntry.panY };
      canvas.classList.add("is-panning");
      return;
    }

    const activeBp = annState.bodyparts[annState.activeBpIndex];
    if (!activeBp) return;

    if (ev.button === 2) {
      ev.preventDefault();
      const prevPoint = clonePoint(viewEntry.keypoints[activeBp]);
      const nextPoint = { x: null, y: null };
      const mutated = !pointsEqual(prevPoint, nextPoint);
      viewEntry.keypoints[activeBp] = nextPoint;
      if (mutated) {
        setDirty(true);
      }
      drawCameraCanvas(viewEntry);
      const shouldAdvanceFrame = annState.clickMode === "next_frame";
      if (!shouldAdvanceFrame) {
        handlePostPlacementAdvance(viewEntry.camera);
      }
      if (mutated) {
        recordKeypointMutation(
          [{ camera: viewEntry.camera, bodypart: activeBp, prevPoint, nextPoint }],
          prevBpIndex,
          prevCamera
        );
      }
      if (shouldAdvanceFrame) {
        handlePostPlacementAdvance(viewEntry.camera);
      }
      return;
    }

    if (ev.button === 0) {
      const { ix, iy } = screenToImage(ev);
      if (ix < 0 || iy < 0 || ix > viewEntry.width || iy > viewEntry.height) return;
      const prevPoint = clonePoint(viewEntry.keypoints[activeBp]);
      const nextPoint = {
        x: Math.round(ix * 100) / 100,
        y: Math.round(iy * 100) / 100,
      };
      viewEntry.keypoints[activeBp] = nextPoint;
      setDirty(true);
      drawCameraCanvas(viewEntry);
      const shouldAdvanceFrame = annState.clickMode === "next_frame";
      if (!shouldAdvanceFrame) {
        handlePostPlacementAdvance(viewEntry.camera);
      }
      if (!pointsEqual(prevPoint, nextPoint)) {
        recordKeypointMutation(
          [{ camera: viewEntry.camera, bodypart: activeBp, prevPoint, nextPoint }],
          prevBpIndex,
          prevCamera
        );
      }
      if (shouldAdvanceFrame) {
        handlePostPlacementAdvance(viewEntry.camera);
      }
    }
  });

  canvas.addEventListener("mousemove", (ev) => {
    const { ix, iy } = screenToImage(ev);
    const labelEl = document.getElementById(`cam-coords-${viewEntry.camera}`);
    if (labelEl && ix >= 0 && iy >= 0 && ix <= viewEntry.width && iy <= viewEntry.height) {
      labelEl.textContent = `${ix.toFixed(1)}, ${iy.toFixed(1)} · ${viewEntry.zoom.toFixed(1)}x`;
    }
    if (viewEntry.panning && viewEntry.panOrigin) {
      ev.preventDefault();
      viewEntry.panX = ev.clientX - viewEntry.panOrigin.x;
      viewEntry.panY = ev.clientY - viewEntry.panOrigin.y;
      drawCameraCanvas(viewEntry);
    }
  });

  canvas.addEventListener(
    "wheel",
    (ev) => {
      ev.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const cx = ev.clientX - rect.left;
      const cy = ev.clientY - rect.top;
      const before = getBaseFitTransform(canvas, viewEntry);
      const ix = (cx - before.offsetX) / before.effScale;
      const iy = (cy - before.offsetY) / before.effScale;

      const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
      const nextZoom = Math.max(0.5, Math.min(12.0, viewEntry.zoom * factor));
      const baseScale = Math.min(before.cw / viewEntry.width, before.ch / viewEntry.height);
      const nextEffScale = baseScale * nextZoom;

      viewEntry.zoom = nextZoom;
      viewEntry.panX = cx - ix * nextEffScale - (before.cw - viewEntry.width * nextEffScale) / 2;
      viewEntry.panY = cy - iy * nextEffScale - (before.ch - viewEntry.height * nextEffScale) / 2;
      drawCameraCanvas(viewEntry);
    },
    { passive: false }
  );
}

function renderBodypartPalette() {
  const pal = document.getElementById("ann-bp-palette");
  if (!pal) return;
  pal.innerHTML = "";
  const camNames = Object.keys(annState.camerasData);
  const singleCam =
    annState.cameraViewFilter !== "__all__" && annState.camerasData[annState.cameraViewFilter]
      ? annState.cameraViewFilter
      : "";

  annState.bodyparts.forEach((bp, idx) => {
    const color = BODYPART_PALETTE[idx % BODYPART_PALETTE.length];
    let labeledCams = 0;
    for (const c of camNames) {
      const pt = annState.camerasData[c].keypoints[bp];
      if (pt && pt.x != null && pt.y != null) labeledCams += 1;
    }
    let countLabel = `${labeledCams}/${camNames.length}`;
    if (singleCam && camNames.length > 1) {
      const singlePt = annState.camerasData[singleCam].keypoints[bp];
      const singleDone = singlePt && singlePt.x != null && singlePt.y != null ? 1 : 0;
      countLabel = `${singleDone}/1 (${labeledCams}/${camNames.length})`;
    }
    const row = document.createElement("div");
    row.className = `bp-item ${idx === annState.activeBpIndex ? "active" : ""}`;
    const keyHint = idx < 9 ? `${idx + 1}. ` : "";
    row.innerHTML = `
      <span><span class="bp-swatch" style="background:${color}"></span>${escapeHtml(keyHint + bp)}</span>
      <span class="subtle-caption">${escapeHtml(countLabel)}</span>
    `;
    row.addEventListener("click", () => {
      annState.activeBpIndex = idx;
      renderBodypartPalette();
      redrawAllCanvases();
    });
    pal.appendChild(row);
  });
}

export async function saveCurrentFrameAnnotations(silent = false) {
  if (annState.saving) return annState.saving;
  if (!annState.dirty) {
    if (!silent && annState.frames.length > 0) {
      setInlineSaveBadge("ann-dirty-badge", "saved", "Saved");
      showToast("All frame annotations saved.");
    }
    return true;
  }
  if (!annState.configPath || !annState.activeSessionId || annState.frames.length === 0) return false;
  const frameName = annState.frames[annState.frameIndex];
  const annotationsByCam = {};
  for (const [cam, v] of Object.entries(annState.camerasData)) {
    annotationsByCam[cam] = v.keypoints;
  }
  const targetConfigPath = annState.configPath;
  const targetSessionId = annState.activeSessionId;
  const snapshotByCam = {};
  for (const [cam, kp] of Object.entries(annotationsByCam)) {
    snapshotByCam[cam] = cloneKeypointsMap(kp);
  }
  const saveBtn = document.getElementById("btn-ann-save");
  if (!silent) {
    setInlineSaveBadge("ann-dirty-badge", "saving", "Saving...");
    if (saveBtn) {
      saveBtn.disabled = true;
      saveBtn.textContent = "Saving...";
    }
  }
  annState.saving = apiPost("/api/annotator/frame", {
    config_path: targetConfigPath,
    session_id: targetSessionId,
    frame_name: frameName,
    annotations_by_camera: snapshotByCam,
  }).then((res) => {
    setDirty(false);
    const cachedSession = annState.sessionFramesCache.get(`${targetConfigPath}::${targetSessionId}`);
    const cachedFrame = cachedSession && cachedSession.get(frameName);
    if (cachedFrame && cachedFrame.cameras) {
      for (const [cam, kpSnap] of Object.entries(snapshotByCam)) {
        if (cachedFrame.cameras[cam]) {
          cachedFrame.cameras[cam].keypoints = cloneKeypointsMap(kpSnap);
        }
      }
    }
    if (res && res.labeled_frames_by_camera) {
      for (const list of [annState.sessions, annState.filteredSessions]) {
        const match = list.find((s) => s.session_id === targetSessionId);
        if (match) {
          match.labeled_frames_by_camera = {
            ...(match.labeled_frames_by_camera || {}),
            ...res.labeled_frames_by_camera,
          };
        }
      }
      const sessSel = document.getElementById("ann-session-select");
      const updatedSess = annState.sessions.find((s) => s.session_id === targetSessionId);
      if (sessSel && updatedSess) {
        const opt = Array.from(sessSel.options).find((o) => o.value === targetSessionId);
        if (opt) opt.textContent = formatSessionOptionText(updatedSess);
      }
    }
    if (!silent) {
      if (saveBtn) {
        saveBtn.disabled = false;
        saveBtn.textContent = "Saved";
        saveBtn.classList.add("btn-confirmed");
        setTimeout(() => {
          saveBtn.classList.remove("btn-confirmed");
          if (saveBtn.textContent === "Saved") saveBtn.textContent = "Save";
        }, 1400);
      }
      showToast(`Saved annotations for ${frameName}.`);
    }
    return true;
  }).catch((err) => {
    setDirty(true);
    if (!silent && saveBtn) {
      saveBtn.disabled = false;
      saveBtn.textContent = "Save";
    }
    showToast(`Could not save annotations: ${err.message}`, true);
    return false;
  }).finally(() => {
    if (!silent && saveBtn && saveBtn.disabled) {
      saveBtn.disabled = false;
      if (saveBtn.textContent === "Saving...") saveBtn.textContent = "Save";
    }
    annState.saving = null;
  });
  return annState.saving;
}

async function navigateAnnotation(action) {
  if (annState.navigating) return false;
  annState.navigating = true;
  try {
    if (!await saveCurrentFrameAnnotations(true)) return false;
    return await action() !== false;
  } finally {
    annState.navigating = false;
  }
}

async function jumpToFrame(targetIndex) {
  const len = annState.frames.length;
  if (len === 0) return;
  const clamped = Math.max(0, Math.min(len - 1, targetIndex));
  if (clamped !== annState.frameIndex) {
    await navigateAnnotation(() => selectSession(annState.activeSessionId, clamped));
  } else if (annState.dirty) {
    await saveCurrentFrameAnnotations(true);
  }
}

async function stepFrame(delta) {
  const len = annState.frames.length;
  if (len === 0) return;
  if (len === 1) {
    if (annState.dirty) {
      await saveCurrentFrameAnnotations(true);
    }
    return;
  }
  const next = ((annState.frameIndex + delta) % len + len) % len;
  if (next !== annState.frameIndex) {
    await navigateAnnotation(() => selectSession(annState.activeSessionId, next));
  } else if (annState.dirty) {
    await saveCurrentFrameAnnotations(true);
  }
}

function occludeActiveKeypoint(allCameras = false) {
  if (annState.navigating || annState.saving) return;
  const activeBp = annState.bodyparts[annState.activeBpIndex];
  if (!activeBp) return;
  const prevBpIndex = annState.activeBpIndex;
  const prevCamera = annState.activeCamera;
  const targets = allCameras
    ? Object.values(annState.camerasData)
    : [annState.camerasData[annState.activeCamera] || Object.values(annState.camerasData)[0]].filter(Boolean);
  const changes = [];
  for (const v of targets) {
    const prevPoint = clonePoint(v.keypoints[activeBp]);
    const nextPoint = { x: null, y: null };
    v.keypoints[activeBp] = nextPoint;
    if (!pointsEqual(prevPoint, nextPoint)) {
      changes.push({ camera: v.camera, bodypart: activeBp, prevPoint, nextPoint });
    }
  }
  if (changes.length > 0) {
    setDirty(true);
  }
  redrawAllCanvases();
  const targetCam = (targets[0] && targets[0].camera) || annState.activeCamera;
  const shouldAdvanceFrame = annState.clickMode === "next_frame";
  if (!shouldAdvanceFrame) {
    handlePostPlacementAdvance(targetCam);
  }
  recordKeypointMutation(changes, prevBpIndex, prevCamera);
  if (shouldAdvanceFrame) {
    handlePostPlacementAdvance(targetCam);
  }
}

function bindAnnotatorEvents() {
  // Progressive Empty State extraction trigger
  document.getElementById("btn-ann-empty-extract").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    await runButtonAction(
      "btn-ann-empty-extract",
      async () => {
        try {
          showToast("Extracting synchronized frames across cameras...");
          const forceExtract = document.getElementById("ann-empty-force").checked;
          const res = await apiPost("/api/annotator/extract", {
            config_path: state.activeConfigPath,
            frame_selection: document.getElementById("ann-empty-mode").value,
            num_frames: Number(document.getElementById("ann-empty-num-frames").value) || 40,
            add_frames: 0,
            force: forceExtract,
          });
          annState.configPath = state.activeConfigPath;
          annState.undoStack = [];
          annState.redoStack = [];
          updateUndoUI();
          clearSessionCaches({ clearImages: forceExtract });
          annState.sessions = res.sessions || [];
          setStudioMode(annState.sessions.length > 0);
          if (annState.sessions.length > 0) {
            await navigateAnnotation(() => applySessionFilter());
          }
          await refreshPipelineStatus();
          showToast("Frames ready for labeling.");
          return true;
        } catch (err) {
          showToast(`Frame extraction failed: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Extracting..." }
    );
  });

  // Studio controls
  document.getElementById("btn-ann-undo").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    undoLastAnnotation();
  });
  document.getElementById("btn-ann-save").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    saveCurrentFrameAnnotations(false);
  });
  document.getElementById("ann-session-filter").addEventListener("change", async (ev) => {
    const selEl = ev.target;
    const previous = selEl.dataset.applied || "all";
    if (await navigateAnnotation(() => applySessionFilter())) selEl.dataset.applied = selEl.value;
    else selEl.value = previous;
    selEl.blur();
  });

  document.getElementById("ann-session-select").addEventListener("change", async (ev) => {
    const selEl = ev.target;
    const sessionId = selEl.value;
    if (!await navigateAnnotation(() => selectSession(sessionId))) selEl.value = annState.activeSessionId;
    selEl.blur();
  });

  document.getElementById("ann-frame-select").addEventListener("change", async (ev) => {
    const selEl = ev.target;
    const index = Number(selEl.value);
    if (!await navigateAnnotation(() => selectSession(annState.activeSessionId, index))) {
      selEl.value = String(annState.frameIndex);
    }
    selEl.blur();
  });

  document.getElementById("btn-ann-first").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    jumpToFrame(0);
  });
  document.getElementById("btn-ann-prev").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    stepFrame(-1);
  });
  document.getElementById("btn-ann-next").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    stepFrame(1);
  });
  document.getElementById("btn-ann-last").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    jumpToFrame(annState.frames.length - 1);
  });
  document.getElementById("ann-camera-view-select").addEventListener("change", (ev) => {
    annState.cameraViewFilter = ev.target.value || "__all__";
    applyCameraViewFilter();
    if (annState.frames.length > 0 && state.activeConfigPath && annState.activeSessionId) {
      prefetchNeighborFrames(state.activeConfigPath, annState.activeSessionId, annState.frames, annState.frameIndex);
    }
    ev.target.blur();
  });

  document.getElementById("ann-brightness").addEventListener("input", (ev) => {
    annState.brightness = Number(ev.target.value);
    redrawAllCanvases();
  });
  document.getElementById("ann-contrast").addEventListener("input", (ev) => {
    annState.contrast = Number(ev.target.value);
    redrawAllCanvases();
  });
  document.getElementById("ann-show-skeleton").addEventListener("change", (ev) => {
    annState.showSkeleton = ev.target.checked;
    ev.target.blur();
    redrawAllCanvases();
  });
  document.getElementById("ann-click-mode").addEventListener("change", (ev) => {
    const mode = ev.target.value;
    annState.clickMode = mode;
    const hint = document.getElementById("ann-click-mode-hint");
    if (hint) {
      if (mode === "next_frame") {
        hint.textContent = "Keeps the active landmark locked, auto-saves, and advances to the next frame on click.";
      } else if (mode === "stay") {
        hint.textContent = "Stays on the active landmark and frame so you can adjust coordinates repeatedly.";
      } else {
        hint.textContent = "Advances to the next unlabeled landmark in the clicked camera.";
      }
    }
    ev.target.blur();
  });

  document.getElementById("btn-ann-reset-view").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    for (const v of Object.values(annState.camerasData)) {
      v.zoom = 1.0;
      v.panX = 0;
      v.panY = 0;
    }
    redrawAllCanvases();
  });

  document.getElementById("btn-ann-occlude").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    occludeActiveKeypoint(ev.shiftKey);
  });

  document.getElementById("btn-ann-extract").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    if (!await saveCurrentFrameAnnotations(true)) return;
    await runButtonAction(
      "btn-ann-extract",
      async () => {
        try {
          showToast("Sampling additional synchronized frames...");
          const res = await apiPost("/api/annotator/extract", {
            config_path: state.activeConfigPath,
            frame_selection: document.getElementById("ann-extract-mode").value,
            add_frames: Number(document.getElementById("ann-add-frames").value) || 10,
            force: false,
          });
          annState.configPath = state.activeConfigPath;
          annState.undoStack = [];
          annState.redoStack = [];
          updateUndoUI();
          clearSessionCaches({ clearImages: false });
          annState.sessions = res.sessions || [];
          await navigateAnnotation(() => applySessionFilter());
          await refreshPipelineStatus();
          showToast("Added synchronized frames.");
          return true;
        } catch (err) {
          showToast(`Could not add frames: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Adding...", doneLabel: "Added", doneMs: 1200 }
    );
  });

  document.getElementById("btn-ann-outliers").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    await runButtonAction(
      "btn-ann-outliers",
      async () => {
        try {
          const res = await apiPost("/api/annotator/extract-outliers", {
            config_path: state.activeConfigPath,
            threshold: Number(document.getElementById("ann-outlier-thresh").value) || 0.6,
            jump_threshold: Number(document.getElementById("ann-outlier-jump").value) || 50.0,
            max_frames: 50,
          });
          showToast("Extracting outlier frames for refinement...");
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

  document.getElementById("btn-ann-build-lp").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    if (!await saveCurrentFrameAnnotations(true)) return;
    await runButtonAction(
      "btn-ann-build-lp",
      async () => {
        try {
          const res = await apiPost("/api/annotator/build-lp", {
            config_path: state.activeConfigPath,
            force: true,
          });
          showToast("Preparing training dataset from labeled frames...");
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

  window.addEventListener("keydown", (ev) => {
    if (state.activeView !== "step-label" || annState.sessions.length === 0) return;
    const tag = (ev.target && ev.target.tagName) || "";
    const inputType = tag === "INPUT" ? String(ev.target.type || "").toLowerCase() : "";
    const isEditableTarget =
      tag === "TEXTAREA" ||
      tag === "SELECT" ||
      Boolean(ev.target && ev.target.isContentEditable) ||
      (tag === "INPUT" && inputType !== "checkbox" && inputType !== "button");

    if ((ev.ctrlKey || ev.metaKey) && !ev.altKey) {
      const keyLower = ev.key.toLowerCase();
      if (keyLower === "s") {
        ev.preventDefault();
        saveCurrentFrameAnnotations(false);
        return;
      }
      if (!isEditableTarget && keyLower === "z" && !ev.shiftKey) {
        ev.preventDefault();
        undoLastAnnotation();
        return;
      }
      if (!isEditableTarget && (keyLower === "y" || (keyLower === "z" && ev.shiftKey))) {
        ev.preventDefault();
        redoLastAnnotation();
        return;
      }
    }

    if (isEditableTarget || ev.ctrlKey || ev.metaKey || ev.altKey) return;

    if (ev.key >= "1" && ev.key <= "9") {
      const idx = Number(ev.key) - 1;
      if (idx < annState.bodyparts.length) {
        annState.activeBpIndex = idx;
        renderBodypartPalette();
        redrawAllCanvases();
      }
    } else if (ev.key === "ArrowLeft" || ev.key === "[") {
      ev.preventDefault();
      stepFrame(-1);
    } else if (ev.key === "ArrowRight" || ev.key === "]") {
      ev.preventDefault();
      stepFrame(1);
    } else if (ev.key === "ArrowUp" && annState.bodyparts.length > 0) {
      ev.preventDefault();
      annState.activeBpIndex =
        (annState.activeBpIndex - 1 + annState.bodyparts.length) % annState.bodyparts.length;
      renderBodypartPalette();
      redrawAllCanvases();
    } else if (ev.key === "ArrowDown" && annState.bodyparts.length > 0) {
      ev.preventDefault();
      annState.activeBpIndex = (annState.activeBpIndex + 1) % annState.bodyparts.length;
      renderBodypartPalette();
      redrawAllCanvases();
    } else if (ev.key === "Delete" || ev.key === "Backspace") {
      ev.preventDefault();
      occludeActiveKeypoint(ev.shiftKey);
    }
  });

  window.addEventListener("mouseup", () => {
    for (const v of Object.values(annState.camerasData)) {
      if (v.panning) {
        v.panning = false;
        v.panOrigin = null;
        if (v.canvas) v.canvas.classList.remove("is-panning");
      }
    }
  });

  window.addEventListener("resize", () => {
    if (state.activeView === "step-label" && annState.sessions.length > 0) {
      redrawAllCanvases();
    }
  });

  window.addEventListener("beforeunload", (event) => {
    if (annState.dirty) event.preventDefault();
  });
}
