import {
  apiGet,
  apiPost,
  escapeHtml,
  focusJobInTerminal,
  refreshPipelineStatus,
  renderStepFooter,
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

          <button id="btn-ann-prev" class="btn btn-secondary btn-sm" type="button" title="Previous frame (Left Arrow or [)">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 18 9 12 15 6"></polyline></svg>
          </button>
          <select id="ann-frame-select" style="min-width: 120px;" aria-label="Active frame" title="Jump directly to a specific extracted frame in this session"></select>
          <span id="ann-frame-counter" class="hig-pill pill-neutral" title="Current frame position within the active session">0 / 0</span>
          <button id="btn-ann-next" class="btn btn-secondary btn-sm" type="button" title="Next frame (Right Arrow or ])">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"></polyline></svg>
          </button>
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
              <div><strong>Left / Right Arrow</strong> (or <strong>[ / ]</strong>): Previous / next frame</div>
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
      annState.undoStack = [];
      annState.redoStack = [];
      updateUndoUI();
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

  const frameSel = document.getElementById("ann-frame-select");
  frameSel.innerHTML = "";
  annState.frames.forEach((fname, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = fname;
    frameSel.appendChild(opt);
  });
  if (annState.frames.length > 0) {
    frameSel.value = String(annState.frameIndex);
    document.getElementById("ann-frame-counter").textContent = `${index + 1} / ${frames.length}`;
  }
  return true;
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
    const params = new URLSearchParams({
      config_path: configPath,
      session_id: sessionId,
      frame_name: frameName,
    });
    const payload = await apiGet(`/api/annotator/frame?${params.toString()}`);
    if (configPath !== state.activeConfigPath || annState.dirty) return false;
    annState.bodyparts = payload.bodyparts || annState.bodyparts;
    annState.skeleton = payload.skeleton || [];
    if (annState.activeBpIndex >= annState.bodyparts.length) {
      annState.activeBpIndex = 0;
    }

    const prevViews = annState.camerasData;
    annState.camerasData = {};
    const camsObj = payload.cameras || {};
    const camNames = Object.keys(camsObj);
    if (!annState.activeCamera || !camsObj[annState.activeCamera]) {
      annState.activeCamera = camNames[0] || "";
    }

    buildMulticamCanvases(camNames, camsObj, prevViews);
    renderBodypartPalette();
    setDirty(false);
    return true;
  } catch (err) {
    showToast(`Could not load frame ${frameName}: ${err.message}`, true);
    return false;
  }
}

function buildMulticamCanvases(camNames, camsObj, prevViews) {
  const grid = document.getElementById("ann-multicam-grid");
  grid.innerHTML = "";

  for (const cam of camNames) {
    const info = camsObj[cam];
    const prev = prevViews[cam];
    const viewEntry = {
      camera: cam,
      exists: Boolean(info.exists),
      width: info.width || 640,
      height: info.height || 480,
      keypoints: JSON.parse(JSON.stringify(info.keypoints || {})),
      imageObj: null,
      zoom: prev ? prev.zoom : 1.0,
      panX: prev ? prev.panX : 0,
      panY: prev ? prev.panY : 0,
      panning: false,
      panOrigin: null,
      canvas: null,
    };
    annState.camerasData[cam] = viewEntry;

    const card = document.createElement("div");
    card.className = "cam-canvas-card";
    card.innerHTML = `
      <div class="cam-canvas-header">
        <span>${escapeHtml(cam)}</span>
        <span id="cam-coords-${escapeHtml(cam)}" class="mono-caption">${info.width} x ${info.height}</span>
      </div>
      <div class="cam-canvas-wrap">
        <canvas data-cam="${escapeHtml(cam)}"></canvas>
      </div>
    `;
    grid.appendChild(card);

    const canvas = card.querySelector("canvas");
    viewEntry.canvas = canvas;
    attachCanvasInteractions(canvas, viewEntry);

    if (info.exists && info.image_url) {
      const img = new Image();
      img.onload = () => {
        viewEntry.imageObj = img;
        viewEntry.width = img.naturalWidth || viewEntry.width;
        viewEntry.height = img.naturalHeight || viewEntry.height;
        drawCameraCanvas(viewEntry);
      };
      img.src = `${info.image_url}&_t=${Date.now()}`;
    } else {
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
    if (annState.frameIndex < annState.frames.length - 1) {
      stepFrame(1);
    } else {
      saveCurrentFrameAnnotations(true);
    }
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

  window.addEventListener("mouseup", () => {
    if (viewEntry.panning) {
      viewEntry.panning = false;
      viewEntry.panOrigin = null;
      canvas.classList.remove("is-panning");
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

  annState.bodyparts.forEach((bp, idx) => {
    const color = BODYPART_PALETTE[idx % BODYPART_PALETTE.length];
    let labeledCams = 0;
    for (const c of camNames) {
      const pt = annState.camerasData[c].keypoints[bp];
      if (pt && pt.x != null && pt.y != null) labeledCams += 1;
    }
    const row = document.createElement("div");
    row.className = `bp-item ${idx === annState.activeBpIndex ? "active" : ""}`;
    const keyHint = idx < 9 ? `${idx + 1}. ` : "";
    row.innerHTML = `
      <span><span class="bp-swatch" style="background:${color}"></span>${escapeHtml(keyHint + bp)}</span>
      <span class="subtle-caption">${labeledCams}/${camNames.length}</span>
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
  if (!annState.dirty) return true;
  if (!annState.configPath || !annState.activeSessionId || annState.frames.length === 0) return false;
  const frameName = annState.frames[annState.frameIndex];
  const annotationsByCam = {};
  for (const [cam, v] of Object.entries(annState.camerasData)) {
    annotationsByCam[cam] = v.keypoints;
  }
  const targetSessionId = annState.activeSessionId;
  annState.saving = apiPost("/api/annotator/frame", {
    config_path: annState.configPath,
    session_id: targetSessionId,
    frame_name: frameName,
    annotations_by_camera: annotationsByCam,
  }).then((res) => {
    setDirty(false);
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
    if (!silent) showToast(`Saved annotations for ${frameName}.`);
    return true;
  }).catch((err) => {
    showToast(`Could not save annotations: ${err.message}`, true);
    return false;
  }).finally(() => {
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

async function stepFrame(delta) {
  if (annState.frames.length === 0) return;
  const next = Math.max(0, Math.min(annState.frames.length - 1, annState.frameIndex + delta));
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
    try {
      showToast("Extracting synchronized frames across cameras...");
      const res = await apiPost("/api/annotator/extract", {
        config_path: state.activeConfigPath,
        frame_selection: document.getElementById("ann-empty-mode").value,
        num_frames: Number(document.getElementById("ann-empty-num-frames").value) || 40,
        add_frames: 0,
        force: document.getElementById("ann-empty-force").checked,
      });
      annState.configPath = state.activeConfigPath;
      annState.undoStack = [];
      annState.redoStack = [];
      updateUndoUI();
      annState.sessions = res.sessions || [];
      setStudioMode(annState.sessions.length > 0);
      if (annState.sessions.length > 0) {
        await navigateAnnotation(() => applySessionFilter());
      }
      await refreshPipelineStatus();
      showToast("Frames ready for labeling.");
    } catch (err) {
      showToast(`Frame extraction failed: ${err.message}`, true);
    }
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

  document.getElementById("btn-ann-prev").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    stepFrame(-1);
  });
  document.getElementById("btn-ann-next").addEventListener("click", (ev) => {
    ev.currentTarget.blur();
    stepFrame(1);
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
      annState.sessions = res.sessions || [];
      await navigateAnnotation(() => applySessionFilter());
      await refreshPipelineStatus();
      showToast("Added synchronized frames.");
    } catch (err) {
      showToast(`Could not add frames: ${err.message}`, true);
    }
  });

  document.getElementById("btn-ann-outliers").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await apiPost("/api/annotator/extract-outliers", {
        config_path: state.activeConfigPath,
        threshold: Number(document.getElementById("ann-outlier-thresh").value) || 0.6,
        jump_threshold: Number(document.getElementById("ann-outlier-jump").value) || 50.0,
        max_frames: 50,
      });
      showToast("Extracting outlier frames for refinement...");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-ann-build-lp").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    if (!await saveCurrentFrameAnnotations(true)) return;
    try {
      const res = await apiPost("/api/annotator/build-lp", {
        config_path: state.activeConfigPath,
        force: true,
      });
      showToast("Preparing training dataset from labeled frames...");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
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

  window.addEventListener("resize", () => {
    if (state.activeView === "step-label" && annState.sessions.length > 0) {
      redrawAllCanvases();
    }
  });

  window.addEventListener("beforeunload", (event) => {
    if (annState.dirty) event.preventDefault();
  });
}
