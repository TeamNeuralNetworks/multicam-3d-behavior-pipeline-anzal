import {
  apiGet,
  apiPost,
  escapeHtml,
  focusJobInTerminal,
  showToast,
  state,
} from "./app.js";

const BODYPART_PALETTE = [
  "#38bdf8",
  "#f59e0b",
  "#34d399",
  "#f472b6",
  "#a78bfa",
  "#fb7185",
  "#2dd4bf",
  "#facc15",
  "#60a5fa",
  "#c084fc",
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
  brightness: 100,
  contrast: 100,
  showSkeleton: true,
  autoAdvance: false,
  camerasData: {}, // cam -> { imageObj, width, height, keypoints, zoom, panX, panY, panning, panOrigin }
};

export function initAnnotator() {
  const mount = document.getElementById("annotator-mount");
  mount.innerHTML = `
    <div class="view-header">
      <div>
        <h1>Synchronized Multi-Camera Keypoint Annotator</h1>
        <p class="view-desc">Extract synchronized frames across all camera views without X11/Napari, label corresponding anatomical landmarks simultaneously, and export exact 3-level MultiIndex <code>CollectedData_*.csv</code> tables.</p>
      </div>
      <div class="header-actions">
        <span id="ann-dirty-badge" class="status-pill pill-neutral">SAVED</span>
        <button id="btn-ann-save" class="btn btn-primary" type="button">Save Frame (Ctrl+S)</button>
      </div>
    </div>

    <!-- Frame Extraction & Active Learning Bar -->
    <div class="card">
      <div class="inline-controls">
        <label class="field-inline">
          <span>Sampling</span>
          <select id="ann-extract-mode">
            <option value="mixed">Mixed (Uniform + K-Means)</option>
            <option value="kmean">K-Means Diversity</option>
            <option value="uniform">Uniform Temporal</option>
          </select>
        </label>
        <label class="field-inline">
          <span>Target Frames</span>
          <input id="ann-num-frames" type="number" class="input-xs" min="2" value="40" />
        </label>
        <label class="field-inline">
          <span>Append (+N)</span>
          <input id="ann-add-frames" type="number" class="input-xs" min="0" value="0" />
        </label>
        <label class="checkbox-inline">
          <input type="checkbox" id="ann-extract-force" />
          <span>Force</span>
        </label>
        <button id="btn-ann-extract" class="btn btn-primary btn-sm" type="button">Extract Synchronized Frames</button>

        <span style="border-left: 1px solid var(--border-color); height: 22px;"></span>

        <label class="field-inline">
          <span>Outlier Conf &lt;</span>
          <input id="ann-outlier-thresh" type="number" class="input-xs" step="0.05" min="0.05" max="0.99" value="0.60" />
        </label>
        <label class="field-inline">
          <span>Jump px &gt;</span>
          <input id="ann-outlier-jump" type="number" class="input-xs" min="5" value="50" />
        </label>
        <button id="btn-ann-outliers" class="btn btn-secondary btn-sm" type="button">Extract Outliers</button>
        <button id="btn-ann-build-lp" class="btn btn-secondary btn-sm" type="button">Rebuild LP (--force)</button>
      </div>
    </div>

    <!-- Session / Frame Navigation & Image Enhancement Toolbar -->
    <div class="card">
      <div class="inline-controls" style="justify-content: space-between;">
        <div class="inline-controls">
          <label class="field-inline">
            <span>Filter</span>
            <select id="ann-session-filter">
              <option value="all">All Sessions</option>
              <option value="outliers">Outliers Only (outliers_*)</option>
            </select>
          </label>
          <label class="field-inline">
            <span>Session</span>
            <select id="ann-session-select" style="min-width: 200px;"></select>
          </label>
          <button id="btn-ann-prev" class="btn btn-secondary btn-sm" type="button">[ Prev</button>
          <select id="ann-frame-select" style="min-width: 145px;"></select>
          <button id="btn-ann-next" class="btn btn-secondary btn-sm" type="button">Next ]</button>
          <span id="ann-frame-counter" class="badge-subtle">0 / 0</span>
        </div>

        <div class="inline-controls">
          <label class="field-inline">
            <span>Brightness</span>
            <input id="ann-brightness" type="range" min="50" max="300" value="100" style="width: 90px;" />
          </label>
          <label class="field-inline">
            <span>Contrast</span>
            <input id="ann-contrast" type="range" min="50" max="300" value="100" style="width: 90px;" />
          </label>
          <label class="checkbox-inline">
            <input type="checkbox" id="ann-show-skeleton" checked />
            <span>Skeleton</span>
          </label>
          <label class="checkbox-inline">
            <input type="checkbox" id="ann-auto-advance" />
            <span>Auto-Advance</span>
          </label>
          <button id="btn-ann-reset-view" class="btn btn-secondary btn-sm" type="button">Reset Zoom</button>
        </div>
      </div>
    </div>

    <!-- Main Annotator Workspace -->
    <div class="annotator-layout">
      <div class="card">
        <div class="card-title-row">
          <h3>Bodyparts (1-9)</h3>
          <button id="btn-ann-occlude" class="btn btn-secondary btn-sm" type="button" title="Set active keypoint to NaN in active camera">Occlude (Del)</button>
        </div>
        <div id="ann-bp-palette" class="bp-palette"></div>
        <div class="muted-note" style="margin-top: 12px; line-height: 1.5;">
          <strong>Controls:</strong><br />
          <code>Left-Click</code>: Place active keypoint<br />
          <code>Right-Click</code> / <code>Del</code>: Clear to NaN<br />
          <code>Wheel</code>: Cursor-centered zoom<br />
          <code>Shift+Drag</code> / <code>Middle</code>: Pan<br />
          <code>1..9</code>: Select bodypart<br />
          <code>[</code> / <code>]</code>: Prev / Next frame (auto-saves)<br />
          <code>Ctrl+S</code>: Save multi-cam CSVs
        </div>
      </div>

      <div id="ann-multicam-grid" class="multicam-grid"></div>
    </div>
  `;

  bindAnnotatorEvents();
}

export async function refreshAnnotator() {
  if (!state.activeConfigPath) return;
  try {
    const data = await apiGet(`/api/annotator/sessions?config_path=${encodeURIComponent(state.activeConfigPath)}`);
    annState.sessions = data.sessions || [];
    annState.bodyparts = data.bodyparts || [];
    applySessionFilter();
  } catch (err) {
    showToast(`Failed to load annotation sessions: ${err.message}`, true);
  }
}

function applySessionFilter() {
  const mode = document.getElementById("ann-session-filter").value;
  annState.filteredSessions = annState.sessions.filter((s) => (mode === "outliers" ? Boolean(s.is_outlier) : true));

  const sel = document.getElementById("ann-session-select");
  sel.innerHTML = "";
  if (annState.filteredSessions.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "(No extracted frame sessions -- run Extract Frames)";
    sel.appendChild(opt);
    annState.activeSessionId = "";
    annState.frames = [];
    document.getElementById("ann-multicam-grid").innerHTML = `
      <div class="card"><p class="muted-note">No extracted frames found under projects_root. Click "Extract Synchronized Frames" above to populate multi-camera PNG folders.</p></div>
    `;
    renderBodypartPalette();
    return;
  }

  for (const s of annState.filteredSessions) {
    const opt = document.createElement("option");
    opt.value = s.session_id;
    const prefix = s.is_outlier ? "[OUTLIER] " : "";
    const camSummary = Object.entries(s.labeled_frames_by_camera || {})
      .map(([c, n]) => `${c}:${n}/${s.total_frames}`)
      .join(" ");
    opt.textContent = `${prefix}${s.session_id} (${camSummary || `${s.total_frames} frames`})`;
    sel.appendChild(opt);
  }

  if (!annState.activeSessionId || !annState.filteredSessions.some((s) => s.session_id === annState.activeSessionId)) {
    annState.activeSessionId = annState.filteredSessions[0].session_id;
  }
  sel.value = annState.activeSessionId;
  selectSession(annState.activeSessionId, 0);
}

async function selectSession(sessionId, frameIdx = 0) {
  const sess = annState.filteredSessions.find((s) => s.session_id === sessionId);
  annState.activeSessionId = sessionId;
  annState.frames = (sess && sess.frames) || [];
  annState.frameIndex = Math.max(0, Math.min(frameIdx, Math.max(0, annState.frames.length - 1)));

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
    await loadSynchronizedFrame();
  }
}

function setDirty(flag) {
  annState.dirty = Boolean(flag);
  const badge = document.getElementById("ann-dirty-badge");
  if (!badge) return;
  badge.className = `status-pill ${annState.dirty ? "pill-running" : "pill-done"}`;
  badge.textContent = annState.dirty ? "UNSAVED" : "SAVED";
}

async function loadSynchronizedFrame() {
  if (!annState.activeSessionId || annState.frames.length === 0) return;
  const frameName = annState.frames[annState.frameIndex];
  document.getElementById("ann-frame-select").value = String(annState.frameIndex);
  document.getElementById("ann-frame-counter").textContent = `${annState.frameIndex + 1} / ${annState.frames.length}`;

  try {
    const params = new URLSearchParams({
      config_path: state.activeConfigPath,
      session_id: annState.activeSessionId,
      frame_name: frameName,
    });
    const payload = await apiGet(`/api/annotator/frame?${params.toString()}`);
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
  } catch (err) {
    showToast(`Failed to load frame ${frameName}: ${err.message}`, true);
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
        <span id="cam-coords-${escapeHtml(cam)}" class="mono-path">${info.width}x${info.height} px</span>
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
  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, cw, ch);

  if (!viewEntry.imageObj) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "12px monospace";
    ctx.fillText(viewEntry.exists ? "Loading frame..." : "Frame PNG absent for this camera", 16, ch / 2);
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

  // Draw skeleton edges
  if (annState.showSkeleton && Array.isArray(annState.skeleton)) {
    ctx.save();
    ctx.strokeStyle = "rgba(248, 250, 252, 0.65)";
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

  // Draw keypoints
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
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(sx, sy, isSel ? 6.5 : 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    if (isSel) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(sx - 10, sy);
      ctx.lineTo(sx + 10, sy);
      ctx.moveTo(sx, sy - 10);
      ctx.lineTo(sx, sy + 10);
      ctx.stroke();
    }

    ctx.fillStyle = "#ffffff";
    ctx.font = "10.5px monospace";
    ctx.fillText(bp, sx + 8, sy - 6);
    ctx.restore();
  });
}

function redrawAllCanvases() {
  for (const v of Object.values(annState.camerasData)) {
    drawCameraCanvas(v);
  }
}

function attachCanvasInteractions(canvas, viewEntry) {
  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());

  const screenToImage = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const cx = ev.clientX - rect.left;
    const cy = ev.clientY - rect.top;
    const { effScale, offsetX, offsetY } = getBaseFitTransform(canvas, viewEntry);
    const ix = (cx - offsetX) / effScale;
    const iy = (cy - offsetY) / effScale;
    return { ix, iy, cx, cy };
  };

  canvas.addEventListener("mousedown", (ev) => {
    annState.activeCamera = viewEntry.camera;
    if (ev.button === 1 || (ev.button === 0 && (ev.shiftKey || ev.altKey))) {
      viewEntry.panning = true;
      viewEntry.panOrigin = { x: ev.clientX - viewEntry.panX, y: ev.clientY - viewEntry.panY };
      return;
    }

    const activeBp = annState.bodyparts[annState.activeBpIndex];
    if (!activeBp) return;

    if (ev.button === 2) {
      // Right-click occludes active bodypart -> null (NaN in CSV)
      viewEntry.keypoints[activeBp] = { x: null, y: null };
      setDirty(true);
      drawCameraCanvas(viewEntry);
      renderBodypartPalette();
      return;
    }

    if (ev.button === 0) {
      const { ix, iy } = screenToImage(ev);
      if (ix < 0 || iy < 0 || ix > viewEntry.width || iy > viewEntry.height) return;
      viewEntry.keypoints[activeBp] = {
        x: Math.round(ix * 100) / 100,
        y: Math.round(iy * 100) / 100,
      };
      setDirty(true);
      drawCameraCanvas(viewEntry);
      if (annState.autoAdvance && annState.activeBpIndex < annState.bodyparts.length - 1) {
        annState.activeBpIndex += 1;
        redrawAllCanvases();
      }
      renderBodypartPalette();
    }
  });

  canvas.addEventListener("mousemove", (ev) => {
    const { ix, iy } = screenToImage(ev);
    const labelEl = document.getElementById(`cam-coords-${viewEntry.camera}`);
    if (labelEl && ix >= 0 && iy >= 0 && ix <= viewEntry.width && iy <= viewEntry.height) {
      labelEl.textContent = `(${ix.toFixed(1)}, ${iy.toFixed(1)}) | ${viewEntry.zoom.toFixed(1)}x`;
    }
    if (viewEntry.panning && viewEntry.panOrigin) {
      viewEntry.panX = ev.clientX - viewEntry.panOrigin.x;
      viewEntry.panY = ev.clientY - viewEntry.panOrigin.y;
      drawCameraCanvas(viewEntry);
    }
  });

  window.addEventListener("mouseup", () => {
    viewEntry.panning = false;
    viewEntry.panOrigin = null;
  });

  canvas.addEventListener(
    "wheel",
    (ev) => {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
      viewEntry.zoom = Math.max(0.5, Math.min(8.0, viewEntry.zoom * factor));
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
    const keyHint = idx < 9 ? `[${idx + 1}] ` : "";
    row.innerHTML = `
      <span><span class="bp-swatch" style="background:${color}"></span>${escapeHtml(keyHint + bp)}</span>
      <span class="badge-subtle">${labeledCams}/${camNames.length}</span>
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
  if (!state.activeConfigPath || !annState.activeSessionId || annState.frames.length === 0) return;
  const frameName = annState.frames[annState.frameIndex];
  const annotationsByCam = {};
  for (const [cam, v] of Object.entries(annState.camerasData)) {
    annotationsByCam[cam] = v.keypoints;
  }
  try {
    await apiPost("/api/annotator/frame", {
      config_path: state.activeConfigPath,
      session_id: annState.activeSessionId,
      frame_name: frameName,
      annotations_by_camera: annotationsByCam,
    });
    setDirty(false);
    if (!silent) showToast(`Saved multi-camera annotations for ${frameName}.`);
  } catch (err) {
    showToast(`Annotation save failed: ${err.message}`, true);
  }
}

async function stepFrame(delta) {
  if (annState.frames.length === 0) return;
  if (annState.dirty) {
    await saveCurrentFrameAnnotations(true);
  }
  const next = Math.max(0, Math.min(annState.frames.length - 1, annState.frameIndex + delta));
  if (next !== annState.frameIndex) {
    annState.frameIndex = next;
    await loadSynchronizedFrame();
  }
}

function occludeActiveKeypoint(allCameras = false) {
  const activeBp = annState.bodyparts[annState.activeBpIndex];
  if (!activeBp) return;
  const targets = allCameras
    ? Object.values(annState.camerasData)
    : [annState.camerasData[annState.activeCamera] || Object.values(annState.camerasData)[0]].filter(Boolean);
  for (const v of targets) {
    v.keypoints[activeBp] = { x: null, y: null };
  }
  setDirty(true);
  redrawAllCanvases();
  renderBodypartPalette();
}

function bindAnnotatorEvents() {
  document.getElementById("btn-ann-save").addEventListener("click", () => saveCurrentFrameAnnotations(false));
  document.getElementById("ann-session-filter").addEventListener("change", applySessionFilter);

  document.getElementById("ann-session-select").addEventListener("change", async (ev) => {
    if (annState.dirty) await saveCurrentFrameAnnotations(true);
    await selectSession(ev.target.value, 0);
  });

  document.getElementById("ann-frame-select").addEventListener("change", async (ev) => {
    if (annState.dirty) await saveCurrentFrameAnnotations(true);
    annState.frameIndex = Number(ev.target.value) || 0;
    await loadSynchronizedFrame();
  });

  document.getElementById("btn-ann-prev").addEventListener("click", () => stepFrame(-1));
  document.getElementById("btn-ann-next").addEventListener("click", () => stepFrame(1));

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
    redrawAllCanvases();
  });
  document.getElementById("ann-auto-advance").addEventListener("change", (ev) => {
    annState.autoAdvance = ev.target.checked;
  });

  document.getElementById("btn-ann-reset-view").addEventListener("click", () => {
    for (const v of Object.values(annState.camerasData)) {
      v.zoom = 1.0;
      v.panX = 0;
      v.panY = 0;
    }
    redrawAllCanvases();
  });

  document.getElementById("btn-ann-occlude").addEventListener("click", (ev) => {
    occludeActiveKeypoint(ev.shiftKey);
  });

  document.getElementById("btn-ann-extract").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace config.yml first.", true);
      return;
    }
    try {
      showToast("Extracting synchronized camera frames...");
      const res = await apiPost("/api/annotator/extract", {
        config_path: state.activeConfigPath,
        frame_selection: document.getElementById("ann-extract-mode").value,
        num_frames: Number(document.getElementById("ann-num-frames").value) || 40,
        add_frames: Number(document.getElementById("ann-add-frames").value) || 0,
        force: document.getElementById("ann-extract-force").checked,
      });
      annState.sessions = res.sessions || [];
      applySessionFilter();
      showToast("Synchronized multi-camera frame extraction complete.");
    } catch (err) {
      showToast(`Frame extraction failed: ${err.message}`, true);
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
      showToast(`Started outlier extraction job ${res.job.id.slice(0, 8)}.`);
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-ann-build-lp").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    if (annState.dirty) await saveCurrentFrameAnnotations(true);
    try {
      const res = await apiPost("/api/annotator/build-lp", {
        config_path: state.activeConfigPath,
        force: true,
      });
      showToast(`Started build-lp --force job ${res.job.id.slice(0, 8)}.`);
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Global keyboard shortcuts when Annotator view is active
  window.addEventListener("keydown", (ev) => {
    if (state.activeView !== "view-annotator") return;
    const tag = (ev.target && ev.target.tagName) || "";
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
      ev.preventDefault();
      saveCurrentFrameAnnotations(false);
      return;
    }
    if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;

    if (ev.key >= "1" && ev.key <= "9") {
      const idx = Number(ev.key) - 1;
      if (idx < annState.bodyparts.length) {
        annState.activeBpIndex = idx;
        renderBodypartPalette();
        redrawAllCanvases();
      }
    } else if (ev.key === "[") {
      ev.preventDefault();
      stepFrame(-1);
    } else if (ev.key === "]") {
      ev.preventDefault();
      stepFrame(1);
    } else if (ev.key === "Delete" || ev.key === "Backspace") {
      ev.preventDefault();
      occludeActiveKeypoint(ev.shiftKey);
    }
  });

  window.addEventListener("resize", () => {
    if (state.activeView === "view-annotator") redrawAllCanvases();
  });
}
