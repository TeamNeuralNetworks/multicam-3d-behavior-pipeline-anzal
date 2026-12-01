import { apiGet, apiPost, escapeHtml, openFolderBrowser, reloadWorkspace, showToast, state } from "./app.js";

const VIEW_COLORS = ["#38bdf8", "#f59e0b", "#34d399", "#f472b6", "#a78bfa", "#fb7185"];

const drawerState = {
  videoPath: "",
  frameIndex: 0,
  videoWidth: 0,
  videoHeight: 0,
  frameCount: 0,
  imageObj: null,
  views: {},
  activeViewName: "",
  dragging: false,
  dragStart: null,
};

export function mountCropDrawer(container) {
  container.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div>
          <h3>Interactive Virtual Camera &amp; Mirror Crop Drawer</h3>
          <p class="muted-note">Load a sample recording frame, drag bounding rectangles for direct and reflected virtual views, verify orientation flips, and persist coordinates to <code>config.yml</code>.</p>
        </div>
        <button id="btn-save-virtual-cams" class="btn btn-primary" type="button">Save Virtual Views to config.yml</button>
      </div>

      <div class="inline-controls" style="margin-bottom: 10px;">
        <label class="field-inline">
          <span>Trial</span>
          <select id="crop-trial-select"></select>
        </label>
        <label class="field-inline">
          <span>Source Camera</span>
          <select id="crop-source-cam-select"></select>
        </label>
        <div class="input-with-btn">
          <input id="crop-video-path" type="text" placeholder="Optional explicit video file path" style="width: 240px;" />
          <button id="btn-crop-browse-video" class="btn btn-secondary btn-sm" type="button">Browse</button>
        </div>
        <label class="field-inline">
          <span>Frame</span>
          <input id="crop-frame-index" type="number" class="input-xs" min="0" value="0" />
        </label>
        <button id="btn-crop-load-frame" class="btn btn-secondary" type="button">Load Frame</button>
      </div>

      <div class="crop-workspace">
        <div class="canvas-stage">
          <canvas id="crop-canvas" width="760" height="440"></canvas>
          <div id="crop-canvas-caption" class="mono-path" style="margin-top: 6px;">Load a camera video frame to draw crop regions interactively.</div>
        </div>

        <div class="crop-sidebar">
          <div class="form-row">
            <label>Configured Virtual / Cropped Views</label>
            <div class="input-with-btn">
              <select id="crop-view-select" style="flex: 1;"></select>
              <button id="btn-crop-delete-view" class="btn btn-danger btn-sm" type="button">Remove</button>
            </div>
          </div>

          <div class="form-row">
            <label>Add Virtual or Direct View</label>
            <div class="input-with-btn">
              <input id="crop-new-view-name" type="text" placeholder="e.g. MirrorSideCam" />
              <button id="btn-crop-add-view" class="btn btn-secondary btn-sm" type="button">Add View</button>
            </div>
          </div>

          <div class="form-row">
            <label>Physical Source Camera for Active View</label>
            <input id="crop-view-source" type="text" placeholder="SideCam" />
          </div>

          <div class="form-grid" style="grid-template-columns: 1fr 1fr;">
            <div class="form-row">
              <label>x1 (left px)</label>
              <input id="crop-x1" type="number" min="0" value="0" />
            </div>
            <div class="form-row">
              <label>y1 (top px)</label>
              <input id="crop-y1" type="number" min="0" value="0" />
            </div>
            <div class="form-row">
              <label>x2 (right px)</label>
              <input id="crop-x2" type="number" min="1" value="720" />
            </div>
            <div class="form-row">
              <label>y2 (bottom px)</label>
              <input id="crop-y2" type="number" min="1" value="1080" />
            </div>
          </div>

          <div class="inline-controls" style="margin: 6px 0 10px;">
            <label class="checkbox-inline">
              <input type="checkbox" id="crop-flip-h" />
              <span>Flip Horizontal</span>
            </label>
            <label class="checkbox-inline">
              <input type="checkbox" id="crop-flip-v" />
              <span>Flip Vertical</span>
            </label>
            <button id="btn-crop-preview-split" class="btn btn-secondary btn-sm" type="button">Preview Crop</button>
          </div>

          <div class="form-row">
            <label>Live Cropped / Flipped Output Preview</label>
            <div class="crop-preview-box">
              <img id="crop-split-preview-img" alt="Cropped view preview" class="hidden" />
              <span id="crop-split-placeholder" class="mono-path">Click "Preview Crop" or finish dragging</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  bindCropDrawerEvents();
}

export async function syncCropDrawerFromConfig(snapshot, trialsList) {
  if (!snapshot) return;
  const cfg = snapshot.config || {};
  const cams = cfg.cameras || [];
  drawerState.views = JSON.parse(JSON.stringify(snapshot.virtual_cameras || {}));
  const viewNames = Object.keys(drawerState.views);
  if (!drawerState.activeViewName || !drawerState.views[drawerState.activeViewName]) {
    drawerState.activeViewName = viewNames[0] || "";
  }

  const camSel = document.getElementById("crop-source-cam-select");
  if (camSel) {
    camSel.innerHTML = "";
    for (const c of cams) {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      camSel.appendChild(opt);
    }
    if (cfg.reference_camera && cams.includes(cfg.reference_camera)) {
      camSel.value = cfg.reference_camera;
    }
  }

  const trialSel = document.getElementById("crop-trial-select");
  if (trialSel) {
    trialSel.innerHTML = "";
    for (const t of trialsList || []) {
      const opt = document.createElement("option");
      opt.value = t.trial_dir;
      opt.textContent = `${t.name} (${t.relative_path})`;
      trialSel.appendChild(opt);
    }
  }

  renderViewSelector();
  populateActiveViewInputs();
  redrawCropCanvas();
}

function renderViewSelector() {
  const sel = document.getElementById("crop-view-select");
  if (!sel) return;
  sel.innerHTML = "";
  const names = Object.keys(drawerState.views);
  if (names.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "(No virtual views configured)";
    sel.appendChild(opt);
    return;
  }
  for (const name of names) {
    const v = drawerState.views[name];
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = `${name} <- ${v.source_camera || name}`;
    sel.appendChild(opt);
  }
  if (drawerState.activeViewName && drawerState.views[drawerState.activeViewName]) {
    sel.value = drawerState.activeViewName;
  }
}

function populateActiveViewInputs() {
  const v = drawerState.views[drawerState.activeViewName];
  if (!v) return;
  document.getElementById("crop-view-source").value = v.source_camera || drawerState.activeViewName;
  const crop = v.crop || [0, 0, drawerState.videoWidth || 640, drawerState.videoHeight || 480];
  document.getElementById("crop-x1").value = crop[0];
  document.getElementById("crop-y1").value = crop[1];
  document.getElementById("crop-x2").value = crop[2];
  document.getElementById("crop-y2").value = crop[3];
  document.getElementById("crop-flip-h").checked = Boolean(v.flip_horizontal);
  document.getElementById("crop-flip-v").checked = Boolean(v.flip_vertical);
}

function readInputsIntoActiveView() {
  const v = drawerState.views[drawerState.activeViewName];
  if (!v) return;
  v.source_camera = document.getElementById("crop-view-source").value.trim() || drawerState.activeViewName;
  const maxW = drawerState.videoWidth || 0;
  const maxH = drawerState.videoHeight || 0;
  let x1 = Math.max(0, Math.round(Number(document.getElementById("crop-x1").value) || 0));
  let y1 = Math.max(0, Math.round(Number(document.getElementById("crop-y1").value) || 0));
  let x2 = Math.max(1, Math.round(Number(document.getElementById("crop-x2").value) || 1));
  let y2 = Math.max(1, Math.round(Number(document.getElementById("crop-y2").value) || 1));
  if (maxW > 0) {
    x1 = Math.min(x1, maxW - 1);
    x2 = Math.min(maxW, Math.max(x1 + 1, x2));
  }
  if (maxH > 0) {
    y1 = Math.min(y1, maxH - 1);
    y2 = Math.min(maxH, Math.max(y1 + 1, y2));
  }
  v.crop = [x1, y1, x2, y2];
  v.flip_horizontal = document.getElementById("crop-flip-h").checked;
  v.flip_vertical = document.getElementById("crop-flip-v").checked;
}

function getCanvasScale() {
  const canvas = document.getElementById("crop-canvas");
  if (!canvas || !drawerState.videoWidth || !drawerState.videoHeight) return 1;
  return canvas.width / drawerState.videoWidth;
}

function redrawCropCanvas() {
  const canvas = document.getElementById("crop-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!drawerState.imageObj) {
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "13px monospace";
    ctx.fillText("No video frame loaded. Select a trial/camera and click 'Load Frame'.", 28, canvas.height / 2);
    return;
  }

  ctx.drawImage(drawerState.imageObj, 0, 0, canvas.width, canvas.height);
  const scale = getCanvasScale();
  const names = Object.keys(drawerState.views);

  names.forEach((name, idx) => {
    const spec = drawerState.views[name];
    if (!spec || !Array.isArray(spec.crop) || spec.crop.length < 4) return;
    const [x1, y1, x2, y2] = spec.crop;
    const sx = x1 * scale;
    const sy = y1 * scale;
    const sw = (x2 - x1) * scale;
    const sh = (y2 - y1) * scale;
    const color = VIEW_COLORS[idx % VIEW_COLORS.length];
    const isActive = name === drawerState.activeViewName;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = isActive ? 2.6 : 1.4;
    if (!isActive) ctx.setLineDash([5, 4]);
    ctx.strokeRect(sx, sy, sw, sh);

    ctx.fillStyle = color;
    const flipTag = `${spec.flip_horizontal ? " [FlipH]" : ""}${spec.flip_vertical ? " [FlipV]" : ""}`;
    const label = `${name} (${x1},${y1})-(${x2},${y2})${flipTag}`;
    const textW = ctx.measureText(label).width + 10;
    ctx.fillRect(sx, Math.max(0, sy - 18), textW, 18);
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 11px monospace";
    ctx.fillText(label, sx + 5, Math.max(13, sy - 5));
    ctx.restore();
  });
}

async function loadBaseFrame() {
  if (!state.activeConfigPath && !document.getElementById("crop-video-path").value.trim()) {
    showToast("Open a workspace or specify an explicit video file path.", true);
    return;
  }
  const explicitVideo = document.getElementById("crop-video-path").value.trim();
  const trialDir = document.getElementById("crop-trial-select").value;
  const cam = document.getElementById("crop-source-cam-select").value;
  const frameIdx = Math.max(0, Number(document.getElementById("crop-frame-index").value) || 0);

  const params = new URLSearchParams({ frame_index: String(frameIdx) });
  if (explicitVideo) {
    params.set("video_path", explicitVideo);
  } else {
    params.set("config_path", state.activeConfigPath);
    if (trialDir) params.set("trial_dir", trialDir);
    if (cam) params.set("camera", cam);
  }

  try {
    const info = await apiGet(`/api/video/info?${params.toString()}`);
    drawerState.videoPath = info.video_path;
    drawerState.videoWidth = info.width;
    drawerState.videoHeight = info.height;
    drawerState.frameCount = info.frame_count;
    drawerState.frameIndex = frameIdx;

    const canvas = document.getElementById("crop-canvas");
    const maxW = 780;
    const scale = info.width > maxW ? maxW / info.width : 1;
    canvas.width = Math.max(320, Math.round(info.width * scale));
    canvas.height = Math.max(200, Math.round(info.height * scale));

    const img = new Image();
    img.onload = () => {
      drawerState.imageObj = img;
      document.getElementById("crop-canvas-caption").textContent =
        `Source: ${info.video_path} | Resolution: ${info.width}x${info.height} px | Frames: ${info.frame_count} @ ${info.fps} fps`;
      redrawCropCanvas();
      refreshSplitPreview();
    };
    img.onerror = () => showToast("Failed to decode frame JPEG from server.", true);
    img.src = `/api/video/frame?${params.toString()}&_t=${Date.now()}`;
  } catch (err) {
    showToast(`Video frame load failed: ${err.message}`, true);
  }
}

function refreshSplitPreview() {
  const v = drawerState.views[drawerState.activeViewName];
  const imgEl = document.getElementById("crop-split-preview-img");
  const placeholder = document.getElementById("crop-split-placeholder");
  if (!v || !drawerState.videoPath || !Array.isArray(v.crop)) {
    imgEl.classList.add("hidden");
    placeholder.classList.remove("hidden");
    return;
  }
  const [x1, y1, x2, y2] = v.crop;
  if (x2 <= x1 || y2 <= y1) return;
  const params = new URLSearchParams({
    video_path: drawerState.videoPath,
    frame_index: String(drawerState.frameIndex || 0),
    crop: `${x1},${y1},${x2},${y2}`,
    flip_h: String(Boolean(v.flip_horizontal)),
    flip_v: String(Boolean(v.flip_vertical)),
    _t: String(Date.now()),
  });
  imgEl.onload = () => {
    imgEl.classList.remove("hidden");
    placeholder.classList.add("hidden");
  };
  imgEl.src = `/api/video/frame?${params.toString()}`;
}

function bindCropDrawerEvents() {
  document.getElementById("btn-crop-browse-video").addEventListener("click", () => {
    openFolderBrowser(document.getElementById("crop-video-path").value, (chosen) => {
      document.getElementById("crop-video-path").value = chosen;
    });
  });

  document.getElementById("btn-crop-load-frame").addEventListener("click", loadBaseFrame);

  document.getElementById("crop-view-select").addEventListener("change", (ev) => {
    drawerState.activeViewName = ev.target.value;
    populateActiveViewInputs();
    redrawCropCanvas();
    refreshSplitPreview();
  });

  document.getElementById("btn-crop-add-view").addEventListener("click", () => {
    const nameInput = document.getElementById("crop-new-view-name");
    const vname = nameInput.value.trim();
    if (!vname) {
      showToast("Enter a view identifier (e.g., MirrorSideCam).", true);
      return;
    }
    const srcCam = document.getElementById("crop-source-cam-select").value || vname;
    const w = drawerState.videoWidth || 720;
    const h = drawerState.videoHeight || 1080;
    drawerState.views[vname] = {
      name: vname,
      source_camera: srcCam,
      crop: [Math.round(w * 0.5), 0, w, h],
      flip_horizontal: vname.toLowerCase().includes("mirror"),
      flip_vertical: false,
    };
    drawerState.activeViewName = vname;
    nameInput.value = "";
    renderViewSelector();
    populateActiveViewInputs();
    redrawCropCanvas();
    refreshSplitPreview();
  });

  document.getElementById("btn-crop-delete-view").addEventListener("click", () => {
    if (!drawerState.activeViewName) return;
    delete drawerState.views[drawerState.activeViewName];
    drawerState.activeViewName = Object.keys(drawerState.views)[0] || "";
    renderViewSelector();
    populateActiveViewInputs();
    redrawCropCanvas();
  });

  for (const id of ["crop-view-source", "crop-x1", "crop-y1", "crop-x2", "crop-y2", "crop-flip-h", "crop-flip-v"]) {
    document.getElementById(id).addEventListener("change", () => {
      readInputsIntoActiveView();
      renderViewSelector();
      redrawCropCanvas();
      refreshSplitPreview();
    });
  }

  document.getElementById("btn-crop-preview-split").addEventListener("click", () => {
    readInputsIntoActiveView();
    refreshSplitPreview();
  });

  // Interactive rectangle dragging directly on the <canvas>
  const canvas = document.getElementById("crop-canvas");
  const canvasToVideoCoords = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const cx = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const cy = ((ev.clientY - rect.top) / rect.height) * canvas.height;
    const scale = getCanvasScale();
    const vx = Math.max(0, Math.min(drawerState.videoWidth, Math.round(cx / scale)));
    const vy = Math.max(0, Math.min(drawerState.videoHeight, Math.round(cy / scale)));
    return { x: vx, y: vy };
  };

  canvas.addEventListener("mousedown", (ev) => {
    if (!drawerState.imageObj) return;
    if (!drawerState.activeViewName) {
      const fallbackCam = document.getElementById("crop-source-cam-select").value || "SideCam";
      drawerState.views[fallbackCam] = {
        name: fallbackCam,
        source_camera: fallbackCam,
        crop: [0, 0, drawerState.videoWidth, drawerState.videoHeight],
        flip_horizontal: false,
        flip_vertical: false,
      };
      drawerState.activeViewName = fallbackCam;
      renderViewSelector();
    }
    drawerState.dragging = true;
    drawerState.dragStart = canvasToVideoCoords(ev);
  });

  canvas.addEventListener("mousemove", (ev) => {
    if (!drawerState.dragging || !drawerState.dragStart || !drawerState.activeViewName) return;
    const cur = canvasToVideoCoords(ev);
    const maxW = drawerState.videoWidth || 1;
    const maxH = drawerState.videoHeight || 1;
    const x1 = Math.min(maxW - 1, Math.min(drawerState.dragStart.x, cur.x));
    const y1 = Math.min(maxH - 1, Math.min(drawerState.dragStart.y, cur.y));
    const x2 = Math.min(maxW, Math.max(x1 + 1, Math.max(drawerState.dragStart.x, cur.x)));
    const y2 = Math.min(maxH, Math.max(y1 + 1, Math.max(drawerState.dragStart.y, cur.y)));
    drawerState.views[drawerState.activeViewName].crop = [x1, y1, x2, y2];
    populateActiveViewInputs();
    redrawCropCanvas();
  });

  window.addEventListener("mouseup", () => {
    if (!drawerState.dragging) return;
    drawerState.dragging = false;
    drawerState.dragStart = null;
    refreshSplitPreview();
  });

  document.getElementById("btn-save-virtual-cams").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open or initialize a workspace config.yml first.", true);
      return;
    }
    readInputsIntoActiveView();
    try {
      await apiPost("/api/virtual-cameras/save", {
        config_path: state.activeConfigPath,
        virtual_cameras: drawerState.views,
        sync_cameras_list: true,
      });
      showToast("Saved virtual camera crop and orientation specs to config.yml.");
      await reloadWorkspace();
    } catch (err) {
      showToast(`Failed to save virtual cameras: ${err.message}`, true);
    }
  });
}
