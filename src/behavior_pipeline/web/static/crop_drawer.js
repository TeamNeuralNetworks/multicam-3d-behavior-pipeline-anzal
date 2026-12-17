import {
  activeWorkspaceJob,
  apiGet,
  apiPost,
  escapeHtml,
  openFolderBrowser,
  registerGateSync,
  reloadWorkspace,
  runButtonAction,
  setButtonGate,
  setInlineSaveBadge,
  showToast,
  state,
} from "./app.js";

const VIEW_COLORS = ["#0071e3", "#ff9f0a", "#34c759", "#af52de", "#ff2d55", "#5ac8fa"];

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

export function getVirtualCameraViewsCount() {
  return Object.keys(drawerState.views || {}).length;
}

export function mountCropDrawer(container) {
  container.innerHTML = `
    <div class="hig-card">
      <div class="card-header-row">
        <div>
          <h3>Virtual &amp; Mirror Camera Regions</h3>
          <p class="field-hint">Load a sample frame and drag crop regions for split or mirror camera views.</p>
        </div>
        <div class="save-feedback-group">
          <span id="crop-save-status" class="hig-pill pill-neutral" role="status" aria-live="polite" title="Shows whether virtual camera crop bounds are saved to config.yml">Saved</span>
          <button id="btn-save-virtual-cams" class="btn btn-primary btn-sm" type="button" title="Save all configured virtual view bounding boxes and mirror flips to config.yml">Save Virtual Views</button>
        </div>
      </div>

      <div class="inline-row" style="margin-bottom: 16px;">
        <div class="inline-row">
          <label for="crop-trial-select" class="field-title">Sample Trial</label>
          <select id="crop-trial-select" style="min-width: 190px;" title="Select an imported workspace trial from which to decode a sample frame"></select>
        </div>
        <div class="inline-row">
          <label for="crop-source-cam-select" class="field-title">Source Camera</label>
          <select id="crop-source-cam-select" title="Select the physical camera recording that contains the direct and/or mirror views"></select>
        </div>
        <div class="inline-row">
          <label for="crop-frame-index" class="field-title">Frame</label>
          <input id="crop-frame-index" type="number" class="input-xs" min="0" value="0" title="Zero-based frame index to decode and preview" />
        </div>
        <button id="btn-crop-load-frame" class="btn btn-secondary btn-sm" type="button" title="Decode the selected frame in memory and render it on the crop canvas">Load Frame</button>
      </div>

      <div class="crop-workspace">
        <div class="canvas-stage">
          <canvas id="crop-canvas" width="760" height="420" title="Click and drag on the frame to draw the [x1, y1, x2, y2] crop box for the active virtual view"></canvas>
          <div id="crop-canvas-caption" class="mono-caption" style="margin-top: 8px; color: #aeaeb2;">Select a camera and click Load Frame to draw crop bounds.</div>
        </div>

        <div class="crop-sidebar">
          <div class="form-field">
            <label for="crop-view-select">Virtual View</label>
            <div class="input-action-row">
              <select id="crop-view-select" title="Select an existing virtual or cropped view to inspect or adjust"></select>
              <button id="btn-crop-delete-view" class="btn btn-danger-subtle btn-sm" type="button" title="Remove the selected virtual view from the current list">Remove</button>
            </div>
          </div>

          <div class="form-field">
            <label for="crop-new-view-name">Add New View</label>
            <div class="input-action-row">
              <input id="crop-new-view-name" type="text" placeholder="MirrorSideCam" title="Enter a derived view identifier (for example, MirrorSideCam)" />
              <button id="btn-crop-add-view" class="btn btn-secondary btn-sm" type="button" title="Create a new virtual view derived from the selected source camera">Add</button>
            </div>
          </div>

          <div class="form-field">
            <label for="crop-view-source">Physical Source Camera</label>
            <input id="crop-view-source" type="text" placeholder="SideCam" title="Physical camera stream from which this virtual view is cropped" />
          </div>

          <div class="form-grid-2">
            <div class="form-field">
              <label for="crop-x1">Left (x1)</label>
              <input id="crop-x1" type="number" min="0" value="0" title="Left crop boundary in pixels (inclusive)" />
            </div>
            <div class="form-field">
              <label for="crop-y1">Top (y1)</label>
              <input id="crop-y1" type="number" min="0" value="0" title="Top crop boundary in pixels (inclusive)" />
            </div>
            <div class="form-field">
              <label for="crop-x2">Right (x2)</label>
              <input id="crop-x2" type="number" min="1" value="720" title="Right crop boundary in pixels (exclusive)" />
            </div>
            <div class="form-field">
              <label for="crop-y2">Bottom (y2)</label>
              <input id="crop-y2" type="number" min="1" value="1080" title="Bottom crop boundary in pixels (exclusive)" />
            </div>
          </div>

          <div class="inline-row" style="margin: 12px 0 4px;">
            <label class="checkbox-row" title="Mirror the cropped region horizontally so reflected left/right chirality matches direct camera views">
              <input type="checkbox" id="crop-flip-h" title="Toggle horizontal mirror reflection" />
              <span>Flip Horizontally</span>
            </label>
            <label class="checkbox-row" title="Mirror the cropped region vertically for overhead or periscope mirror geometry">
              <input type="checkbox" id="crop-flip-v" title="Toggle vertical mirror reflection" />
              <span>Flip Vertically</span>
            </label>
            <button id="btn-crop-preview-split" class="btn btn-secondary btn-sm" type="button" title="Preview the cropped and reflected view in memory without writing files to disk">Preview</button>
          </div>
          <p class="field-hint" style="margin-bottom: 12px;">Enable Flip Horizontally on mirror views so anatomical chirality matches direct views.</p>

          <div class="form-field">
            <label>Cropped View Preview</label>
            <div class="crop-preview-box">
              <img id="crop-split-preview-img" alt="Cropped view preview" class="hidden" />
              <span id="crop-split-placeholder" class="mono-caption" style="color: #aeaeb2;">Preview appears after loading a frame</span>
            </div>
          </div>

          <details id="crop-custom-video-details" class="hig-disclosure" open>
            <summary title="Expand to load a sample recording directly from disk before saving Step 1 or importing trials">Load Custom Video File</summary>
            <div class="disclosure-body">
              <div class="input-action-row">
                <input id="crop-video-path" type="text" placeholder="/path/to/sample_video.mp4" title="Path to any .mp4, .avi, .mkv, or .mov file (or trial directory) for stateless frame previewing" />
                <button id="btn-crop-browse-video" class="btn btn-secondary btn-sm" type="button" title="Browse local directories and video files to load a sample frame">Browse</button>
              </div>
              <p class="field-hint">Preview any <code>.mp4</code>, <code>.avi</code>, <code>.mkv</code>, or <code>.mov</code> file in memory before importing trials.</p>
            </div>
          </details>
        </div>
      </div>
    </div>
  `;

  bindCropDrawerEvents();
  registerGateSync(syncCropDrawerGates);
  syncCropDrawerGates();
}

export function syncCropDrawerGates() {
  const busyJob = Boolean(activeWorkspaceJob());
  const busyReason = "Wait for the active background process to finish.";
  const hasConfig = Boolean(state.activeConfigPath);
  const hasViews = Object.keys(drawerState.views || {}).length > 0;
  const hasLoadedVideo = Boolean(drawerState.videoPath);

  setButtonGate(
    "btn-save-virtual-cams",
    hasConfig && !busyJob,
    !hasConfig
      ? "Save your Step 1 (Rig) workspace folder before saving virtual camera views."
      : busyReason
  );
  setButtonGate(
    "btn-crop-delete-view",
    hasViews && !busyJob,
    !hasViews ? "No virtual camera views are configured to remove." : busyReason
  );
  setButtonGate(
    "btn-crop-preview-split",
    hasLoadedVideo && hasViews,
    !hasLoadedVideo
      ? "Load a sample frame first to preview the cropped region."
      : "Add or select a virtual view to preview."
  );
}

export function syncCropDrawerCameras(cameras, preferredRefCam = null) {
  const camSel = document.getElementById("crop-source-cam-select");
  if (!camSel) return;
  const cams = Array.isArray(cameras) ? cameras : [];
  const prev = camSel.value;
  camSel.innerHTML = "";
  for (const c of cams) {
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    camSel.appendChild(opt);
  }
  if (prev && cams.includes(prev)) {
    camSel.value = prev;
  } else if (preferredRefCam && cams.includes(preferredRefCam)) {
    camSel.value = preferredRefCam;
  }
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

  syncCropDrawerCameras(cams, cfg.reference_camera);

  const customDetails = document.getElementById("crop-custom-video-details");
  if (customDetails) {
    customDetails.open = !trialsList || trialsList.length === 0;
  }

  const trialSel = document.getElementById("crop-trial-select");
  if (trialSel) {
    trialSel.innerHTML = "";
    if (!trialsList || trialsList.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No imported trials yet";
      trialSel.appendChild(opt);
    } else {
      for (const t of trialsList) {
        const opt = document.createElement("option");
        opt.value = t.trial_dir;
        opt.textContent = t.name;
        trialSel.appendChild(opt);
      }
    }
  }

  renderViewSelector();
  populateActiveViewInputs();
  redrawCropCanvas();
  setInlineSaveBadge(
    "crop-save-status",
    viewNames.length > 0 ? "saved" : "neutral",
    viewNames.length > 0 ? "Saved" : "No views saved"
  );
}

function renderViewSelector() {
  const sel = document.getElementById("crop-view-select");
  if (!sel) return;
  sel.innerHTML = "";
  const names = Object.keys(drawerState.views);
  if (names.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No virtual views configured";
    sel.appendChild(opt);
    return;
  }
  for (const name of names) {
    const v = drawerState.views[name];
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = `${name} (from ${v.source_camera || name})`;
    sel.appendChild(opt);
  }
  if (drawerState.activeViewName && drawerState.views[drawerState.activeViewName]) {
    sel.value = drawerState.activeViewName;
  }
  syncCropDrawerGates();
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
    ctx.fillStyle = "#1c1c1e";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#8e8e93";
    ctx.font = "13px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillText("Click 'Load Frame' above to preview a camera frame and drag crop regions.", 28, canvas.height / 2);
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
    ctx.lineWidth = isActive ? 2.5 : 1.5;
    if (!isActive) ctx.setLineDash([5, 4]);
    ctx.strokeRect(sx, sy, sw, sh);

    ctx.fillStyle = color;
    const flipTag = `${spec.flip_horizontal ? " · Flip H" : ""}${spec.flip_vertical ? " · Flip V" : ""}`;
    const label = `${name} (${x1},${y1})-(${x2},${y2})${flipTag}`;
    ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
    const textW = ctx.measureText(label).width + 12;
    ctx.fillRect(sx, Math.max(0, sy - 20), textW, 20);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, sx + 6, Math.max(14, sy - 6));
    ctx.restore();
  });
}

async function loadBaseFrame() {
  const explicitEl = document.getElementById("crop-video-path");
  const explicitVideo = explicitEl ? explicitEl.value.trim() : "";
  if (!state.activeConfigPath && !explicitVideo) {
    const customDetails = document.getElementById("crop-custom-video-details");
    if (customDetails) customDetails.open = true;
    showToast("Choose a sample video under Load Custom Video File or open a workspace first.", true);
    return;
  }
  const trialDir = document.getElementById("crop-trial-select").value;
  const cam = document.getElementById("crop-source-cam-select").value;
  const frameIdx = Math.max(0, Number(document.getElementById("crop-frame-index").value) || 0);

  const params = new URLSearchParams({ frame_index: String(frameIdx) });
  if (explicitVideo) {
    params.set("video_path", explicitVideo);
    if (cam) params.set("camera", cam);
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
        `${info.width} x ${info.height} px · ${info.frame_count} frames at ${info.fps} fps`;
      redrawCropCanvas();
      refreshSplitPreview();
      syncCropDrawerGates();
    };
    img.onerror = () => showToast("Could not decode frame preview from server.", true);
    img.src = `/api/video/frame?${params.toString()}&_t=${Date.now()}`;
  } catch (err) {
    showToast(`Could not load video frame: ${err.message}`, true);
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
    const rawFallback = document.getElementById("cfg-raw-root");
    const initial =
      document.getElementById("crop-video-path").value.trim() ||
      (rawFallback ? rawFallback.value.trim() : "");
    openFolderBrowser(
      initial,
      (chosen) => {
        document.getElementById("crop-video-path").value = chosen;
        loadBaseFrame();
      },
      { allowFiles: true, includeVideos: true }
    );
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
      showToast("Enter a virtual view name such as MirrorSideCam.", true);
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
    setInlineSaveBadge("crop-save-status", "dirty", "Unsaved changes");
    renderViewSelector();
    populateActiveViewInputs();
    redrawCropCanvas();
    refreshSplitPreview();
  });

  document.getElementById("btn-crop-delete-view").addEventListener("click", () => {
    if (!drawerState.activeViewName) return;
    delete drawerState.views[drawerState.activeViewName];
    drawerState.activeViewName = Object.keys(drawerState.views)[0] || "";
    setInlineSaveBadge("crop-save-status", "dirty", "Unsaved changes");
    renderViewSelector();
    populateActiveViewInputs();
    redrawCropCanvas();
  });

  for (const id of ["crop-view-source", "crop-x1", "crop-y1", "crop-x2", "crop-y2", "crop-flip-h", "crop-flip-v"]) {
    document.getElementById(id).addEventListener("change", () => {
      readInputsIntoActiveView();
      setInlineSaveBadge("crop-save-status", "dirty", "Unsaved changes");
      renderViewSelector();
      redrawCropCanvas();
      refreshSplitPreview();
    });
  }

  document.getElementById("btn-crop-preview-split").addEventListener("click", () => {
    readInputsIntoActiveView();
    refreshSplitPreview();
  });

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
    setInlineSaveBadge("crop-save-status", "dirty", "Unsaved changes");
    refreshSplitPreview();
  });

  document.getElementById("btn-save-virtual-cams").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    readInputsIntoActiveView();
    await runButtonAction(
      "btn-save-virtual-cams",
      async () => {
        try {
          await apiPost("/api/virtual-cameras/save", {
            config_path: state.activeConfigPath,
            virtual_cameras: drawerState.views,
            sync_cameras_list: true,
          });
          showToast("Virtual camera views saved.");
          await reloadWorkspace();
          setInlineSaveBadge("crop-save-status", "saved", "Saved");
          return true;
        } catch (err) {
          showToast(`Could not save virtual views: ${err.message}`, true);
          return false;
        }
      },
      {
        busyLabel: "Saving...",
        doneLabel: "Saved",
        badgeId: "crop-save-status",
        savedBadgeText: "Saved",
      }
    );
  });
}
