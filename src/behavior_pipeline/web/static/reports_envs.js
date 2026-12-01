import {
  apiGet,
  apiPost,
  apiPut,
  escapeHtml,
  focusJobInTerminal,
  getStepStatus,
  openLightbox,
  refreshPipelineStatus,
  renderStepFooter,
  showToast,
  state,
  updateStepperAndProgress,
} from "./app.js";

const CURVE_COLORS = ["#0071e3", "#ff3b30", "#34c759", "#af52de", "#ff9f0a", "#30b0c7"];

export function initReportsAndEnvs() {
  mountStep7Triangulate();
  mountStep8Export();
  mountEnvsSheet();
  bindReportsAndEnvsEvents();
}

function mountStep7Triangulate() {
  const mount = document.getElementById("step-triangulate-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <div class="step-eyebrow">Step 7 of 8</div>
        <h1 id="heading-step-triangulate">Reconstruct 3D Trajectories</h1>
        <p class="step-subtitle">Triangulate calibrated 3D world coordinates across verified trials and generate orthographic 3D plots.</p>
      </div>
    </div>

    <div class="hig-card">
      <div class="readiness-banner">
        <div class="readiness-top">
          <span id="triangulate-readiness-metric" class="readiness-metric">0 of 0 verified trials ready</span>
          <span id="triangulate-calib-pill" class="hig-pill pill-neutral">Checking Calibration</span>
        </div>
        <div class="hig-progress-track">
          <div id="triangulate-readiness-bar" class="hig-progress-fill" style="width: 0%"></div>
        </div>
        <div id="triangulate-subcaption" class="field-hint" style="margin-top: 8px;">3D coordinates are stored per trial for the active model tag.</div>
      </div>

      <div class="form-field">
        <label class="checkbox-row">
          <input type="checkbox" id="triangulate-with-plots" checked />
          <span>Also generate static 3D trajectory plots</span>
        </label>
      </div>

      <details class="hig-disclosure">
        <summary>Triangulation Options</summary>
        <div class="disclosure-body">
          <div class="inline-row" style="justify-content: space-between;">
            <div class="inline-row">
              <label for="triangulate-score-threshold" class="field-title">Confidence Threshold</label>
              <input id="triangulate-score-threshold" type="number" class="input-sm" min="0" max="1" step="0.05" placeholder="0.50" />
              <label class="checkbox-row" style="margin-left: 8px;">
                <input type="checkbox" id="triangulate-force" />
                <span>Re-run completed trials</span>
              </label>
            </div>
            <button id="btn-run-static-plots-only" class="btn btn-secondary btn-sm" type="button">Run Static Plots Only</button>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span class="subtle-caption">Requires camera calibration and formatted 2D trajectories.</span>
        <button id="btn-run-triangulate" class="btn btn-primary" type="button">Reconstruct 3D Trajectories</button>
      </div>
    </div>

    ${renderStepFooter("step-calibrate", "Calibrate", "step-export", "Export")}
  `;
}

function mountStep8Export() {
  const mount = document.getElementById("step-export-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <div class="step-eyebrow">Step 8 of 8</div>
        <h1 id="heading-step-export">Export &amp; Diagnostics</h1>
        <p class="step-subtitle">Export standardized 3D trajectory bundles for synchronized playback and review diagnostic figures.</p>
      </div>
    </div>

    <!-- Hero Card: Export for avialsync -->
    <div class="hig-card">
      <div class="card-header-row">
        <div>
          <h2>Export for avialsync</h2>
          <p class="field-hint">Packages calibrated 3D trajectory CSVs and camera manifest metadata into <code>tracking_export/</code>. Interactive synchronized 2D/3D video playback is handled by <code>avialsync</code>.</p>
        </div>
        <span id="export-status-badge" class="hig-pill pill-neutral">Ready to Export</span>
      </div>

      <div id="avialsync-export-result" class="mono-caption hidden" style="margin-bottom: 12px;"></div>

      <div class="cta-row" style="margin-top: 14px;">
        <span id="export-ready-note" class="subtle-caption">Exports verified 3D trajectories for the active model tag.</span>
        <button id="btn-export-avialsync" class="btn btn-primary" type="button">Export 3D Trajectories</button>
      </div>
    </div>

    <!-- Diagnostic Figures Gallery (Full card when plots > 0; quiet 1-line row when 0) -->
    <div id="export-plots-populated" class="hig-card hidden">
      <div class="card-header-row">
        <div class="inline-row">
          <h3>3D &amp; Evaluation Figures</h3>
          <span id="plots-count-badge" class="hig-pill pill-neutral">0 Figures</span>
        </div>
        <button id="btn-run-evaluate-populated" class="btn btn-secondary btn-sm" type="button">Run Evaluation Plots</button>
      </div>
      <div id="reports-plot-gallery" class="plot-gallery"></div>
    </div>

    <div id="export-plots-empty" class="hig-card compact-card">
      <div class="inline-row" style="justify-content: space-between;">
        <span class="subtle-caption">No static 3D or evaluation figures generated yet.</span>
        <button id="btn-run-evaluate" class="btn btn-secondary btn-sm" type="button">Run Evaluation Plots</button>
      </div>
    </div>

    <!-- Sync & Quality Ledgers Disclosure -->
    <div class="hig-card compact-card">
      <details class="hig-disclosure" style="margin-top: 0; border-top: none; padding-top: 0;">
        <summary>Sync &amp; Quality Ledgers</summary>
        <div class="disclosure-body">
          <div class="card-header-row" style="margin-bottom: 10px;">
            <h3>Video Conversion Ledger</h3>
            <button id="btn-run-ssim" class="btn btn-secondary btn-sm" type="button">Run SSIM Quality Audit</button>
          </div>
          <div id="ledger-table-wrap" style="margin-bottom: 16px;"></div>

          <h3 style="margin: 0 0 10px; font-size: 14px;">SSIM Quality Report</h3>
          <div id="ssim-table-wrap"></div>
        </div>
      </details>
    </div>

    ${renderStepFooter("step-triangulate", "Triangulate", null, "")}
  `;
}

function mountEnvsSheet() {
  const mount = document.getElementById("envs-sheet-mount");
  mount.innerHTML = `
    <div id="env-health-cards" class="form-grid-3" style="margin-bottom: 14px; gap: 10px;"></div>

    <div class="form-field" style="margin-bottom: 12px;">
      <span class="field-title">Isolated Conda Environments</span>
      <div id="env-roles-container" style="display: flex; flex-direction: column; gap: 8px; margin-top: 6px;"></div>
    </div>

    <div class="switch-row" style="align-items: flex-start; flex-direction: column; gap: 8px; padding: 12px 14px;">
      <div class="inline-row" style="width: 100%; justify-content: space-between;">
        <div>
          <div class="switch-row-title">WSL2 NVIDIA DALI CPU Video Reader Patch</div>
          <div class="switch-row-desc">Enable on Windows WSL2 hosts lacking hardware NVDEC video decoding; keep native GPU reader on Linux and HPC nodes.</div>
        </div>
        <span id="dali-status-pill" class="hig-pill pill-neutral">Checking</span>
      </div>
      <div class="inline-row" style="width: 100%; justify-content: space-between;">
        <span id="dali-status-detail" class="mono-caption" style="flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;"></span>
        <div class="inline-row">
          <button id="btn-dali-apply" class="btn btn-primary btn-sm" type="button">Apply WSL2 CPU Patch</button>
          <button id="btn-dali-revert" class="btn btn-secondary btn-sm" type="button">Use Native GPU Reader</button>
        </div>
      </div>
    </div>

    <details class="hig-disclosure" style="margin-top: 10px; padding-top: 10px;">
      <summary>Detected NVIDIA GPUs</summary>
      <div id="env-gpus-wrap" class="disclosure-body"></div>
    </details>
  `;
}

// -- Step Refreshers ----------------------------------------------------------

export async function refreshTriangulateStep() {
  if (!state.activeConfigPath) return;
  try {
    const [snap, status] = await Promise.all([
      apiGet(`/api/config?config_path=${encodeURIComponent(state.activeConfigPath)}`),
      refreshPipelineStatus(),
    ]);
    state.configSnapshot = snap;
    const triCfg = ((snap.config || {}).anipose || {}).triangulation || {};
    if (triCfg.score_threshold != null && document.getElementById("triangulate-score-threshold").value === "") {
      document.getElementById("triangulate-score-threshold").value = triCfg.score_threshold;
    }

    const total = (status && status.configured_trials) || 0;
    const ready3d = (status && status.pose3d_ready_trials) || 0;
    const trials = (status && status.trials) || [];
    const ready2d = trials.filter((t) => t.selected && !t.preflight_failed && t.matrix && t.matrix.pose_2d).length;
    const pct = total > 0 ? Math.round((ready3d / total) * 100) : 0;

    document.getElementById("triangulate-readiness-metric").textContent =
      `${ready3d} of ${total} verified trials reconstructed (${ready2d} have 2D poses)`;
    document.getElementById("triangulate-readiness-bar").style.width = `${pct}%`;
    document.getElementById("triangulate-subcaption").textContent =
      `Active model tag: ${(status && status.model_tag) || "default"}`;

    const isCalib = Boolean(status && status.calibrated) || getStepStatus("calibrate") === "done";
    const calibPill = document.getElementById("triangulate-calib-pill");
    calibPill.className = `hig-pill ${isCalib ? "pill-done" : "pill-pending"}`;
    calibPill.textContent = isCalib ? "Calibration Ready" : "Calibration Needed";
  } catch (err) {
    showToast(`Could not load triangulation status: ${err.message}`, true);
  }
}

export async function refreshExportStep() {
  if (!state.activeConfigPath) return;
  try {
    const [summary, status] = await Promise.all([
      apiGet(`/api/reports/summary?config_path=${encodeURIComponent(state.activeConfigPath)}`),
      refreshPipelineStatus(),
    ]);
    state.reportsSummary = summary;
    updateStepperAndProgress();

    const exportedCount = (summary.exported_csvs || []).length;
    const badge = document.getElementById("export-status-badge");
    const resultEl = document.getElementById("avialsync-export-result");

    if (exportedCount > 0) {
      badge.className = "hig-pill pill-done";
      badge.textContent = `Exported (${exportedCount} CSV${exportedCount === 1 ? "" : "s"})`;
      resultEl.classList.remove("hidden");
      resultEl.textContent = `${summary.tracking_export_dir} · ${exportedCount} exported trajectory file(s)`;
    } else {
      badge.className = "hig-pill pill-neutral";
      badge.textContent = "Ready to Export";
      resultEl.classList.add("hidden");
    }

    const ready3d = (status && status.pose3d_ready_trials) || 0;
    document.getElementById("export-ready-note").textContent =
      `${ready3d} reconstructed 3D trial(s) available for export.`;

    renderPlotGallery(summary.plots || []);
    renderCsvPreview("ledger-table-wrap", summary.conversion_ledger, "No conversion ledger generated yet.");
    renderCsvPreview("ssim-table-wrap", summary.ssim_report, "No SSIM quality audit generated yet.");
  } catch (err) {
    showToast(`Could not load export summary: ${err.message}`, true);
  }
}

export function drawLossChart(curves) {
  const canvas = document.getElementById("loss-chart-canvas");
  const legend = document.getElementById("loss-legend");
  if (!canvas || !legend) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  legend.innerHTML = "";

  if (!curves || curves.length === 0) return;

  let maxEpoch = 1;
  let minLoss = Infinity;
  let maxLoss = -Infinity;
  for (const c of curves) {
    for (const pt of c.points || []) {
      if (pt.epoch > maxEpoch) maxEpoch = pt.epoch;
      for (const v of [pt.train_loss, pt.val_loss]) {
        if (v != null && Number.isFinite(v)) {
          if (v < minLoss) minLoss = v;
          if (v > maxLoss) maxLoss = v;
        }
      }
    }
  }
  if (!Number.isFinite(minLoss) || !Number.isFinite(maxLoss)) {
    minLoss = 0;
    maxLoss = 1;
  }
  if (maxLoss === minLoss) maxLoss = minLoss + 1;

  const padL = 56;
  const padR = 18;
  const padT = 14;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = "rgba(0, 0, 0, 0.12)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  ctx.fillStyle = "#6e6e73";
  ctx.font = "11px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.fillText(maxLoss.toFixed(2), 6, padT + 10);
  ctx.fillText(minLoss.toFixed(2), 6, padT + plotH);
  ctx.fillText("Epoch 0", padL, h - 7);
  ctx.fillText(`Epoch ${maxEpoch}`, padL + plotW - 60, h - 7);

  curves.forEach((curve, idx) => {
    const color = CURVE_COLORS[idx % CURVE_COLORS.length];
    const badge = document.createElement("span");
    badge.className = "hig-pill pill-neutral";
    badge.innerHTML = `<span class="bp-swatch" style="background:${color}; margin-right:4px;"></span>${escapeHtml(curve.label)}`;
    legend.appendChild(badge);

    for (const [key, dashed] of [["train_loss", false], ["val_loss", true]]) {
      const pts = (curve.points || []).filter((p) => p[key] != null && Number.isFinite(p[key]));
      if (pts.length === 0) continue;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.0;
      if (dashed) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = padL + (p.epoch / Math.max(1, maxEpoch)) * plotW;
        const y = padT + plotH - ((p[key] - minLoss) / (maxLoss - minLoss)) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }
  });
}

function renderPlotGallery(plots) {
  const populatedCard = document.getElementById("export-plots-populated");
  const emptyCard = document.getElementById("export-plots-empty");
  const gal = document.getElementById("reports-plot-gallery");

  if (!plots || plots.length === 0) {
    populatedCard.classList.add("hidden");
    emptyCard.classList.remove("hidden");
    gal.innerHTML = "";
    return;
  }

  emptyCard.classList.add("hidden");
  populatedCard.classList.remove("hidden");
  document.getElementById("plots-count-badge").textContent = `${plots.length} Figure${plots.length === 1 ? "" : "s"}`;
  gal.innerHTML = "";

  for (const p of plots) {
    const card = document.createElement("div");
    card.className = "plot-card";
    card.innerHTML = `
      <img src="${escapeHtml(p.url)}" alt="${escapeHtml(p.name)}" loading="lazy" />
      <div class="plot-card-caption" title="${escapeHtml(p.path)}">${escapeHtml(p.category)}: ${escapeHtml(p.name)}</div>
    `;
    card.addEventListener("click", () => openLightbox(`${p.category} — ${p.name}`, p.url, p.path));
    gal.appendChild(card);
  }
}

function renderCsvPreview(containerId, csvObj, emptyMessage) {
  const wrap = document.getElementById(containerId);
  if (!wrap) return;
  if (!csvObj || !csvObj.columns || csvObj.columns.length === 0) {
    wrap.innerHTML = `<p class="subtle-caption">${escapeHtml(emptyMessage)}</p>`;
    return;
  }
  const headers = csvObj.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
  const rows = (csvObj.rows || [])
    .map((r) => `<tr>${csvObj.columns.map((c) => `<td>${escapeHtml(r[c] ?? "")}</td>`).join("")}</tr>`)
    .join("");
  wrap.innerHTML = `
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr>${headers}</tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

// -- System & Conda Environments Sheet ----------------------------------------

export async function refreshEnvsView() {
  try {
    const info = await apiGet("/api/environments");

    const healthCards = document.getElementById("env-health-cards");
    const miniCard = (title, ok, detail) => `
      <div class="disclosure-body" style="margin-top: 0; padding: 10px 14px;">
        <div class="inline-row" style="justify-content: space-between; margin-bottom: 2px;">
          <strong style="font-size: 13px;">${escapeHtml(title)}</strong>
          <span class="hig-pill ${ok ? "pill-done" : "pill-pending"}">${ok ? "Ready" : "Missing"}</span>
        </div>
        <div class="subtle-caption">${escapeHtml(detail)}</div>
      </div>
    `;
    const gpus = info.gpus || [];
    const gpuSummary = gpus.length > 0
      ? `${gpus[0].name} (${gpus[0].memory_used_mib}/${gpus[0].memory_total_mib} MiB)`
      : "No NVIDIA GPU detected";

    healthCards.innerHTML =
      miniCard("Conda", info.conda_available, `${(info.discovered_envs || []).length} environment(s) found`) +
      miniCard("FFmpeg", info.ffmpeg_available && info.ffprobe_available, "Video transcoding & probing") +
      miniCard("GPU Accelerator", gpus.length > 0, gpuSummary);

    const rolesContainer = document.getElementById("env-roles-container");
    rolesContainer.innerHTML = "";
    const discovered = info.discovered_envs || [];

    for (const [roleKey, role] of Object.entries(info.roles || {})) {
      const rowCard = document.createElement("div");
      rowCard.className = "disclosure-body";
      rowCard.style.marginTop = "0";
      rowCard.style.padding = "12px 14px";
      const opts = [
        `<option value="">Select discovered Conda environment...</option>`,
        ...discovered.map(
          (e) =>
            `<option value="${escapeHtml(e.python_path)}" data-name="${escapeHtml(e.name)}" ${
              e.python_path === role.python_path ? "selected" : ""
            }>${escapeHtml(e.name)} (${escapeHtml(e.prefix)})</option>`
        ),
      ].join("");

      rowCard.innerHTML = `
        <div class="inline-row" style="justify-content: space-between; margin-bottom: 8px;">
          <div class="inline-row">
            <strong>${escapeHtml(role.label)}</strong>
            <span class="hig-pill ${role.exists ? "pill-done" : "pill-neutral"}">${role.exists ? "Mapped" : (role.required ? "Unmapped" : "Optional")}</span>
          </div>
          <div class="inline-row">
            <button type="button" class="btn btn-primary btn-sm btn-map-env">Save Mapping</button>
            <button type="button" class="btn btn-secondary btn-sm btn-prov-env">Provision</button>
          </div>
        </div>
        <div class="form-grid-2" style="gap: 10px;">
          <select class="env-discovered-sel" aria-label="Discovered Conda environment">${opts}</select>
          <input type="text" class="env-py-input" value="${escapeHtml(role.python_path || "")}" placeholder="/path/to/conda/envs/bp_.../bin/python" aria-label="Python executable path" />
        </div>
      `;

      const sel = rowCard.querySelector(".env-discovered-sel");
      const pyInp = rowCard.querySelector(".env-py-input");
      sel.addEventListener("change", () => {
        if (sel.value) pyInp.value = sel.value;
      });

      rowCard.querySelector(".btn-map-env").addEventListener("click", async () => {
        const pyPath = pyInp.value.trim();
        if (!pyPath) {
          showToast("Provide a Python interpreter path.", true);
          return;
        }
        try {
          await apiPost("/api/environments/map", { role_key: roleKey, python_path: pyPath });
          showToast(`Mapped ${role.label}.`);
          await refreshEnvsView();
        } catch (err) {
          showToast(err.message, true);
        }
      });

      rowCard.querySelector(".btn-prov-env").addEventListener("click", async () => {
        try {
          const res = await apiPost("/api/environments/provision", { role_key: roleKey });
          showToast(`Provisioning ${role.label} in background...`);
          await focusJobInTerminal(res.job);
        } catch (err) {
          showToast(err.message, true);
        }
      });

      rolesContainer.appendChild(rowCard);
    }

    const dali = info.wsl2_dali || {};
    const daliPill = document.getElementById("dali-status-pill");
    daliPill.className = `hig-pill ${dali.patched ? "pill-done" : "pill-neutral"}`;
    daliPill.textContent = dali.patched ? "WSL2 CPU Reader Active" : "Native GPU Reader";
    document.getElementById("dali-status-detail").textContent =
      `${dali.message || ""}${dali.dali_path ? " · " + dali.dali_path : ""}`;

    const gpuWrap = document.getElementById("env-gpus-wrap");
    if (gpus.length === 0) {
      gpuWrap.innerHTML = `<p class="subtle-caption" style="margin: 0;">No NVIDIA GPUs detected on this machine.</p>`;
    } else {
      gpuWrap.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>GPU</th><th>Model</th><th>Load</th><th>Used MiB</th><th>Total MiB</th><th>Temp</th></tr></thead>
            <tbody>
              ${gpus
                .map(
                  (g) => `
                <tr>
                  <td>${escapeHtml(g.index)}</td>
                  <td>${escapeHtml(g.name)}</td>
                  <td>${g.utilization_pct}%</td>
                  <td>${g.memory_used_mib}</td>
                  <td>${g.memory_total_mib}</td>
                  <td>${g.temperature_c != null ? g.temperature_c + " C" : "-"}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      `;
    }
  } catch (err) {
    showToast(`Could not inspect system environments: ${err.message}`, true);
  }
}

function bindReportsAndEnvsEvents() {
  // Step 7: Triangulate
  document.getElementById("btn-run-triangulate").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    const rawThresh = document.getElementById("triangulate-score-threshold").value;
    const scoreThreshold = rawThresh !== "" ? Number(rawThresh) : null;
    const withPlots = document.getElementById("triangulate-with-plots").checked;
    const force = document.getElementById("triangulate-force").checked;

    try {
      if (scoreThreshold !== null) {
        await apiPut("/api/config", {
          config_path: state.activeConfigPath,
          config: { anipose: { triangulation: { score_threshold: scoreThreshold } } },
        });
      }

      if (withPlots) {
        const res = await apiPost("/api/pipeline/run-sequence", {
          config_path: state.activeConfigPath,
          steps: ["triangulate", "visualize-3d"],
          score_threshold: scoreThreshold,
          static_only: true,
          force,
        });
        showToast("Reconstructing 3D trajectories and generating static 3D plots...");
        await focusJobInTerminal(res.job);
      } else {
        const res = await apiPost("/api/pipeline/run", {
          config_path: state.activeConfigPath,
          target_type: "step",
          target_name: "triangulate",
          score_threshold: scoreThreshold,
          force,
        });
        showToast("Reconstructing 3D trajectories...");
        await focusJobInTerminal(res.job);
      }
    } catch (err) {
      showToast(`Triangulation failed to start: ${err.message}`, true);
    }
  });

  document.getElementById("btn-run-static-plots-only").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await apiPost("/api/pipeline/run", {
        config_path: state.activeConfigPath,
        target_type: "step",
        target_name: "visualize-3d",
        static_only: true,
        force: document.getElementById("triangulate-force").checked,
      });
      showToast("Generating static 3D orthographic plots...");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Step 8: Export & Diagnostics
  document.getElementById("btn-export-avialsync").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    try {
      const res = await apiPost("/api/reports/export-avialsync", { config_path: state.activeConfigPath });
      const el = document.getElementById("avialsync-export-result");
      el.classList.remove("hidden");
      el.textContent = res.exported_count > 0
        ? `Exported ${res.exported_count} 3D trajectory CSV(s) and manifest to ${res.tracking_export_dir}`
        : `Created ${res.manifest_path} (0 3D CSVs found — complete Step 7 first).`;
      showToast(`Exported ${res.exported_count} trajectory file(s) for avialsync.`);
      await refreshExportStep();
    } catch (err) {
      showToast(`Export failed: ${err.message}`, true);
    }
  });

  const runEvaluate = async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await apiPost("/api/pipeline/run", {
        config_path: state.activeConfigPath,
        target_type: "evaluate",
        camera_comparison: true,
        export_errors_csv: true,
      });
      showToast("Generating evaluation error figures...");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  };
  document.getElementById("btn-run-evaluate").addEventListener("click", runEvaluate);
  document.getElementById("btn-run-evaluate-populated").addEventListener("click", runEvaluate);

  document.getElementById("btn-run-ssim").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await apiPost("/api/pipeline/run", {
        config_path: state.activeConfigPath,
        target_type: "ssim-audit",
      });
      showToast("Running SSIM quality audit...");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // System Sheet controls
  document.getElementById("btn-refresh-envs").addEventListener("click", refreshEnvsView);

  document.getElementById("btn-dali-apply").addEventListener("click", async () => {
    try {
      await apiPost("/api/environments/dali", { enable: true });
      showToast("Enabled WSL2 DALI CPU video reader patch.");
      await refreshEnvsView();
    } catch (err) {
      showToast(`Could not apply DALI patch: ${err.message}`, true);
    }
  });

  document.getElementById("btn-dali-revert").addEventListener("click", async () => {
    try {
      await apiPost("/api/environments/dali", { enable: false });
      showToast("Restored native GPU DALI video reader.");
      await refreshEnvsView();
    } catch (err) {
      showToast(`Could not revert DALI patch: ${err.message}`, true);
    }
  });
}
