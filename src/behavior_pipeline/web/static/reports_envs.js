import {
  apiGet,
  apiPost,
  escapeHtml,
  focusJobInTerminal,
  openLightbox,
  showToast,
  state,
} from "./app.js";

const CURVE_COLORS = ["#0284c7", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2"];

export function initReportsAndEnvs() {
  initReportsSection();
  initEnvsSection();
}

function initReportsSection() {
  const mount = document.getElementById("reports-mount");
  mount.innerHTML = `
    <div class="view-header">
      <div>
        <h1>Static Diagnostics, Convergence Telemetry &amp; avialsync Export</h1>
        <p class="view-desc">Inspect training epoch loss trajectories, static 3D orthographic and compression-error figures, SSIM/conversion ledgers, and export standardized 3D trajectory CSVs.</p>
      </div>
      <div class="header-actions">
        <button id="btn-run-evaluate" class="btn btn-secondary btn-sm" type="button">Run Compression Evaluation</button>
        <button id="btn-run-ssim" class="btn btn-secondary btn-sm" type="button">Run SSIM Audit</button>
        <button id="btn-refresh-reports" class="btn btn-secondary btn-sm" type="button">Refresh</button>
      </div>
    </div>

    <div class="callout-banner">
      <strong>3D Trajectory Visualization Handoff:</strong> Interactive synchronized multi-camera 2D/3D video-trajectory playback is handled by <code>avialsync</code>. Use the export panel below to assemble clean per-trial <code>pose-3d</code> CSVs and camera manifest paths under <code>&lt;analysis_root&gt;/tracking_export/</code>.
    </div>

    <!-- avialsync Export Card -->
    <div class="card">
      <div class="card-title-row">
        <div>
          <h3>Export Tracking CSVs for <code>avialsync</code></h3>
          <p class="muted-note">Copies validated per-trial <code>pose-3d/&lt;tag&gt;/*.csv</code> outputs and generates <code>avialsync_manifest.json</code>.</p>
        </div>
        <button id="btn-export-avialsync" class="btn btn-primary" type="button">Export Tracking CSVs for avialsync</button>
      </div>
      <div id="avialsync-export-result" class="mono-path">Export directory not yet generated in this session.</div>
    </div>

    <!-- Training Convergence Curves -->
    <div class="card">
      <div class="card-title-row">
        <h3>Lightning Pose Training Convergence (<code>metrics.csv</code>)</h3>
        <div id="loss-legend" class="inline-controls"></div>
      </div>
      <canvas id="loss-chart-canvas" width="920" height="240" style="width: 100%; max-height: 250px; border: 1px solid var(--border-color); border-radius: 4px; background: #ffffff;"></canvas>
    </div>

    <!-- Static Diagnostic PNG Gallery -->
    <div class="card">
      <div class="card-title-row">
        <h3>Static Orthographic 3D &amp; Evaluation Figures</h3>
        <span id="plots-count-badge" class="badge-subtle">0 Figures</span>
      </div>
      <div id="reports-plot-gallery" class="plot-gallery"></div>
    </div>

    <!-- CSV Ledgers -->
    <div class="two-col-grid">
      <div class="card">
        <div class="card-title-row">
          <h3>Ingestion Conversion Ledger (<code>conversion_ledger.csv</code>)</h3>
        </div>
        <div id="ledger-table-wrap" class="table-wrap"></div>
      </div>

      <div class="card">
        <div class="card-title-row">
          <h3>Structural Similarity Audit (<code>ssim_report.csv</code>)</h3>
        </div>
        <div id="ssim-table-wrap" class="table-wrap"></div>
      </div>
    </div>
  `;

  document.getElementById("btn-refresh-reports").addEventListener("click", refreshReportsView);

  document.getElementById("btn-export-avialsync").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace config.yml first.", true);
      return;
    }
    try {
      const res = await apiPost("/api/reports/export-avialsync", { config_path: state.activeConfigPath });
      const el = document.getElementById("avialsync-export-result");
      const filesHtml = (res.trials || [])
        .map((t) => `<li><strong>${escapeHtml(t.trial_name)}</strong>: ${escapeHtml(t.exported_csv)}</li>`)
        .join("");
      el.innerHTML = `
        <div><strong>Export Directory:</strong> ${escapeHtml(res.tracking_export_dir)}</div>
        <div><strong>Manifest File:</strong> ${escapeHtml(res.manifest_path)} (${res.exported_count} trial CSV(s))</div>
        ${filesHtml ? `<ul style="margin: 6px 0 0; padding-left: 18px;">${filesHtml}</ul>` : `<div class="muted-note">No non-empty pose-3d CSV files found yet -- run step triangulate first.</div>`}
      `;
      showToast(`Exported ${res.exported_count} tracking CSV(s) to ${res.tracking_export_dir}`);
    } catch (err) {
      showToast(`avialsync export failed: ${err.message}`, true);
    }
  });

  document.getElementById("btn-run-evaluate").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await apiPost("/api/pipeline/run", {
        config_path: state.activeConfigPath,
        target_type: "evaluate",
        camera_comparison: true,
        export_errors_csv: true,
      });
      showToast(`Started evaluation job ${res.job.id.slice(0, 8)}.`);
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-run-ssim").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await apiPost("/api/pipeline/run", {
        config_path: state.activeConfigPath,
        target_type: "ssim-audit",
      });
      showToast(`Started SSIM quality audit job ${res.job.id.slice(0, 8)}.`);
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });
}

export async function refreshReportsView() {
  if (!state.activeConfigPath) return;
  try {
    const [summary, metrics] = await Promise.all([
      apiGet(`/api/reports/summary?config_path=${encodeURIComponent(state.activeConfigPath)}`),
      apiGet(`/api/telemetry/metrics?config_path=${encodeURIComponent(state.activeConfigPath)}`),
    ]);

    if (summary.exported_csvs && summary.exported_csvs.length > 0) {
      document.getElementById("avialsync-export-result").textContent =
        `Ready in ${summary.tracking_export_dir} (${summary.exported_csvs.length} exported CSV file(s))`;
    }

    drawLossChart(metrics.curves || []);
    renderPlotGallery(summary.plots || []);
    renderCsvPreview("ledger-table-wrap", summary.conversion_ledger, "No conversion_ledger.csv generated yet.");
    renderCsvPreview("ssim-table-wrap", summary.ssim_report, "No ssim_report.csv generated yet.");
  } catch (err) {
    showToast(`Diagnostics load failed: ${err.message}`, true);
  }
}

function drawLossChart(curves) {
  const canvas = document.getElementById("loss-chart-canvas");
  const legend = document.getElementById("loss-legend");
  if (!canvas || !legend) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  legend.innerHTML = "";

  if (!curves || curves.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px monospace";
    ctx.fillText("No Lightning Pose metrics.csv files discovered yet. Train a model slot to inspect loss convergence.", 24, h / 2);
    return;
  }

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

  const padL = 58;
  const padR = 20;
  const padT = 16;
  const padB = 30;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  ctx.fillStyle = "#475569";
  ctx.font = "11px monospace";
  ctx.fillText(maxLoss.toFixed(3), 6, padT + 10);
  ctx.fillText(minLoss.toFixed(3), 6, padT + plotH);
  ctx.fillText("Epoch 0", padL, h - 8);
  ctx.fillText(`Epoch ${maxEpoch}`, padL + plotW - 64, h - 8);

  curves.forEach((curve, idx) => {
    const color = CURVE_COLORS[idx % CURVE_COLORS.length];
    const badge = document.createElement("span");
    badge.className = "badge-subtle";
    badge.style.borderLeft = `4px solid ${color}`;
    badge.textContent = `${curve.label} (solid=train, dashed=val)`;
    legend.appendChild(badge);

    for (const [key, dashed] of [["train_loss", false], ["val_loss", true]]) {
      const pts = (curve.points || []).filter((p) => p[key] != null && Number.isFinite(p[key]));
      if (pts.length === 0) continue;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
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
  const gal = document.getElementById("reports-plot-gallery");
  document.getElementById("plots-count-badge").textContent = `${plots.length} Figure(s)`;
  gal.innerHTML = "";
  if (plots.length === 0) {
    gal.innerHTML = `<div class="muted-note">No static PNG diagnostic plots discovered under outputs/ yet.</div>`;
    return;
  }
  for (const p of plots) {
    const card = document.createElement("div");
    card.className = "plot-card";
    card.innerHTML = `
      <img src="${escapeHtml(p.url)}" alt="${escapeHtml(p.name)}" loading="lazy" />
      <div class="plot-card-caption" title="${escapeHtml(p.path)}">${escapeHtml(p.category)}: ${escapeHtml(p.name)}</div>
    `;
    card.addEventListener("click", () => openLightbox(`${p.category} -- ${p.name}`, p.url, p.path));
    gal.appendChild(card);
  }
}

function renderCsvPreview(containerId, csvObj, emptyMessage) {
  const wrap = document.getElementById(containerId);
  if (!csvObj || !csvObj.columns || csvObj.columns.length === 0) {
    wrap.innerHTML = `<p class="muted-note">${escapeHtml(emptyMessage)}</p>`;
    return;
  }
  const headers = csvObj.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
  const rows = (csvObj.rows || [])
    .map((r) => `<tr>${csvObj.columns.map((c) => `<td>${escapeHtml(r[c] ?? "")}</td>`).join("")}</tr>`)
    .join("");
  wrap.innerHTML = `
    <div class="mono-path" style="margin-bottom: 6px;">${escapeHtml(csvObj.path)}</div>
    <table class="data-table">
      <thead><tr>${headers}</tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

// -- VIEW 6: Environments & System Health -------------------------------------

function initEnvsSection() {
  const mount = document.getElementById("envs-mount");
  mount.innerHTML = `
    <div class="view-header">
      <div>
        <h1>Isolated Conda Environments &amp; Hardware Health</h1>
        <p class="view-desc">Map or provision isolated Conda environments for Lightning Pose + EKS and Anipose, verify FFmpeg/GPU availability, and manage the WSL2 DALI software video reader patch.</p>
      </div>
      <div class="header-actions">
        <button id="btn-refresh-envs" class="btn btn-secondary" type="button">Re-Scan System</button>
      </div>
    </div>

    <div class="three-col-grid" id="env-health-cards"></div>

    <div class="card">
      <div class="card-title-row">
        <h3>Conda Environment Registry (<code>~/.behavior_pipeline_envs.json</code>)</h3>
      </div>
      <div id="env-roles-container" class="three-col-grid"></div>
    </div>

    <div class="two-col-grid">
      <!-- WSL2 DALI Patch Card -->
      <div class="card">
        <div class="card-title-row">
          <h3>WSL2 DALI CPU Video Reader Patch</h3>
          <span id="dali-status-pill" class="status-pill pill-neutral">UNKNOWN</span>
        </div>
        <p class="muted-note" style="margin-bottom: 10px;">
          WSL2 does not expose hardware NVDEC video decoding to NVIDIA DALI. When enabled, this patches Lightning Pose's <code>dali.py</code> inside <code>bp_lightning-pose-eks</code> to decode frames via <code>fn.experimental.readers.video(device="cpu")</code> before transferring tensors to the GPU. Revert to native GPU NVDEC on bare-metal Linux / HPC nodes.
        </p>
        <div id="dali-status-detail" class="mono-path" style="margin-bottom: 10px;"></div>
        <div class="inline-controls">
          <button id="btn-dali-apply" class="btn btn-primary btn-sm" type="button">Apply WSL2 CPU Patch</button>
          <button id="btn-dali-revert" class="btn btn-secondary btn-sm" type="button">Revert to Native GPU NVDEC</button>
        </div>
      </div>

      <!-- GPU Telemetry Table -->
      <div class="card">
        <div class="card-title-row">
          <h3>Detected NVIDIA GPUs (<code>nvidia-smi</code>)</h3>
        </div>
        <div id="env-gpus-wrap" class="table-wrap"></div>
      </div>
    </div>
  `;

  document.getElementById("btn-refresh-envs").addEventListener("click", refreshEnvsView);

  document.getElementById("btn-dali-apply").addEventListener("click", async () => {
    try {
      await apiPost("/api/environments/dali", { enable: true });
      showToast("Applied WSL2 DALI CPU-decode patch.");
      await refreshEnvsView();
    } catch (err) {
      showToast(`DALI patch failed: ${err.message}`, true);
    }
  });

  document.getElementById("btn-dali-revert").addEventListener("click", async () => {
    try {
      await apiPost("/api/environments/dali", { enable: false });
      showToast("Reverted DALI reader to original GPU NVDEC configuration.");
      await refreshEnvsView();
    } catch (err) {
      showToast(`DALI revert failed: ${err.message}`, true);
    }
  });
}

export async function refreshEnvsView() {
  try {
    const info = await apiGet("/api/environments");

    const healthCards = document.getElementById("env-health-cards");
    const itemCard = (title, ok, detail) => `
      <div class="card">
        <div class="card-title-row">
          <h3>${escapeHtml(title)}</h3>
          <span class="status-pill ${ok ? "pill-done" : "pill-failed"}">${ok ? "AVAILABLE" : "MISSING"}</span>
        </div>
        <div class="mono-path">${escapeHtml(detail)}</div>
      </div>
    `;
    healthCards.innerHTML =
      itemCard("Conda Package Manager", info.conda_available, `${(info.discovered_envs || []).length} environment(s) discovered`) +
      itemCard("FFmpeg / FFprobe", info.ffmpeg_available && info.ffprobe_available, "Required for H.264 ingest and SSIM audits") +
      itemCard("CUDA Accelerators", (info.gpus || []).length > 0, `${(info.gpus || []).length} GPU device(s) online`);

    // Render role cards
    const rolesContainer = document.getElementById("env-roles-container");
    rolesContainer.innerHTML = "";
    const discovered = info.discovered_envs || [];

    for (const [roleKey, role] of Object.entries(info.roles || {})) {
      const card = document.createElement("div");
      card.className = "card";
      card.style.marginBottom = "0";
      const opts = [
        `<option value="">-- Select Discovered Conda Env --</option>`,
        ...discovered.map(
          (e) =>
            `<option value="${escapeHtml(e.python_path)}" data-name="${escapeHtml(e.name)}" ${
              e.python_path === role.python_path ? "selected" : ""
            }>${escapeHtml(e.name)} (${escapeHtml(e.prefix)})</option>`
        ),
      ].join("");

      card.innerHTML = `
        <div class="card-title-row">
          <strong>${escapeHtml(role.label)}</strong>
          <span class="status-pill ${role.exists ? "pill-done" : "pill-neutral"}">${role.exists ? "MAPPED" : (role.required ? "UNMAPPED" : "OPTIONAL")}</span>
        </div>
        <div class="form-row">
          <label>Discovered Conda Environments</label>
          <select class="env-discovered-sel">${opts}</select>
        </div>
        <div class="form-row">
          <label>Python Executable Path</label>
          <input type="text" class="env-py-input" value="${escapeHtml(role.python_path || "")}" placeholder="/path/to/conda/envs/bp_.../bin/python" />
        </div>
        <div class="inline-controls">
          <button type="button" class="btn btn-primary btn-sm btn-map-env">Save Mapping</button>
          <button type="button" class="btn btn-secondary btn-sm btn-prov-env">Provision Conda Env</button>
        </div>
      `;

      const sel = card.querySelector(".env-discovered-sel");
      const pyInp = card.querySelector(".env-py-input");
      sel.addEventListener("change", () => {
        if (sel.value) pyInp.value = sel.value;
      });

      card.querySelector(".btn-map-env").addEventListener("click", async () => {
        const pyPath = pyInp.value.trim();
        if (!pyPath) {
          showToast("Provide a Python interpreter path.", true);
          return;
        }
        try {
          await apiPost("/api/environments/map", { role_key: roleKey, python_path: pyPath });
          showToast(`Mapped '${roleKey}' to ${pyPath}`);
          await refreshEnvsView();
        } catch (err) {
          showToast(err.message, true);
        }
      });

      card.querySelector(".btn-prov-env").addEventListener("click", async () => {
        try {
          const res = await apiPost("/api/environments/provision", { role_key: roleKey });
          showToast(`Started Conda provisioning job ${res.job.id.slice(0, 8)} for ${roleKey}.`);
          await focusJobInTerminal(res.job);
        } catch (err) {
          showToast(err.message, true);
        }
      });

      rolesContainer.appendChild(card);
    }

    // DALI status
    const dali = info.wsl2_dali || {};
    const daliPill = document.getElementById("dali-status-pill");
    daliPill.className = `status-pill ${dali.patched ? "pill-done" : "pill-neutral"}`;
    daliPill.textContent = dali.patched ? "PATCHED (CPU)" : (dali.state || "UNAVAILABLE").toUpperCase();
    document.getElementById("dali-status-detail").textContent =
      `${dali.message || ""}${dali.dali_path ? " | " + dali.dali_path : ""}`;

    // GPUs table
    const gpuWrap = document.getElementById("env-gpus-wrap");
    const gpus = info.gpus || [];
    if (gpus.length === 0) {
      gpuWrap.innerHTML = `<p class="muted-note">No NVIDIA GPUs reported by nvidia-smi on this host.</p>`;
    } else {
      gpuWrap.innerHTML = `
        <table class="data-table">
          <thead><tr><th>ID</th><th>Model</th><th>Util</th><th>Used MiB</th><th>Free MiB</th><th>Total MiB</th><th>Temp</th></tr></thead>
          <tbody>
            ${gpus
              .map(
                (g) => `
              <tr>
                <td>${escapeHtml(g.index)}</td>
                <td>${escapeHtml(g.name)}</td>
                <td>${g.utilization_pct}%</td>
                <td>${g.memory_used_mib}</td>
                <td>${g.memory_free_mib}</td>
                <td>${g.memory_total_mib}</td>
                <td>${g.temperature_c != null ? g.temperature_c + " C" : "-"}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      `;
    }
  } catch (err) {
    showToast(`Failed to inspect environments: ${err.message}`, true);
  }
}
