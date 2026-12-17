import {
  activeWorkspaceJob,
  apiGet,
  apiPost,
  copyPath,
  escapeHtml,
  focusJobInTerminal,
  formatActionTimestamp,
  openComputeProfilesModal,
  openLightbox,
  refreshPipelineStatus,
  registerGateSync,
  renderStepFooter,
  runButtonAction,
  setButtonGate,
  showToast,
  state,
  updateStepperAndProgress,
} from "./app.js";

const CURVE_COLORS = ["#0071e3", "#ff3b30", "#34c759", "#af52de", "#ff9f0a", "#30b0c7"];

let envScope = "local"; // "local" | "remote"
let cachedLocalEnvInfo = null;
let remoteEnvProfiles = [];
let selectedRemoteEnvProfileId = "";
let lastExportedAt = null;
let lastExportedConfigPath = null;

export function initReportsAndEnvs() {
  mountStep7Triangulate();
  mountStep8Export();
  mountEnvsSheet();
  bindReportsAndEnvsEvents();
  registerGateSync(syncReportsAndEnvsGates);
  syncReportsAndEnvsGates();
}

export function syncReportsAndEnvsGates() {
  const busyJob = Boolean(activeWorkspaceJob());
  const busyReason = "Wait for the active background process to finish.";
  const hasConfig = Boolean(state.activeConfigPath);
  const status = state.pipelineStatus || {};
  const configuredTrials = status.configured_trials || 0;
  const isCalib = Boolean(status.calibrated);
  const trials = status.trials || [];
  const pose2dReady =
    status.pose2d_ready_trials ??
    trials.filter((t) => t.selected && !t.preflight_failed && t.matrix?.pose_2d).length;
  const pose3dReady = status.pose3d_ready_trials || 0;
  const totalTrials = status.total_trials ?? trials.length;
  const hasEvalInputs =
    Boolean(status.has_any_evaluation_inputs) ||
    (status.predictions_ready_trials || 0) > 0 ||
    (status.eks_ready_trials || 0) > 0 ||
    pose3dReady > 0;

  // Step 7: Triangulate
  let triReason = "";
  if (!hasConfig) triReason = "Create or open a workspace in Step 1 (Rig) first.";
  else if (!isCalib) {
    triReason = "Calibrate your camera array in Step 6 (Calibrate) before reconstructing 3D coordinates.";
  } else if (configuredTrials < 1) {
    triReason = "Import and select at least one trial in Step 2 (Ingest) first.";
  } else if (pose2dReady < 1) {
    triReason = "Format 2D trajectories (eks2anipose) in Step 5 (Track) before reconstructing 3D coordinates.";
  } else if (busyJob) {
    triReason = busyReason;
  }
  setButtonGate("btn-run-triangulate", !triReason, triReason);

  let plotsOnlyReason = "";
  if (!hasConfig) plotsOnlyReason = "Create or open a workspace in Step 1 (Rig) first.";
  else if (pose3dReady < 1) {
    plotsOnlyReason = "Reconstruct 3D trajectories first before rendering static 3D orthographic plots.";
  } else if (busyJob) {
    plotsOnlyReason = busyReason;
  }
  setButtonGate("btn-run-static-plots-only", !plotsOnlyReason, plotsOnlyReason);

  // Step 8: Export & Diagnostics
  let exportReason = "";
  if (!hasConfig) exportReason = "Create or open a workspace in Step 1 (Rig) first.";
  else if (pose3dReady < 1) {
    exportReason = "Reconstruct 3D trajectories in Step 7 (Triangulate) before exporting flat 3D CSVs.";
  } else if (busyJob) {
    exportReason = busyReason;
  }
  setButtonGate("btn-export-avialsync", !exportReason, exportReason);

  let evalReason = "";
  if (!hasConfig) evalReason = "Create or open a workspace in Step 1 (Rig) first.";
  else if (!hasEvalInputs) {
    evalReason = "Generate 2D predictions or 3D trajectories before plotting evaluation diagnostics.";
  } else if (busyJob) {
    evalReason = busyReason;
  }
  setButtonGate("btn-run-evaluate", !evalReason, evalReason);
  setButtonGate("btn-run-evaluate-populated", !evalReason, evalReason);

  let ssimReason = "";
  if (!hasConfig) ssimReason = "Create or open a workspace in Step 1 (Rig) first.";
  else if (totalTrials < 1) {
    ssimReason = "Import trial videos in Step 2 (Ingest) before running an SSIM conversion quality audit.";
  } else if (busyJob) {
    ssimReason = busyReason;
  }
  setButtonGate("btn-run-ssim", !ssimReason, ssimReason);

  // System & Environments Modal (WSL2 DALI)
  if (cachedLocalEnvInfo) {
    const dali = cachedLocalEnvInfo.wsl2_dali || {};
    const hasDali = Boolean(dali.dali_path);
    setButtonGate(
      "btn-dali-apply",
      hasDali && !dali.patched,
      !hasDali
        ? "NVIDIA DALI was not detected in the mapped Lightning Pose environment."
        : "WSL2 CPU video reader patch is already active."
    );
    setButtonGate(
      "btn-dali-revert",
      hasDali && Boolean(dali.patched),
      !hasDali
        ? "NVIDIA DALI was not detected in the mapped Lightning Pose environment."
        : "Native GPU video reader is already active."
    );
  }
}

function mountStep7Triangulate() {
  const mount = document.getElementById("step-triangulate-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <h1 id="heading-step-triangulate">Reconstruct 3D Trajectories</h1>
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
        <label class="checkbox-row" title="Render orthographic 3D trajectory overview figures immediately after triangulation completes">
          <input type="checkbox" id="triangulate-with-plots" checked title="Toggle static 3D trajectory figure generation" />
          <span>Also generate static 3D trajectory plots</span>
        </label>
      </div>

      <details class="hig-disclosure">
        <summary title="Expand to adjust minimum 2D keypoint confidence threshold, force re-triangulation, or render static 3D plots only">Triangulation Options</summary>
        <div class="disclosure-body">
          <div class="inline-row" style="justify-content: space-between;">
            <div class="inline-row">
              <label for="triangulate-score-threshold" class="field-title">
                Confidence Threshold
                <span class="help-tip" tabindex="0" data-tip="Minimum 2D keypoint likelihood (0.0 to 1.0) required for a camera view to participate in 3D triangulation on a given frame.">?</span>
              </label>
              <input id="triangulate-score-threshold" type="number" class="input-sm" min="0" max="1" step="any" placeholder="0.50" title="Minimum 2D confidence score [0.0, 1.0] required to include a camera view in 3D triangulation" />
              <label class="checkbox-row" style="margin-left: 8px;" title="Overwrite existing 3D CSVs and recompute triangulation across selected trials (--force)">
                <input type="checkbox" id="triangulate-force" title="Toggle forced 3D re-triangulation" />
                <span>Re-run completed trials</span>
              </label>
            </div>
            <button id="btn-run-static-plots-only" class="btn btn-secondary btn-sm" type="button" title="Regenerate static 3D orthographic figures from existing 3D CSVs without re-running triangulation">Run Static Plots Only</button>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span id="triangulate-next-hint" class="subtle-caption">Requires camera calibration and formatted 2D trajectories.</span>
        <div class="inline-row">
          <button id="btn-triangulate-calibrate" class="btn btn-secondary hidden" type="button" data-goto-step="step-calibrate" title="Open Step 6 (Calibrate) to solve camera intrinsics and extrinsics">Calibrate Cameras</button>
          <button id="btn-triangulate-track" class="btn btn-secondary hidden" type="button" data-goto-step="step-track" title="Open Step 5 (Track) to predict and format 2D poses first">Go to Tracking</button>
          <button id="btn-run-triangulate" class="btn btn-primary" type="button" title="Triangulate calibrated 3D world coordinates across all selected trials">Reconstruct 3D</button>
        </div>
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
        <h1 id="heading-step-export">Review &amp; Export Results</h1>
      </div>
    </div>

    <!-- Hero Card: Export for avialsync -->
    <div class="hig-card">
      <div class="card-header-row">
        <div>
          <h2>
            Export for avialsync
            <span class="help-tip" tabindex="0" data-tip="Writes verified 3D pose CSVs, camera manifests, and synchronization metadata into tracking_export/ inside your active run folder for synchronized multi-view 2D/3D inspection.">?</span>
          </h2>
          <p class="field-hint">Packages calibrated 3D trajectory CSVs and camera manifest metadata into <code>tracking_export/</code>. Interactive synchronized 2D/3D playback is handled by <code>avialsync</code>.</p>
        </div>
        <span id="export-status-badge" class="hig-pill pill-neutral" title="Export readiness for the active dataset and model tag">Ready to Export</span>
      </div>

      <div id="avialsync-export-result" class="hidden">
        <p id="avialsync-export-count" role="status"></p>
        <p id="avialsync-export-folder" class="mono-caption folder-path"></p>
        <button id="btn-copy-export-folder" class="btn btn-secondary btn-sm" type="button" title="Copy the tracking_export/ directory path to the clipboard">Copy Export Folder</button>
      </div>

      <div class="cta-row" style="margin-top: 14px;">
        <span id="export-ready-note" class="subtle-caption">Exports verified 3D trajectories for the active model tag.</span>
        <button id="btn-export-avialsync" class="btn btn-primary" type="button" title="Validate and package current 3D trajectories and camera manifests into tracking_export/">Export 3D Trajectories</button>
      </div>
    </div>

    <details class="hig-card compact-card diagnostics-panel">
      <summary title="Expand to view 3D evaluation figures, conversion ledgers, and SSIM quality audit reports">Diagnostics</summary>
    <!-- Diagnostic Figures Gallery (Full card when plots > 0; quiet 1-line row when 0) -->
    <div id="export-plots-populated" class="hig-card hidden">
      <div class="card-header-row">
        <div class="inline-row">
          <h3>3D &amp; Evaluation Figures</h3>
          <span id="plots-count-badge" class="hig-pill pill-neutral">0 Figures</span>
        </div>
        <button id="btn-run-evaluate-populated" class="btn btn-secondary btn-sm" type="button" title="Generate 2D/3D tracking accuracy and smoothing diagnostic figures">Run Evaluation Plots</button>
      </div>
      <div id="reports-plot-gallery" class="plot-gallery"></div>
    </div>

    <div id="export-plots-empty" class="hig-card compact-card">
      <div class="inline-row" style="justify-content: space-between;">
        <span class="subtle-caption">No static 3D or evaluation figures generated yet.</span>
        <button id="btn-run-evaluate" class="btn btn-secondary btn-sm" type="button" title="Generate 2D/3D tracking accuracy and smoothing diagnostic figures">Run Evaluation Plots</button>
      </div>
    </div>

    <!-- Sync & Quality Ledgers Disclosure -->
    <div class="hig-card compact-card">
      <details class="hig-disclosure" style="margin-top: 0; border-top: none; padding-top: 0;">
        <summary title="Expand to inspect per-file transcoding records and grayscale SSIM scores">Sync &amp; Quality Ledgers</summary>
        <div class="disclosure-body">
          <div class="card-header-row" style="margin-bottom: 10px;">
            <h3>Conversion Ledger</h3>
            <button id="btn-run-ssim" class="btn btn-secondary btn-sm" type="button" title="Compute Structural Similarity (SSIM >= 0.98 visually lossless) between raw source files and converted MP4s">Run SSIM Quality Audit</button>
          </div>
          <div id="ledger-table-wrap" style="margin-bottom: 16px;"></div>

          <h3 style="margin: 0 0 10px; font-size: 14px;">SSIM Quality Report</h3>
          <div id="ssim-table-wrap"></div>
        </div>
      </details>
    </div>
    </details>

    ${renderStepFooter("step-triangulate", "Triangulate", null, "")}
  `;
}

function mountEnvsSheet() {
  const mount = document.getElementById("envs-sheet-mount");
  mount.innerHTML = `
    <div class="inline-row" style="justify-content: space-between; margin-bottom: 16px;">
      <div class="segmented-control" role="tablist" aria-label="Environment execution host">
        <button type="button" class="seg-btn active" data-env-scope="local" title="Inspect Conda environments, FFmpeg, NVIDIA GPUs, and WSL2 DALI settings on this machine">This Machine (Local / WSL)</button>
        <button type="button" class="seg-btn" data-env-scope="remote" title="Inspect and map Conda environments on a remote SSH GPU server or HPC cluster">Remote Server / HPC</button>
      </div>
      <span id="env-host-badge" class="hig-pill pill-neutral" title="Active execution host being inspected">Local</span>
    </div>

    <div id="env-local-pane">
      <p id="env-host-detail" class="field-hint hidden"></p>
      <div id="env-health-cards" class="form-grid-3" style="margin-bottom: 14px; gap: 10px;"></div>

      <div class="form-field" style="margin-bottom: 12px;">
        <span class="field-title">Isolated Conda Environments</span>
        <p class="field-hint">Select an existing Conda environment and click Save Mapping, or click Provision to create and install one in the background.</p>
        <div id="env-roles-container" style="display: flex; flex-direction: column; gap: 8px; margin-top: 6px;"></div>
      </div>

      <div class="switch-row" style="align-items: flex-start; flex-direction: column; gap: 8px; padding: 12px 14px;">
        <div class="inline-row" style="width: 100%; justify-content: space-between;">
          <div>
            <div class="switch-row-title">WSL2 NVIDIA DALI CPU Video Reader Patch</div>
            <div class="switch-row-desc">Enable on Windows WSL2 hosts lacking hardware NVDEC video decoding; keep native GPU reader on Linux and HPC nodes.</div>
          </div>
          <span id="dali-status-pill" class="hig-pill pill-neutral" title="Current NVIDIA DALI video reader configuration in bp_lightning-pose-eks">Checking</span>
        </div>
        <div class="inline-row" style="width: 100%; justify-content: space-between;">
          <span id="dali-status-detail" class="mono-caption" style="flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;"></span>
          <div class="inline-row">
            <button id="btn-dali-apply" class="btn btn-primary btn-sm" type="button" title="Patch NVIDIA DALI in bp_lightning-pose-eks to decode frames on CPU before GPU transfer (required on WSL2)">Apply WSL2 CPU Patch</button>
            <button id="btn-dali-revert" class="btn btn-secondary btn-sm" type="button" title="Restore native GPU NVDEC frame decoding in NVIDIA DALI (use on Linux workstations and HPC clusters)">Use Native GPU Reader</button>
          </div>
        </div>
      </div>

      <details class="hig-disclosure" style="margin-top: 10px; padding-top: 10px;">
        <summary title="Expand to view detected NVIDIA GPUs, VRAM usage, and temperature">Detected NVIDIA GPUs</summary>
        <div id="env-gpus-wrap" class="disclosure-body"></div>
      </details>
    </div>

    <div id="env-remote-pane" class="hidden">
      <div class="form-field" style="margin-bottom: 14px;">
        <label for="remote-env-profile-select">Target Server</label>
        <div class="input-action-row">
          <select id="remote-env-profile-select" title="Select the configured SSH server or HPC cluster profile to inspect"></select>
          <button id="btn-scan-remote-envs" class="btn btn-primary btn-sm" type="button" title="Query remote Conda environments, tmux availability, and GPUs over SSH">Scan Remote Environments</button>
          <button id="btn-remote-env-manage-servers" class="btn btn-secondary btn-sm" type="button" title="Open Compute Server Profiles to configure hosts or authenticate SSH / 2FA">Manage Servers...</button>
        </div>
      </div>

      <div id="remote-env-health-cards" class="form-grid-4" style="margin-bottom: 14px; gap: 10px;"></div>

      <div id="remote-env-status-banner" class="disclosure-body hidden" style="margin-top: 0; margin-bottom: 12px; padding: 12px 14px;"></div>

      <div class="form-field" style="margin-bottom: 12px;">
        <span class="field-title">Remote HPC Conda Role Mappings (~/.behavior_pipeline_envs.json)</span>
        <p class="field-hint">Select each sub-environment on the remote host and click Save Remote Mapping to update <code>~/.behavior_pipeline_envs.json</code> over SSH.</p>
        <div id="remote-env-roles-container" style="display: flex; flex-direction: column; gap: 8px; margin-top: 6px;"></div>
      </div>

      <details class="hig-disclosure" style="margin-top: 10px; padding-top: 10px;">
        <summary title="Expand to inspect GPUs visible on the remote login or compute node">Remote Login / Compute Node GPUs</summary>
        <div id="remote-env-gpus-wrap" class="disclosure-body">
          <p class="subtle-caption" style="margin: 0;">Scan a remote server to inspect visible GPUs.</p>
        </div>
      </details>
    </div>
  `;
}

// -- Step Refreshers ----------------------------------------------------------

export async function refreshTriangulateStep() {
  const configPath = state.activeConfigPath;
  if (!configPath) return;
  try {
    const [snap, status] = await Promise.all([
      apiGet(`/api/config?config_path=${encodeURIComponent(configPath)}`),
      refreshPipelineStatus(),
    ]);
    if (configPath !== state.activeConfigPath) return;
    state.configSnapshot = snap;
    const triCfg = ((snap.config || {}).anipose || {}).triangulation || {};
    const threshold = document.getElementById("triangulate-score-threshold");
    const context = JSON.stringify([snap.config_path, status?.analysis_root, status?.model_tag]);
    if (threshold.dataset.context !== context) {
      threshold.value = triCfg.score_threshold ?? "";
      threshold.dataset.context = context;
    }

    const total = (status && status.configured_trials) || 0;
    const ready3d = (status && status.pose3d_ready_trials) || 0;
    const trials = (status && status.trials) || [];
    const ready2d = trials.filter((t) => t.selected && !t.preflight_failed && t.matrix && t.matrix.pose_2d).length;
    const readiness = trials.filter(trial => trial.selected && !trial.preflight_failed)
      .flatMap(trial => Object.values(trial.pose_3d_freshness || {}));
    const stale = readiness.filter(value => value === "stale").length;
    const unknown = readiness.filter(value => value === "unknown").length;
    const pct = total > 0 ? Math.round((ready3d / total) * 100) : 0;

    document.getElementById("triangulate-readiness-metric").textContent =
      `${ready3d} of ${total} selected trials reconstructed (${ready2d} have 2D poses)` +
      (stale ? ` ? ${stale} result(s) with changed inputs` : "") +
      (unknown ? ` ? ${unknown} with unknown freshness` : "");
    document.getElementById("triangulate-readiness-bar").style.width = `${pct}%`;
    document.getElementById("triangulate-subcaption").textContent =
      `Active model tag: ${(status && status.model_tag) || "default"}`;

    const isCalib = Boolean(status && status.calibrated);
    const calibPill = document.getElementById("triangulate-calib-pill");
    calibPill.className = `hig-pill ${isCalib ? "pill-done" : "pill-pending"}`;
    calibPill.textContent = isCalib ? "Calibration Ready" : "Calibration Needed";
    document.getElementById("btn-triangulate-calibrate").classList.toggle("hidden", isCalib);
    document.getElementById("btn-triangulate-track").classList.toggle("hidden", !isCalib || ready2d > 0);
    document.getElementById("triangulate-next-hint").textContent = isCalib
      ? ready2d > 0 ? "Using the workspace’s saved calibration." : "Track trials before reconstructing 3D."
      : "Set up camera calibration before reconstructing 3D.";
  } catch (err) {
    showToast(`Could not load triangulation status: ${err.message}`, true);
  }
}

function showExportReceipt(folder, exportedCount, trialCount = null) {
  document.getElementById("avialsync-export-result").classList.toggle("hidden", exportedCount === 0);
  document.getElementById("avialsync-export-count").textContent = trialCount === null ? ""
    : `${trialCount} trial${trialCount === 1 ? "" : "s"} exported.`;
  document.getElementById("avialsync-export-folder").textContent = folder;
}

export async function refreshExportStep(exportResult = null) {
  const configPath = state.activeConfigPath;
  if (!configPath) return;
  try {
    const [summary, status] = await Promise.all([
      apiGet(`/api/reports/summary?config_path=${encodeURIComponent(configPath)}`),
      refreshPipelineStatus(),
    ]);
    if (configPath !== state.activeConfigPath) return;
    state.reportsSummary = summary;
    updateStepperAndProgress();

    const exportedCount = exportResult?.exported_count ?? (summary.exported_csvs || []).length;
    const badge = document.getElementById("export-status-badge");
    const trialCount = exportResult ? new Set(exportResult.trials.map((trial) => trial.trial_dir)).size : null;
    showExportReceipt(summary.tracking_export_dir, exportedCount, trialCount);

    if (exportedCount > 0) {
      badge.className = "hig-pill pill-done";
      badge.textContent = `Exported (${exportedCount} CSV${exportedCount === 1 ? "" : "s"})`;
    } else {
      badge.className = "hig-pill pill-neutral";
      badge.textContent = status?.pose3d_ready_trials ? "Ready to Export" : "Waiting for 3D Results";
    }

    const ready3d = (status && status.pose3d_ready_trials) || 0;
    const exportTimeSuffix =
      lastExportedAt && lastExportedConfigPath === configPath
        ? ` · Last exported at ${lastExportedAt}`
        : "";
    document.getElementById("export-ready-note").textContent =
      `${ready3d} reconstructed 3D trial(s) available for export.${exportTimeSuffix}`;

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

function renderMiniHealthCard(title, ok, detail, okLabel = "Ready", missingLabel = "Missing") {
  return `
    <div class="disclosure-body" style="margin-top: 0; padding: 10px 14px;">
      <div class="inline-row" style="justify-content: space-between; margin-bottom: 2px;">
        <strong style="font-size: 13px;">${escapeHtml(title)}</strong>
        <span class="hig-pill ${ok ? "pill-done" : "pill-pending"}">${escapeHtml(ok ? okLabel : missingLabel)}</span>
      </div>
      <div class="subtle-caption">${escapeHtml(detail)}</div>
    </div>
  `;
}

function updateEnvHostBadge() {
  const badge = document.getElementById("env-host-badge");
  if (!badge) return;
  if (envScope === "remote") {
    const prof = remoteEnvProfiles.find((p) => p.id === selectedRemoteEnvProfileId);
    if (prof && prof.host) {
      badge.className = "hig-pill pill-running";
      badge.textContent = prof.user ? `${prof.user}@${prof.host}` : prof.host;
    } else {
      badge.className = "hig-pill pill-neutral";
      badge.textContent = "Remote HPC";
    }
    return;
  }

  const info = cachedLocalEnvInfo || {};
  const isWsl = Boolean(info.is_wsl2 || info.host_platform === "wsl2");
  badge.className = `hig-pill ${isWsl ? "pill-running" : "pill-neutral"}`;
  badge.textContent = isWsl ? "WSL2" : info.host_platform === "win32" ? "Windows" : "Local";
}

function setEnvScope(scope) {
  envScope = scope === "remote" ? "remote" : "local";
  document.querySelectorAll("[data-env-scope]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.envScope === envScope);
  });
  document.getElementById("env-local-pane").classList.toggle("hidden", envScope !== "local");
  document.getElementById("env-remote-pane").classList.toggle("hidden", envScope !== "remote");
  updateEnvHostBadge();
  if (envScope === "remote") {
    refreshRemoteEnvProfilesAndScan({ autoScan: true });
  }
}

async function refreshRemoteEnvProfilesAndScan({ autoScan = false } = {}) {
  try {
    const q = state.activeConfigPath ? `?config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
    const profResp = await apiGet(`/api/compute/profiles${q}`);
    const allProfs = profResp.profiles || [];
    remoteEnvProfiles = allProfs.filter((p) => p.kind !== "local");

    const sel = document.getElementById("remote-env-profile-select");
    const scanBtn = document.getElementById("btn-scan-remote-envs");
    sel.innerHTML = "";

    if (remoteEnvProfiles.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No remote SSH / HPC servers configured";
      sel.appendChild(opt);
      sel.disabled = true;
      scanBtn.disabled = true;
      selectedRemoteEnvProfileId = "";
      updateEnvHostBadge();
      renderEmptyRemoteEnvState(
        "No remote SSH or HPC server profiles are configured yet. Open Manage Servers to add your cluster host and authenticate once."
      );
      return;
    }

    sel.disabled = false;
    scanBtn.disabled = false;
    for (const p of remoteEnvProfiles) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.name} (${p.host || p.kind.toUpperCase()})`;
      sel.appendChild(opt);
    }

    if (!remoteEnvProfiles.some((p) => p.id === selectedRemoteEnvProfileId)) {
      selectedRemoteEnvProfileId = remoteEnvProfiles[0].id;
    }
    sel.value = selectedRemoteEnvProfileId;
    updateEnvHostBadge();

    if (autoScan && selectedRemoteEnvProfileId) {
      await scanRemoteEnvironments();
    }
  } catch (err) {
    showToast(`Could not load remote servers: ${err.message}`, true);
  }
}

function renderEmptyRemoteEnvState(message) {
  const healthCards = document.getElementById("remote-env-health-cards");
  const banner = document.getElementById("remote-env-status-banner");
  const rolesContainer = document.getElementById("remote-env-roles-container");

  healthCards.innerHTML =
    renderMiniHealthCard("SSH Session", false, "Not connected", "Connected", "Offline") +
    renderMiniHealthCard("Remote Conda", false, "Scan required", "Ready", "Pending") +
    renderMiniHealthCard("tmux", false, "Detached sessions", "Ready", "Pending") +
    renderMiniHealthCard("Remote GPUs", false, "Login / compute node", "Visible", "Pending");

  banner.classList.remove("hidden");
  banner.innerHTML = `
    <div class="inline-row" style="justify-content: space-between;">
      <span class="subtle-caption">${escapeHtml(message)}</span>
      <button type="button" class="btn btn-secondary btn-sm" id="btn-banner-open-servers" title="Open Compute Server Profiles to add a remote SSH or HPC server">Manage Servers &amp; SSH Login...</button>
    </div>
  `;
  const btn = document.getElementById("btn-banner-open-servers");
  if (btn) {
    btn.addEventListener("click", () => {
      document.getElementById("modal-system-envs").classList.add("hidden");
      openComputeProfilesModal();
    });
  }
  rolesContainer.innerHTML = "";
}

export async function scanRemoteEnvironments() {
  const profileId = document.getElementById("remote-env-profile-select").value || selectedRemoteEnvProfileId;
  if (!profileId) {
    showToast("Add or select a remote server profile first.", true);
    return;
  }
  selectedRemoteEnvProfileId = profileId;
  updateEnvHostBadge();

  const scanBtn = document.getElementById("btn-scan-remote-envs");
  const prevText = scanBtn.textContent;
  scanBtn.disabled = true;
  scanBtn.textContent = "Scanning...";

  try {
    const q = state.activeConfigPath ? `?config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
    const [sessInfo, remInfo] = await Promise.all([
      apiGet(`/api/compute/profiles/${encodeURIComponent(profileId)}/session-status${q}`).catch(() => ({ ok: false, connected: false })),
      apiGet(`/api/compute/profiles/${encodeURIComponent(profileId)}/environments${q}`),
    ]);

    const healthCards = document.getElementById("remote-env-health-cards");
    const banner = document.getElementById("remote-env-status-banner");
    const rolesContainer = document.getElementById("remote-env-roles-container");
    const gpuWrap = document.getElementById("remote-env-gpus-wrap");

    const sshConnected = Boolean(remInfo.ok || sessInfo.connected || sessInfo.multiplex_active);
    const discovered = (remInfo.discovered_envs || []).map((e) => {
      const prefix = e.prefix || e.path || "";
      const py = e.python_path || e.python || (prefix ? `${prefix.replace(/\/$/, "")}/bin/python` : "");
      const name = e.name || (prefix ? prefix.split("/").pop() : py);
      return { name, prefix, python_path: py };
    });
    const rGpus = remInfo.gpus || [];
    const gpuDetail = rGpus.length > 0
      ? `${rGpus.length} GPU(s) visible (${typeof rGpus[0] === "string" ? rGpus[0] : (rGpus[0].name || "NVIDIA GPU")})`
      : "Allocated via Slurm compute nodes";

    healthCards.innerHTML =
      renderMiniHealthCard(
        "SSH Session",
        sshConnected,
        sessInfo.multiplex_active ? "Multiplexed socket active" : (sshConnected ? (remInfo.host || "Reachable") : "Authenticate in Manage Servers"),
        "Connected",
        "Login Needed"
      ) +
      renderMiniHealthCard(
        "Remote Conda",
        Boolean(remInfo.conda_available || discovered.length > 0),
        `${discovered.length} environment(s) discovered`,
        "Ready",
        "Missing"
      ) +
      renderMiniHealthCard(
        "tmux",
        Boolean(remInfo.tmux_available ?? sessInfo.tmux_available),
        "Disconnect-safe SSH sessions",
        "Available",
        "Missing"
      ) +
      renderMiniHealthCard(
        "Remote GPUs",
        rGpus.length > 0,
        gpuDetail,
        "Detected",
        "Queue Only"
      );

    if (!remInfo.ok) {
      banner.classList.remove("hidden");
      banner.innerHTML = `
        <div class="inline-row" style="justify-content: space-between;">
          <span class="subtle-caption">${escapeHtml(remInfo.error || sessInfo.message || "SSH authentication is required before scanning remote Conda environments.")}</span>
          <button type="button" class="btn btn-primary btn-sm" id="btn-banner-login-ssh" title="Open Compute Server Profiles to establish a multiplexed SSH or 2FA session">Open SSH / 2FA Login</button>
        </div>
      `;
      document.getElementById("btn-banner-login-ssh").addEventListener("click", () => {
        document.getElementById("modal-system-envs").classList.add("hidden");
        openComputeProfilesModal();
      });
    } else {
      banner.classList.add("hidden");
      banner.innerHTML = "";
    }

    const rawRoles = remInfo.roles || {};
    const remoteRoleDefs = [
      {
        key: "lightning-pose",
        defaultLabel: "Lightning Pose + EKS",
        hint: "GPU training, batched video inference, and Ensemble Kalman Smoothing",
      },
      {
        key: "anipose",
        defaultLabel: "Anipose 3D",
        hint: "Multi-camera calibration and 3D triangulation",
      },
    ];

    rolesContainer.innerHTML = "";
    for (const def of remoteRoleDefs) {
      const roleObj = rawRoles[def.key] || {};
      const curPy = roleObj.python_path || roleObj.path || "";
      const isMapped = Boolean(roleObj.exists ?? roleObj.valid ?? curPy);
      const label = roleObj.label || roleObj.display_name || def.defaultLabel;

      const opts = [
        `<option value="">Select remote HPC Conda environment...</option>`,
        ...discovered.map(
          (e) =>
            `<option value="${escapeHtml(e.python_path)}" ${
              e.python_path === curPy ? "selected" : ""
            }>${escapeHtml(e.name)}${e.prefix ? " (" + escapeHtml(e.prefix) + ")" : ""}</option>`
        ),
      ].join("");

      const rowCard = document.createElement("div");
      rowCard.className = "disclosure-body";
      rowCard.style.marginTop = "0";
      rowCard.style.padding = "12px 14px";
      rowCard.innerHTML = `
        <div class="inline-row" style="justify-content: space-between; margin-bottom: 6px;">
          <div>
            <div class="inline-row" style="gap: 8px;">
              <strong>${escapeHtml(label)}</strong>
              <span class="hig-pill ${isMapped ? "pill-done" : "pill-neutral"}">${isMapped ? "Mapped on HPC" : "Unmapped"}</span>
            </div>
            <div class="subtle-caption">${escapeHtml(def.hint)}</div>
          </div>
          <button type="button" class="btn btn-primary btn-sm btn-save-remote-map" title="Write this Python interpreter path into ~/.behavior_pipeline_envs.json on the remote host">Save Remote Mapping</button>
        </div>
        <div class="form-grid-2" style="gap: 10px;">
          <select class="rem-env-sel" aria-label="Discovered remote Conda environment" title="Select a discovered remote Conda environment to populate its Python path">${opts}</select>
          <input type="text" class="rem-py-input" value="${escapeHtml(curPy)}" placeholder="/home/user/miniconda3/envs/bp_.../bin/python" aria-label="Remote Python interpreter path" title="Explicit path to the Python binary for ${escapeHtml(label)} on the remote host" />
        </div>
      `;

      const selEl = rowCard.querySelector(".rem-env-sel");
      const pyInp = rowCard.querySelector(".rem-py-input");
      selEl.addEventListener("change", () => {
        if (selEl.value) pyInp.value = selEl.value;
      });

      const mapRemoteBtn = rowCard.querySelector(".btn-save-remote-map");
      mapRemoteBtn.addEventListener("click", async () => {
        const pyPath = pyInp.value.trim();
        if (!pyPath) {
          showToast("Select a remote Conda environment or enter its Python binary path.", true);
          return;
        }
        await runButtonAction(
          mapRemoteBtn,
          async () => {
            try {
              const mapRes = await apiPost(
                `/api/compute/profiles/${encodeURIComponent(profileId)}/environments/map`,
                {
                  role: def.key,
                  python_path: pyPath,
                  config_path: state.activeConfigPath,
                }
              );
              if (mapRes && mapRes.ok === false) {
                throw new Error(mapRes.error || mapRes.message || "Failed to save remote mapping.");
              }
              showToast(`Saved remote ${def.defaultLabel} mapping to ~/.behavior_pipeline_envs.json.`);
              await scanRemoteEnvironments();
              return true;
            } catch (err) {
              showToast(`Remote mapping failed: ${err.message}`, true);
              return false;
            }
          },
          { busyLabel: "Saving...", doneLabel: "Saved" }
        );
      });

      rolesContainer.appendChild(rowCard);
    }

    if (rGpus.length === 0) {
      gpuWrap.innerHTML = `<p class="subtle-caption" style="margin: 0;">No GPUs visible on login host (expected on Slurm login nodes where GPUs are allocated via sbatch).</p>`;
    } else {
      gpuWrap.innerHTML = `
        <div class="chip-list" style="margin-bottom: 0;">
          ${rGpus
            .map((g, idx) => {
              const text = typeof g === "string" ? g : `${g.name || "GPU " + idx}${g.memory_total_mib ? " (" + g.memory_total_mib + " MiB)" : ""}`;
              return `<span class="chip">${escapeHtml(text)}</span>`;
            })
            .join("")}
        </div>
      `;
    }
  } catch (err) {
    showToast(`Could not scan remote environments: ${err.message}`, true);
  } finally {
    scanBtn.disabled = false;
    scanBtn.textContent = prevText;
  }
}

export async function refreshEnvsView() {
  try {
    const info = await apiGet("/api/environments");
    cachedLocalEnvInfo = info;
    updateEnvHostBadge();

    const healthCards = document.getElementById("env-health-cards");
    const gpus = info.gpus || [];
    const gpuSummary = gpus.length > 0
      ? `${gpus[0].name} (${gpus[0].memory_used_mib}/${gpus[0].memory_total_mib} MiB)`
      : "No NVIDIA GPU detected";
    const isWsl = Boolean(info.is_wsl2 || info.host_platform === "wsl2");
    const hostDetail = document.getElementById("env-host-detail");
    hostDetail.classList.toggle("hidden", info.host_platform !== "win32");
    hostDetail.textContent = "Unsupported native Windows runtime detected. Run behavior-pipeline inside Ubuntu on WSL2 or a Linux workstation/HPC server.";

    const fftoolsReady = Boolean(info.ffmpeg_available && info.ffprobe_available !== false);
    const fftoolsDetail = fftoolsReady
      ? "ffmpeg and ffprobe ready"
      : (!info.ffmpeg_available && info.ffprobe_available === false
          ? "Run: conda install -c conda-forge ffmpeg -y"
          : (!info.ffmpeg_available
              ? "ffmpeg missing — run: conda install -c conda-forge ffmpeg -y"
              : "ffprobe missing — run: conda install -c conda-forge ffmpeg -y"));

    healthCards.innerHTML =
      renderMiniHealthCard(
        "Conda",
        Boolean(info.conda_available || (info.discovered_envs || []).length > 0),
        `${(info.discovered_envs || []).length} environment(s) on ${isWsl ? "WSL2" : "Linux"} host`
      ) +
      renderMiniHealthCard("FFmpeg & FFprobe", fftoolsReady, fftoolsDetail) +
      renderMiniHealthCard("GPU Accelerator", gpus.length > 0, gpuSummary);

    const rolesContainer = document.getElementById("env-roles-container");
    rolesContainer.innerHTML = "";
    const discovered = info.discovered_envs || [];

    const normEnvPath = (p) => String(p || "").replace(/\\/g, "/").replace(/\/+$/, "");

    for (const [roleKey, role] of Object.entries(info.roles || {})) {
      const rowCard = document.createElement("div");
      rowCard.className = "disclosure-body";
      rowCard.style.marginTop = "0";
      rowCard.style.padding = "12px 14px";
      const rolePy = normEnvPath(role.python_path);
      const isOptionSelected = (e) => {
        if (!e || (!rolePy && !role.name)) return false;
        const candPy = normEnvPath(e.python_path);
        const candPrefix = normEnvPath(e.prefix);
        if (rolePy && candPy && rolePy === candPy) return true;
        if (role.name && e.name && e.name === role.name) return true;
        if (rolePy && candPrefix && (rolePy === candPrefix || rolePy.startsWith(`${candPrefix}/`))) return true;
        return false;
      };
      let matchedAnyOption = false;
      const opts = [
        `<option value="">Select discovered Conda environment...</option>`,
        ...discovered.map((e) => {
          const selAttr = !matchedAnyOption && isOptionSelected(e);
          if (selAttr) matchedAnyOption = true;
          return `<option value="${escapeHtml(e.python_path)}" data-name="${escapeHtml(e.name)}" ${
            selAttr ? "selected" : ""
          }>${escapeHtml(e.name)} (${escapeHtml(e.prefix)})</option>`;
        }),
      ].join("");

      const missingPkgs = Array.isArray(role.missing_packages) ? role.missing_packages : [];
      const inferredEnvName =
        role.name ||
        (rolePy.includes("/envs/") ? rolePy.split("/envs/")[1].split("/")[0] : "");
      const pillClass = !role.exists
        ? "pill-neutral"
        : (missingPkgs.length > 0 ? "pill-warn" : "pill-done");
      const pillLabel = !role.exists
        ? (role.required ? "Unmapped" : "Optional")
        : (missingPkgs.length > 0
            ? `${inferredEnvName || "Mapped"} · missing packages`
            : (inferredEnvName ? `Mapped: ${inferredEnvName}` : "Mapped"));
      const missingNoticeHtml = missingPkgs.length > 0
        ? `<div class="subtle-caption" style="margin-top: 6px; color: #b45309;">Missing required package(s) in <strong>${escapeHtml(inferredEnvName || "mapped environment")}</strong>: <code>${escapeHtml(missingPkgs.join(", "))}</code>. Click <strong>Provision</strong> to install them automatically.</div>`
        : "";

      rowCard.innerHTML = `
        <div class="inline-row" style="justify-content: space-between; margin-bottom: 8px;">
          <div class="inline-row" style="gap: 8px;">
            <strong>${escapeHtml(role.label)}</strong>
            <span class="hig-pill ${pillClass} env-role-status-pill">${escapeHtml(pillLabel)}</span>
          </div>
          <div class="inline-row">
            <button type="button" class="btn btn-primary btn-sm btn-map-env" title="Save the selected Python interpreter path to ~/.behavior_pipeline_envs.json">Save Mapping</button>
            <button type="button" class="btn btn-secondary btn-sm btn-prov-env" title="Create and install this Conda sub-environment automatically in a background job">Provision</button>
          </div>
        </div>
        <div class="form-grid-2" style="gap: 10px;">
          <select class="env-discovered-sel" aria-label="Discovered Conda environment" title="Choose a discovered local Conda environment to populate its Python binary path">${opts}</select>
          <input type="text" class="env-py-input" value="${escapeHtml(role.python_path || "")}" placeholder="/path/to/conda/envs/bp_.../bin/python" aria-label="Python executable path" title="Full path to the Python interpreter for ${escapeHtml(role.label)}" />
        </div>
        ${missingNoticeHtml}
      `;

      const sel = rowCard.querySelector(".env-discovered-sel");
      const pyInp = rowCard.querySelector(".env-py-input");
      const rolePill = rowCard.querySelector(".env-role-status-pill");
      const markRoleUnsaved = () => {
        if (rolePill) {
          rolePill.className = "hig-pill pill-warn env-role-status-pill";
          rolePill.textContent = "Unsaved selection";
        }
      };
      sel.addEventListener("change", () => {
        if (sel.value) {
          pyInp.value = sel.value;
          markRoleUnsaved();
        }
      });
      pyInp.addEventListener("input", markRoleUnsaved);

      const mapLocalBtn = rowCard.querySelector(".btn-map-env");
      mapLocalBtn.addEventListener("click", async () => {
        const pyPath = pyInp.value.trim();
        if (!pyPath) {
          showToast("Provide a Python interpreter path.", true);
          return;
        }
        const selectedOpt = sel.options[sel.selectedIndex];
        const chosenName =
          selectedOpt && normEnvPath(selectedOpt.value) === normEnvPath(pyPath)
            ? (selectedOpt.dataset.name || "")
            : "";
        await runButtonAction(
          mapLocalBtn,
          async () => {
            try {
              const mapRes = await apiPost("/api/environments/map", {
                role_key: roleKey,
                python_path: pyPath,
                env_name: chosenName || null,
              });
              const savedName = (mapRes && mapRes.name) || chosenName || pyPath;
              const miss = (mapRes && Array.isArray(mapRes.missing_packages)) ? mapRes.missing_packages : [];
              if (miss.length > 0) {
                showToast(
                  `Mapped ${role.label} to '${savedName}'. Missing package(s): ${miss.join(", ")} — click Provision to install.`,
                  true
                );
              } else {
                showToast(`Mapped ${role.label} to '${savedName}'.`);
              }
              await refreshEnvsView();
              return true;
            } catch (err) {
              showToast(err.message, true);
              return false;
            }
          },
          { busyLabel: "Saving...", doneLabel: "Saved" }
        );
      });

      const provBtn = rowCard.querySelector(".btn-prov-env");
      provBtn.addEventListener("click", async () => {
        const selectedOpt = sel.options[sel.selectedIndex];
        const candidateEnvName = (selectedOpt && selectedOpt.dataset && selectedOpt.dataset.name) || inferredEnvName || "";
        const protectedBaseEnvs = new Set(["base", "behavior-pipeline", "behavior_pipeline"]);
        const targetEnvName = candidateEnvName && !protectedBaseEnvs.has(candidateEnvName)
          ? candidateEnvName
          : null;
        await runButtonAction(
          provBtn,
          async () => {
            try {
              const payload = targetEnvName
                ? { role_key: roleKey, env_name: targetEnvName }
                : { role_key: roleKey };
              const res = await apiPost("/api/environments/provision", payload);
              showToast(
                targetEnvName
                  ? `Installing / repairing packages in '${targetEnvName}'...`
                  : `Provisioning ${role.label} in background...`
              );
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

      rolesContainer.appendChild(rowCard);
    }

    const dali = info.wsl2_dali || {};
    const daliPill = document.getElementById("dali-status-pill");
    daliPill.className = `hig-pill ${dali.patched ? "pill-done" : "pill-neutral"}`;
    daliPill.textContent = dali.patched ? "WSL2 CPU Reader Active" : "Native GPU Reader";
    document.getElementById("dali-status-detail").textContent =
      `${dali.message || ""}${dali.dali_path ? " · " + dali.dali_path : ""}`;
    syncReportsAndEnvsGates();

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

    if (envScope === "remote") {
      await refreshRemoteEnvProfilesAndScan({ autoScan: false });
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
    const threshold = document.getElementById("triangulate-score-threshold");
    if (!threshold.reportValidity()) return;
    const scoreThreshold = threshold.value === "" ? null : threshold.valueAsNumber;
    const withPlots = document.getElementById("triangulate-with-plots").checked;
    const force = document.getElementById("triangulate-force").checked;

    await runButtonAction(
      "btn-run-triangulate",
      async () => {
        try {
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
          return true;
        } catch (err) {
          showToast(`Triangulation failed to start: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Starting..." }
    );
  });

  document.getElementById("btn-run-static-plots-only").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    await runButtonAction(
      "btn-run-static-plots-only",
      async () => {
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
          return true;
        } catch (err) {
          showToast(err.message, true);
          return false;
        }
      },
      { busyLabel: "Starting..." }
    );
  });

  // Step 8: Export & Diagnostics
  document.getElementById("btn-copy-export-folder").addEventListener("click", async () => {
    await runButtonAction(
      "btn-copy-export-folder",
      async () => {
        await copyPath(document.getElementById("avialsync-export-folder").textContent);
        return true;
      },
      { busyLabel: "Copying...", doneLabel: "Copied", doneMs: 1400 }
    );
  });
  document.getElementById("btn-export-avialsync").addEventListener("click", async () => {
    const configPath = state.activeConfigPath;
    if (!configPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    await runButtonAction(
      "btn-export-avialsync",
      async () => {
        try {
          const result = await apiPost("/api/reports/export-avialsync", { config_path: configPath });
          if (configPath !== state.activeConfigPath) return false;
          const trialCount = new Set(result.trials.map((trial) => trial.trial_dir)).size;
          if (result.exported_count) {
            lastExportedAt = formatActionTimestamp();
            lastExportedConfigPath = configPath;
          }
          showExportReceipt(result.tracking_export_dir, result.exported_count, trialCount);
          showToast(
            result.exported_count
              ? "Results exported for avialsync."
              : "Reconstruct 3D trajectories before exporting."
          );
          await refreshExportStep(result);
          return Boolean(result.exported_count);
        } catch (err) {
          showToast(`Export failed: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Exporting...", doneLabel: "Exported" }
    );
  });

  const runEvaluate = async (btnId) => {
    if (!state.activeConfigPath) return;
    await runButtonAction(
      btnId,
      async () => {
        try {
          const res = await apiPost("/api/pipeline/run", {
            config_path: state.activeConfigPath,
            target_type: "evaluate",
            camera_comparison: true,
            export_errors_csv: true,
          });
          showToast("Generating evaluation error figures...");
          await focusJobInTerminal(res.job);
          return true;
        } catch (err) {
          showToast(err.message, true);
          return false;
        }
      },
      { busyLabel: "Starting..." }
    );
  };
  document.getElementById("btn-run-evaluate").addEventListener("click", () => runEvaluate("btn-run-evaluate"));
  document.getElementById("btn-run-evaluate-populated").addEventListener("click", () => runEvaluate("btn-run-evaluate-populated"));

  document.getElementById("btn-run-ssim").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    await runButtonAction(
      "btn-run-ssim",
      async () => {
        try {
          const res = await apiPost("/api/pipeline/run", {
            config_path: state.activeConfigPath,
            target_type: "ssim-audit",
          });
          showToast("Running SSIM quality audit...");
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

  // System Sheet controls (Local / WSL vs Remote Server / HPC)
  document.querySelectorAll("[data-env-scope]").forEach((btn) => {
    btn.addEventListener("click", () => setEnvScope(btn.dataset.envScope));
  });

  document.getElementById("remote-env-profile-select").addEventListener("change", (ev) => {
    selectedRemoteEnvProfileId = ev.target.value;
    updateEnvHostBadge();
    if (selectedRemoteEnvProfileId) {
      scanRemoteEnvironments();
    }
  });

  document.getElementById("btn-scan-remote-envs").addEventListener("click", scanRemoteEnvironments);

  document.getElementById("btn-remote-env-manage-servers").addEventListener("click", () => {
    document.getElementById("modal-system-envs").classList.add("hidden");
    openComputeProfilesModal();
  });

  document.getElementById("btn-refresh-envs").addEventListener("click", () => {
    if (envScope === "remote") {
      refreshRemoteEnvProfilesAndScan({ autoScan: true });
    } else {
      refreshEnvsView();
    }
  });

  document.getElementById("btn-dali-apply").addEventListener("click", async () => {
    await runButtonAction(
      "btn-dali-apply",
      async () => {
        try {
          await apiPost("/api/environments/dali", { enable: true });
          showToast("Enabled WSL2 DALI CPU video reader patch.");
          await refreshEnvsView();
          return true;
        } catch (err) {
          showToast(`Could not apply DALI patch: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Applying...", doneLabel: "Applied" }
    );
  });

  document.getElementById("btn-dali-revert").addEventListener("click", async () => {
    await runButtonAction(
      "btn-dali-revert",
      async () => {
        try {
          await apiPost("/api/environments/dali", { enable: false });
          showToast("Restored native GPU DALI video reader.");
          await refreshEnvsView();
          return true;
        } catch (err) {
          showToast(`Could not revert DALI patch: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Restoring...", doneLabel: "Restored" }
    );
  });
}
