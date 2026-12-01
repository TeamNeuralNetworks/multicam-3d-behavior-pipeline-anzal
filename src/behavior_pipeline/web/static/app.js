import { initRigWizard, refreshRigWizard } from "./rig_wizard.js";
import { initAnnotator, refreshAnnotator } from "./annotator.js";
import { initHpcCoordinator, refreshHpcCoordinator } from "./hpc_coordinator.js";
import { initReportsAndEnvs, refreshReportsView, refreshEnvsView } from "./reports_envs.js";

export const state = {
  activeConfigPath: null,
  configSnapshot: null,
  pipelineStatus: null,
  profiles: [],
  jobs: [],
  selectedJobId: null,
  lastLogSeq: 0,
  activeView: "view-overview",
};

// -- Shared HTTP Client & UI Utilities ----------------------------------------

export async function apiRequest(path, options = {}) {
  const headers = Object.assign({ "Content-Type": "application/json" }, options.headers || {});
  const resp = await fetch(path, { ...options, headers });
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const errJson = await resp.json();
      if (errJson && errJson.detail) {
        detail = typeof errJson.detail === "string" ? errJson.detail : JSON.stringify(errJson.detail);
      }
    } catch (_e) {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return resp.json();
}

export const apiGet = (path) => apiRequest(path, { method: "GET" });
export const apiPost = (path, body) => apiRequest(path, { method: "POST", body: JSON.stringify(body || {}) });
export const apiPut = (path, body) => apiRequest(path, { method: "PUT", body: JSON.stringify(body || {}) });
export const apiDelete = (path) => apiRequest(path, { method: "DELETE" });

let toastTimer = null;
export function showToast(message, isError = false) {
  const el = document.getElementById("global-toast");
  if (!el) return;
  el.textContent = message;
  el.classList.toggle("toast-error", Boolean(isError));
  el.classList.remove("hidden");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), isError ? 7000 : 4000);
}

export function statusPillClass(status) {
  const s = String(status || "pending").toLowerCase();
  if (s === "done" || s === "completed" || s === "ok" || s === "ready") return "pill-done";
  if (s === "running" || s === "queued" || s === "cancelling") return "pill-running";
  if (s === "failed" || s === "error" || s === "cancelled" || s === "interrupted") return "pill-failed";
  return "pill-neutral";
}

export function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// -- Lightbox & Directory Browser Modals --------------------------------------

export function openLightbox(title, imgUrl, diskPath = "") {
  document.getElementById("lightbox-title").textContent = title || "Diagnostic Figure";
  document.getElementById("lightbox-img").src = imgUrl;
  document.getElementById("lightbox-path").textContent = diskPath || "";
  document.getElementById("modal-lightbox").classList.remove("hidden");
}

let fsSelectCallback = null;
let fsParentPath = null;

export async function openFolderBrowser(initialPath, onSelect) {
  fsSelectCallback = onSelect;
  document.getElementById("modal-fs-browser").classList.remove("hidden");
  await navigateFolderBrowser(initialPath || "");
}

async function navigateFolderBrowser(targetPath) {
  try {
    const q = targetPath ? `?path=${encodeURIComponent(targetPath)}` : "";
    const data = await apiGet(`/api/fs/browse${q}`);
    fsParentPath = data.parent_path;
    document.getElementById("fs-current-input").value = data.current_path;
    document.getElementById("fs-meta-bar").textContent =
      `Videos in folder: ${data.video_count} | config.yml present: ${data.has_config_yml ? "Yes" : "No"}`;

    const rootsBar = document.getElementById("fs-roots-bar");
    rootsBar.innerHTML = "";
    for (const r of data.roots || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-secondary btn-sm";
      btn.textContent = r.label;
      btn.addEventListener("click", () => navigateFolderBrowser(r.path));
      rootsBar.appendChild(btn);
    }

    const listEl = document.getElementById("fs-entries-list");
    listEl.innerHTML = "";
    if (!data.entries || data.entries.length === 0) {
      listEl.innerHTML = `<div class="fs-entry"><span>(No subdirectories or configuration files)</span></div>`;
      return;
    }
    for (const entry of data.entries) {
      const row = document.createElement("div");
      row.className = "fs-entry";
      const tag = entry.kind === "dir"
        ? (entry.has_config_yml ? "[DIR | config.yml]" : "[DIR]")
        : "[FILE]";
      row.innerHTML = `<span>${escapeHtml(entry.name)}</span><span class="badge-subtle">${escapeHtml(tag)}</span>`;
      row.addEventListener("click", () => {
        if (entry.kind === "dir") {
          navigateFolderBrowser(entry.path);
        } else {
          document.getElementById("fs-current-input").value = entry.path;
        }
      });
      listEl.appendChild(row);
    }
  } catch (err) {
    showToast(`Directory browse error: ${err.message}`, true);
  }
}

// -- Terminal Log Dock & Job Tracking -----------------------------------------

export async function focusJobInTerminal(job) {
  if (!job || !job.id) return;
  const existingIdx = state.jobs.findIndex((j) => j.id === job.id);
  if (existingIdx >= 0) {
    state.jobs[existingIdx] = job;
  } else {
    state.jobs.unshift(job);
  }
  state.selectedJobId = job.id;
  state.lastLogSeq = 0;
  document.getElementById("terminal-dock").classList.remove("collapsed");
  document.getElementById("terminal-output").textContent = "";
  renderJobSelector();
  await fetchSelectedJobLogs();
}

function renderJobSelector() {
  const sel = document.getElementById("job-select");
  const prev = state.selectedJobId;
  sel.innerHTML = "";
  if (state.jobs.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No jobs executed in this session";
    sel.appendChild(opt);
    updateActiveJobBadge(null);
    return;
  }
  for (const job of state.jobs) {
    const opt = document.createElement("option");
    opt.value = job.id;
    opt.textContent = `[${job.status.toUpperCase()}] ${job.kind} (${job.id.slice(0, 8)})`;
    sel.appendChild(opt);
  }
  if (prev && state.jobs.some((j) => j.id === prev)) {
    sel.value = prev;
  } else {
    state.selectedJobId = state.jobs[0].id;
    sel.value = state.selectedJobId;
  }
  const activeJob = state.jobs.find((j) => j.id === state.selectedJobId) || null;
  updateActiveJobBadge(activeJob);
}

function updateActiveJobBadge(job) {
  const badge = document.getElementById("active-job-badge");
  const cancelBtn = document.getElementById("btn-cancel-job");
  if (!job) {
    badge.className = "status-pill pill-neutral";
    badge.textContent = "IDLE";
    cancelBtn.disabled = true;
    return;
  }
  badge.className = `status-pill ${statusPillClass(job.status)}`;
  badge.textContent = job.status.toUpperCase();
  cancelBtn.disabled = !["running", "queued", "cancelling"].includes(job.status);
}

function appendTerminalLine(line) {
  const pre = document.getElementById("terminal-output");
  if (pre.textContent.startsWith("Ready. Subprocess standard output")) {
    pre.textContent = "";
  }
  pre.textContent += (pre.textContent ? "\n" : "") + line;
  if (document.getElementById("log-autoscroll").checked) {
    pre.scrollTop = pre.scrollHeight;
  }
}

async function fetchSelectedJobLogs() {
  if (!state.selectedJobId) return;
  try {
    const data = await apiGet(`/api/jobs/${encodeURIComponent(state.selectedJobId)}/logs?after_seq=${state.lastLogSeq}`);
    if (data.job) {
      const idx = state.jobs.findIndex((j) => j.id === data.job.id);
      if (idx >= 0) state.jobs[idx] = data.job;
      updateActiveJobBadge(data.job);
    }
    for (const item of data.logs || []) {
      if (item.seq > state.lastLogSeq) {
        state.lastLogSeq = item.seq;
        appendTerminalLine(item.line);
      }
    }
  } catch (_e) {
    // ignore transient log fetch errors
  }
}

// -- WebSocket Event Connection -----------------------------------------------

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}/ws/events`;
  const pill = document.getElementById("ws-pill");
  const ws = new WebSocket(wsUrl);

  ws.addEventListener("open", () => {
    pill.className = "status-pill pill-done";
    pill.textContent = "WS: Connected";
  });

  ws.addEventListener("message", (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "job_update" && msg.job) {
        const idx = state.jobs.findIndex((j) => j.id === msg.job.id);
        if (idx >= 0) state.jobs[idx] = msg.job;
        else state.jobs.unshift(msg.job);
        if (!state.selectedJobId) state.selectedJobId = msg.job.id;
        renderJobSelector();
        if (["completed", "failed", "cancelled"].includes(msg.job.status)) {
          refreshOverview();
        }
      } else if (msg.type === "job_log") {
        if (msg.job_id === state.selectedJobId && msg.seq > state.lastLogSeq) {
          state.lastLogSeq = msg.seq;
          appendTerminalLine(msg.line);
        }
      } else if (msg.type === "step_state") {
        refreshOverview();
      } else if (msg.type === "backlog_update" && state.activeView === "view-hpc") {
        refreshHpcCoordinator();
      }
    } catch (_err) {
      // ignore malformed ws message
    }
  });

  ws.addEventListener("close", () => {
    pill.className = "status-pill pill-pending";
    pill.textContent = "WS: Reconnecting";
    setTimeout(connectWebSocket, 2500);
  });
}

// -- Workspace Loading & Overview View ----------------------------------------

export async function reloadWorkspace() {
  try {
    const projResp = await apiGet("/api/projects");
    const sel = document.getElementById("project-select");
    sel.innerHTML = "";
    const projects = projResp.projects || [];
    if (projects.length === 0 && !projResp.active_config) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No workspace loaded";
      sel.appendChild(opt);
      document.getElementById("sidebar-config-path").textContent = "None loaded";
      return;
    }
    for (const p of projects) {
      const opt = document.createElement("option");
      opt.value = p.config_path;
      opt.textContent = `${p.name} (${p.config_path})`;
      sel.appendChild(opt);
    }
    state.activeConfigPath = projResp.active_config || (projects[0] && projects[0].config_path) || null;
    if (state.activeConfigPath) {
      sel.value = state.activeConfigPath;
      document.getElementById("sidebar-config-path").textContent = state.activeConfigPath;
      const snap = await apiGet(`/api/config?config_path=${encodeURIComponent(state.activeConfigPath)}`);
      state.configSnapshot = snap;
      populateHeaderRunControls(snap);
    }

    const profResp = await apiGet("/api/compute/profiles");
    state.profiles = profResp.profiles || [];
    populateRunnerProfiles();

    const jobsResp = await apiGet("/api/jobs?limit=25");
    state.jobs = jobsResp.jobs || [];
    renderJobSelector();

    await refreshActiveView();
  } catch (err) {
    showToast(err.message, true);
  }
}

function populateHeaderRunControls(snap) {
  const cfg = (snap && snap.config) || {};
  const paths = cfg.paths || {};
  const runSel = document.getElementById("active-run-select");
  runSel.innerHTML = "";
  const roots = paths.analysis_roots || {};
  const keys = Object.keys(roots);
  if (keys.length > 0) {
    for (const k of keys) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = `${k} (${roots[k]})`;
      runSel.appendChild(opt);
    }
    if (paths.active_analysis_root && roots[paths.active_analysis_root]) {
      runSel.value = paths.active_analysis_root;
    }
    runSel.disabled = false;
  } else {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = (snap.resolved_paths && snap.resolved_paths.analysis_root) || "Single root";
    runSel.appendChild(opt);
    runSel.disabled = true;
  }

  const baseTag = String(paths.active_model_tag || "default").replace(/_(mv|sv)$/, "");
  document.getElementById("header-model-tag").value = baseTag;
  const mv = Boolean((cfg.lightning_pose || {}).multiview);
  document.getElementById("header-view-mode").value = mv ? "multiview" : "singleview";
}

function populateRunnerProfiles() {
  const sel = document.getElementById("runner-profile-select");
  if (!sel) return;
  sel.innerHTML = "";
  for (const p of state.profiles) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${p.name} [${p.kind.toUpperCase()}]`;
    sel.appendChild(opt);
  }
}

export async function refreshOverview() {
  if (!state.activeConfigPath) return;
  try {
    const status = await apiGet(`/api/pipeline/status?config_path=${encodeURIComponent(state.activeConfigPath)}`);
    state.pipelineStatus = status;

    const total = status.configured_trials || 0;
    const ready = status.pose3d_ready_trials || 0;
    const pct = total > 0 ? Math.round((ready / total) * 100) : 0;
    document.getElementById("readiness-fraction").textContent = `${ready} / ${total} Trials`;
    document.getElementById("readiness-bar").style.width = `${pct}%`;
    document.getElementById("readiness-subtext").textContent = `Active Tag: ${status.model_tag} (${pct}% pose-3d complete)`;

    renderPhasesGrid(status.phases || {});
    renderTrialsMatrix(status.trials || []);
  } catch (err) {
    showToast(`Failed to load pipeline status: ${err.message}`, true);
  }
}

function collectRunnerOptions() {
  const slots = Array.from(document.querySelectorAll(".runner-slot:checked")).map((cb) => Number(cb.value));
  const trainN = document.getElementById("runner-train-n").value;
  const maxEpochs = document.getElementById("runner-max-epochs").value;
  const scoreThresh = document.getElementById("runner-score-threshold").value;
  return {
    config_path: state.activeConfigPath,
    profile_id: document.getElementById("runner-profile-select").value || "local",
    force: document.getElementById("runner-force").checked,
    static_only: document.getElementById("runner-static-only").checked,
    slots: slots.length > 0 ? slots : null,
    train_n: trainN ? Number(trainN) : null,
    max_epochs: maxEpochs ? Number(maxEpochs) : null,
    score_threshold: scoreThresh !== "" ? Number(scoreThresh) : null,
  };
}

async function launchStepOrPhase(targetType, targetName) {
  if (!state.activeConfigPath) {
    showToast("Open or initialize a workspace config.yml first.", true);
    return;
  }
  try {
    const payload = {
      ...collectRunnerOptions(),
      target_type: targetType,
      target_name: targetName,
    };
    const res = await apiPost("/api/pipeline/run", payload);
    showToast(`Started ${targetType} '${targetName}' (Job ${res.job.id.slice(0, 8)}).`);
    await focusJobInTerminal(res.job);
  } catch (err) {
    showToast(`Launch error: ${err.message}`, true);
  }
}

function renderPhasesGrid(phases) {
  const container = document.getElementById("phases-container");
  container.innerHTML = "";
  const phaseTitles = {
    local: "Phase 1: Local Preparation",
    hpc: "Phase 2: Model Training & Inference (HPC)",
    "3d": "Phase 3: 3D Calibration & Reconstruction",
  };

  for (const [phaseKey, steps] of Object.entries(phases)) {
    const col = document.createElement("div");
    col.className = "phase-column";

    const header = document.createElement("div");
    header.className = "phase-header";
    header.innerHTML = `<span class="phase-title">${escapeHtml(phaseTitles[phaseKey] || phaseKey)}</span>`;
    const runPhaseBtn = document.createElement("button");
    runPhaseBtn.type = "button";
    runPhaseBtn.className = "btn btn-primary btn-sm";
    runPhaseBtn.textContent = `Run ${phaseKey.toUpperCase()}`;
    runPhaseBtn.addEventListener("click", () => launchStepOrPhase("phase", phaseKey));
    header.appendChild(runPhaseBtn);
    col.appendChild(header);

    for (const s of steps) {
      const card = document.createElement("div");
      card.className = "step-card";
      const badges = [];
      if (s.tag_scoped) badges.push(`<span class="badge-subtle">TAG</span>`);
      if (s.repeatable) badges.push(`<span class="badge-subtle">SLOTS</span>`);
      if (s.interactive) badges.push(`<span class="badge-subtle">LEGACY-GUI</span>`);
      const tsLabel = s.ts ? s.ts.slice(0, 19).replace("T", " ") : "";

      const infoDiv = document.createElement("div");
      infoDiv.innerHTML = `
        <div class="step-name">${escapeHtml(s.step)}</div>
        <div class="step-meta">${badges.join(" ")} <span>${escapeHtml(tsLabel)}</span></div>
      `;

      const actionsDiv = document.createElement("div");
      actionsDiv.className = "step-actions";
      actionsDiv.innerHTML = `<span class="status-pill ${statusPillClass(s.status)}">${escapeHtml(s.status)}</span>`;

      const runBtn = document.createElement("button");
      runBtn.type = "button";
      runBtn.className = "btn btn-secondary btn-sm";
      runBtn.textContent = s.interactive ? "Open Annotator" : "Run";
      runBtn.addEventListener("click", () => {
        if (s.interactive) {
          switchView("view-annotator");
        } else {
          launchStepOrPhase("step", s.step);
        }
      });
      actionsDiv.appendChild(runBtn);

      card.appendChild(infoDiv);
      card.appendChild(actionsDiv);
      col.appendChild(card);
    }
    container.appendChild(col);
  }
}

function renderTrialsMatrix(trials) {
  const tbody = document.querySelector("#trials-matrix-table tbody");
  tbody.innerHTML = "";
  if (!trials || trials.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" class="muted-note">No converted trial directories discovered under analysis_root. Run Ingestion or Adopt in Rig Setup.</td></tr>`;
    return;
  }

  const badge = (ok, yesText = "DONE", noText = "PENDING") =>
    `<span class="status-pill ${ok ? "pill-done" : "pill-neutral"}">${ok ? yesText : noText}</span>`;

  for (const t of trials) {
    const m = t.matrix || {};
    const pfClass = m.preflight === "failed" ? "pill-failed" : (m.preflight === "ready" ? "pill-done" : "pill-neutral");
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>
        <input type="checkbox" class="trial-scope-cb" data-rel="${escapeHtml(t.relative_path)}"
          ${t.selected ? "checked" : ""} ${t.preflight_failed ? "disabled" : ""} />
      </td>
      <td><strong>${escapeHtml(t.name)}</strong></td>
      <td class="mono-path">${escapeHtml(t.relative_path)}</td>
      <td>${badge(m.mp4, `${(t.mp4_files || []).length} MP4`, "NONE")}</td>
      <td><span class="status-pill ${pfClass}">${escapeHtml(String(m.preflight || "").toUpperCase())}</span></td>
      <td>${badge(m.predictions)}</td>
      <td>${badge(m.eks)}</td>
      <td>${badge(m.pose_2d)}</td>
      <td>${badge(m.pose_3d)}</td>
    `;
    tbody.appendChild(tr);
  }
}

// -- Navigation & Telemetry Polling -------------------------------------------

export async function switchView(viewId) {
  state.activeView = viewId;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewId);
  });
  document.querySelectorAll(".view-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === viewId);
  });
  await refreshActiveView();
}

async function refreshActiveView() {
  if (state.activeView === "view-overview") await refreshOverview();
  else if (state.activeView === "view-rig") await refreshRigWizard();
  else if (state.activeView === "view-annotator") await refreshAnnotator();
  else if (state.activeView === "view-hpc") await refreshHpcCoordinator();
  else if (state.activeView === "view-reports") await refreshReportsView();
  else if (state.activeView === "view-envs") await refreshEnvsView();
}

async function pollGpuTelemetry() {
  const pill = document.getElementById("gpu-pill");
  try {
    const data = await apiGet("/api/telemetry/gpus");
    if (data.available && data.gpus && data.gpus.length > 0) {
      const g = data.gpus[0];
      pill.className = "status-pill pill-done";
      pill.textContent = `GPU ${g.index}: ${g.memory_used_mib}/${g.memory_total_mib} MiB (${g.utilization_pct}%)`;
    } else {
      pill.className = "status-pill pill-neutral";
      pill.textContent = "GPU: None / CPU Mode";
    }
  } catch (_e) {
    pill.className = "status-pill pill-neutral";
    pill.textContent = "GPU: Offline";
  }
}

// -- Bootstrap ----------------------------------------------------------------

window.addEventListener("DOMContentLoaded", async () => {
  initRigWizard();
  initAnnotator();
  initHpcCoordinator();
  initReportsAndEnvs();

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById(btn.dataset.closeModal).classList.add("hidden");
    });
  });

  document.getElementById("btn-open-project-modal").addEventListener("click", () => {
    document.getElementById("modal-config-path").value = state.activeConfigPath || "";
    document.getElementById("modal-project").classList.remove("hidden");
  });

  document.getElementById("btn-browse-for-project").addEventListener("click", () => {
    openFolderBrowser(document.getElementById("modal-config-path").value, (chosen) => {
      document.getElementById("modal-config-path").value = chosen;
    });
  });

  document.getElementById("btn-confirm-open-project").addEventListener("click", async () => {
    const cfgPath = document.getElementById("modal-config-path").value.trim();
    if (!cfgPath) {
      showToast("Provide a workspace directory or config.yml path.", true);
      return;
    }
    try {
      await apiPost("/api/projects/open", {
        config_path: cfgPath,
        name: document.getElementById("modal-project-name").value.trim() || null,
        create_if_missing: document.getElementById("modal-create-missing").checked,
      });
      document.getElementById("modal-project").classList.add("hidden");
      showToast("Workspace configuration loaded.");
      await reloadWorkspace();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("project-select").addEventListener("change", async (ev) => {
    if (!ev.target.value) return;
    try {
      await apiPost("/api/projects/open", { config_path: ev.target.value, create_if_missing: false });
      await reloadWorkspace();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-apply-run-context").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const runSel = document.getElementById("active-run-select");
      await apiPost("/api/config/active-run", {
        config_path: state.activeConfigPath,
        active_analysis_root: !runSel.disabled && runSel.value ? runSel.value : null,
        active_model_tag: document.getElementById("header-model-tag").value.trim() || "default",
        multiview: document.getElementById("header-view-mode").value === "multiview",
      });
      showToast("Updated active run and model tag.");
      await reloadWorkspace();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-refresh-overview").addEventListener("click", refreshOverview);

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
          ? "Trial scope cleared (all valid trials active)."
          : `Pinned ${selected.length} selected trial(s) in paths.selected_trials.`
      );
      await refreshOverview();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Filesystem modal controls
  document.getElementById("btn-fs-go").addEventListener("click", () => {
    navigateFolderBrowser(document.getElementById("fs-current-input").value.trim());
  });
  document.getElementById("btn-fs-up").addEventListener("click", () => {
    if (fsParentPath) navigateFolderBrowser(fsParentPath);
  });
  document.getElementById("btn-fs-select-current").addEventListener("click", () => {
    const val = document.getElementById("fs-current-input").value.trim();
    document.getElementById("modal-fs-browser").classList.add("hidden");
    if (fsSelectCallback && val) fsSelectCallback(val);
  });

  // Terminal dock controls
  document.getElementById("job-select").addEventListener("change", async (ev) => {
    state.selectedJobId = ev.target.value || null;
    state.lastLogSeq = 0;
    document.getElementById("terminal-output").textContent = "";
    const activeJob = state.jobs.find((j) => j.id === state.selectedJobId) || null;
    updateActiveJobBadge(activeJob);
    await fetchSelectedJobLogs();
  });

  document.getElementById("btn-cancel-job").addEventListener("click", async () => {
    if (!state.selectedJobId) return;
    try {
      const res = await apiPost(`/api/jobs/${encodeURIComponent(state.selectedJobId)}/cancel`, {});
      showToast(`Cancellation requested for job ${res.job.id.slice(0, 8)}.`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-clear-log").addEventListener("click", () => {
    document.getElementById("terminal-output").textContent = "";
  });

  document.getElementById("btn-toggle-dock").addEventListener("click", (ev) => {
    const dock = document.getElementById("terminal-dock");
    dock.classList.toggle("collapsed");
    ev.target.textContent = dock.classList.contains("collapsed") ? "Expand" : "Collapse";
  });

  connectWebSocket();
  await reloadWorkspace();
  await pollGpuTelemetry();
  setInterval(pollGpuTelemetry, 15000);
});
