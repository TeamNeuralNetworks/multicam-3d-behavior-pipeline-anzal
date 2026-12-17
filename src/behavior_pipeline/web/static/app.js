import {
  initRigWizard,
  refreshSetupStep,
  refreshIngestStep,
  refreshCalibrateStep,
  setIngestMode,
} from "./rig_wizard.js";
import { initAnnotator, refreshAnnotator, saveCurrentFrameAnnotations } from "./annotator.js";
import {
  initHpcCoordinator,
  refreshTrainStep,
  refreshTrackStep,
  refreshComputeProfilesModal,
  updateBacklogRun,
  updateRemoteSession,
} from "./hpc_coordinator.js";
import {
  initReportsAndEnvs,
  refreshTriangulateStep,
  refreshExportStep,
  refreshEnvsView,
} from "./reports_envs.js";

export const STEP_ORDER = [
  { id: "step-setup", num: 1, title: "Rig" },
  { id: "step-ingest", num: 2, title: "Ingest" },
  { id: "step-label", num: 3, title: "Label" },
  { id: "step-train", num: 4, title: "Train" },
  { id: "step-track", num: 5, title: "Track" },
  { id: "step-calibrate", num: 6, title: "Calibrate" },
  { id: "step-triangulate", num: 7, title: "Triangulate" },
  { id: "step-export", num: 8, title: "Export" },
];

const CHECKMARK_SVG = `<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"></polyline></svg>`;

const WORKFLOW_STEPS = {
  track: ["step-ingest", "step-track", "step-triangulate", "step-export"],
  train: ["step-setup", "step-ingest", "step-label", "step-train"],
  convert: ["step-ingest"],
};

export const state = {
  activeConfigPath: null,
  configSnapshot: null,
  pipelineStatus: null,
  reportsSummary: null,
  profiles: [],
  jobs: [],
  selectedJobId: null,
  lastLogSeq: 0,
  latestLogLine: "",
  activeView: "step-workflow",
  workflow: null,
  wideStudio: {
    crop: false,
    label: false,
  },
};

// -- Shared HTTP Client & Formatting Helpers ----------------------------------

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

export async function getWorkspaceConfig(configPath = state.activeConfigPath) {
  return apiGet(`/api/config?config_path=${encodeURIComponent(configPath)}`);
}

export async function waitForJob(job) {
  while (["running", "queued", "cancelling"].includes(job.status)) {
    await new Promise((resolve) => setTimeout(resolve, 750));
    ({ job } = await apiGet(`/api/jobs/${encodeURIComponent(job.id)}`));
  }
  return job;
}

export function selectedTrials(status = state.pipelineStatus) {
  return (status?.trials || []).filter((trial) => trial.selected && !trial.preflight_failed);
}

export function activeWorkspaceJob() {
  return state.jobs.find((job) =>
    (job.config_path || null) === state.activeConfigPath &&
    ["running", "queued", "cancelling"].includes(job.status));
}

const gateSyncHandlers = new Set();

export function registerGateSync(handler) {
  if (typeof handler === "function") {
    gateSyncHandlers.add(handler);
  }
}

export function syncAllPrerequisiteGates() {
  for (const fn of gateSyncHandlers) {
    try {
      fn();
    } catch (_err) {
      // ignore transient DOM mount timing
    }
  }
}

export function setButtonGate(btnOrId, enabled, disabledReason = "") {
  const btn = typeof btnOrId === "string" ? document.getElementById(btnOrId) : btnOrId;
  if (!btn) return;
  if (btn.dataset.defaultTitle === undefined) {
    btn.dataset.defaultTitle = btn.getAttribute("title") || "";
  }
  const allow = Boolean(enabled);
  const reason = allow ? "" : String(disabledReason || "");
  btn.dataset.gateDisabled = allow ? "false" : "true";
  btn.dataset.gateReason = reason;
  if (btn.dataset.actionBusy !== "true") {
    btn.disabled = !allow;
  }
  if (allow) {
    btn.title = btn.dataset.defaultTitle || "";
  } else if (reason) {
    btn.title = reason.startsWith("Unavailable:") ? reason : `Unavailable: ${reason}`;
  } else {
    btn.title = btn.dataset.defaultTitle || "";
  }
}

let toastTimer = null;
export function showToast(message, isError = false) {
  const el = document.getElementById("global-toast");
  if (!el) return;
  const errFlag = Boolean(isError);
  const lower = String(message || "").toLowerCase();
  const isInProgress =
    !errFlag &&
    (lower.endsWith("...") ||
      lower.startsWith("started ") ||
      lower.startsWith("starting ") ||
      lower.startsWith("running ") ||
      lower.startsWith("rebuilding ") ||
      lower.startsWith("verifying ") ||
      lower.startsWith("importing ") ||
      lower.startsWith("extracting ") ||
      lower.startsWith("sampling ") ||
      lower.startsWith("provisioning ") ||
      lower.startsWith("stopping "));
  el.textContent = message;
  el.classList.toggle("toast-error", errFlag);
  el.classList.toggle("toast-info", isInProgress);
  el.title = "Click to dismiss notification";
  el.classList.remove("hidden");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), errFlag ? 7000 : 4200);
}

export function formatActionTimestamp(date = new Date()) {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function setInlineSaveBadge(badgeOrId, mode, customText = null) {
  const el = typeof badgeOrId === "string" ? document.getElementById(badgeOrId) : badgeOrId;
  if (!el) return;
  if (mode === "hidden") {
    el.classList.add("hidden");
    return;
  }
  el.classList.remove("hidden");
  if (mode === "dirty") {
    el.className = "hig-pill pill-pending";
    el.textContent = customText || "Unsaved changes";
  } else if (mode === "saving") {
    el.className = "hig-pill pill-running";
    el.textContent = customText || "Saving...";
  } else if (mode === "saved") {
    el.className = "hig-pill pill-done";
    el.textContent = customText || "Saved";
  } else {
    el.className = "hig-pill pill-neutral";
    el.textContent = customText || "Not saved yet";
  }
}

const buttonFeedbackTimers = new WeakMap();

export async function runButtonAction(
  btnOrId,
  actionFn,
  {
    busyLabel = "Working...",
    doneLabel = null,
    doneMs = 1800,
    badgeId = null,
    savingBadgeText = "Saving...",
    savedBadgeText = "Saved",
    revertBadgeOnError = "dirty",
  } = {}
) {
  const btn = typeof btnOrId === "string" ? document.getElementById(btnOrId) : btnOrId;
  if (!btn) return actionFn();
  if (btn.dataset.actionBusy === "true") return false;

  const priorTimer = buttonFeedbackTimers.get(btn);
  if (priorTimer) {
    clearTimeout(priorTimer);
    buttonFeedbackTimers.delete(btn);
  }
  btn.classList.remove("btn-confirmed");

  const restingLabel = btn.dataset.restingLabel || btn.textContent;
  btn.dataset.restingLabel = restingLabel;
  btn.dataset.actionBusy = "true";
  btn.disabled = true;
  btn.classList.add("is-busy");
  if (busyLabel) btn.textContent = busyLabel;
  if (badgeId) setInlineSaveBadge(badgeId, "saving", savingBadgeText);

  let succeeded = false;
  try {
    const result = await actionFn();
    succeeded = result !== false;
    return result;
  } catch (err) {
    succeeded = false;
    throw err;
  } finally {
    delete btn.dataset.actionBusy;
    btn.classList.remove("is-busy");
    syncAllPrerequisiteGates();
    btn.disabled = btn.dataset.gateDisabled === "true";

    if (succeeded) {
      if (badgeId) setInlineSaveBadge(badgeId, "saved", savedBadgeText);
      if (doneLabel) {
        // If actionFn changed the button label dynamically (e.g. Calibrate -> Recalibrate), capture it
        const postActionLabel =
          btn.textContent && btn.textContent !== busyLabel ? btn.textContent : restingLabel;
        btn.dataset.restingLabel = postActionLabel;
        btn.textContent = doneLabel;
        btn.classList.add("btn-confirmed");
        const timer = setTimeout(() => {
          btn.classList.remove("btn-confirmed");
          if (btn.textContent === doneLabel) {
            btn.textContent = btn.dataset.restingLabel || postActionLabel;
          }
          delete btn.dataset.restingLabel;
          buttonFeedbackTimers.delete(btn);
        }, doneMs);
        buttonFeedbackTimers.set(btn, timer);
      } else {
        if (btn.textContent === busyLabel) {
          btn.textContent = restingLabel;
        }
        delete btn.dataset.restingLabel;
      }
    } else {
      if (badgeId && revertBadgeOnError) {
        setInlineSaveBadge(badgeId, revertBadgeOnError);
      }
      if (btn.textContent === busyLabel) {
        btn.textContent = restingLabel;
      }
      delete btn.dataset.restingLabel;
    }
  }
}

export async function copyPath(path) {
  if (!path) return;
  try {
    await navigator.clipboard.writeText(path);
    showToast("Copied folder path.");
  } catch {
    showToast("Select and copy the folder path shown on screen.", true);
  }
}

export function statusPillClass(status) {
  const s = String(status || "pending").toLowerCase();
  if (s === "done" || s === "completed" || s === "ok" || s === "ready" || s === "calibrated" || s === "verified") {
    return "pill-done";
  }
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

export function setWideStudio(reasonKey, enabled) {
  state.wideStudio[reasonKey] = Boolean(enabled);
  updateViewportWidth();
}

function updateViewportWidth() {
  const container = document.getElementById("step-viewport-container");
  if (!container) return;
  const shouldExpand =
    (state.activeView === "step-label" && state.wideStudio.label) ||
    (state.activeView === "step-setup" && state.wideStudio.crop);
  container.classList.toggle("wide-studio", shouldExpand);
}

export function renderStepFooter(prevView, prevLabel, nextView, nextLabel) {
  const left = prevView
    ? `<button type="button" class="step-nav-link" data-goto-step="${escapeHtml(prevView)}" title="Return to ${escapeHtml(prevLabel)}">
         <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 18 9 12 15 6"></polyline></svg>
         <span>Previous: ${escapeHtml(prevLabel)}</span>
       </button>`
    : `<span></span>`;

  const right = nextView
    ? `<button type="button" class="step-nav-link" data-goto-step="${escapeHtml(nextView)}" title="Proceed to ${escapeHtml(nextLabel)}">
         <span>Continue to ${escapeHtml(nextLabel)}</span>
         <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"></polyline></svg>
       </button>`
    : `<span></span>`;

  return `<div class="step-footer-nav">${left}${right}</div>`;
}

export function getStepStatus(stepName) {
  const phases = (state.pipelineStatus && state.pipelineStatus.phases) || {};
  for (const list of Object.values(phases)) {
    for (const item of list || []) {
      if (item.step === stepName) {
        return String(item.status || "pending").toLowerCase();
      }
    }
  }
  return "pending";
}

function humanizeJobKind(kind) {
  const k = String(kind || "");
  if (k === "ingest") return "Importing & Verifying Videos";
  if (k === "ingest_calibration") return "Importing Calibration Videos";
  if (k === "hpc:backlog") return "Running HPC Batch Loop";
  if (k.startsWith("env:provision:")) return `Provisioning ${k.split(":")[2] || "Environment"}`;
  if (k.includes("predict+eks+eks2anipose")) return "Running Prediction & Smoothing";
  if (k.includes("triangulate+visualize-3d")) return "Reconstructing 3D Trajectories";
  if (k.includes("adopt+preflight")) return "Adopting & Verifying Videos";
  if (k.includes("build-lp")) return "Preparing Training Dataset";
  if (k.includes("extract-outliers")) return "Extracting Outlier Frames";
  if (k.includes("train")) return "Training Pose Model";
  if (k.includes("predict")) return "Running 2D Pose Prediction";
  if (k.includes("eks2anipose")) return "Formatting 2D Trajectories";
  if (k.includes("eks")) return "Smoothing Trajectories (EKS)";
  if (k.includes("calibrate")) return "Calibrating Camera Array";
  if (k.includes("triangulate")) return "Reconstructing 3D Coordinates";
  if (k.includes("visualize-3d")) return "Generating 3D Static Plots";
  if (k.includes("evaluate")) return "Generating Evaluation Plots";
  if (k.includes("ssim-audit")) return "Running SSIM Quality Audit";
  if (k.includes("label-videos")) return "Rendering Labeled Videos";
  return `Running ${k.replace(/^(remote:|sequence:|step:|phase:)+/, "")}`;
}

function mapRunningJobToStepId(job) {
  if (!job) return null;
  const k = String(job.kind || "");
  if (k === "ingest" || k.includes("adopt") || k.includes("preflight")) return "step-ingest";
  if (k.includes("build-lp") || k.includes("extract-outliers") || k.includes("dlc-setup")) return "step-label";
  if (k.includes("train")) return "step-train";
  if (k.includes("predict") || k.includes("eks") || k.includes("label-videos") || k === "hpc:backlog") return "step-track";
  if (k.includes("calibrate") || k === "ingest_calibration") return "step-calibrate";
  if (k.includes("triangulate") || k.includes("visualize-3d")) return "step-triangulate";
  if (k.includes("evaluate") || k.includes("ssim-audit")) return "step-export";
  return null;
}

// -- Top 8-Step Stepper & Progress Bar ----------------------------------------

export function updateStepperAndProgress() {
  const snap = state.configSnapshot;
  const cfg = (snap && snap.config) || {};
  const status = state.pipelineStatus || {};
  const trials = selectedTrials(status);
  const camsCount = status.cameras_count ?? (Array.isArray(cfg.cameras) ? cfg.cameras.length : 0);
  const bpsCount = status.bodyparts_count ?? (Array.isArray(cfg.bodyparts) ? cfg.bodyparts.length : 0);

  const runningJob = activeWorkspaceJob();
  const runningStepId = mapRunningJobToStepId(runningJob);

  const readyTrials = trials.filter((t) => t.matrix?.preflight === "ready").length;
  const pose2dCount = trials.filter((t) => t.matrix?.pose_2d).length;
  const pose2dAnyCount = trials.filter((t) => t.matrix?.pose_2d || t.matrix?.pose_2d_partial).length;
  const pose3dCount = status.pose3d_ready_trials || 0;
  const report = state.reportsSummary;
  const exportedCount = report && report.model_tag === status.model_tag && report.analysis_root === status.analysis_root
    ? (report.exported_csvs || []).filter((path) => path.endsWith(`__${status.model_tag}__pose3d.csv`)).length
    : status.exported_csvs_count || 0;

  const completionMap = {
    "step-setup": Boolean(state.activeConfigPath) && camsCount >= 1 && bpsCount >= 1,
    "step-ingest": getStepStatus("preflight") === "done" && trials.length > 0 && readyTrials === trials.length,
    "step-label": getStepStatus("build-lp") === "done",
    "step-train": getStepStatus("train") === "done" && Boolean(status.has_trained_model),
    "step-track": trials.length > 0 && pose2dCount === trials.length,
    "step-calibrate": Boolean(status.calibrated),
    "step-triangulate": trials.length > 0 && pose3dCount === trials.length,
    "step-export": trials.length > 0 && exportedCount === trials.length && pose3dCount === trials.length,
  };

  const partialMap = {
    "step-ingest": !completionMap["step-ingest"] && readyTrials >= 1,
    "step-label": !completionMap["step-label"] && (status.annotation_sessions_count || 0) > 0,
    "step-train": !completionMap["step-train"] && Boolean(status.has_trained_model),
    "step-track": !completionMap["step-track"] && pose2dAnyCount > 0,
    "step-triangulate": !completionMap["step-triangulate"] && pose3dCount > 0,
    "step-export": !completionMap["step-export"] && exportedCount > 0,
  };

  for (const step of STEP_ORDER) {
    const isComplete = Boolean(completionMap[step.id]);
    const isRunning = runningStepId === step.id;
    const isPartial = Boolean(partialMap[step.id]);
    const btn = document.querySelector(`.step-tab[data-view="${step.id}"]`);
    const badge = document.querySelector(`[data-badge-for="${step.id}"]`);
    if (!btn || !badge) continue;

    btn.classList.toggle("active", state.activeView === step.id);
    if (state.activeView === step.id) btn.setAttribute("aria-current", "step");
    else btn.removeAttribute("aria-current");
    btn.classList.toggle("is-complete", isComplete && !isRunning);
    btn.classList.toggle("is-running", isRunning);
    btn.classList.toggle("is-partial", isPartial && !isRunning);

    if (isRunning) {
      badge.innerHTML = "";
    } else if (isComplete) {
      badge.innerHTML = CHECKMARK_SVG;
    } else {
      badge.textContent = String(step.num);
    }
  }

  updateWorkflowProgress(completionMap, runningStepId);
  updateRunContext();
  syncAllPrerequisiteGates();
}

function updateWorkflowProgress(completed, runningStep) {
  const steps = WORKFLOW_STEPS[state.workflow] || [];
  const onStart = state.activeView === "step-workflow";
  const start = document.getElementById("btn-workflows");
  start.classList.toggle("active", onStart);
  if (onStart) start.setAttribute("aria-current", "page");
  else start.removeAttribute("aria-current");
  const nav = document.getElementById("workflow-steps");
  const bar = document.getElementById("stepper-progressbar");
  const label = document.getElementById("stepper-progress-label");
  const showProgress = !onStart && steps.length > 0;
  nav.classList.toggle("hidden", !showProgress);
  bar.classList.toggle("hidden", !showProgress);
  label.textContent = "";
  if (!showProgress) return;

  const conversion = state.workflow === "convert";
  if (conversion) {
    const result = latestIngestJob({ conversionOnly: true })?.summary.ingest_result;
    completed = { "step-ingest": runningStep !== "step-ingest" && result?.conversion === "saved" && result.audit === "saved" };
  }
  const count = steps.filter((step) => completed[step]).length;
  const fill = document.getElementById("stepper-progress-fill");
  label.textContent = `${count} of ${steps.length} complete`;
  bar.setAttribute("aria-valuemax", String(steps.length));
  bar.setAttribute("aria-valuenow", String(count));
  fill.style.width = `${100 * count / steps.length}%`;
  fill.classList.toggle("all-complete", count === steps.length);

  const buttons = steps.map((step) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-secondary btn-sm workflow-step";
    btn.dataset.gotoStep = step;
    btn.textContent = conversion ? "Convert videos" : STEP_ORDER.find(({ id }) => id === step).title;
    const status = step === runningStep ? "Running" : completed[step] ? "Complete" : "";
    if (status) btn.setAttribute("aria-label", `${btn.textContent}, ${status}`);
    if (status === "Complete") btn.classList.add("workflow-step-complete");
    if (step === state.activeView) btn.setAttribute("aria-current", "step");
    return btn;
  });
  const existing = [...nav.children];
  if (existing.length !== buttons.length || buttons.some((btn, index) => !btn.isEqualNode(existing[index]))) {
    nav.replaceChildren(...buttons);
  }
}

function updateRunContext() {
  const status = state.pipelineStatus;
  const paths = state.configSnapshot?.config?.paths || {};
  const canTrack = Boolean(status?.has_trained_model && selectedTrials(status).length);
  document.getElementById("btn-continue-tracking").hidden = !canTrack;
  const show = Boolean(state.activeConfigPath && !["step-workflow", "step-setup"].includes(state.activeView) &&
    state.workflow !== "convert");
  document.getElementById("workspace-run-context").classList.toggle("hidden", !show);
  if (!show) return;

  const dataset = document.getElementById("context-dataset");
  const root = status?.analysis_root || state.configSnapshot?.resolved_paths?.analysis_root || "";
  dataset.textContent = paths.active_analysis_root || root.split(/[/\\]/).filter(Boolean).at(-1) || "Workspace folder";
  dataset.title = root;
  document.getElementById("context-model").textContent = status?.model_tag || paths.active_model_tag || "default";
  const count = status?.configured_trials;
  document.getElementById("context-trials").textContent = count == null ? "" : `${count} selected trial${count === 1 ? "" : "s"}`;
  document.getElementById("btn-review-selected-trials").classList.toggle("hidden", state.activeView === "step-ingest");
}

// -- Modals, Console Drawer & Directory Browser -------------------------------

export function openConsoleDrawer() {
  const drawer = document.getElementById("console-drawer");
  if (drawer) drawer.classList.remove("hidden");
  document.body.classList.add("console-drawer-open");
}

export function closeConsoleDrawer() {
  const drawer = document.getElementById("console-drawer");
  if (drawer) drawer.classList.add("hidden");
  document.body.classList.remove("console-drawer-open");
}

export async function openComputeProfilesModal() {
  document.getElementById("modal-compute-profiles").classList.remove("hidden");
  await refreshComputeProfilesModal();
}

export async function openSystemModal() {
  document.getElementById("modal-system-envs").classList.remove("hidden");
  await refreshEnvsView();
}

export function openLightbox(title, imgUrl, diskPath = "") {
  document.getElementById("lightbox-title").textContent = title || "Figure Preview";
  document.getElementById("lightbox-img").src = imgUrl;
  document.getElementById("lightbox-path").textContent = diskPath || "";
  document.getElementById("modal-lightbox").classList.remove("hidden");
}

let fsSelectCallback = null;
let fsParentPath = null;
let fsSelectedPath = null;
let fsAllowFiles = false;
let fsIncludeVideos = false;
let fsNavigationId = 0;

export async function openFolderBrowser(
  initialPath,
  onSelect,
  { allowFiles = false, includeVideos = false } = {}
) {
  fsSelectCallback = onSelect;
  fsAllowFiles = allowFiles;
  fsIncludeVideos = Boolean(includeVideos);
  fsParentPath = null;
  document.getElementById("fs-current-input").value = initialPath || "";
  document.getElementById("fs-roots-bar").replaceChildren();
  document.getElementById("fs-entries-list").replaceChildren();
  document.getElementById("modal-fs-browser").classList.remove("hidden");
  await navigateFolderBrowser(initialPath || "", { fallback: true });
}

function setFolderBrowserSelection(path, isFile = false) {
  fsSelectedPath = path;
  const select = document.getElementById("btn-fs-select-current");
  select.disabled = !path;
  select.textContent = isFile ? "Select File" : "Select Folder";
  select.title = isFile
    ? "Confirm and use the selected file path"
    : "Confirm and use the currently open folder path";
}

async function navigateFolderBrowser(targetPath, { fallback = false } = {}) {
  const navigationId = ++fsNavigationId;
  const meta = document.getElementById("fs-meta-bar");
  const up = document.getElementById("btn-fs-up");
  setFolderBrowserSelection(null);
  up.disabled = true;
  meta.textContent = "Opening folder...";
  try {
    const params = new URLSearchParams();
    if (targetPath) params.set("path", targetPath);
    if (fsIncludeVideos) params.set("include_videos", "true");
    const q = params.toString() ? `?${params.toString()}` : "";
    const data = await apiGet(`/api/fs/browse${q}`);
    if (navigationId !== fsNavigationId) return;
    fsParentPath = data.parent_path;
    up.disabled = !fsParentPath;
    document.getElementById("fs-current-input").value = data.current_path;
    setFolderBrowserSelection(data.current_path);
    meta.textContent =
      `${data.video_count} video file(s) in this folder` +
      (data.has_config_yml ? " · Project configuration detected" : "");

    const rootsBar = document.getElementById("fs-roots-bar");
    rootsBar.innerHTML = "";
    for (const r of data.roots || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-secondary btn-sm";
      btn.textContent = r.label;
      btn.title = `Open ${r.path}`;
      btn.addEventListener("click", () => navigateFolderBrowser(r.path));
      rootsBar.appendChild(btn);
    }

    const listEl = document.getElementById("fs-entries-list");
    listEl.innerHTML = "";
    const entries = (data.entries || []).filter((entry) => entry.kind === "dir" || fsAllowFiles);
    if (entries.length === 0) {
      const emptyMsg = fsAllowFiles
        ? "No subfolders or selectable files in this location"
        : "No subfolders in this location";
      listEl.innerHTML = `<div class="fs-entry"><span class="subtle-caption">${emptyMsg}</span></div>`;
      return;
    }
    for (const entry of entries) {
      const row = document.createElement("div");
      row.className = "fs-entry";
      const tag = entry.kind === "dir"
        ? (entry.has_config_yml ? "Project Folder" : "Folder")
        : (entry.file_type === "video" ? "Video File" : "File");
      row.title = entry.kind === "dir"
        ? `Open folder ${entry.path}`
        : `Select file ${entry.path}`;
      row.innerHTML = `<span>${escapeHtml(entry.name)}</span><span class="hig-pill pill-neutral">${escapeHtml(tag)}</span>`;
      row.addEventListener("click", () => {
        if (entry.kind === "dir") {
          navigateFolderBrowser(entry.path);
        } else {
          document.getElementById("fs-current-input").value = entry.path;
          setFolderBrowserSelection(entry.path, true);
        }
      });
      listEl.appendChild(row);
    }
  } catch (err) {
    if (navigationId !== fsNavigationId) return;
    if (fallback && targetPath) {
      await navigateFolderBrowser("");
      return;
    }
    meta.textContent = `Could not browse folder: ${err.message}`;
    up.disabled = !fsParentPath;
  }
}

// -- Job Tracking, Inline Job Banner & Slide-Up Console -----------------------

export async function focusJobInTerminal(job, { openDrawer = true } = {}) {
  if (!job || !job.id) return;
  if (!state.jobs.some((existing) => existing.id === job.id)) state.jobs.unshift(job);
  state.selectedJobId = job.id;
  state.lastLogSeq = 0;
  state.latestLogLine = "Starting process...";
  const termOut = document.getElementById("terminal-output");
  if (termOut) termOut.textContent = "Waiting for process output...";
  if (openDrawer) {
    openConsoleDrawer();
  }
  renderJobSelector();
  updateInlineJobBanner();
  updateStepperAndProgress();
  await fetchSelectedJobLogs();
}

function renderJobSelector() {
  const sel = document.getElementById("job-select");
  if (!sel) return;
  const prev = state.selectedJobId;
  sel.innerHTML = "";
  if (state.jobs.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No background jobs in this session";
    sel.appendChild(opt);
    updateActiveJobBadge(null);
    return;
  }
  for (const job of state.jobs) {
    const opt = document.createElement("option");
    opt.value = job.id;
    opt.textContent = `${humanizeJobKind(job.kind)} — ${job.status}`;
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

function latestIngestJob({ conversionOnly = false } = {}) {
  return state.jobs.find((job) => {
    const result = job.summary?.ingest_result;
    return result && (job.config_path || null) === state.activeConfigPath &&
      (!conversionOnly || result.verification === "skipped");
  });
}

function formatIngestResult(result) {
  if (result.conversion !== "saved" && result.conversion !== "partial") {
    return result.published ? `Saved ${result.published} videos before conversion stopped.`
      : "Video conversion did not finish. Check the job log for details.";
  }
  if (result.verification === "failed") return "Videos saved. Synchronization could not be verified.";
  if (result.audit === "failed") return "Videos saved. The conversion record is incomplete.";
  if (result.activation === "failed") return "Videos saved and verified. Could not switch to this dataset.";
  if (result.verification === "partial" && result.activation === "activated") {
    const okCount = result.verified_trials ?? 0;
    const flagCount = result.quarantined_trials ?? 0;
    return `Videos saved and dataset activated (${okCount} trial(s) verified, ${flagCount} quarantined for sync review).`;
  }
  if (result.activation === "activated") return "Videos saved, verified, and activated.";
  return "Videos saved.";
}

function renderIngestResult() {
  const card = document.getElementById("ingest-result-card");
  const job = latestIngestJob();
  const result = job?.summary.ingest_result;
  card.classList.toggle("hidden", !result);
  if (!result) return;

  document.getElementById("ingest-result-title").textContent = formatIngestResult(result);
  document.getElementById("ingest-result-path").textContent = result.output_dir || "";
  document.getElementById("ingest-result-details").textContent =
    `Conversion: ${result.conversion} · Verification: ${result.verification} · Conversion record: ${result.audit} · Dataset activation: ${result.activation}`;
  document.getElementById("btn-copy-ingest-path").disabled = !result.output_dir;
  const activeRun = state.pipelineStatus?.analysis_root;
  document.getElementById("btn-ingest-result-next").classList.toggle("hidden",
    result.activation !== "activated" || result.output_dir !== activeRun ||
    !state.pipelineStatus?.has_trained_model || !selectedTrials().length);
}

function updateActiveJobBadge(job) {
  const badge = document.getElementById("active-job-badge");
  const cancelBtn = document.getElementById("btn-cancel-job");
  if (!badge || !cancelBtn) return;
  if (!job) {
    badge.className = "hig-pill pill-neutral";
    badge.textContent = "Idle";
    badge.title = "";
    cancelBtn.disabled = true;
    return;
  }
  badge.className = `hig-pill ${statusPillClass(job.status)}`;
  const label = String(job.status || "idle");
  badge.textContent = label.charAt(0).toUpperCase() + label.slice(1);
  badge.title = job.summary?.ingest_result ? formatIngestResult(job.summary.ingest_result) : "";
  cancelBtn.disabled = !["running", "queued", "cancelling"].includes(job.status);
}

function updateInlineJobBanner() {
  renderIngestResult();
  const banner = document.getElementById("inline-job-banner");
  const consoleBadge = document.getElementById("header-console-badge");
  const runningJob = activeWorkspaceJob();

  if (consoleBadge) {
    consoleBadge.classList.toggle("hidden", !runningJob);
  }
  if (!banner) return;
  if (!runningJob) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  document.getElementById("inline-job-title").textContent = `${humanizeJobKind(runningJob.kind)}...`;
  document.getElementById("inline-job-line").textContent = state.latestLogLine || "Running in isolated background process...";
}

function appendTerminalLine(line) {
  const pre = document.getElementById("terminal-output");
  if (!pre) return;
  if (
    pre.textContent === "No background output yet." ||
    pre.textContent === "Waiting for process output..."
  ) {
    pre.textContent = "";
  }
  pre.textContent += (pre.textContent ? "\n" : "") + line;
  if (line && line.trim()) {
    state.latestLogLine = line.trim();
    updateInlineJobBanner();
  }
  const auto = document.getElementById("log-autoscroll");
  if (auto && auto.checked) {
    pre.scrollTop = pre.scrollHeight;
  }
}

async function fetchSelectedJobLogs() {
  const jobId = state.selectedJobId;
  if (!jobId) return;
  try {
    const data = await apiGet(`/api/jobs/${encodeURIComponent(jobId)}/logs?after_seq=${state.lastLogSeq}`);
    if (jobId !== state.selectedJobId) return;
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
    updateInlineJobBanner();
  } catch (_e) {
    // ignore transient log fetch errors
  }
}

// -- WebSocket Event Stream ---------------------------------------------------

function connectWebSocket(reconnecting = false) {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}/ws/events`;
  const ws = new WebSocket(wsUrl);

  ws.addEventListener("message", (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "job_update" && msg.job) {
        const idx = state.jobs.findIndex((j) => j.id === msg.job.id);
        if (idx >= 0) state.jobs[idx] = msg.job;
        else state.jobs.unshift(msg.job);
        if (!state.selectedJobId) state.selectedJobId = msg.job.id;
        renderJobSelector();
        updateInlineJobBanner();
        updateStepperAndProgress();
        if (["completed", "failed", "cancelled", "interrupted"].includes(msg.job.status) &&
            (msg.job.config_path || null) === state.activeConfigPath) {
          refreshPipelineStatus();
          refreshActiveView();
          const result = msg.job.summary?.ingest_result;
          if (result) {
            showToast(formatIngestResult(result),
              msg.job.status === "failed");
          } else if (msg.job.status === "failed") {
            showToast(`${humanizeJobKind(msg.job.kind)} failed. Open Console for details.`, true);
          }
        }
      } else if (msg.type === "job_log") {
        if (msg.job_id === state.selectedJobId && msg.seq > state.lastLogSeq) {
          state.lastLogSeq = msg.seq;
          appendTerminalLine(msg.line);
        }
      } else if (msg.type === "step_state") {
        refreshPipelineStatus();
      } else if (msg.type === "remote_session_update" && msg.session) {
        updateRemoteSession(msg.session);
      } else if (msg.type === "backlog_update" && msg.run) {
        updateBacklogRun(msg.run);
      } else if (msg.type === "backlog_progress" && msg.run_id) {
        updateBacklogRun({ id: msg.run_id }, msg.progress);
      }
    } catch (_err) {
      // ignore malformed message
    }
  });
  ws.addEventListener("open", async () => {
    if (reconnecting) {
      try {
        const { jobs } = await apiGet("/api/jobs?limit=25");
        const byId = new Map((jobs || []).map((job) => [job.id, job]));
        state.jobs = [...byId.values(), ...state.jobs.filter((job) => !byId.has(job.id))];
        renderJobSelector();
        updateInlineJobBanner();
        await refreshPipelineStatus();
        await refreshActiveView();
      } catch (err) {
        showToast(`Could not refresh job status: ${err.message}`, true);
      }
    }
    await fetchSelectedJobLogs();
  });

  ws.addEventListener("close", () => {
    setTimeout(() => connectWebSocket(true), 2500);
  });
}

// -- Workspace & Status Loading -----------------------------------------------

export async function refreshPipelineStatus() {
  const configPath = state.activeConfigPath;
  if (!configPath) {
    updateStepperAndProgress();
    return null;
  }
  try {
    const status = await apiGet(`/api/pipeline/status?config_path=${encodeURIComponent(configPath)}`);
    if (configPath !== state.activeConfigPath) return null;
    state.pipelineStatus = status;
    updateStepperAndProgress();
    renderIngestResult();
    return status;
  } catch (_err) {
    return null;
  }
}

export async function reloadWorkspace() {
  try {
    const projResp = await apiGet("/api/projects");
    const projects = projResp.projects || [];
    const sel = document.getElementById("project-select");
    const recentBlock = document.getElementById("recent-projects-block");
    sel.innerHTML = "";

    if (projects.length > 0) {
      recentBlock.classList.remove("hidden");
      for (const p of projects) {
        const opt = document.createElement("option");
        opt.value = p.config_path;
        opt.textContent = `${p.name} — ${p.config_path}`;
        sel.appendChild(opt);
      }
    } else {
      recentBlock.classList.add("hidden");
    }

    const configPath = projResp.active_config || (projects[0] && projects[0].config_path) || null;
    if (configPath !== state.activeConfigPath) {
      state.configSnapshot = null;
      state.pipelineStatus = null;
      state.reportsSummary = null;
    }
    state.activeConfigPath = configPath;
    if (!state.activeConfigPath) {
      document.getElementById("header-project-name").textContent = "Open Workspace";
      const { jobs } = await apiGet("/api/jobs?limit=25");
      state.jobs = jobs || [];
      renderJobSelector();
      updateInlineJobBanner();
      updateStepperAndProgress();
      await refreshActiveView();
      return;
    }

    if (projects.length > 0) {
      sel.value = state.activeConfigPath;
    }

    const activeProj = projects.find((p) => p.config_path === state.activeConfigPath);
    const folderName = state.activeConfigPath.replace(/\\/g, "/").split("/").slice(-2, -1)[0] || "Workspace";
    document.getElementById("header-project-name").textContent = (activeProj && activeProj.name) || folderName;

    const snap = await apiGet(`/api/config?config_path=${encodeURIComponent(state.activeConfigPath)}`);
    state.configSnapshot = snap;
    populateHeaderRunControls(snap);

    const [profResp, jobsResp] = await Promise.all([
      apiGet(`/api/compute/profiles?config_path=${encodeURIComponent(state.activeConfigPath)}`),
      apiGet("/api/jobs?limit=25"),
    ]);
    state.profiles = profResp.profiles || [];
    state.jobs = jobsResp.jobs || [];
    renderJobSelector();
    updateInlineJobBanner();

    await refreshPipelineStatus();
    await refreshActiveView();
  } catch (err) {
    showToast(err.message, true);
  }
}

function populateHeaderRunControls(snap) {
  const cfg = (snap && snap.config) || {};
  const paths = cfg.paths || {};
  const runSel = document.getElementById("active-run-select");
  const rootRow = document.getElementById("popover-run-root-row");
  runSel.innerHTML = "";
  const roots = paths.analysis_roots || {};
  const keys = Object.keys(roots);

  if (keys.length > 0) {
    rootRow.classList.remove("hidden");
    const base = document.createElement("option");
    base.value = "";
    base.textContent = "Base working folder";
    runSel.appendChild(base);
    for (const k of keys) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = k;
      runSel.appendChild(opt);
    }
    if (paths.active_analysis_root && roots[paths.active_analysis_root]) {
      runSel.value = paths.active_analysis_root;
    }
    runSel.disabled = false;
  } else {
    rootRow.classList.add("hidden");
    runSel.disabled = true;
  }

  const baseTag = String(paths.active_model_tag || "default").replace(/_(mv|sv)$/, "");
  document.getElementById("header-model-tag").value = baseTag;
  const mv = Boolean((cfg.lightning_pose || {}).multiview);
  document.getElementById("header-view-mode").value = mv ? "multiview" : "singleview";
  document.getElementById("header-tag-summary").textContent =
    `Tag: ${baseTag} (${mv ? "Multi-View" : "Single-View"})`;
}

// -- Step Switching & System Health Dot ---------------------------------------

export async function switchView(viewId) {
  if (viewId !== "step-workflow" && !STEP_ORDER.some((s) => s.id === viewId)) return false;
  if (state.activeView === "step-label" && viewId !== "step-label" && !await saveCurrentFrameAnnotations(true)) return false;
  state.activeView = viewId;
  document.querySelectorAll(".step-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === viewId);
  });
  updateViewportWidth();
  updateStepperAndProgress();
  await refreshActiveView();
  return true;
}

async function refreshActiveView() {
  if (!state.activeConfigPath && state.activeView !== "step-setup" && state.activeView !== "step-ingest") {
    return;
  }
  if (state.activeView === "step-setup") await refreshSetupStep();
  else if (state.activeView === "step-ingest") await refreshIngestStep();
  else if (state.activeView === "step-label") await refreshAnnotator();
  else if (state.activeView === "step-train") await refreshTrainStep();
  else if (state.activeView === "step-track") await refreshTrackStep();
  else if (state.activeView === "step-calibrate") await refreshCalibrateStep();
  else if (state.activeView === "step-triangulate") await refreshTriangulateStep();
  else if (state.activeView === "step-export") await refreshExportStep();
}

async function pollSystemHealthDot() {
  const dot = document.getElementById("system-status-dot");
  const sysBtn = document.getElementById("btn-open-system");
  if (!dot) return;
  try {
    const info = await apiGet("/api/environments");
    const ffprobeOk = info.ffprobe_available !== false;
    const ffmpegOk = Boolean(info.ffmpeg_available && ffprobeOk);
    const ok = Boolean(info.conda_available && ffmpegOk);
    dot.className = `health-dot ${ok ? "dot-ok" : "dot-warn"}`;
    const ingestWarn = document.getElementById("ingest-fftools-warning");
    if (ingestWarn) {
      ingestWarn.classList.toggle("hidden", ffmpegOk);
    }
    if (sysBtn) {
      const missing = [];
      if (!info.conda_available) missing.push("Conda");
      if (!info.ffmpeg_available) missing.push("ffmpeg");
      if (!ffprobeOk) missing.push("ffprobe");
      sysBtn.title = ok
        ? "System ready (Conda, ffmpeg, and ffprobe detected) — click to manage Conda environments and GPUs"
        : `System attention needed (missing ${missing.join(", ")} — run 'conda install -c conda-forge ffmpeg -y' if FFmpeg/ffprobe is missing) — click to inspect System & Environments`;
    }
  } catch (_e) {
    dot.className = "health-dot dot-warn";
  }
}

// -- Application Bootstrap ----------------------------------------------------

window.addEventListener("DOMContentLoaded", async () => {
  initRigWizard();
  initAnnotator();
  initHpcCoordinator();
  initReportsAndEnvs();

  // Click-to-dismiss floating toast notification
  const globalToastEl = document.getElementById("global-toast");
  if (globalToastEl) {
    globalToastEl.addEventListener("click", () => {
      globalToastEl.classList.add("hidden");
      if (toastTimer) clearTimeout(toastTimer);
    });
  }

  // Stepper tab clicks
  document.querySelectorAll(".step-tab[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  // Delegated bottom step navigation clicks
  document.addEventListener("click", async (ev) => {
    const startBtn = ev.target.closest("[data-workflow]");
    if (startBtn) {
      const workflow = startBtn.dataset.workflow;
      const view = startBtn.dataset.gotoStep ||
        (workflow === "train" || (workflow === "track" && !state.activeConfigPath) ? "step-setup" : "step-ingest");
      if (await switchView(view)) {
        state.workflow = workflow;
        setIngestMode(workflow === "convert" ? "convert" : "ingest");
        updateStepperAndProgress();
      }
      return;
    }
    const gotoBtn = ev.target.closest("[data-goto-step]");
    if (gotoBtn) {
      if (await switchView(gotoBtn.dataset.gotoStep) && gotoBtn.id === "btn-review-selected-trials") {
        const trials = document.getElementById("ingest-trials-card");
        if (!trials.classList.contains("hidden")) trials.scrollIntoView({ block: "start" });
      }
    }
  });

  // Modal close buttons & backdrop click
  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById(btn.dataset.closeModal).classList.add("hidden");
    });
  });
  document.querySelectorAll(".hig-backdrop").forEach((backdrop) => {
    backdrop.addEventListener("click", (ev) => {
      if (ev.target === backdrop) backdrop.classList.add("hidden");
    });
  });

  // Header popover toggle & outside click
  const tagPill = document.getElementById("btn-run-tag-pill");
  const tagPopover = document.getElementById("popover-run-context");
  const toggleRunContext = (ev) => {
    ev.stopPropagation();
    const isHidden = tagPopover.classList.toggle("hidden");
    tagPill.setAttribute("aria-expanded", String(!isHidden));
  };
  tagPill.addEventListener("click", toggleRunContext);
  document.getElementById("btn-edit-run-context").addEventListener("click", toggleRunContext);
  document.addEventListener("click", (ev) => {
    if (!tagPopover.classList.contains("hidden") && !ev.target.closest(".popover-anchor")) {
      tagPopover.classList.add("hidden");
      tagPill.setAttribute("aria-expanded", "false");
    }
  });

  // Escape key closes popovers & modals
  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      tagPopover.classList.add("hidden");
      document.querySelectorAll(".hig-backdrop:not(.hidden)").forEach((m) => m.classList.add("hidden"));
    }
  });

  // Project sheet
  document.getElementById("btn-open-project-modal").addEventListener("click", () => {
    document.getElementById("modal-config-path").value = state.activeConfigPath || "";
    document.getElementById("modal-project").classList.remove("hidden");
  });

  document.getElementById("btn-browse-for-project").addEventListener("click", () => {
    openFolderBrowser(document.getElementById("modal-config-path").value, (chosen) => {
      document.getElementById("modal-config-path").value = chosen;
    }, { allowFiles: true });
  });

  document.getElementById("project-select").addEventListener("change", async (ev) => {
    if (!ev.target.value) return;
    const configPath = ev.target.value;
    if (!await saveCurrentFrameAnnotations(true)) {
      ev.target.value = state.activeConfigPath;
      return;
    }
    try {
      await apiPost("/api/projects/open", { config_path: configPath, create_if_missing: false });
      document.getElementById("modal-project").classList.add("hidden");
      await reloadWorkspace();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-confirm-open-project").addEventListener("click", async () => {
    if (!await saveCurrentFrameAnnotations(true)) return;
    const cfgPath = document.getElementById("modal-config-path").value.trim();
    if (!cfgPath) {
      showToast("Choose a workspace folder first.", true);
      return;
    }
    await runButtonAction(
      "btn-confirm-open-project",
      async () => {
        try {
          await apiPost("/api/projects/open", {
            config_path: cfgPath,
            name: document.getElementById("modal-project-name").value.trim() || null,
            create_if_missing: document.getElementById("modal-create-missing").checked,
          });
          document.getElementById("modal-project").classList.add("hidden");
          showToast("Workspace opened.");
          await reloadWorkspace();
          return true;
        } catch (err) {
          showToast(err.message, true);
          return false;
        }
      },
      { busyLabel: "Opening...", doneLabel: "Opened" }
    );
  });

  // Apply Active Model Tag & Tracking Mode
  document.getElementById("btn-apply-run-context").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    if (!await saveCurrentFrameAnnotations(true)) return;
    const configPath = state.activeConfigPath;
    await runButtonAction(
      "btn-apply-run-context",
      async () => {
        try {
          const runSel = document.getElementById("active-run-select");
          const { config } = await getWorkspaceConfig(configPath);
          const paths = { ...config.paths };
          if (!runSel.disabled) {
            if ((paths.active_analysis_root || "") !== runSel.value) {
              if (runSel.value) paths.active_analysis_root = runSel.value;
              else delete paths.active_analysis_root;
              delete paths.selected_trials;
              delete paths.trial_scope;
            }
          }
          paths.active_model_tag = (document.getElementById("header-model-tag").value.trim() || "default")
            .replace(/_(mv|sv)$/, "");
          delete paths.model_tag;
          await apiPut("/api/config", {
            config_path: configPath,
            baseline: config,
            config: {
              paths,
              lightning_pose: {
                ...config.lightning_pose,
                multiview: document.getElementById("header-view-mode").value === "multiview",
              },
            },
          });
          tagPopover.classList.add("hidden");
          showToast("Updated the active run and model settings.");
          await reloadWorkspace();
          return true;
        } catch (err) {
          showToast(err.message, true);
          return false;
        }
      },
      { busyLabel: "Applying...", doneLabel: "Applied" }
    );
  });

  // Header Console & System triggers
  document.getElementById("btn-open-console").addEventListener("click", () => {
    const drawer = document.getElementById("console-drawer");
    drawer.classList.toggle("hidden");
  });
  document.getElementById("btn-close-console").addEventListener("click", closeConsoleDrawer);
  document.getElementById("btn-open-system").addEventListener("click", openSystemModal);
  document.getElementById("btn-copy-ingest-path").addEventListener("click", () => {
    copyPath(latestIngestJob()?.summary.ingest_result.output_dir);
  });
  document.getElementById("btn-view-ingest-logs").addEventListener("click", () => {
    focusJobInTerminal(latestIngestJob(), { openDrawer: true });
  });

  // Inline job banner buttons
  document.getElementById("btn-banner-view-logs").addEventListener("click", openConsoleDrawer);
  document.getElementById("btn-banner-stop-job").addEventListener("click", async () => {
    const runningJob = activeWorkspaceJob();
    if (!runningJob) return;
    try {
      await apiPost(`/api/jobs/${encodeURIComponent(runningJob.id)}/cancel`, {});
      showToast("Stopping running job...");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Console drawer controls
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
      await apiPost(`/api/jobs/${encodeURIComponent(state.selectedJobId)}/cancel`, {});
      showToast("Stopping job...");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-clear-log").addEventListener("click", () => {
    document.getElementById("terminal-output").textContent = "No background output yet.";
  });

  // Filesystem browser buttons
  const folderPathInput = document.getElementById("fs-current-input");
  folderPathInput.addEventListener("input", () => {
    ++fsNavigationId;
    document.getElementById("btn-fs-up").disabled = !fsParentPath;
    setFolderBrowserSelection(null);
  });
  folderPathInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      navigateFolderBrowser(folderPathInput.value.trim());
    }
  });
  document.getElementById("btn-fs-go").addEventListener("click", () => {
    navigateFolderBrowser(folderPathInput.value.trim());
  });
  document.getElementById("btn-fs-up").addEventListener("click", () => {
    if (fsParentPath) navigateFolderBrowser(fsParentPath);
  });
  document.getElementById("btn-fs-select-current").addEventListener("click", () => {
    if (!fsSelectedPath) return;
    document.getElementById("modal-fs-browser").classList.add("hidden");
    if (fsSelectCallback) fsSelectCallback(fsSelectedPath);
  });

  connectWebSocket();
  await reloadWorkspace();
  await pollSystemHealthDot();
  setInterval(pollSystemHealthDot, 25000);
});
