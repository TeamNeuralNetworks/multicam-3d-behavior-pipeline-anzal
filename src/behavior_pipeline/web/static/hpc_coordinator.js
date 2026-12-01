import {
  apiDelete,
  apiGet,
  apiPost,
  apiPut,
  escapeHtml,
  focusJobInTerminal,
  getStepStatus,
  openComputeProfilesModal,
  refreshPipelineStatus,
  reloadWorkspace,
  renderStepFooter,
  showToast,
  state,
  statusPillClass,
} from "./app.js";
import { drawLossChart } from "./reports_envs.js";

let hpcProfiles = [];
let selectedProfileId = "local";
let trainRunOn = "local"; // "local" | "remote"
let trainViewMode = "multiview"; // "multiview" | "singleview"
let trackMode = "local"; // "local" | "hpc"

export function initHpcCoordinator() {
  mountStep4Train();
  mountStep5Track();
  mountComputeProfilesSheet();
  bindHpcEvents();
}

function mountStep4Train() {
  const mount = document.getElementById("step-train-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <div class="step-eyebrow">Step 4 of 8</div>
        <h1 id="heading-step-train">Train Pose Model</h1>
        <p class="step-subtitle">Train a multi-camera or single-camera Lightning Pose ensemble locally or submit to a remote GPU cluster.</p>
      </div>
    </div>

    <div class="hig-card">
      <div class="form-field">
        <span class="field-title">Run On</span>
        <div>
          <div class="segmented-control" role="tablist" aria-label="Training target">
            <button type="button" class="seg-btn active" data-train-runon="local">This Machine</button>
            <button type="button" class="seg-btn" data-train-runon="remote">Remote GPU / HPC</button>
          </div>
        </div>
      </div>

      <div id="train-remote-row" class="form-field hidden">
        <label for="train-profile-select">Target Server</label>
        <div class="input-action-row">
          <select id="train-profile-select"></select>
          <button id="btn-train-manage-servers" class="btn btn-secondary" type="button">Manage Servers...</button>
        </div>
      </div>

      <div class="form-grid-2" style="align-items: end;">
        <div class="form-field">
          <span class="field-title">Tracking Mode</span>
          <div>
            <div class="segmented-control" role="tablist" aria-label="Tracking architecture">
              <button type="button" class="seg-btn active" data-train-viewmode="multiview">Multi-View</button>
              <button type="button" class="seg-btn" data-train-viewmode="singleview">Single-View</button>
            </div>
          </div>
        </div>

        <div class="form-field">
          <label for="train-ensemble-n">Ensemble Size (Models)</label>
          <input id="train-ensemble-n" type="number" min="1" max="5" value="3" />
        </div>
      </div>

      <details class="hig-disclosure">
        <summary>Advanced Training Options</summary>
        <div class="disclosure-body">
          <div class="form-grid-3">
            <div class="form-field">
              <label for="cfg-lp-epochs">Maximum Epochs</label>
              <input id="cfg-lp-epochs" type="number" min="1" value="300" />
            </div>
            <div class="form-field">
              <label for="cfg-lp-backbone">Backbone Network</label>
              <input id="cfg-lp-backbone" type="text" value="resnet50_animal_ap10k" />
            </div>
            <div class="form-field">
              <label for="cfg-lp-h">Image Size (Height x Width)</label>
              <div class="input-action-row">
                <input id="cfg-lp-h" type="number" min="64" step="32" value="256" />
                <input id="cfg-lp-w" type="number" min="64" step="32" value="256" />
              </div>
            </div>
          </div>

          <div class="inline-row" style="margin-top: 12px; justify-content: space-between;">
            <div class="inline-row">
              <span class="field-title">Model Slots:</span>
              <label class="checkbox-row"><input type="checkbox" class="train-slot-cb" value="0" /> 0</label>
              <label class="checkbox-row"><input type="checkbox" class="train-slot-cb" value="1" /> 1</label>
              <label class="checkbox-row"><input type="checkbox" class="train-slot-cb" value="2" /> 2</label>
              <label class="checkbox-row"><input type="checkbox" class="train-slot-cb" value="3" /> 3</label>
              <label class="checkbox-row"><input type="checkbox" class="train-slot-cb" value="4" /> 4</label>
              <label class="checkbox-row" style="margin-left: 8px;">
                <input type="checkbox" id="train-force" />
                <span>Re-train completed models</span>
              </label>
            </div>
            <button id="btn-train-rebuild-lp" class="btn btn-secondary btn-sm" type="button">Rebuild LP Dataset</button>
          </div>
        </div>
      </details>

      <div class="cta-row">
        <span id="train-status-caption" class="subtle-caption">Trains ensemble members with distinct random seeds for uncertainty-weighted smoothing.</span>
        <button id="btn-run-train" class="btn btn-primary" type="button">Train Pose Model</button>
      </div>
    </div>

    <!-- Training Convergence Card (Strictly hidden until metrics.csv exists) -->
    <div id="train-loss-card" class="hig-card hidden">
      <div class="card-header-row">
        <h3>Training Convergence</h3>
        <div id="loss-legend" class="inline-row"></div>
      </div>
      <canvas id="loss-chart-canvas" width="800" height="220" style="width: 100%; max-height: 230px; display: block;"></canvas>
    </div>

    ${renderStepFooter("step-label", "Label", "step-track", "Track")}
  `;
}

function mountStep5Track() {
  const mount = document.getElementById("step-track-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <div class="step-eyebrow">Step 5 of 8</div>
        <h1 id="heading-step-track">Predict &amp; Smooth 2D Trajectories</h1>
        <p class="step-subtitle">Run batched 2D pose inference, Ensemble Kalman Smoothing, and export 2D coordinates across verified trials.</p>
      </div>
    </div>

    <!-- Clean 3-Pill Sub-Stage Status Strip -->
    <div class="substage-strip" aria-label="2D tracking sub-stages">
      <div class="substage-item">
        <span>1. Predict</span>
        <span id="track-pill-predict" class="hig-pill pill-neutral">Pending</span>
      </div>
      <svg class="substage-arrow" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"></polyline></svg>
      <div class="substage-item">
        <span>2. Smooth (EKS)</span>
        <span id="track-pill-eks" class="hig-pill pill-neutral">Pending</span>
      </div>
      <svg class="substage-arrow" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"></polyline></svg>
      <div class="substage-item">
        <span>3. Format 2D</span>
        <span id="track-pill-format2d" class="hig-pill pill-neutral">Pending</span>
      </div>
    </div>

    <div class="hig-card">
      <div class="form-field">
        <span class="field-title">Execution Mode</span>
        <div>
          <div class="segmented-control" role="tablist" aria-label="Tracking execution mode">
            <button type="button" class="seg-btn active" data-track-mode="local">This Machine</button>
            <button type="button" class="seg-btn" data-track-mode="hpc">Automated HPC Batch Loop</button>
          </div>
        </div>
      </div>

      <!-- Local / Single-Batch Execution Pane -->
      <div id="track-local-pane">
        <p id="track-local-summary" class="subtle-caption" style="margin-top: 8px;">
          Sequentially executes 2D ensemble prediction, Kalman smoothing, and Anipose 2D formatting on all selected trials.
        </p>

        <details class="hig-disclosure">
          <summary>Run Individual Sub-steps &amp; Options</summary>
          <div class="disclosure-body">
            <div class="form-grid-2">
              <div class="form-field">
                <label for="cfg-lp-smooth">Kalman Smoothness Parameter</label>
                <input id="cfg-lp-smooth" type="number" step="0.5" value="10.0" />
              </div>
              <div class="form-field" style="justify-content: flex-end;">
                <label class="checkbox-row">
                  <input type="checkbox" id="track-force" />
                  <span>Re-run completed sub-steps</span>
                </label>
              </div>
            </div>

            <div class="inline-row" style="margin: 10px 0 14px;">
              <span class="field-title">Model Slots:</span>
              <label class="checkbox-row"><input type="checkbox" class="track-slot-cb" value="0" /> 0</label>
              <label class="checkbox-row"><input type="checkbox" class="track-slot-cb" value="1" /> 1</label>
              <label class="checkbox-row"><input type="checkbox" class="track-slot-cb" value="2" /> 2</label>
              <label class="checkbox-row"><input type="checkbox" class="track-slot-cb" value="3" /> 3</label>
              <label class="checkbox-row"><input type="checkbox" class="track-slot-cb" value="4" /> 4</label>
            </div>

            <div class="inline-row">
              <button type="button" class="btn btn-secondary btn-sm" data-track-substep="predict">Predict</button>
              <button type="button" class="btn btn-secondary btn-sm" data-track-substep="eks">Smooth (EKS)</button>
              <button type="button" class="btn btn-secondary btn-sm" data-track-substep="eks2anipose">Format 2D</button>
              <button type="button" class="btn btn-secondary btn-sm" data-track-substep="label-videos">Render Labeled Videos</button>
            </div>
          </div>
        </details>

        <div class="cta-row">
          <span id="track-ready-caption" class="subtle-caption">0 verified trials queued</span>
          <button id="btn-run-track-sequence" class="btn btn-primary" type="button">Run Prediction &amp; Smoothing</button>
        </div>
      </div>

      <!-- Automated Quota-Aware HPC Batch Loop Pane -->
      <div id="track-hpc-pane" class="hidden">
        <div class="form-grid-3" style="margin-top: 12px;">
          <div class="form-field">
            <label for="backlog-profile-select">Server</label>
            <div class="input-action-row">
              <select id="backlog-profile-select"></select>
              <button id="btn-track-manage-servers" class="btn btn-secondary btn-sm" type="button">Manage Servers...</button>
            </div>
          </div>

          <div class="form-field">
            <label for="backlog-limit-mode">Batch Policy</label>
            <select id="backlog-limit-mode">
              <option value="budget">Disk Quota Cap</option>
              <option value="group">Trials per Experiment</option>
              <option value="all">All Untracked Trials</option>
            </select>
          </div>

          <div class="form-field" id="backlog-budget-row">
            <label for="backlog-budget-gb">Disk Quota Cap (GiB)</label>
            <input id="backlog-budget-gb" type="number" step="0.5" min="0.1" value="50.0" />
          </div>

          <div class="form-field hidden" id="backlog-group-row">
            <label for="backlog-per-group">Trials per Experiment</label>
            <input id="backlog-per-group" type="number" min="1" value="5" />
          </div>
        </div>

        <div class="inline-row" style="margin: 10px 0;">
          <label class="checkbox-row">
            <input type="checkbox" id="backlog-dry-run" />
            <span>Dry-run preview cycle only</span>
          </label>
          <label class="checkbox-row">
            <input type="checkbox" id="backlog-auto-cleanup" />
            <span>Remove remote videos automatically after local 3D verification</span>
          </label>
        </div>

        <div id="backlog-preview-box" class="field-hint hidden" style="margin: 8px 0;"></div>

        <div id="backlog-runs-wrap" class="table-wrap hidden" style="margin-top: 14px;">
          <table class="data-table" id="backlog-runs-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Server</th>
                <th>Tag</th>
                <th>Status</th>
                <th>Batches</th>
                <th></th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>

        <details class="hig-disclosure">
          <summary>Free Up Remote Disk Space (Verified Raw Video Cleanup)</summary>
          <div class="disclosure-body">
            <p class="field-hint" style="margin-top: 0; margin-bottom: 10px;">
              Audits remote trial folders that already have verified 3D trajectories on disk before allowing raw video deletion.
            </p>
            <div class="inline-row">
              <button id="btn-cleanup-dryrun" class="btn btn-secondary btn-sm" type="button">1. Run Cleanup Audit</button>
              <button id="btn-cleanup-confirm" class="btn btn-danger-subtle btn-sm" type="button" disabled>2. Confirm Delete Verified Videos</button>
            </div>
            <pre id="cleanup-output-box" class="code-block hidden" style="margin-top: 10px; max-height: 180px;"></pre>
          </div>
        </details>

        <div class="cta-row">
          <span class="subtle-caption">Uploads untracked chunks, runs cluster tracking, and pulls results back locally.</span>
          <div class="inline-row">
            <button id="btn-backlog-preview" class="btn btn-secondary" type="button">Preview Batch</button>
            <button id="btn-backlog-start" class="btn btn-primary" type="button">Start HPC Batch Loop</button>
          </div>
        </div>
      </div>
    </div>

    ${renderStepFooter("step-train", "Train", "step-calibrate", "Calibrate")}
  `;
}

function mountComputeProfilesSheet() {
  const mount = document.getElementById("compute-profiles-sheet-mount");
  mount.innerHTML = `
    <div class="card-header-row">
      <div class="inline-row">
        <label for="hpc-profile-select" class="field-title">Saved Server</label>
        <select id="hpc-profile-select" style="min-width: 220px;"></select>
      </div>
      <button id="btn-hpc-new-profile" class="btn btn-secondary btn-sm" type="button">New Server Profile</button>
    </div>

    <div class="form-grid-3">
      <div class="form-field">
        <label for="prof-name">Display Name</label>
        <input id="prof-name" type="text" placeholder="University Slurm A100" />
      </div>
      <div class="form-field">
        <label for="prof-id">Profile Identifier</label>
        <input id="prof-id" type="text" placeholder="cluster-a100" />
      </div>
      <div class="form-field">
        <label for="prof-kind">Server Type</label>
        <select id="prof-kind">
          <option value="local">Local Workstation</option>
          <option value="ssh">Remote SSH Workstation</option>
          <option value="hpc">HPC Cluster Scheduler</option>
        </select>
      </div>
    </div>

    <div id="prof-ssh-section" class="hidden">
      <div class="form-grid-3">
        <div class="form-field">
          <label for="prof-host">SSH Host</label>
          <input id="prof-host" type="text" placeholder="login.hpc.university.edu" />
        </div>
        <div class="form-field">
          <label for="prof-user">Username &amp; Port</label>
          <div class="input-action-row">
            <input id="prof-user" type="text" placeholder="researcher" />
            <input id="prof-port" type="number" class="input-xs" value="22" />
          </div>
        </div>
        <div class="form-field">
          <label for="prof-key">SSH Key Path (Optional)</label>
          <input id="prof-key" type="text" placeholder="~/.ssh/id_ed25519" />
        </div>
      </div>

      <div class="form-grid-3">
        <div class="form-field">
          <label for="prof-remote-data">Remote Data Folder</label>
          <input id="prof-remote-data" type="text" placeholder="/scratch/user/behavior_data" />
        </div>
        <div class="form-field">
          <label for="prof-remote-repo">Remote Pipeline Folder</label>
          <input id="prof-remote-repo" type="text" placeholder="/home/user/behavior_pipeline" />
        </div>
        <div class="form-field">
          <label for="prof-env-act">Environment Activation</label>
          <input id="prof-env-act" type="text" placeholder="conda activate bp_lightning-pose-eks" />
        </div>
      </div>
    </div>

    <div id="prof-scheduler-section" class="hidden">
      <div class="form-grid-3">
        <div class="form-field">
          <label for="prof-scheduler">Batch Scheduler</label>
          <select id="prof-scheduler">
            <option value="slurm">Slurm</option>
            <option value="sge">Sun Grid Engine</option>
            <option value="pbs">PBS / Torque</option>
            <option value="custom">Custom Template</option>
          </select>
        </div>
        <div class="form-field">
          <label for="prof-partition">Partition / Queue</label>
          <input id="prof-partition" type="text" placeholder="gpu" />
        </div>
        <div class="form-field">
          <label for="prof-account">Account / Allocation</label>
          <input id="prof-account" type="text" placeholder="neuro_lab" />
        </div>
      </div>

      <div class="form-grid-3">
        <div class="form-field">
          <label for="prof-gpus">GPUs &amp; Model</label>
          <div class="input-action-row">
            <input id="prof-gpus" type="number" class="input-xs" min="0" value="1" />
            <input id="prof-gpu-type" type="text" placeholder="a100 (optional)" />
          </div>
        </div>
        <div class="form-field">
          <label for="prof-cpus">CPUs &amp; Memory (GiB)</label>
          <div class="input-action-row">
            <input id="prof-cpus" type="number" class="input-xs" min="1" value="8" />
            <input id="prof-mem" type="number" class="input-xs" min="4" value="32" />
          </div>
        </div>
        <div class="form-field">
          <label for="prof-walltime">Time Limit</label>
          <input id="prof-walltime" type="text" value="24:00:00" />
        </div>
      </div>

      <details class="hig-disclosure">
        <summary>Cluster Modules &amp; Extra Directives</summary>
        <div class="disclosure-body">
          <div class="form-grid-2">
            <div class="form-field">
              <label for="prof-modules">Environment Modules (one per line)</label>
              <textarea id="prof-modules" rows="2" placeholder="cuda/12.1"></textarea>
            </div>
            <div class="form-field">
              <label for="prof-directives">Extra Scheduler Directives</label>
              <textarea id="prof-directives" rows="2" placeholder="#SBATCH --mail-type=END"></textarea>
            </div>
          </div>
        </div>
      </details>
    </div>

    <div class="inline-row" style="margin-top: 16px; justify-content: space-between;">
      <div class="inline-row">
        <button id="btn-prof-save" class="btn btn-primary btn-sm" type="button">Save Profile</button>
        <button id="btn-prof-test" class="btn btn-secondary btn-sm" type="button">Test SSH &amp; Cluster</button>
        <button id="btn-prof-preview-script" class="btn btn-secondary btn-sm" type="button">Update Script Preview</button>
      </div>
      <button id="btn-prof-delete" class="btn btn-danger-subtle btn-sm" type="button">Delete</button>
    </div>

    <div id="prof-test-output" class="field-hint" style="margin-top: 8px;"></div>

    <details class="hig-disclosure" open>
      <summary>Generated Scheduler Script Preview</summary>
      <div class="disclosure-body">
        <div class="inline-row" style="margin-bottom: 10px;">
          <label class="checkbox-row"><input type="checkbox" class="preview-step-cb" value="train" checked /> Train</label>
          <label class="checkbox-row"><input type="checkbox" class="preview-step-cb" value="predict" checked /> Predict</label>
          <label class="checkbox-row"><input type="checkbox" class="preview-step-cb" value="eks" checked /> Smooth (EKS)</label>
          <label class="checkbox-row"><input type="checkbox" class="preview-step-cb" value="eks2anipose" checked /> Format 2D</label>
          <label class="checkbox-row"><input type="checkbox" class="preview-step-cb" value="triangulate" /> Triangulate</label>
        </div>
        <pre id="hpc-script-preview" class="code-block">Select a server profile to preview its generated scheduler script.</pre>
      </div>
    </details>
  `;
}

// -- Step Refreshers ----------------------------------------------------------

export async function refreshTrainStep() {
  if (!state.activeConfigPath) return;
  try {
    const q = `?config_path=${encodeURIComponent(state.activeConfigPath)}`;
    const [snap, profResp, metrics] = await Promise.all([
      apiGet(`/api/config${q}`),
      apiGet(`/api/compute/profiles${q}`),
      apiGet(`/api/telemetry/metrics${q}`),
      refreshPipelineStatus(),
    ]);
    state.configSnapshot = snap;
    hpcProfiles = profResp.profiles || [];
    renderAllProfileDropdowns();

    const cfg = snap.config || {};
    const lp = cfg.lightning_pose || {};
    setTrainViewMode(lp.multiview ? "multiview" : "singleview");
    document.getElementById("train-ensemble-n").value = cfg.ensemble_size ?? lp.train_n ?? 3;
    document.getElementById("cfg-lp-epochs").value = lp.max_epochs ?? 300;
    document.getElementById("cfg-lp-backbone").value = lp.backbone || "resnet50_animal_ap10k";
    document.getElementById("cfg-lp-h").value = lp.image_height ?? 256;
    document.getElementById("cfg-lp-w").value = lp.image_width ?? 256;

    const curves = (metrics && metrics.curves) || [];
    const lossCard = document.getElementById("train-loss-card");
    lossCard.classList.toggle("hidden", curves.length === 0);
    if (curves.length > 0) {
      drawLossChart(curves);
    }
  } catch (err) {
    showToast(`Could not load training settings: ${err.message}`, true);
  }
}

export async function refreshTrackStep() {
  if (!state.activeConfigPath) return;
  try {
    const q = `?config_path=${encodeURIComponent(state.activeConfigPath)}`;
    const [snap, profResp, runsResp, status] = await Promise.all([
      apiGet(`/api/config${q}`),
      apiGet(`/api/compute/profiles${q}`),
      apiGet("/api/hpc/backlog"),
      refreshPipelineStatus(),
    ]);
    state.configSnapshot = snap;
    hpcProfiles = profResp.profiles || [];
    renderAllProfileDropdowns();

    const lp = (snap.config && snap.config.lightning_pose) || {};
    document.getElementById("cfg-lp-smooth").value = lp.smooth_param ?? 10.0;

    const trials = (status && status.trials) || [];
    const hasPred = getStepStatus("predict") === "done" || trials.some((t) => t.matrix && t.matrix.predictions);
    const hasEks = getStepStatus("eks") === "done" || trials.some((t) => t.matrix && t.matrix.eks);
    const has2d = getStepStatus("eks2anipose") === "done" || trials.some((t) => t.matrix && t.matrix.pose_2d);

    setSubstagePill("track-pill-predict", hasPred);
    setSubstagePill("track-pill-eks", hasEks);
    setSubstagePill("track-pill-format2d", has2d);

    const configuredCount = (status && status.configured_trials) || 0;
    document.getElementById("track-ready-caption").textContent =
      `${configuredCount} verified trial(s) selected for tracking`;

    renderBacklogRuns(runsResp.runs || []);
  } catch (err) {
    showToast(`Could not load tracking status: ${err.message}`, true);
  }
}

export async function refreshComputeProfilesModal() {
  try {
    const q = state.activeConfigPath ? `?config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
    const profResp = await apiGet(`/api/compute/profiles${q}`);
    hpcProfiles = profResp.profiles || [];
    renderAllProfileDropdowns();
    populateProfileForm(selectedProfileId);
    await refreshScriptPreview();
  } catch (err) {
    showToast(`Could not load server profiles: ${err.message}`, true);
  }
}

// -- Internal Helpers ---------------------------------------------------------

function setSubstagePill(elId, isDone) {
  const el = document.getElementById(elId);
  if (!el) return;
  el.className = `hig-pill ${isDone ? "pill-done" : "pill-neutral"}`;
  el.textContent = isDone ? "Complete" : "Pending";
}

function setTrainRunOn(mode) {
  trainRunOn = mode === "remote" ? "remote" : "local";
  document.querySelectorAll("[data-train-runon]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.trainRunon === trainRunOn);
  });
  document.getElementById("train-remote-row").classList.toggle("hidden", trainRunOn !== "remote");
  document.getElementById("btn-run-train").textContent =
    trainRunOn === "remote" ? "Submit Training Job" : "Train Pose Model";
}

function setTrainViewMode(mode) {
  trainViewMode = mode === "singleview" ? "singleview" : "multiview";
  document.querySelectorAll("[data-train-viewmode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.trainViewmode === trainViewMode);
  });
}

function setTrackMode(mode) {
  trackMode = mode === "hpc" ? "hpc" : "local";
  document.querySelectorAll("[data-track-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.trackMode === trackMode);
  });
  document.getElementById("track-local-pane").classList.toggle("hidden", trackMode !== "local");
  document.getElementById("track-hpc-pane").classList.toggle("hidden", trackMode !== "hpc");
}

function renderAllProfileDropdowns() {
  const modalSel = document.getElementById("hpc-profile-select");
  const trainSel = document.getElementById("train-profile-select");
  const backlogSel = document.getElementById("backlog-profile-select");

  if (modalSel) modalSel.innerHTML = "";
  if (trainSel) trainSel.innerHTML = "";
  if (backlogSel) backlogSel.innerHTML = "";

  const remoteProfiles = hpcProfiles.filter((p) => p.kind !== "local");
  const listForRemote = remoteProfiles.length > 0 ? remoteProfiles : hpcProfiles;

  for (const p of hpcProfiles) {
    if (modalSel) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.name} (${p.kind.toUpperCase()})`;
      modalSel.appendChild(opt);
    }
  }

  for (const p of listForRemote) {
    for (const sel of [trainSel, backlogSel]) {
      if (!sel) continue;
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.kind === "local" ? `${p.name} (Configure a remote server)` : `${p.name} (${p.kind.toUpperCase()})`;
      sel.appendChild(opt);
    }
  }

  if (!hpcProfiles.some((p) => p.id === selectedProfileId)) {
    const firstRemote = remoteProfiles[0];
    selectedProfileId = (firstRemote && firstRemote.id) || (hpcProfiles[0] && hpcProfiles[0].id) || "local";
  }
  if (modalSel && hpcProfiles.some((p) => p.id === selectedProfileId)) {
    modalSel.value = selectedProfileId;
  }
}

function populateProfileForm(profileId) {
  const p = hpcProfiles.find((item) => item.id === profileId) || {
    id: "slurm-cluster",
    name: "HPC Slurm Cluster",
    kind: "hpc",
    port: 22,
    scheduler: "slurm",
    gpus: 1,
    cpus_per_task: 8,
    mem_gb: 32,
    walltime: "24:00:00",
    module_loads: [],
    extra_directives: [],
  };
  selectedProfileId = p.id;

  document.getElementById("prof-id").value = p.id || "";
  document.getElementById("prof-id").disabled = p.id === "local";
  document.getElementById("prof-name").value = p.name || "";
  document.getElementById("prof-kind").value = p.kind || "local";
  document.getElementById("prof-host").value = p.host || "";
  document.getElementById("prof-user").value = p.user || "";
  document.getElementById("prof-port").value = p.port ?? 22;
  document.getElementById("prof-key").value = p.ssh_key_path || "";
  document.getElementById("prof-remote-data").value = p.remote_data_root || "";
  document.getElementById("prof-remote-repo").value = p.remote_pipeline_root || "";
  document.getElementById("prof-env-act").value = p.env_activate || "";
  document.getElementById("prof-scheduler").value = p.scheduler || "slurm";
  document.getElementById("prof-partition").value = p.partition || "";
  document.getElementById("prof-account").value = p.account || "";
  document.getElementById("prof-gpus").value = p.gpus ?? 1;
  document.getElementById("prof-gpu-type").value = p.gpu_type || "";
  document.getElementById("prof-cpus").value = p.cpus_per_task ?? 8;
  document.getElementById("prof-mem").value = p.mem_gb ?? 32;
  document.getElementById("prof-walltime").value = p.walltime || "24:00:00";
  document.getElementById("prof-modules").value = (p.module_loads || []).join("\n");
  document.getElementById("prof-directives").value = (p.extra_directives || []).join("\n");
  document.getElementById("btn-prof-delete").disabled = p.id === "local";

  toggleProfileKindSections();
}

function toggleProfileKindSections() {
  const kind = document.getElementById("prof-kind").value;
  document.getElementById("prof-ssh-section").classList.toggle("hidden", kind === "local");
  document.getElementById("prof-scheduler-section").classList.toggle("hidden", kind !== "hpc");
}

function readProfileForm() {
  return {
    id: document.getElementById("prof-id").value.trim(),
    name: document.getElementById("prof-name").value.trim() || "Compute Profile",
    kind: document.getElementById("prof-kind").value,
    host: document.getElementById("prof-host").value.trim(),
    user: document.getElementById("prof-user").value.trim(),
    port: Number(document.getElementById("prof-port").value) || 22,
    ssh_key_path: document.getElementById("prof-key").value.trim(),
    remote_data_root: document.getElementById("prof-remote-data").value.trim(),
    remote_pipeline_root: document.getElementById("prof-remote-repo").value.trim(),
    env_activate: document.getElementById("prof-env-act").value.trim(),
    scheduler: document.getElementById("prof-scheduler").value,
    partition: document.getElementById("prof-partition").value.trim(),
    account: document.getElementById("prof-account").value.trim(),
    gpus: Number(document.getElementById("prof-gpus").value) || 0,
    gpu_type: document.getElementById("prof-gpu-type").value.trim(),
    cpus_per_task: Number(document.getElementById("prof-cpus").value) || 8,
    mem_gb: Number(document.getElementById("prof-mem").value) || 32,
    walltime: document.getElementById("prof-walltime").value.trim() || "24:00:00",
    module_loads: document
      .getElementById("prof-modules")
      .value.split("\n")
      .map((s) => s.trim())
      .filter(Boolean),
    extra_directives: document
      .getElementById("prof-directives")
      .value.split("\n")
      .map((s) => s.trim())
      .filter(Boolean),
  };
}

async function refreshScriptPreview() {
  const prof = readProfileForm();
  const steps = Array.from(document.querySelectorAll(".preview-step-cb:checked")).map((cb) => cb.value);
  const remoteCfg = prof.remote_data_root ? `${prof.remote_data_root.replace(/\/$/, "")}/config.yml` : "config.yml";
  try {
    const res = await apiPost("/api/compute/preview-script", {
      config_path: state.activeConfigPath,
      profile: prof,
      steps: steps.length > 0 ? steps : ["train"],
      remote_config_path: remoteCfg,
      job_name: `bp_${prof.id || "job"}`,
    });
    document.getElementById("hpc-script-preview").textContent = res.script;
  } catch (err) {
    document.getElementById("hpc-script-preview").textContent = `Preview error: ${err.message}`;
  }
}

function renderBacklogRuns(runs) {
  const wrap = document.getElementById("backlog-runs-wrap");
  const tbody = document.querySelector("#backlog-runs-table tbody");
  if (!wrap || !tbody) return;
  tbody.innerHTML = "";
  if (!runs || runs.length === 0) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  for (const r of runs) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono-caption">${escapeHtml(r.id)}</td>
      <td>${escapeHtml(r.profile_id)}</td>
      <td class="mono-caption">${escapeHtml(r.model_tag || "")}</td>
      <td><span class="hig-pill ${statusPillClass(r.status)}">${escapeHtml(r.status)}</span></td>
      <td>${r.batches_completed}</td>
      <td></td>
    `;
    if (r.status === "running") {
      const stopBtn = document.createElement("button");
      stopBtn.type = "button";
      stopBtn.className = "btn btn-danger-subtle btn-sm";
      stopBtn.textContent = "Stop";
      stopBtn.addEventListener("click", async () => {
        await apiPost(`/api/hpc/backlog/${encodeURIComponent(r.id)}/stop`, {});
        await refreshTrackStep();
      });
      tr.lastElementChild.appendChild(stopBtn);
    }
    tbody.appendChild(tr);
  }
}

function getBacklogBudgetParams() {
  const mode = document.getElementById("backlog-limit-mode").value;
  if (mode === "budget") {
    return { budget_gb: Number(document.getElementById("backlog-budget-gb").value) || 50.0, per_group: null };
  }
  if (mode === "group") {
    return { budget_gb: null, per_group: Number(document.getElementById("backlog-per-group").value) || 5 };
  }
  return { budget_gb: null, per_group: null };
}

function bindHpcEvents() {
  // Step 4: Train segmented controls & triggers
  document.querySelectorAll("[data-train-runon]").forEach((btn) => {
    btn.addEventListener("click", () => setTrainRunOn(btn.dataset.trainRunon));
  });

  document.querySelectorAll("[data-train-viewmode]").forEach((btn) => {
    btn.addEventListener("click", () => setTrainViewMode(btn.dataset.trainViewmode));
  });

  document.getElementById("btn-train-manage-servers").addEventListener("click", openComputeProfilesModal);
  document.getElementById("btn-track-manage-servers").addEventListener("click", openComputeProfilesModal);

  document.getElementById("btn-train-rebuild-lp").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await apiPost("/api/annotator/build-lp", {
        config_path: state.activeConfigPath,
        force: true,
      });
      showToast("Rebuilding Lightning Pose dataset...");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-run-train").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    const existing = (state.configSnapshot && state.configSnapshot.config) || {};
    const nModels = Math.max(1, Math.min(5, Number(document.getElementById("train-ensemble-n").value) || 3));
    const maxEpochs = Number(document.getElementById("cfg-lp-epochs").value) || 300;
    const isMv = trainViewMode === "multiview";

    try {
      await apiPut("/api/config", {
        config_path: state.activeConfigPath,
        config: {
          ensemble_size: nModels,
          lightning_pose: Object.assign({}, existing.lightning_pose || {}, {
            multiview: isMv,
            max_epochs: maxEpochs,
            backbone: document.getElementById("cfg-lp-backbone").value.trim() || "resnet50_animal_ap10k",
            image_height: Number(document.getElementById("cfg-lp-h").value) || 256,
            image_width: Number(document.getElementById("cfg-lp-w").value) || 256,
          }),
        },
      });

      const slots = Array.from(document.querySelectorAll(".train-slot-cb:checked")).map((cb) => Number(cb.value));
      const profileId = trainRunOn === "remote"
        ? (document.getElementById("train-profile-select").value || "local")
        : "local";

      if (trainRunOn === "remote" && profileId === "local") {
        showToast("Add or select a remote server profile first.", true);
        openComputeProfilesModal();
        return;
      }

      const res = await apiPost("/api/pipeline/run", {
        config_path: state.activeConfigPath,
        target_type: "step",
        target_name: "train",
        profile_id: profileId,
        multiview: isMv,
        train_n: nModels,
        max_epochs: maxEpochs,
        force: document.getElementById("train-force").checked,
        slots: slots.length > 0 ? slots : null,
      });
      showToast(trainRunOn === "remote" ? "Submitted remote training job." : "Started pose model training.");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(`Training launch failed: ${err.message}`, true);
    }
  });

  // Step 5: Track segmented controls & sequence / sub-steps
  document.querySelectorAll("[data-track-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setTrackMode(btn.dataset.trackMode));
  });

  document.getElementById("btn-run-track-sequence").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    const existing = (state.configSnapshot && state.configSnapshot.config) || {};
    const smoothVal = Number(document.getElementById("cfg-lp-smooth").value) || 10.0;
    const slots = Array.from(document.querySelectorAll(".track-slot-cb:checked")).map((cb) => Number(cb.value));

    try {
      await apiPut("/api/config", {
        config_path: state.activeConfigPath,
        config: {
          lightning_pose: Object.assign({}, existing.lightning_pose || {}, {
            smooth_param: smoothVal,
          }),
        },
      });

      const res = await apiPost("/api/pipeline/run-sequence", {
        config_path: state.activeConfigPath,
        steps: ["predict", "eks", "eks2anipose"],
        profile_id: "local",
        force: document.getElementById("track-force").checked,
        slots: slots.length > 0 ? slots : null,
      });
      showToast("Started 2D prediction, Kalman smoothing, and 2D formatting.");
      await focusJobInTerminal(res.job);
    } catch (err) {
      showToast(`Tracking launch failed: ${err.message}`, true);
    }
  });

  document.querySelectorAll("[data-track-substep]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.activeConfigPath) return;
      const stepName = btn.dataset.trackSubstep;
      const slots = Array.from(document.querySelectorAll(".track-slot-cb:checked")).map((cb) => Number(cb.value));
      try {
        const res = await apiPost("/api/pipeline/run", {
          config_path: state.activeConfigPath,
          target_type: "step",
          target_name: stepName,
          profile_id: "local",
          force: document.getElementById("track-force").checked,
          slots: slots.length > 0 ? slots : null,
        });
        showToast(`Started ${stepName}...`);
        await focusJobInTerminal(res.job);
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  // HPC Backlog Loop & Remote Cleanup
  document.getElementById("backlog-limit-mode").addEventListener("change", (ev) => {
    const m = ev.target.value;
    document.getElementById("backlog-budget-row").classList.toggle("hidden", m !== "budget");
    document.getElementById("backlog-group-row").classList.toggle("hidden", m !== "group");
  });

  document.getElementById("btn-backlog-preview").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await apiPost("/api/hpc/backlog/preview", {
        config_path: state.activeConfigPath,
        ...getBacklogBudgetParams(),
      });
      const gib = (res.selected_bytes / (1024 ** 3)).toFixed(2);
      const box = document.getElementById("backlog-preview-box");
      box.classList.remove("hidden");
      box.textContent =
        `Selected ${res.selected.length} of ${res.total_untracked} untracked trial(s) (${gib} GiB; ${res.remaining} remaining for later batches).`;
    } catch (err) {
      showToast(`Batch preview failed: ${err.message}`, true);
    }
  });

  document.getElementById("btn-backlog-start").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    try {
      const res = await apiPost("/api/hpc/backlog/start", {
        config_path: state.activeConfigPath,
        profile_id: document.getElementById("backlog-profile-select").value,
        dry_run: document.getElementById("backlog-dry-run").checked,
        auto_cleanup: document.getElementById("backlog-auto-cleanup").checked,
        ...getBacklogBudgetParams(),
      });
      showToast(`Started HPC batch loop (${res.run.id}).`);
      await focusJobInTerminal(res.job);
      await refreshTrackStep();
    } catch (err) {
      showToast(`Could not start HPC batch loop: ${err.message}`, true);
    }
  });

  document.getElementById("btn-cleanup-dryrun").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    const outBox = document.getElementById("cleanup-output-box");
    outBox.classList.remove("hidden");
    outBox.textContent = "Checking remote trial directories for verified 3D trajectories...";
    try {
      const res = await apiPost("/api/hpc/cleanup", {
        config_path: state.activeConfigPath,
        profile_id: document.getElementById("backlog-profile-select").value,
        confirm_delete: false,
      });
      const dryBytes = res.would_free_bytes ?? res.freed_bytes ?? 0;
      const mb = (dryBytes / (1024 ** 2)).toFixed(2);
      const msg = res.error || res.message || "";
      const list = (res.files || []).join("\n") || "No eligible remote videos found.";
      outBox.textContent = `Audit complete: ${res.files ? res.files.length : 0} video(s) eligible (${mb} MiB)\n${msg ? msg + "\n" : ""}${list}`;
      document.getElementById("btn-cleanup-confirm").disabled = !(res.files && res.files.length > 0);
    } catch (err) {
      outBox.textContent = `Cleanup audit failed: ${err.message}`;
    }
  });

  document.getElementById("btn-cleanup-confirm").addEventListener("click", async () => {
    const outBox = document.getElementById("cleanup-output-box");
    outBox.classList.remove("hidden");
    try {
      const res = await apiPost("/api/hpc/cleanup", {
        config_path: state.activeConfigPath,
        profile_id: document.getElementById("backlog-profile-select").value,
        confirm_delete: true,
      });
      const mb = (res.freed_bytes / (1024 ** 2)).toFixed(2);
      outBox.textContent = `Removed ${(res.files || []).length} verified remote video(s), freeing ${mb} MiB.`;
      document.getElementById("btn-cleanup-confirm").disabled = true;
    } catch (err) {
      outBox.textContent = `Remote deletion failed: ${err.message}`;
    }
  });

  // Compute Profiles Modal controls
  document.getElementById("hpc-profile-select").addEventListener("change", (ev) => {
    selectedProfileId = ev.target.value;
    populateProfileForm(selectedProfileId);
    refreshScriptPreview();
  });

  document.getElementById("btn-hpc-new-profile").addEventListener("click", () => {
    selectedProfileId = "";
    populateProfileForm("__new__");
    document.getElementById("prof-id").disabled = false;
    document.getElementById("prof-id").value = "slurm-cluster";
    document.getElementById("prof-name").value = "HPC Slurm Cluster";
    document.getElementById("prof-kind").value = "hpc";
    toggleProfileKindSections();
    refreshScriptPreview();
  });

  document.getElementById("prof-kind").addEventListener("change", () => {
    toggleProfileKindSections();
    refreshScriptPreview();
  });

  document.querySelectorAll(".preview-step-cb").forEach((cb) => {
    cb.addEventListener("change", refreshScriptPreview);
  });

  document.getElementById("btn-prof-preview-script").addEventListener("click", refreshScriptPreview);

  document.getElementById("btn-prof-save").addEventListener("click", async () => {
    const prof = readProfileForm();
    try {
      const res = await apiPost("/api/compute/profiles", {
        config_path: state.activeConfigPath,
        profile: prof,
      });
      selectedProfileId = res.saved_id;
      showToast(`Saved server profile '${prof.name}'.`);
      await reloadWorkspace();
      await refreshComputeProfilesModal();
    } catch (err) {
      showToast(`Could not save profile: ${err.message}`, true);
    }
  });

  document.getElementById("btn-prof-delete").addEventListener("click", async () => {
    const id = document.getElementById("prof-id").value.trim();
    if (!id || id === "local") return;
    try {
      const q = state.activeConfigPath ? `?config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
      await apiDelete(`/api/compute/profiles/${encodeURIComponent(id)}${q}`);
      selectedProfileId = "local";
      showToast(`Deleted server profile '${id}'.`);
      await reloadWorkspace();
      await refreshComputeProfilesModal();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-prof-test").addEventListener("click", async () => {
    const out = document.getElementById("prof-test-output");
    out.textContent = "Testing SSH and scheduler connectivity...";
    try {
      const res = await apiPost("/api/compute/test-profile", { profile: readProfileForm() });
      out.textContent = `${res.ok ? "Connected" : "Check Failed"}: ${res.message || ""} ${res.stdout ? "· " + res.stdout : ""}`;
    } catch (err) {
      out.textContent = `Connection test error: ${err.message}`;
    }
  });
}
