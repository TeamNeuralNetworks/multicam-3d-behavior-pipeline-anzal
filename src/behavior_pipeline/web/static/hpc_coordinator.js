import {
  activeWorkspaceJob,
  apiDelete,
  apiGet,
  apiPost,
  apiPut,
  escapeHtml,
  focusJobInTerminal,
  getStepStatus,
  getWorkspaceConfig,
  openComputeProfilesModal,
  refreshPipelineStatus,
  registerGateSync,
  reloadWorkspace,
  renderStepFooter,
  runButtonAction,
  selectedTrials,
  setButtonGate,
  setInlineSaveBadge,
  showToast,
  state,
  statusPillClass,
  switchView,
  waitForJob,
} from "./app.js";
import { drawLossChart } from "./reports_envs.js";

let hpcProfiles = [];
let selectedProfileId = "local";
let trainRunOn = "local"; // "local" | "remote"
let trainViewMode = "multiview"; // "multiview" | "singleview"
let trainDraftContext = null;
let trackMode = "local"; // "local" | "remote_session" | "hpc"
let remoteSessions = [];
let sessionStatusByProfile = {};
let activeLogModalSessionId = null;
let cleanupAuditId = null;
let remoteRefreshPending = false;
let backlogRuns = [];
const queuedDownloads = new Set();
const failedDownloads = new Set();

export function initHpcCoordinator() {
  mountStep4Train();
  mountStep5Track();
  mountComputeProfilesSheet();
  bindHpcEvents();
  registerGateSync(syncHpcPrerequisiteGates);
  syncHpcPrerequisiteGates();
  setInterval(() => {
    if (!document.hidden && !document.getElementById("modal-cluster-jobs").classList.contains("hidden") &&
        remoteSessions.some((session) => !["COMPLETED", "FAILED", "CANCELLED"].includes(session.status))) {
      refreshRemoteSessions({ refreshRemote: true, discover: false });
    }
  }, 10000);
}

function mountStep4Train() {
  const mount = document.getElementById("step-train-mount");
  mount.innerHTML = `
    <div class="step-header">
      <div>
        <div class="step-eyebrow">Step 4 of 8</div>
        <h1 id="heading-step-train">Train Pose Model</h1>
        <p class="step-subtitle">Train a multi-camera or single-camera Lightning Pose ensemble locally or submit a disconnect-safe job to a remote GPU server or HPC cluster.</p>
      </div>
    </div>

    <div id="train-storage-strip" class="storage-context-strip hidden"></div>

    <div class="hig-card">
      <div class="form-field">
        <span class="field-title">Run On</span>
        <div>
          <div class="segmented-control" role="tablist" aria-label="Training target">
            <button type="button" class="seg-btn active" data-train-runon="local" title="Train directly on this machine's local GPU">This Computer</button>
            <button type="button" class="seg-btn" data-train-runon="remote" title="Stage training inputs over SSH and submit a detached Slurm or tmux job on a remote GPU server">Cluster</button>
          </div>
        </div>
      </div>

      <div id="train-remote-row" class="server-status-strip hidden">
        <div class="server-strip-top">
          <div class="server-strip-controls">
            <label for="train-profile-select" class="field-title" style="margin-right: 4px;">Target Server</label>
            <select id="train-profile-select" aria-label="Training target server" title="Choose the configured SSH GPU server or HPC cluster profile"></select>
            <span id="train-conn-pill" class="hig-pill pill-neutral" title="Current SSH connectivity status for the selected target server">
              <span class="health-dot dot-warn" aria-hidden="true"></span>
              <span>Checking</span>
            </span>
          </div>
          <div class="inline-row">
            <button id="btn-train-connect" class="btn btn-secondary btn-sm" type="button" title="Establish or verify the multiplexed SSH session to this server">Connect</button>
            <button id="btn-train-manage-servers" class="btn btn-secondary btn-sm" type="button" title="Open Compute Server Profiles to add or edit SSH and Slurm settings">Manage Servers...</button>
          </div>
        </div>
        <div class="server-strip-top">
          <span class="persistence-note-pill">Survives closing browser &amp; UI via Slurm / detached tmux</span>
          <div class="inline-row">
            <select id="train-session-mode" class="btn-sm" style="height: 30px; font-size: 12.5px;" aria-label="Session persistence mode" title="Choose how the remote training job stays alive when disconnected">
              <option value="">Profile Default Mode</option>
              <option value="slurm">Slurm Batch (sbatch)</option>
              <option value="tmux">Detached tmux Session</option>
            </select>
            <label class="checkbox-row" style="font-size: 12.5px;" title="Upload the local Lightning Pose training dataset and config.yml before submitting">
              <input type="checkbox" id="train-sync-before" checked title="Toggle pre-submission upload of local training dataset" />
              <span>Upload local training inputs</span>
            </label>
          </div>
        </div>
      </div>

      <div class="form-grid-2" style="align-items: end;">
        <div class="form-field">
          <span class="field-title">
            Tracking Mode
            <span class="help-tip" tabindex="0" data-tip="Multi-View trains a single multi-camera model using cross-view geometric consistency (_mv tag). Single-View trains an independent 2D network per camera (_sv tag).">?</span>
          </span>
          <div>
            <div class="segmented-control" role="tablist" aria-label="Tracking architecture">
              <button type="button" class="seg-btn active" data-train-viewmode="multiview" title="Joint multi-camera model leveraging cross-view geometric consistency (_mv)">Multi-View</button>
              <button type="button" class="seg-btn" data-train-viewmode="singleview" title="Independent 2D network per camera view (_sv)">Single-View</button>
            </div>
          </div>
        </div>

        <div class="form-field">
          <label for="train-ensemble-n">
            Ensemble Size (Models)
            <span class="help-tip" tabindex="0" data-tip="Number of differently seeded model slots (model_0 .. model_N-1) trained so Ensemble Kalman Smoothing (EKS) can weight predictions by ensemble variance.">?</span>
          </label>
          <input id="train-ensemble-n" type="number" min="1" max="5" value="3" title="Number of independent random-seed models (1-5) to train for EKS smoothing (3+ recommended)" />
        </div>
      </div>

      <details class="hig-disclosure">
        <summary title="Expand to configure maximum epochs, ResNet/ViT backbone, input resolution, or individual model slots">Advanced Training Options</summary>
        <div class="disclosure-body">
          <div class="form-grid-3">
            <div class="form-field">
              <label for="cfg-lp-epochs">Maximum Epochs</label>
              <input id="cfg-lp-epochs" type="number" min="1" value="300" title="Upper bound on training epochs per model slot (early stopping halts sooner if validation plateaus)" />
            </div>
            <div class="form-field">
              <label for="cfg-lp-backbone">Backbone Network</label>
              <input id="cfg-lp-backbone" type="text" value="resnet50_animal_ap10k" title="Pretrained Lightning Pose feature extractor (for example, resnet50_animal_ap10k or resnet50)" />
            </div>
            <div class="form-field">
              <label for="cfg-lp-h">Image Size (Height x Width)</label>
              <div class="input-action-row">
                <input id="cfg-lp-h" type="number" min="64" step="32" value="256" title="Resized input frame height in pixels (multiple of 32)" />
                <input id="cfg-lp-w" type="number" min="64" step="32" value="256" aria-label="Image width" title="Resized input frame width in pixels (multiple of 32)" />
              </div>
            </div>
          </div>

          <div class="inline-row" style="margin-top: 12px; justify-content: space-between;">
            <div class="inline-row">
              <span class="field-title">Model Slots:</span>
              <label class="checkbox-row" title="Target ensemble slot 0"><input type="checkbox" class="train-slot-cb" value="0" /> 0</label>
              <label class="checkbox-row" title="Target ensemble slot 1"><input type="checkbox" class="train-slot-cb" value="1" /> 1</label>
              <label class="checkbox-row" title="Target ensemble slot 2"><input type="checkbox" class="train-slot-cb" value="2" /> 2</label>
              <label class="checkbox-row" title="Target ensemble slot 3"><input type="checkbox" class="train-slot-cb" value="3" /> 3</label>
              <label class="checkbox-row" title="Target ensemble slot 4"><input type="checkbox" class="train-slot-cb" value="4" /> 4</label>
              <label class="checkbox-row" style="margin-left: 8px;" title="Retrain slots even if a completed checkpoint already exists in the Trained Models Folder">
                <input type="checkbox" id="train-force" title="Toggle forced model retraining" />
                <span>Re-train completed models</span>
              </label>
            </div>
            <button id="btn-train-rebuild-lp" class="btn btn-secondary btn-sm" type="button" title="Save modified architecture/image-size settings and regenerate the Lightning Pose training scaffold">Rebuild LP Dataset</button>
          </div>
          <p class="field-hint">Selecting model slots reruns those slots. With no slots selected, re-training uses the requested ensemble size.</p>
        </div>
      </details>

      <div class="cta-row">
        <span id="train-status-caption" class="subtle-caption">Trains ensemble members with distinct random seeds for uncertainty-weighted smoothing.</span>
        <div class="save-feedback-group">
          <span id="train-config-status" class="hig-pill pill-neutral" role="status" aria-live="polite" title="Indicates whether the active architecture and view mode match the prepared Lightning Pose dataset">Ready</span>
          <button id="btn-run-train" class="btn btn-primary" type="button" title="Start training the pose ensemble and save checkpoints into the Trained Models Folder">Train Pose Model</button>
        </div>
      </div>
    </div>

    <button id="btn-train-refresh-sessions" class="btn btn-secondary btn-sm cluster-jobs-link" type="button" title="View active and completed remote training and tracking jobs">Cluster Jobs</button>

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
        <p class="step-subtitle">Run batched 2D pose inference, Ensemble Kalman Smoothing, and export 2D coordinates locally or on a remote HPC cluster.</p>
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

    <div id="track-storage-strip" class="storage-context-strip hidden"></div>

    <div class="hig-card">
      <div class="form-field">
        <span class="field-title">Where to run tracking</span>
        <div>
          <div class="segmented-control" role="group" aria-label="Tracking location">
            <button type="button" class="seg-btn active" data-track-mode="local" aria-pressed="true" title="Run 2D pose prediction and Kalman smoothing on this machine">This Computer</button>
            <button type="button" id="btn-track-cluster" class="seg-btn" data-track-mode="remote_session" aria-pressed="false" title="Run detached batch tracking or quota-aware backlog streaming on a remote SSH/HPC server">Cluster</button>
          </div>
        </div>
      </div>
      <div id="track-cluster-job-type" class="form-field hidden">
        <span class="field-title">Cluster job type</span>
        <div>
          <div class="segmented-control" role="group" aria-label="Cluster job type">
            <button type="button" class="seg-btn" data-track-mode="remote_session" title="Submit a single detached Slurm or tmux tracking session for the active dataset">One Job</button>
            <button type="button" class="seg-btn" data-track-mode="hpc" title="Automatically stream untracked trials in disk-quota-bounded batches, pull results, and optionally clean remote scratch">Process a Backlog</button>
          </div>
        </div>
      </div>

      <!-- Pane 1: Local Execution -->
      <div id="track-local-pane">
        <p id="track-local-summary" class="subtle-caption" style="margin-top: 8px;">
          Sequentially executes 2D ensemble prediction, Kalman smoothing, and Anipose 2D formatting on all selected trials.
        </p>

        <details class="hig-disclosure">
          <summary title="Expand to adjust EKS smoothness, target individual model slots, or run a single sub-step">Run Individual Sub-steps &amp; Options</summary>
          <div class="disclosure-body">
            <div class="form-grid-2">
              <div class="form-field">
                <label for="cfg-lp-smooth">
                  Kalman Smoothness Parameter
                  <span class="help-tip" tabindex="0" data-tip="Ensemble Kalman Smoother (EKS) temporal smoothness strength. Higher values enforce stronger temporal continuity; lower values follow rapid movements more tightly.">?</span>
                </label>
                <input id="cfg-lp-smooth" type="number" step="any" value="10.0" title="Temporal smoothing strength passed to Ensemble Kalman Smoother (default 10.0)" />
              </div>
              <div class="form-field" style="justify-content: flex-end;">
                <label class="checkbox-row" title="Recompute 2D predictions, EKS outputs, or formatted H5 poses even if already completed (--force)">
                  <input type="checkbox" id="track-force" title="Toggle forced re-execution of completed tracking sub-steps" />
                  <span>Re-run completed sub-steps</span>
                </label>
              </div>
            </div>

            <div class="inline-row" style="margin: 10px 0 14px;">
              <span class="field-title">Model Slots:</span>
              <label class="checkbox-row" title="Target ensemble slot 0"><input type="checkbox" class="track-slot-cb" value="0" /> 0</label>
              <label class="checkbox-row" title="Target ensemble slot 1"><input type="checkbox" class="track-slot-cb" value="1" /> 1</label>
              <label class="checkbox-row" title="Target ensemble slot 2"><input type="checkbox" class="track-slot-cb" value="2" /> 2</label>
              <label class="checkbox-row" title="Target ensemble slot 3"><input type="checkbox" class="track-slot-cb" value="3" /> 3</label>
              <label class="checkbox-row" title="Target ensemble slot 4"><input type="checkbox" class="track-slot-cb" value="4" /> 4</label>
            </div>
            <p class="field-hint">Selecting model slots reruns prediction or smoothing for those slots.</p>

            <div class="inline-row">
              <button type="button" class="btn btn-secondary btn-sm" data-track-substep="predict" title="Run 2D keypoint inference only across selected trials">Predict</button>
              <button type="button" class="btn btn-secondary btn-sm" data-track-substep="eks" title="Run Ensemble Kalman Smoothing only on existing model predictions">Smooth (EKS)</button>
              <button type="button" class="btn btn-secondary btn-sm" data-track-substep="eks2anipose" title="Convert smoothed 2D CSVs into Anipose pose-2d H5 files ready for triangulation">Format 2D</button>
              <button type="button" class="btn btn-secondary btn-sm" data-track-substep="label-videos" title="Render 2D keypoint overlay MP4s for visual quality inspection">Render Labeled Videos</button>
            </div>
          </div>
        </details>

        <div class="cta-row">
          <span id="track-ready-caption" class="subtle-caption">0 verified trials queued</span>
          <button id="btn-run-track-sequence" class="btn btn-primary" type="button" title="Run Predict, Smooth (EKS), and Format 2D sequentially across all selected trials">Track Selected Trials</button>
        </div>
      </div>

      <!-- Pane 2: Disconnect-Safe Remote Session (tmux / Slurm) -->
      <div id="track-remote-session-pane" class="hidden">
        <div class="server-status-strip" style="margin-top: 8px;">
          <div class="server-strip-top">
            <div class="server-strip-controls">
              <label for="track-session-profile-select" class="field-title" style="margin-right: 4px;">Target Server</label>
              <select id="track-session-profile-select" aria-label="Remote tracking server"></select>
              <span id="track-session-conn-pill" class="hig-pill pill-neutral">
                <span class="health-dot dot-warn" aria-hidden="true"></span>
                <span>Checking</span>
              </span>
            </div>
            <div class="inline-row">
              <button id="btn-track-session-connect" class="btn btn-secondary btn-sm" type="button" title="Establish or verify the multiplexed SSH connection to this server">Connect</button>
              <button id="btn-track-session-manage-servers" class="btn btn-secondary btn-sm" type="button" title="Open Compute Server Profiles to add or edit remote SSH/HPC servers">Manage Servers...</button>
            </div>
          </div>
          <div class="server-strip-top">
            <span class="persistence-note-pill">Survives closing browser &amp; UI via Slurm / detached tmux</span>
            <div class="inline-row">
              <select id="track-session-mode" class="btn-sm" style="height: 30px; font-size: 12.5px;" aria-label="Tracking session persistence mode" title="Select how the remote tracking session persists when disconnected">
                <option value="">Profile Default Mode</option>
                <option value="slurm">Slurm Batch (sbatch)</option>
                <option value="tmux">Detached tmux Session</option>
              </select>
              <label class="checkbox-row" style="font-size: 12.5px;" title="Upload selected local trial MP4s, trained model checkpoints, and calibration files before submitting">
                <input type="checkbox" id="track-session-sync" checked title="Toggle pre-submission upload of local trials and model checkpoints" />
                <span>Upload local trials and dependencies</span>
              </label>
            </div>
          </div>
        </div>

        <div class="form-field">
          <span class="field-title">Pipeline Steps in Detached Session</span>
          <div class="inline-row" style="margin-top: 4px;">
            <label class="checkbox-row" title="Include 2D ensemble prediction"><input type="checkbox" class="track-remote-step-cb" value="predict" checked /> Predict</label>
            <label class="checkbox-row" title="Include Ensemble Kalman Smoothing"><input type="checkbox" class="track-remote-step-cb" value="eks" checked /> Smooth (EKS)</label>
            <label class="checkbox-row" title="Include conversion to Anipose 2D H5 format"><input type="checkbox" class="track-remote-step-cb" value="eks2anipose" checked /> Format 2D</label>
            <label class="checkbox-row" title="Include 3D triangulation (requires calibrated cameras)"><input type="checkbox" class="track-remote-step-cb" value="triangulate" /> Triangulate 3D</label>
            <label class="checkbox-row" style="margin-left: 8px;" title="Pass --force so completed remote outputs are recomputed">
              <input type="checkbox" id="track-remote-force" title="Toggle forced remote re-execution" />
              <span>Force re-run</span>
            </label>
          </div>
        </div>

        <div class="cta-row">
          <span class="subtle-caption">Submits a detached cluster or tmux session; reconnect later to inspect logs or pull results.</span>
          <button id="btn-submit-detached-track" class="btn btn-primary" type="button" title="Stage inputs and submit a disconnect-safe remote tracking job">Submit Tracking Job</button>
        </div>
      </div>

      <!-- Pane 3: Automated Quota-Aware HPC Batch Loop -->
      <div id="track-hpc-pane" class="hidden">
        <div class="server-status-strip" style="margin-top: 8px;">
          <div class="server-strip-top">
            <div class="server-strip-controls">
              <label for="backlog-profile-select" class="field-title" style="margin-right: 4px;">Target Server</label>
              <select id="backlog-profile-select" aria-label="Backlog target server" title="Choose the remote HPC profile used to stream untracked trial batches"></select>
              <span id="backlog-conn-pill" class="hig-pill pill-neutral" title="Current SSH connectivity status for the selected target server">
                <span class="health-dot dot-warn" aria-hidden="true"></span>
                <span>Checking</span>
              </span>
            </div>
            <div class="inline-row">
              <button id="btn-backlog-connect" class="btn btn-secondary btn-sm" type="button" title="Establish or verify the multiplexed SSH session to this server">Connect</button>
              <button id="btn-track-manage-servers" class="btn btn-secondary btn-sm" type="button" title="Open Compute Server Profiles to add or edit remote SSH/HPC servers">Manage Servers...</button>
            </div>
          </div>
          <div class="server-strip-top">
            <span class="persistence-note-pill">Survives closing browser &amp; UI via Slurm / detached tmux</span>
            <span class="subtle-caption">Streams untracked chunks within remote scratch storage limits</span>
          </div>
        </div>

        <div class="form-grid-2" style="margin-top: 12px;">
          <div class="form-field">
            <label for="backlog-limit-mode">
              Batch Policy
              <span class="help-tip" tabindex="0" data-tip="Controls how untracked trials are grouped into batches so remote scratch storage never overflows.">?</span>
            </label>
            <select id="backlog-limit-mode" title="Choose how untracked trials are partitioned into upload batches">
              <option value="budget">Disk Quota Cap</option>
              <option value="group">Trials per Experiment</option>
              <option value="all">All Untracked Trials</option>
            </select>
          </div>

          <div class="form-field" id="backlog-budget-row">
            <label for="backlog-budget-gb">Maximum Trial Upload per Batch (GiB)</label>
            <input id="backlog-budget-gb" type="number" step="0.1" min="0.1" value="50.0" title="Maximum total MP4 size uploaded in a single HPC batch (GiB)" />
          </div>

          <div class="form-field hidden" id="backlog-group-row">
            <label for="backlog-per-group">Trials per Experiment</label>
            <input id="backlog-per-group" type="number" min="1" value="5" title="Maximum number of untracked trials uploaded per experiment subfolder in each batch" />
          </div>
        </div>

        <div class="inline-row" style="margin: 10px 0;">
          <label class="checkbox-row" title="Compute and inspect the planned batch manifest locally without opening an SSH connection">
            <input type="checkbox" id="backlog-dry-run" title="Toggle local dry-run batch preview" />
            <span>Preview the first batch without connecting</span>
          </label>
        </div>

        <div id="backlog-preview-box" class="field-hint hidden" style="margin: 8px 0;"></div>

        <details class="hig-disclosure">
          <summary title="Expand to audit and delete remote raw MP4s only after verified 3D trajectories are saved locally">Remote Disk Cleanup</summary>
          <div class="disclosure-body">
            <p class="field-hint" style="margin-top: 0; margin-bottom: 10px;">
              Audits remote trial folders that already have verified 3D trajectories on disk before allowing raw MP4 deletion.
            </p>
            <div class="inline-row">
              <label for="cleanup-session-select">Cleanup workspace</label>
              <select id="cleanup-session-select" title="Select the remote batch workspace or server data root to audit for cleanup"><option value="">Server data root</option></select>
              <button id="btn-cleanup-dryrun" class="btn btn-secondary btn-sm" type="button" title="Step 1: Verify byte-for-byte local 3D trajectory provenance before approving any remote MP4 deletion">1. Run Cleanup Audit</button>
              <button id="btn-cleanup-confirm" class="btn btn-danger-subtle btn-sm" type="button" disabled title="Step 2: Permanently delete only remote MP4s that passed the cleanup audit">2. Confirm Delete Verified Videos</button>
              <button id="btn-cleanup-discard" class="btn btn-secondary btn-sm hidden" type="button" title="Cancel the pending cleanup approval without deleting remote files">Discard Approval</button>
            </div>
            <pre id="cleanup-output-box" class="code-block hidden" style="margin-top: 10px; max-height: 180px;"></pre>
            <label class="checkbox-row" title="Automatically delete staged remote MP4s after each batch's 3D trajectories are downloaded and locally verified">
              <input type="checkbox" id="backlog-auto-cleanup" title="Toggle automatic post-verification remote MP4 cleanup" />
              <span>Allow this backlog to remove remote videos after local 3D verification</span>
            </label>
          </div>
        </details>

        <div class="cta-row">
          <span class="subtle-caption">A saved batch resumes when the dataset, model, and server match.</span>
          <div class="inline-row">
            <button id="btn-backlog-preview" class="btn btn-secondary" type="button" title="Inspect which untracked trials and total GiB will be included in the next batch">Preview Batch</button>
            <button id="btn-backlog-start" class="btn btn-primary" type="button" title="Start or resume automated quota-bounded batch upload, remote tracking, and result download">Start or Resume Backlog</button>
          </div>
        </div>
      </div>
    </div>

    <button id="btn-track-refresh-sessions" class="btn btn-secondary btn-sm cluster-jobs-link" type="button" title="View active and completed remote training and tracking jobs">Cluster Jobs</button>

    ${renderStepFooter("step-ingest", "Import", "step-triangulate", "Reconstruct 3D")}
  `;
}

function mountComputeProfilesSheet() {
  const mount = document.getElementById("compute-profiles-sheet-mount");
  mount.innerHTML = `
    <div class="card-header-row">
      <div class="inline-row">
        <label for="hpc-profile-select" class="field-title">Saved Server</label>
        <select id="hpc-profile-select" style="min-width: 230px;" title="Select a saved server or cluster profile to inspect or edit"></select>
      </div>
      <button id="btn-hpc-new-profile" class="btn btn-secondary btn-sm" type="button" title="Initialize a new SSH GPU server or HPC cluster profile">New Server Profile</button>
    </div>

    <div class="form-grid-3">
      <div class="form-field">
        <label for="prof-name">Display Name</label>
        <input id="prof-name" type="text" placeholder="University Slurm A100" title="Human-readable server name shown across Training, Tracking, and System menus" />
      </div>
      <div class="form-field">
        <label for="prof-id">Profile Identifier</label>
        <input id="prof-id" type="text" placeholder="cluster-a100" title="Unique short identifier used in compute_profiles.json and remote session records" />
      </div>
      <div class="form-field">
        <label for="prof-kind">Server Type</label>
        <select id="prof-kind" title="Local Workstation runs locally; SSH GPU Server targets a standalone Linux host; HPC Cluster uses Slurm, SGE, or PBS">
          <option value="local">Local Workstation</option>
          <option value="ssh">SSH GPU Server</option>
          <option value="hpc">HPC Cluster (Slurm / SGE / PBS)</option>
        </select>
      </div>
    </div>

    <div id="prof-ssh-section" class="hidden">
      <div class="hig-section-label">Connection &amp; Session Login</div>
      <div class="form-grid-3">
        <div class="form-field">
          <label for="prof-host">Host</label>
          <input id="prof-host" type="text" placeholder="login.hpc.university.edu" title="Hostname or IP address of the remote SSH server or HPC login node" />
        </div>
        <div class="form-field">
          <label for="prof-user">Username &amp; Port</label>
          <div class="input-action-row">
            <input id="prof-user" type="text" placeholder="researcher" title="SSH username on the remote host" />
            <input id="prof-port" type="number" class="input-xs" value="22" aria-label="SSH port" title="SSH TCP port (default 22)" />
          </div>
        </div>
        <div class="form-field">
          <label for="prof-key">SSH Key Path</label>
          <input id="prof-key" type="text" placeholder="~/.ssh/id_ed25519 (optional)" title="Optional path to a private SSH key; leave empty to use SSH agent or default keys" />
        </div>
      </div>

      <div class="form-grid-2">
        <div class="form-field">
          <label for="prof-session-mode">Session Persistence Mode</label>
          <select id="prof-session-mode" title="Execution wrapper used so remote jobs survive closing the browser or stopping the local Web UI">
            <option value="auto">Auto (Slurm / Detached tmux)</option>
            <option value="slurm">Slurm Batch (sbatch)</option>
            <option value="tmux">Detached tmux Session</option>
            <option value="nohup">Background nohup</option>
          </select>
        </div>
        <div class="form-field" style="justify-content: flex-end;">
          <span class="subtle-caption">Detached Slurm and tmux sessions continue running if the browser or Web UI closes.</span>
        </div>
      </div>

      <!-- Interactive HPC Session Bar -->
      <div class="hpc-session-bar">
        <div class="inline-row">
          <span id="prof-session-pill" class="hig-pill pill-neutral" title="Current SSH connectivity and ControlMaster socket status">Not Connected</span>
          <span id="prof-session-detail" class="subtle-caption">Check or establish a multiplexed SSH session.</span>
        </div>
        <div class="inline-row">
          <button id="btn-prof-connect" class="btn btn-primary btn-sm" type="button" title="Save profile and open a 12-hour multiplexed SSH session (or display a 2FA terminal login command)">Connect SSH Session</button>
          <button id="btn-prof-disconnect" class="btn btn-secondary btn-sm" type="button" title="Close the active multiplexed SSH ControlMaster socket">Disconnect</button>
        </div>
      </div>

      <!-- Interactive 2FA / Duo Multiplexed Terminal Login Box -->
      <div id="prof-2fa-box" class="hpc-login-box hidden">
        <div class="inline-row" style="justify-content: space-between; margin-bottom: 6px;">
          <span class="subtle-caption" style="color: var(--text-primary); font-weight: 500;">
            Authenticate once in your terminal; this Web UI reuses the multiplexed SSH socket for 12 hours.
          </span>
          <button id="btn-copy-login-cmd" class="btn btn-secondary btn-sm" type="button" title="Copy the one-line SSH ControlMaster command to complete interactive 2FA or Duo login in a terminal">Copy Login Command</button>
        </div>
        <code id="prof-login-cmd" class="cmd-copy-line"></code>
      </div>

      <div class="hig-section-label">Remote Paths &amp; Environment Selection</div>
      <div class="form-grid-2">
        <div class="form-field">
          <label for="prof-remote-data">Remote Data Folder</label>
          <input id="prof-remote-data" type="text" placeholder="/scratch/user/behavior_data" title="Remote scratch or project directory where staged workspaces, trial recordings, and outputs are stored" />
          <label for="prof-quota-command">Quota Command</label>
          <input id="prof-quota-command" type="text" title="Optional command that prints available bytes. {path} is the batch directory." />
          <p class="field-hint">Scratch or project path on the server where staged runs and trial files are stored.</p>
        </div>
        <div class="form-field">
          <label for="prof-remote-repo">Remote Pipeline Folder</label>
          <input id="prof-remote-repo" type="text" placeholder="/home/user/behavior_pipeline" title="Path to the cloned behavior-pipeline repository on the remote host" />
          <p class="field-hint">Directory containing the cloned <code>behavior-pipeline</code> codebase on the remote host.</p>
        </div>
      </div>

      <div class="form-grid-2">
        <div class="form-field">
          <label for="prof-env-act">Environment Activation</label>
          <input id="prof-env-act" type="text" placeholder="conda activate behavior-pipeline" title="Shell command run inside batch or tmux scripts to activate the base behavior-pipeline Conda environment" />
        </div>
        <div class="form-field">
          <label for="prof-remote-env-picker">Remote Conda Environments</label>
          <div class="input-action-row">
            <select id="prof-remote-env-picker" title="Pick a discovered remote Conda environment to fill Environment Activation automatically">
              <option value="">Click Scan HPC Envs to list...</option>
            </select>
            <button id="btn-prof-scan-envs" class="btn btn-secondary btn-sm" type="button" title="Scan Conda environments installed on the remote server over SSH">Scan HPC Envs</button>
          </div>
        </div>
      </div>
    </div>

    <div id="prof-scheduler-section" class="hidden">
      <div class="hig-section-label">Cluster Resources</div>
      <div class="form-grid-3">
        <div class="form-field">
          <label for="prof-scheduler">Scheduler</label>
          <select id="prof-scheduler" title="Cluster batch workload manager used to generate job directives">
            <option value="slurm">Slurm</option>
            <option value="sge">SGE</option>
            <option value="pbs">PBS</option>
            <option value="custom">Custom</option>
          </select>
        </div>
        <div class="form-field">
          <label for="prof-partition">Partition</label>
          <input id="prof-partition" type="text" placeholder="gpu" title="Cluster queue or partition name (for example, gpu or a100)" />
        </div>
        <div class="form-field">
          <label for="prof-account">Account</label>
          <input id="prof-account" type="text" placeholder="neuro_lab" title="Optional institutional allocation or billing account (--account)" />
        </div>
      </div>

      <div class="form-grid-3">
        <div class="form-field">
          <label for="prof-gpus">GPUs &amp; GPU Type</label>
          <div class="input-action-row">
            <input id="prof-gpus" type="number" class="input-xs" min="0" value="1" aria-label="GPUs" title="Number of GPUs requested per job" />
            <input id="prof-gpu-type" type="text" placeholder="a100 (optional)" aria-label="GPU Type" title="Optional GPU hardware constraint (for example, a100, v100, or l40s)" />
          </div>
        </div>
        <div class="form-field">
          <label for="prof-cpus">CPUs &amp; Memory (GB)</label>
          <div class="input-action-row">
            <input id="prof-cpus" type="number" class="input-xs" min="1" value="8" aria-label="CPUs" title="CPU cores requested per task" />
            <input id="prof-mem" type="number" class="input-xs" min="4" value="32" aria-label="Memory GB" title="System RAM in gigabytes requested per job" />
          </div>
        </div>
        <div class="form-field">
          <label for="prof-walltime">Walltime</label>
          <input id="prof-walltime" type="text" value="24:00:00" title="Maximum batch job duration formatted as HH:MM:SS" />
        </div>
      </div>
    </div>

    <details class="hig-disclosure" id="prof-script-disclosure">
      <summary title="Expand to specify module loads, custom scheduler flags, and preview the generated batch script">Preview Generated Batch Script &amp; Module Loads</summary>
      <div class="disclosure-body">
        <div class="form-grid-2" style="margin-bottom: 12px;">
          <div class="form-field">
            <label for="prof-modules">
              Environment Modules (comma- or newline-separated)
              <span class="help-tip" tabindex="0" data-tip="Enter HPC module names separated by commas, semicolons, or newlines (for example: cuda/12.1, gcc/11.4). Each module is loaded before activating Conda.">?</span>
            </label>
            <textarea id="prof-modules" rows="2" placeholder="cuda/12.1, gcc/11.4" title="Environment module names passed to 'module load' prior to Conda activation (separate with commas or newlines)"></textarea>
          </div>
          <div class="form-field">
            <label for="prof-directives">Extra Scheduler Directives</label>
            <textarea id="prof-directives" rows="2" placeholder="#SBATCH --mail-type=END" title="Additional raw scheduler header lines inserted verbatim into the generated batch script"></textarea>
          </div>
        </div>
        <div class="inline-row" style="margin-bottom: 10px; justify-content: space-between;">
          <div class="inline-row">
            <label class="checkbox-row" title="Include step train in the previewed batch script"><input type="checkbox" class="preview-step-cb" value="train" checked title="Toggle train in script preview" /> Train</label>
            <label class="checkbox-row" title="Include step predict in the previewed batch script"><input type="checkbox" class="preview-step-cb" value="predict" checked title="Toggle predict in script preview" /> Predict</label>
            <label class="checkbox-row" title="Include step eks in the previewed batch script"><input type="checkbox" class="preview-step-cb" value="eks" checked title="Toggle eks in script preview" /> Smooth (EKS)</label>
            <label class="checkbox-row" title="Include step eks2anipose in the previewed batch script"><input type="checkbox" class="preview-step-cb" value="eks2anipose" checked title="Toggle eks2anipose in script preview" /> Format 2D</label>
            <label class="checkbox-row" title="Include step triangulate in the previewed batch script"><input type="checkbox" class="preview-step-cb" value="triangulate" title="Toggle triangulate in script preview" /> Triangulate</label>
          </div>
          <button id="btn-prof-preview-script" class="btn btn-secondary btn-sm" type="button" title="Regenerate the scheduler batch script preview from the current profile fields">Update Script Preview</button>
        </div>
        <pre id="hpc-script-preview" class="code-block">Select a server profile to preview its generated scheduler script.</pre>
      </div>
    </details>

    <div class="inline-row" style="margin-top: 16px; justify-content: space-between;">
      <div class="inline-row">
        <button id="btn-prof-save" class="btn btn-primary btn-sm" type="button" title="Save this server profile to ~/.behavior_pipeline/compute_profiles.json">Save Profile</button>
        <span id="prof-save-status" class="hig-pill pill-done" role="status" aria-live="polite" title="Shows whether edits to this server profile are saved">Profile saved</span>
        <button id="btn-prof-test" class="btn btn-secondary btn-sm" type="button" title="Verify non-interactive SSH connectivity and scheduler availability on the remote host">Test SSH &amp; Cluster</button>
      </div>
      <button id="btn-prof-delete" class="btn btn-danger-subtle btn-sm" type="button" title="Delete this remote server profile">Delete</button>
    </div>

    <div id="prof-test-output" class="field-hint" style="margin-top: 8px;"></div>
  `;
}

// -- Step & Modal Refreshers --------------------------------------------------

function renderStorageContextStrips(snap) {
  const resolved = (snap && snap.resolved_paths) || {};
  const tag = (snap && snap.effective_model_tag) || "default";
  const modelBase = resolved.model_dir || "";
  const sep = modelBase.includes("\\") ? "\\" : "/";
  const modelScoped = modelBase ? `${modelBase.replace(/[\\/]+$/, "")}${sep}${tag}` : tag;

  const trainStrip = document.getElementById("train-storage-strip");
  if (trainStrip) {
    trainStrip.classList.toggle("hidden", !modelBase);
    trainStrip.innerHTML = `
      <div class="storage-context-items">
        <span title="Trained Lightning Pose checkpoints are saved here and can be shared across run folders">Trained models saved to: <code>${escapeHtml(modelScoped)}</code></span>
        <span title="Extracted frames and CollectedData CSVs used to train this model">Training dataset: <code>${escapeHtml(resolved.projects_root || "")}</code></span>
      </div>
      <button type="button" class="btn btn-secondary btn-sm" data-goto-step="step-setup" title="Open Step 1 (Rig) to change where trained models or training datasets are stored">Change Folders in Rig</button>
    `;
  }

  const trackStrip = document.getElementById("track-storage-strip");
  if (trackStrip) {
    trackStrip.classList.toggle("hidden", !resolved.analysis_root && !modelBase);
    trackStrip.innerHTML = `
      <div class="storage-context-items">
        <span title="Active trial dataset folder receiving 2D predictions and smoothed trajectories">Active run folder: <code>${escapeHtml(resolved.analysis_root || "")}</code></span>
        <span title="Trained model checkpoint directory loaded for 2D inference">Using trained model: <code>${escapeHtml(modelScoped)}</code></span>
      </div>
      <button type="button" class="btn btn-secondary btn-sm" data-goto-step="step-setup" title="Open Step 1 (Rig) to inspect or separate the Trained Models Folder from the Run Folder">Folders</button>
    `;
  }
}

export async function refreshTrainStep() {
  const configPath = state.activeConfigPath;
  if (!configPath) return;
  try {
    const q = `?config_path=${encodeURIComponent(configPath)}`;
    const [snap, profResp, metrics, sessResp] = await Promise.all([
      apiGet(`/api/config${q}`),
      apiGet(`/api/compute/profiles${q}`),
      apiGet(`/api/telemetry/metrics${q}`),
      apiGet(`/api/compute/sessions${q}`).catch(() => ({ sessions: [] })),
      refreshPipelineStatus(),
    ]);
    if (configPath !== state.activeConfigPath) return;
    state.configSnapshot = snap;
    renderStorageContextStrips(snap);
    hpcProfiles = profResp.profiles || [];
    remoteSessions = sessResp.sessions || [];
    renderAllProfileDropdowns();
    renderRemoteSessionsCards();

    if (trainDraftContext !== trainingContext(snap)) {
      trainDraftContext = null;
      const cfg = snap.config || {};
      const lp = cfg.lightning_pose || {};
      setTrainViewMode(lp.multiview ? "multiview" : "singleview");
      document.getElementById("train-ensemble-n").value = cfg.ensemble_size ?? lp.train_n ?? 3;
      document.getElementById("cfg-lp-epochs").value = lp.max_epochs ?? 300;
      document.getElementById("cfg-lp-backbone").value = lp.backbone || "resnet50_animal_ap10k";
      document.getElementById("cfg-lp-h").value = lp.image_resize?.[0] ?? lp.image_height ?? 256;
      document.getElementById("cfg-lp-w").value = lp.image_resize?.[1] ?? lp.image_width ?? 256;
    }
    syncTrainConfigBadge(snap);

    const curves = (metrics && metrics.curves) || [];
    const lossCard = document.getElementById("train-loss-card");
    lossCard.classList.toggle("hidden", curves.length === 0);
    if (curves.length > 0) {
      drawLossChart(curves);
    }

    if (trainRunOn === "remote") {
      await refreshStripConnectionBadge("train-profile-select", "train-conn-pill");
    }
  } catch (err) {
    showToast(`Could not load training settings: ${err.message}`, true);
  }
}

export async function refreshTrackStep() {
  const configPath = state.activeConfigPath;
  if (!configPath) return;
  try {
    const q = `?config_path=${encodeURIComponent(configPath)}`;
    const [snap, profResp, runsResp, sessResp, status] = await Promise.all([
      apiGet(`/api/config${q}`),
      apiGet(`/api/compute/profiles${q}`),
      apiGet(`/api/hpc/backlog${q}`),
      apiGet(`/api/compute/sessions${q}`).catch(() => ({ sessions: [] })),
      refreshPipelineStatus(),
    ]);
    if (configPath !== state.activeConfigPath) return;
    state.configSnapshot = snap;
    renderStorageContextStrips(snap);
    hpcProfiles = profResp.profiles || [];
    remoteSessions = sessResp.sessions || [];
    renderAllProfileDropdowns();
    renderRemoteSessionsCards();

    const lp = (snap.config && snap.config.lightning_pose) || {};
    document.getElementById("cfg-lp-smooth").value = lp.smooth_param ?? 10.0;

    const trials = selectedTrials(status);
    setSubstagePill("track-pill-predict", trials.length > 0 && trials.every((trial) => trial.matrix?.predictions));
    setSubstagePill("track-pill-eks", trials.length > 0 && trials.every((trial) => trial.matrix?.eks));
    setSubstagePill("track-pill-format2d", trials.length > 0 && trials.every((trial) => trial.matrix?.pose_2d));

    const configuredCount = (status && status.configured_trials) || 0;
    document.getElementById("track-ready-caption").textContent =
      `${configuredCount} trial(s) selected for tracking`;

    renderBacklogRuns(runsResp.runs || []);

    if (trackMode === "remote_session") {
      await refreshStripConnectionBadge("track-session-profile-select", "track-session-conn-pill");
    } else if (trackMode === "hpc") {
      await refreshStripConnectionBadge("backlog-profile-select", "backlog-conn-pill");
    }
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
    await checkModalProfileSessionStatus();
  } catch (err) {
    showToast(`Could not load server profiles: ${err.message}`, true);
  }
}

// -- Internal Helpers ---------------------------------------------------------

async function copyTextToClipboard(text, label = "Command") {
  if (!text) return;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      showToast(`${label} copied to clipboard.`);
      return;
    }
  } catch (_e) {
    // Fallback below
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  document.execCommand("copy");
  document.body.removeChild(ta);
  showToast(`${label} copied to clipboard.`);
}

function sessionStatusPillClass(status) {
  const s = String(status || "PENDING").toUpperCase();
  if (s === "COMPLETED" || s === "DONE" || s === "OK") return "pill-done";
  if (s === "RUNNING" || s === "COMPLETING") return "pill-running";
  if (s === "PENDING" || s === "CONFIGURING" || s === "QUEUED") return "pill-pending";
  if (s === "FAILED" || s === "CANCELLED" || s === "TIMEOUT" || s === "OUT_OF_MEMORY" || s === "ERROR") {
    return "pill-failed";
  }
  return statusPillClass(status);
}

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
    trainRunOn === "remote" ? "Submit Detached Training" : "Train Pose Model";
  renderRemoteSessionsCards();
  if (trainRunOn === "remote") {
    refreshStripConnectionBadge("train-profile-select", "train-conn-pill");
  }
  syncHpcPrerequisiteGates();
}

function setTrainViewMode(mode) {
  trainViewMode = mode === "singleview" ? "singleview" : "multiview";
  document.querySelectorAll("[data-train-viewmode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.trainViewmode === trainViewMode);
  });
}

function setTrackMode(mode) {
  trackMode = ["local", "remote_session", "hpc"].includes(mode) ? mode : "local";
  document.querySelectorAll("[data-track-mode]").forEach((btn) => {
    const active = btn.id === "btn-track-cluster" ? trackMode !== "local" : btn.dataset.trackMode === trackMode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  document.getElementById("track-cluster-job-type").classList.toggle("hidden", trackMode === "local");
  document.getElementById("track-local-pane").classList.toggle("hidden", trackMode !== "local");
  document.getElementById("track-remote-session-pane").classList.toggle("hidden", trackMode !== "remote_session");
  document.getElementById("track-hpc-pane").classList.toggle("hidden", trackMode !== "hpc");
  renderRemoteSessionsCards();
  if (trackMode === "remote_session") {
    refreshStripConnectionBadge("track-session-profile-select", "track-session-conn-pill");
  } else if (trackMode === "hpc") {
    refreshStripConnectionBadge("backlog-profile-select", "backlog-conn-pill");
  }
  syncHpcPrerequisiteGates();
}

function renderAllProfileDropdowns() {
  const modalSel = document.getElementById("hpc-profile-select");
  const trainSel = document.getElementById("train-profile-select");
  const trackSessionSel = document.getElementById("track-session-profile-select");
  const backlogSel = document.getElementById("backlog-profile-select");

  const prevValues = {
    train: trainSel ? trainSel.value : "",
    trackSession: trackSessionSel ? trackSessionSel.value : "",
    backlog: backlogSel ? backlogSel.value : "",
  };

  for (const el of [modalSel, trainSel, trackSessionSel, backlogSel]) {
    if (el) el.innerHTML = "";
  }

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
    for (const sel of [trainSel, trackSessionSel, backlogSel]) {
      if (!sel) continue;
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent =
        p.kind === "local"
          ? `${p.name} (Configure a remote server)`
          : `${p.name} (${p.host || p.kind.toUpperCase()})`;
      sel.appendChild(opt);
    }
  }

  if (trainSel && prevValues.train && listForRemote.some((p) => p.id === prevValues.train)) {
    trainSel.value = prevValues.train;
  }
  if (trackSessionSel && prevValues.trackSession && listForRemote.some((p) => p.id === prevValues.trackSession)) {
    trackSessionSel.value = prevValues.trackSession;
  }
  if (backlogSel && prevValues.backlog && listForRemote.some((p) => p.id === prevValues.backlog)) {
    backlogSel.value = prevValues.backlog;
  }

  if (!hpcProfiles.some((p) => p.id === selectedProfileId)) {
    const firstRemote = remoteProfiles[0];
    selectedProfileId = (firstRemote && firstRemote.id) || (hpcProfiles[0] && hpcProfiles[0].id) || "local";
  }
  if (modalSel && hpcProfiles.some((p) => p.id === selectedProfileId)) {
    modalSel.value = selectedProfileId;
  }
  syncHpcPrerequisiteGates();
}

async function refreshStripConnectionBadge(selectId, pillId) {
  const sel = document.getElementById(selectId);
  const pill = document.getElementById(pillId);
  if (!sel || !pill) return;
  const profileId = sel.value;
  if (!profileId || profileId === "local") {
    pill.className = "hig-pill pill-neutral";
    pill.innerHTML = `<span class="health-dot dot-warn" aria-hidden="true"></span><span>Configure Server</span>`;
    return;
  }
  try {
    const q = state.activeConfigPath ? `?config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
    const status = await apiGet(`/api/compute/profiles/${encodeURIComponent(profileId)}/session-status${q}`);
    sessionStatusByProfile[profileId] = status;
    const isConn = Boolean(status.connected || status.multiplex_active);
    pill.className = `hig-pill ${isConn ? "pill-done" : "pill-pending"}`;
    pill.innerHTML = `<span class="health-dot ${isConn ? "dot-ok" : "dot-warn"}" aria-hidden="true"></span><span>${
      status.multiplex_active ? "Connected" : isConn ? "Reachable" : "Login Needed"
    }</span>`;
  } catch (_err) {
    pill.className = "hig-pill pill-neutral";
    pill.innerHTML = `<span class="health-dot dot-warn" aria-hidden="true"></span><span>Login Needed</span>`;
  }
}

async function quickConnectFromStrip(selectId, pillId) {
  const sel = document.getElementById(selectId);
  const profileId = sel ? sel.value : "";
  if (!profileId || profileId === "local") {
    openComputeProfilesModal();
    return;
  }
  try {
    const res = await apiPost(`/api/compute/profiles/${encodeURIComponent(profileId)}/connect`, {
      config_path: state.activeConfigPath,
    });
    if (res.connected || res.multiplex_active) {
      showToast(`Connected SSH session to '${profileId}'.`);
      await refreshStripConnectionBadge(selectId, pillId);
      await refreshRemoteSessions({ refreshRemote: true, profileId });
    } else {
      selectedProfileId = profileId;
      await openComputeProfilesModal();
      renderModalSessionState(res);
      showToast("Interactive 2FA / password login required. Copy the terminal login command shown.", true);
    }
  } catch (err) {
    showToast(`SSH connection failed: ${err.message}`, true);
  }
}

function renderModalSessionState(info) {
  const pill = document.getElementById("prof-session-pill");
  const detail = document.getElementById("prof-session-detail");
  const box = document.getElementById("prof-2fa-box");
  const cmdEl = document.getElementById("prof-login-cmd");
  if (!pill || !detail || !box || !cmdEl) return;

  if (!info) {
    pill.className = "hig-pill pill-neutral";
    pill.textContent = "Not Connected";
    detail.textContent = "Save profile or click Connect SSH Session to establish multiplexed access.";
    box.classList.add("hidden");
    return;
  }

  const isMultiplex = Boolean(info.multiplex_active);
  const isConnected = Boolean(info.connected || isMultiplex);

  if (isMultiplex) {
    pill.className = "hig-pill pill-done";
    pill.textContent = "Connected (Multiplexed)";
  } else if (isConnected) {
    pill.className = "hig-pill pill-done";
    pill.textContent = "Connected";
  } else {
    pill.className = "hig-pill pill-pending";
    pill.textContent = "Not Connected";
  }

  const caps = [];
  if (info.tmux_available) caps.push("tmux ready");
  if (info.scheduler_available) caps.push("Slurm ready");
  detail.textContent =
    [info.message || "", caps.join(" · ")].filter(Boolean).join(" — ") ||
    (isConnected ? "SSH control socket ready." : "Authentication required.");

  const loginCmd = info.interactive_login_cmd || "";
  if (loginCmd && (info.auth_required || !isMultiplex)) {
    box.classList.remove("hidden");
    cmdEl.textContent = loginCmd;
  } else {
    box.classList.add("hidden");
    cmdEl.textContent = loginCmd;
  }
}

async function checkModalProfileSessionStatus() {
  const kind = document.getElementById("prof-kind").value;
  const profId = document.getElementById("prof-id").value.trim();
  if (kind === "local" || !profId || !hpcProfiles.some((p) => p.id === profId)) {
    renderModalSessionState(null);
    return;
  }
  try {
    const q = state.activeConfigPath ? `?config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
    const info = await apiGet(`/api/compute/profiles/${encodeURIComponent(profId)}/session-status${q}`);
    sessionStatusByProfile[profId] = info;
    renderModalSessionState(info);
  } catch (_err) {
    renderModalSessionState(null);
  }
}

function populateProfileForm(profileId) {
  const p = hpcProfiles.find((item) => item.id === profileId) || {
    id: "slurm-cluster",
    name: "HPC Slurm Cluster",
    kind: "hpc",
    port: 22,
    session_mode: "auto",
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
  document.getElementById("prof-session-mode").value = p.session_mode || "auto";
  document.getElementById("prof-remote-data").value = p.remote_data_root || "";
  document.getElementById("prof-quota-command").value = p.quota_bytes_cmd || "";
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

  const envPicker = document.getElementById("prof-remote-env-picker");
  if (envPicker) {
    envPicker.innerHTML = `<option value="">Click Scan HPC Envs to list...</option>`;
  }

  toggleProfileKindSections();
}

function toggleProfileKindSections() {
  const kind = document.getElementById("prof-kind").value;
  document.getElementById("prof-ssh-section").classList.toggle("hidden", kind === "local");
  document.getElementById("prof-scheduler-section").classList.toggle("hidden", kind !== "hpc");
  document.getElementById("prof-script-disclosure").classList.toggle("hidden", kind === "local");
  syncHpcPrerequisiteGates();
}

export function syncHpcPrerequisiteGates() {
  const busyJob = Boolean(activeWorkspaceJob());
  const busyReason = "Wait for the active background process to finish.";
  const hasConfig = Boolean(state.activeConfigPath);
  const status = state.pipelineStatus || {};
  const cfg = (state.configSnapshot && state.configSnapshot.config) || {};
  const camsCount = status.cameras_count ?? (Array.isArray(cfg.cameras) ? cfg.cameras.length : 0);
  const bpsCount = status.bodyparts_count ?? (Array.isArray(cfg.bodyparts) ? cfg.bodyparts.length : 0);
  const rigReady = hasConfig && (status.rig_ready ?? (camsCount >= 1 && bpsCount >= 1));
  const rigReason = !hasConfig
    ? "Create or open a workspace in Step 1 (Rig) first."
    : "Save cameras and keypoints in Step 1 (Rig) first.";

  const hasTrainingInputs =
    Boolean(status.has_lp_dataset) ||
    (status.labeled_frames_count || 0) > 0 ||
    getStepStatus("build-lp") === "done";
  const configuredTrials = status.configured_trials || 0;
  const hasTrainedModel = Boolean(status.has_trained_model);
  const predsReady = (status.predictions_ready_trials || 0) > 0;
  const eksOrPredsReady = (status.eks_ready_trials || 0) > 0 || predsReady;

  // Step 4: Train
  setButtonGate(
    "btn-train-refresh-sessions",
    hasConfig,
    "Open a workspace first to inspect its cluster jobs."
  );

  let rebuildReason = "";
  if (!rigReady) rebuildReason = rigReason;
  else if (!hasTrainingInputs) {
    rebuildReason = "Label at least one synchronized frame in Step 3 (Label) before building the Lightning Pose dataset.";
  } else if (busyJob) {
    rebuildReason = busyReason;
  }
  setButtonGate("btn-train-rebuild-lp", !rebuildReason, rebuildReason);

  let trainReason = "";
  if (!rigReady) {
    trainReason = rigReason;
  } else if (trainRunOn === "remote") {
    const trainProfId = document.getElementById("train-profile-select")?.value || "local";
    const syncBefore = Boolean(document.getElementById("train-sync-before")?.checked);
    if (!trainProfId || trainProfId === "local") {
      trainReason = "Add and select a remote SSH or HPC server profile first.";
    } else if (syncBefore && !hasTrainingInputs) {
      trainReason =
        "Label frames and prepare the Lightning Pose dataset in Step 3 (Label), or uncheck Upload local training inputs if the dataset is already on the remote server.";
    } else if (busyJob) {
      trainReason = busyReason;
    }
  } else if (!hasTrainingInputs) {
    trainReason = "Label frames and prepare the Lightning Pose dataset in Step 3 (Label) before training.";
  } else if (busyJob) {
    trainReason = busyReason;
  }
  setButtonGate("btn-run-train", !trainReason, trainReason);

  // Step 5: Track
  setButtonGate(
    "btn-track-refresh-sessions",
    hasConfig,
    "Open a workspace first to inspect its cluster jobs."
  );

  let localPredictReason = "";
  if (!rigReady) localPredictReason = rigReason;
  else if (configuredTrials < 1) {
    localPredictReason = "Import and select at least one trial in Step 2 (Ingest) first.";
  } else if (!hasTrainedModel) {
    localPredictReason =
      "Train a pose model in Step 4 (Train) — or point Trained Models Folder in Step 1 (Rig) to an existing model — before running local prediction.";
  } else if (busyJob) {
    localPredictReason = busyReason;
  }
  setButtonGate("btn-run-track-sequence", !localPredictReason, localPredictReason);
  setButtonGate(
    document.querySelector('[data-track-substep="predict"]'),
    !localPredictReason,
    localPredictReason
  );

  let localEksReason = "";
  if (!rigReady) localEksReason = rigReason;
  else if (configuredTrials < 1) {
    localEksReason = "Import and select at least one trial in Step 2 (Ingest) first.";
  } else if (!predsReady) {
    localEksReason = "Run 2D Prediction first so ensemble prediction CSVs exist for Kalman smoothing.";
  } else if (busyJob) {
    localEksReason = busyReason;
  }
  setButtonGate(
    document.querySelector('[data-track-substep="eks"]'),
    !localEksReason,
    localEksReason
  );

  let localFormatReason = "";
  if (!rigReady) localFormatReason = rigReason;
  else if (configuredTrials < 1) {
    localFormatReason = "Import and select at least one trial in Step 2 (Ingest) first.";
  } else if (!eksOrPredsReady) {
    localFormatReason = "Run 2D Prediction (and optional Smooth EKS) before formatting 2D trajectories for Anipose.";
  } else if (busyJob) {
    localFormatReason = busyReason;
  }
  setButtonGate(
    document.querySelector('[data-track-substep="eks2anipose"]'),
    !localFormatReason,
    localFormatReason
  );
  setButtonGate(
    document.querySelector('[data-track-substep="label-videos"]'),
    !localFormatReason,
    !eksOrPredsReady && rigReady && configuredTrials >= 1
      ? "Run 2D Prediction first before rendering labeled overlay videos."
      : localFormatReason
  );

  const trackProfId = document.getElementById("track-session-profile-select")?.value || "local";
  const chosenRemoteSteps = Array.from(document.querySelectorAll(".track-remote-step-cb:checked"));
  const syncTrackBefore = Boolean(document.getElementById("track-session-sync")?.checked);
  let remoteTrackReason = "";
  if (!rigReady) remoteTrackReason = rigReason;
  else if (!trackProfId || trackProfId === "local") {
    remoteTrackReason = "Add and select a remote SSH or HPC server profile first.";
  } else if (chosenRemoteSteps.length === 0) {
    remoteTrackReason = "Check at least one remote tracking step to submit.";
  } else if (syncTrackBefore && configuredTrials < 1) {
    remoteTrackReason =
      "Import and select at least one trial in Step 2 (Ingest), or uncheck Upload active run trial videos if trials are already on the server.";
  } else if (busyJob) {
    remoteTrackReason = busyReason;
  }
  setButtonGate("btn-submit-detached-track", !remoteTrackReason, remoteTrackReason);

  const backlogProfId = document.getElementById("backlog-profile-select")?.value || "local";
  const isDryRun = Boolean(document.getElementById("backlog-dry-run")?.checked);
  let backlogPreviewReason = "";
  if (!hasConfig) backlogPreviewReason = "Open a workspace first.";
  else if (configuredTrials < 1) {
    backlogPreviewReason = "Import and select trials in Step 2 (Ingest) before previewing batches.";
  }
  setButtonGate("btn-backlog-preview", !backlogPreviewReason, backlogPreviewReason);

  let backlogStartReason = "";
  if (!rigReady) backlogStartReason = rigReason;
  else if (configuredTrials < 1) {
    backlogStartReason = "Import and select trials in Step 2 (Ingest) before starting the batch loop.";
  } else if (!isDryRun && (!backlogProfId || backlogProfId === "local")) {
    backlogStartReason = "Select a remote SSH or HPC server profile (or enable Dry-run mode to test batching locally).";
  } else if (busyJob) {
    backlogStartReason = busyReason;
  }
  setButtonGate("btn-backlog-start", !backlogStartReason, backlogStartReason);

  let cleanupDryReason = "";
  if (!hasConfig) cleanupDryReason = "Open a workspace first.";
  else if (!backlogProfId || backlogProfId === "local") {
    cleanupDryReason = "Select a remote SSH or HPC server profile before auditing remote videos.";
  }
  setButtonGate("btn-cleanup-dryrun", !cleanupDryReason, cleanupDryReason);

  // Compute Profiles Modal
  const profKind = document.getElementById("prof-kind")?.value || "local";
  setButtonGate(
    "btn-prof-test",
    profKind !== "local",
    "Select SSH GPU Server or HPC Cluster to test remote SSH connectivity."
  );
}

function readProfileForm() {
  const id = document.getElementById("prof-id").value.trim();
  return {
    ...hpcProfiles.find((profile) => profile.id === id),
    id,
    name: document.getElementById("prof-name").value.trim() || "Compute Profile",
    kind: document.getElementById("prof-kind").value,
    host: document.getElementById("prof-host").value.trim(),
    user: document.getElementById("prof-user").value.trim(),
    port: Number(document.getElementById("prof-port").value) || 22,
    ssh_key_path: document.getElementById("prof-key").value.trim(),
    session_mode: document.getElementById("prof-session-mode").value || "auto",
    remote_data_root: document.getElementById("prof-remote-data").value.trim(),
    quota_bytes_cmd: document.getElementById("prof-quota-command").value.trim(),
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
    module_loads: Array.from(
      new Set(
        document
          .getElementById("prof-modules")
          .value.split(/[,;\r\n]+/)
          .map((s) => s.trim())
          .filter(Boolean)
      )
    ),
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

// -- Disconnect-Safe Remote HPC Sessions (List, Refresh, Logs, Pull, Cancel) --

async function refreshRemoteSessions({ refreshRemote = false, profileId = "", discover = true, showError = discover } = {}) {
  if (remoteRefreshPending) return;
  const configPath = state.activeConfigPath;
  remoteRefreshPending = true;
  try {
    const params = new URLSearchParams();
    if (configPath) params.set("config_path", configPath);
    if (profileId && profileId !== "local") params.set("profile_id", profileId);
    if (refreshRemote) params.set("refresh", "true");
    if (!discover) params.set("discover", "false");
    const qs = params.toString() ? `?${params.toString()}` : "";
    const res = await apiGet(`/api/compute/sessions${qs}`);
    if (configPath !== state.activeConfigPath) return;
    remoteSessions = res.sessions || [];
    renderRemoteSessionsCards();
    if (discover && res.errors?.length) showToast(res.errors.join("\n"), true);
  } catch (err) {
    if (showError && configPath === state.activeConfigPath) {
      document.getElementById("track-sessions-list").textContent = "Could not load cluster jobs.";
      showToast(`Could not refresh cluster jobs. ${err.message}`, true);
    }
  } finally {
    remoteRefreshPending = false;
  }
}

async function openClusterJobs() {
  const configPath = state.activeConfigPath;
  if (!configPath) {
    showToast("Open a workspace to see its cluster jobs.", true);
    return;
  }
  document.getElementById("track-sessions-list").textContent = "Loading cluster jobs…";
  document.getElementById("backlog-runs-wrap").classList.add("hidden");
  document.getElementById("modal-cluster-jobs").classList.remove("hidden");
  await Promise.all([
    refreshRemoteSessions({ discover: false, showError: true }),
    apiGet(`/api/hpc/backlog?config_path=${encodeURIComponent(configPath)}`)
      .then(({ runs }) => {
        if (configPath === state.activeConfigPath) renderBacklogRuns(runs);
      })
      .catch((err) => showToast(`Could not load backlogs. ${err.message}`, true)),
  ]);
}

export function updateRemoteSession(session) {
  if (session.config_path && session.config_path !== state.activeConfigPath) return;
  const index = remoteSessions.findIndex((item) => item.session_id === session.session_id);
  if (index >= 0) remoteSessions[index] = session;
  else remoteSessions.unshift(session);
  renderRemoteSessionsCards();
}

function renderRemoteSessionsCards() {
  const cleanupSelect = document.getElementById("cleanup-session-select");
  if (cleanupSelect) {
    const current = cleanupSelect.value;
    const profileId = document.getElementById("backlog-profile-select")?.value;
    const options = remoteSessions.filter(session => session.profile_id === profileId &&
      session.status === "COMPLETED" && session.steps?.includes("triangulate") && session.summary?.workspace_profile);
    cleanupSelect.replaceChildren(new Option("Server data root", ""),
      ...options.map(session => new Option(`Batch ${session.remote_job_id} ? ${session.model_tag}`, session.session_id)));
    if (options.some(session => session.session_id === current)) cleanupSelect.value = current;
  }
  const container = document.getElementById("track-sessions-list");
  container.replaceChildren();
  if (!remoteSessions.length) {
    container.innerHTML = `<p class="subtle-caption">No cluster jobs recorded for this workspace. Refresh Jobs to check the cluster.</p>`;
    return;
  }
  for (const sess of remoteSessions) {
    const row = document.createElement("div");
    row.className = "session-row-card";
    const modeRaw = String(sess.mode || "slurm").toLowerCase();
    const modeLabel = ({ tmux: "tmux", nohup: "nohup", slurm: "Slurm", sge: "SGE", pbs: "PBS" })[modeRaw] || modeRaw;
    const statusLabel = String(sess.status || "RUNNING").toUpperCase();
    const stepsSummary = Array.isArray(sess.steps) && sess.steps.length > 0 ? sess.steps.join(" -> ") : "remote job";
    const jobTitle = sess.job_name || sess.tmux_session || sess.remote_job_id || sess.session_id;
    const idSub = sess.remote_job_id && sess.remote_job_id !== jobTitle ? ` · ID ${sess.remote_job_id}` : "";
    const isActive = ["RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "QUEUED", "UNKNOWN"].includes(statusLabel);
    const canPull = sess.can_pull && statusLabel === "COMPLETED";
    const downloading = queuedDownloads.has(sess.session_id);
    const downloadLabel = downloading ? "Downloading…" : failedDownloads.has(sess.session_id) ? "Retry Download" : "Download Results";
    const pullHint = sess.can_pull ? "Wait for the session to complete." : "This session has no recorded result destination.";

    row.innerHTML = `
      <div class="session-row-meta">
        <div class="session-row-title">
          <span>${escapeHtml(jobTitle)}</span>
          <span class="hig-pill pill-neutral">${escapeHtml(modeLabel)}</span>
          <span class="hig-pill ${sessionStatusPillClass(statusLabel)}">${escapeHtml(statusLabel)}</span>
        </div>
        <div class="mono-caption">
          ${escapeHtml(sess.profile_name || sess.profile_id)}${escapeHtml(idSub)} · ${escapeHtml(stepsSummary)}${
      sess.model_tag ? " · Tag " + escapeHtml(sess.model_tag) : ""
    }
        </div>
        ${sess.status_message ? `<div class="field-hint">${escapeHtml(sess.status_message)}</div>` : ""}
      </div>
      <div class="session-row-actions">
        <button type="button" class="btn btn-secondary btn-sm btn-sess-logs">Logs</button>
        <button type="button" class="btn btn-primary btn-sm btn-sess-pull" ${canPull && !downloading ? "" : `disabled title="${escapeHtml(downloading ? "Download in progress" : pullHint)}"`}>${downloadLabel}</button>
        ${isActive ? `<button type="button" class="btn btn-danger-subtle btn-sm btn-sess-stop">Stop</button>` : ""}
      </div>
    `;

    row.querySelector(".btn-sess-logs").addEventListener("click", () => openRemoteSessionLogsModal(sess));
    row.querySelector(".btn-sess-pull").addEventListener("click", () => pullRemoteSessionResults(sess));
    const stopBtn = row.querySelector(".btn-sess-stop");
    if (stopBtn) {
      stopBtn.addEventListener("click", () => cancelRemoteSession(sess));
    }

    container.appendChild(row);
  }
}

async function openRemoteSessionLogsModal(sess) {
  activeLogModalSessionId = sess.session_id;
  document.getElementById("modal-remote-logs").classList.remove("hidden");
  const modeLabel = String(sess.mode || "slurm").toLowerCase() === "tmux" ? "tmux" : "Slurm";
  document.getElementById("remote-logs-title").textContent =
    `${sess.job_name || sess.remote_job_id || sess.session_id}`;
  document.getElementById("remote-logs-mode-pill").textContent = modeLabel;
  const stPill = document.getElementById("remote-logs-status-pill");
  stPill.className = `hig-pill ${sessionStatusPillClass(sess.status)}`;
  stPill.textContent = String(sess.status || "RUNNING").toUpperCase();
  document.getElementById("remote-logs-output").textContent = "Fetching live output from remote host...";
  await fetchActiveRemoteSessionLogs();
}

async function fetchActiveRemoteSessionLogs() {
  if (!activeLogModalSessionId) return;
  const sessionId = activeLogModalSessionId;
  try {
    const q = state.activeConfigPath ? `&config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
    const [pollRes, logRes] = await Promise.all([
      apiPost(`/api/compute/sessions/${encodeURIComponent(sessionId)}/poll`, {}).catch(() => null),
      apiGet(`/api/compute/sessions/${encodeURIComponent(sessionId)}/logs?tail_lines=160${q}`),
    ]);
    if (activeLogModalSessionId !== sessionId) return;

    const updatedSession = (pollRes && pollRes.session) || logRes.session;
    if (updatedSession) {
      const stPill = document.getElementById("remote-logs-status-pill");
      stPill.className = `hig-pill ${sessionStatusPillClass(updatedSession.status)}`;
      stPill.textContent = String(updatedSession.status || "RUNNING").toUpperCase();
      const idx = remoteSessions.findIndex((s) => s.session_id === updatedSession.session_id);
      if (idx >= 0) remoteSessions[idx] = updatedSession;
      renderRemoteSessionsCards();
    }

    const attachCmd = logRes.tmux_attach_cmd || (updatedSession && updatedSession.tmux_attach_cmd) || "";
    const attachBar = document.getElementById("remote-logs-attach-bar");
    const attachCode = document.getElementById("remote-logs-attach-cmd");
    if (attachCmd) {
      attachBar.classList.remove("hidden");
      attachCode.textContent = attachCmd;
    } else {
      attachBar.classList.add("hidden");
      attachCode.textContent = "";
    }

    document.getElementById("remote-logs-path").textContent = logRes.remote_log_path
      ? `Remote log file: ${logRes.remote_log_path}`
      : "";
    document.getElementById("remote-logs-output").textContent =
      logRes.lines || logRes.error || pollRes?.error || "No log output written yet (job may still be pending in queue).";
  } catch (err) {
    document.getElementById("remote-logs-output").textContent = `Could not read remote logs: ${err.message}`;
  }
}

async function pullRemoteSessionResults(sess) {
  if (queuedDownloads.has(sess.session_id)) return;
  queuedDownloads.add(sess.session_id);
  renderRemoteSessionsCards();
  try {
    showToast(`Pulling predictions, checkpoints, and 3D coordinates from '${sess.profile_id}'...`);
    const res = await apiPost(`/api/compute/sessions/${encodeURIComponent(sess.session_id)}/pull`, {});
    if (res && res.ok === false) {
      throw new Error(res.error || res.stderr || "Remote rsync pull failed.");
    }
    failedDownloads.delete(sess.session_id);
    showToast(`Synchronized remote results into ${res.analysis_root}.`);
    await refreshPipelineStatus();
    if (state.activeView === "step-train") await refreshTrainStep();
    else if (state.activeView === "step-track") await refreshTrackStep();
  } catch (err) {
    failedDownloads.add(sess.session_id);
    showToast(`Download failed. ${err.message}`, true);
  } finally {
    queuedDownloads.delete(sess.session_id);
    renderRemoteSessionsCards();
  }
}

async function cancelRemoteSession(sess) {
  try {
    const res = await apiPost(`/api/compute/sessions/${encodeURIComponent(sess.session_id)}/cancel`, {});
    if (!res.ok) throw new Error(res.message || "Remote cancellation failed.");
    showToast(res.message || `Cancelled remote session '${sess.remote_job_id || sess.session_id}'.`);
    await refreshRemoteSessions({ refreshRemote: false });
  } catch (err) {
    showToast(`Could not stop remote session: ${err.message}`, true);
  }
}

function renderBacklogRuns(runs) {
  backlogRuns = runs || [];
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
      <td><span class="hig-pill ${statusPillClass(r.status)}">${escapeHtml(r.status)}</span>
        ${r.summary?.error ? `<div class="field-hint">${escapeHtml(r.summary.error)}</div>` :
          (r.status === "running" && r.summary?.phase ? `<div class="field-hint">${escapeHtml(r.summary.phase)}</div>` : "")}</td>
      <td>${r.batches_completed}</td>
      <td></td>
    `;
    if (r.status === "running") {
      const stopBtn = document.createElement("button");
      stopBtn.type = "button";
      stopBtn.className = "btn btn-danger-subtle btn-sm";
      stopBtn.textContent = "Stop";
      stopBtn.addEventListener("click", async () => {
        try {
          const res = await apiPost(`/api/hpc/backlog/${encodeURIComponent(r.id)}/stop`, {});
          updateBacklogRun(res.run);
        } catch (err) {
          showToast(`Could not stop the backlog: ${err.message}`, true);
        }
      });
      tr.lastElementChild.appendChild(stopBtn);
    } else if (["failed", "interrupted", "cancelled"].includes(r.status) && !r.dry_run) {
      const settings = document.createElement("button");
      settings.type = "button";
      settings.className = "btn btn-secondary btn-sm";
      settings.textContent = "Reuse Settings";
      settings.addEventListener("click", async () => {
        if (!await switchView("step-track") || r.config_path !== state.activeConfigPath) return;
        const profile = document.getElementById("backlog-profile-select");
        if (!Array.from(profile.options).some((option) => option.value === r.profile_id)) {
          showToast("The recorded server is no longer available in this workspace.", true);
          return;
        }
        profile.value = r.profile_id;
        profile.dispatchEvent(new Event("change"));
        const policy = document.getElementById("backlog-limit-mode");
        policy.value = r.budget_gb != null ? "budget" : r.per_group != null ? "group" : "all";
        policy.dispatchEvent(new Event("change"));
        if (r.budget_gb != null) {
          const gibVal = (r.budget_gb * 1e9) / (1024 ** 3);
          document.getElementById("backlog-budget-gb").value = String(Math.max(0.1, Math.round(gibVal * 10) / 10));
        }
        if (r.per_group != null) document.getElementById("backlog-per-group").value = r.per_group;
        document.getElementById("backlog-dry-run").checked = false;
        document.getElementById("backlog-auto-cleanup").checked = false;
        setTrackMode("hpc");
        document.getElementById("modal-cluster-jobs").classList.add("hidden");
        showToast(`Backlog settings loaded. Check the dataset and model before starting. Recorded model: ${r.model_tag}.`);
      });
      tr.lastElementChild.appendChild(settings);
    }
    tbody.appendChild(tr);
  }
}

export function updateBacklogRun(run, progress = null) {
  if (!run?.id) return;
  if (run.config_path && run.config_path !== state.activeConfigPath) return;
  const index = backlogRuns.findIndex((item) => item.id === run.id);
  const runs = [...backlogRuns];
  if (progress) {
    if (index < 0) return;
    runs[index] = { ...runs[index], summary: { phase: progress.phase, error: progress.error } };
  } else if (index >= 0) runs[index] = run;
  else runs.unshift(run);
  renderBacklogRuns(runs);
}

function getBacklogBudgetParams() {
  const mode = document.getElementById("backlog-limit-mode").value;
  if (mode === "budget") {
    const gib = Number(document.getElementById("backlog-budget-gb").value) || 50.0;
    return { budget_gb: gib * (1024 ** 3) / 1e9, per_group: null };
  }
  if (mode === "group") {
    return { budget_gb: null, per_group: Number(document.getElementById("backlog-per-group").value) || 5 };
  }
  return { budget_gb: null, per_group: null };
}

function readTrainingForm() {
  const [ensemble, epochs, height, width] = ["train-ensemble-n", "cfg-lp-epochs", "cfg-lp-h", "cfg-lp-w"]
    .map((id) => document.getElementById(id));
  if (![ensemble, epochs, height, width].every((field) => field.reportValidity())) return null;
  return {
    ensemble_size: ensemble.valueAsNumber || 3,
    max_epochs: epochs.valueAsNumber || 300,
    multiview: trainViewMode === "multiview",
    backbone: document.getElementById("cfg-lp-backbone").value.trim() || "resnet50_animal_ap10k",
    image_height: height.valueAsNumber || 256,
    image_width: width.valueAsNumber || 256,
  };
}

function syncTrainConfigBadge(snap = state.configSnapshot) {
  const cfg = (snap && snap.config) || {};
  const lp = cfg.lightning_pose || {};
  const isMv = trainViewMode === "multiview";
  const backbone = document.getElementById("cfg-lp-backbone")?.value || "resnet50_animal_ap10k";
  const h = Number(document.getElementById("cfg-lp-h")?.value) || 256;
  const w = Number(document.getElementById("cfg-lp-w")?.value) || 256;
  const savedH = lp.image_resize?.[0] ?? lp.image_height ?? 256;
  const savedW = lp.image_resize?.[1] ?? lp.image_width ?? 256;
  const buildStatus = getStepStatus("build-lp");
  if (
    isMv !== Boolean(lp.multiview) ||
    backbone !== (lp.backbone || "resnet50_animal_ap10k") ||
    h !== savedH ||
    w !== savedW ||
    buildStatus === "failed"
  ) {
    setInlineSaveBadge("train-config-status", "dirty", "Rebuild LP dataset needed");
  } else if (buildStatus === "done" || buildStatus === "completed" || buildStatus === "ready") {
    setInlineSaveBadge("train-config-status", "saved", "Dataset ready");
  } else {
    setInlineSaveBadge("train-config-status", "neutral", "Settings auto-save on start");
  }
}

function trainingContext(snapshot) {
  return JSON.stringify([snapshot?.config_path, snapshot?.resolved_paths?.analysis_root, snapshot?.effective_model_tag]);
}

async function saveTrainingForm(configPath, form, baseline) {
  const { ensemble_size, ...options } = form;
  const lightning_pose = { ...baseline.lightning_pose, ...options };
  delete lightning_pose.image_resize;
  await apiPut("/api/config", { config_path: configPath, baseline, config: { ensemble_size, lightning_pose } });
}

async function saveTrackingSmoothness(configPath, smoothParam) {
  const { config } = await getWorkspaceConfig(configPath);
  if (config.lightning_pose?.smooth_param === smoothParam) return;
  await apiPut("/api/config", {
    config_path: configPath,
    baseline: config,
    config: { lightning_pose: { ...config.lightning_pose, smooth_param: smoothParam } },
  });
}

function bindHpcEvents() {
  // Step 4: Train segmented controls & server strip
  document.querySelectorAll("[data-train-runon]").forEach((btn) => {
    btn.addEventListener("click", () => setTrainRunOn(btn.dataset.trainRunon));
  });

  document.querySelectorAll("[data-train-viewmode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      trainDraftContext = trainingContext(state.configSnapshot);
      setTrainViewMode(btn.dataset.trainViewmode);
      syncTrainConfigBadge();
    });
  });
  for (const id of ["train-ensemble-n", "cfg-lp-epochs", "cfg-lp-backbone", "cfg-lp-h", "cfg-lp-w"]) {
    document.getElementById(id).addEventListener("input", () => {
      trainDraftContext = trainingContext(state.configSnapshot);
      syncTrainConfigBadge();
    });
    document.getElementById(id).addEventListener("change", () => {
      trainDraftContext = trainingContext(state.configSnapshot);
      syncTrainConfigBadge();
    });
  }

  document.getElementById("train-profile-select").addEventListener("change", () => {
    refreshStripConnectionBadge("train-profile-select", "train-conn-pill");
    syncHpcPrerequisiteGates();
  });
  document.getElementById("train-sync-before")?.addEventListener("change", syncHpcPrerequisiteGates);
  document.getElementById("btn-train-connect").addEventListener("click", () => {
    quickConnectFromStrip("train-profile-select", "train-conn-pill");
  });
  document.getElementById("btn-train-manage-servers").addEventListener("click", openComputeProfilesModal);

  document.getElementById("btn-train-refresh-sessions").addEventListener("click", openClusterJobs);
  document.getElementById("btn-refresh-cluster-jobs").addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      await refreshRemoteSessions({ refreshRemote: true });
    } finally {
      button.disabled = false;
    }
  });

  document.getElementById("btn-train-rebuild-lp").addEventListener("click", async () => {
    const configPath = state.activeConfigPath;
    if (!configPath) return;
    const form = readTrainingForm();
    if (!form) return;
    const rebuild = document.getElementById("btn-train-rebuild-lp");
    const train = document.getElementById("btn-run-train");
    const origText = rebuild.textContent;
    rebuild.disabled = true;
    rebuild.textContent = "Rebuilding...";
    train.disabled = true;
    setInlineSaveBadge("train-config-status", "saving", "Rebuilding dataset...");
    try {
      const { config } = await getWorkspaceConfig(configPath);
      await saveTrainingForm(configPath, form, config);
      const res = await apiPost("/api/annotator/build-lp", {
        config_path: configPath,
        force: true,
      });
      showToast("Rebuilding Lightning Pose dataset...");
      await focusJobInTerminal(res.job);
      const job = await waitForJob(res.job);
      if (state.activeConfigPath === configPath) await refreshTrainStep();
      if (job.status === "completed") {
        setInlineSaveBadge("train-config-status", "saved", "Dataset ready");
        showToast("Lightning Pose training dataset rebuilt.");
      } else {
        showToast(`Dataset rebuild ${job.status}. Check the console before training.`, true);
      }
    } catch (err) {
      showToast(err.message, true);
      syncTrainConfigBadge();
    } finally {
      rebuild.textContent = origText;
      syncHpcPrerequisiteGates();
    }
  });

  document.getElementById("btn-run-train").addEventListener("click", async () => {
    const configPath = state.activeConfigPath;
    if (!configPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    const form = readTrainingForm();
    if (!form) return;
    const { ensemble_size: nModels, max_epochs: maxEpochs, multiview: isMv } = form;
    const remote = trainRunOn === "remote";
    const profileId = remote ? document.getElementById("train-profile-select").value || "local" : "local";
    if (remote && profileId === "local") {
      showToast("Add or select a remote server profile first.", true);
      openComputeProfilesModal();
      return;
    }
    const selected = Array.from(document.querySelectorAll(".train-slot-cb:checked"), (cb) => Number(cb.value));
    if (selected.some((slot) => slot >= nModels)) {
      showToast("Increase Ensemble Size to include the highest selected model slot.", true);
      return;
    }
    const force = document.getElementById("train-force").checked;
    const slots = selected.length ? selected : force ? Array.from({ length: nModels }, (_, index) => index) : [];

    await runButtonAction(
      "btn-run-train",
      async () => {
        try {
          const { config } = await getWorkspaceConfig(configPath);
          const lp = config.lightning_pose || {};
          if (
            isMv !== Boolean(lp.multiview) ||
            form.backbone !== (lp.backbone || "resnet50_animal_ap10k") ||
            form.image_height !== (lp.image_resize?.[0] ?? lp.image_height ?? 256) ||
            form.image_width !== (lp.image_resize?.[1] ?? lp.image_width ?? 256) ||
            getStepStatus("build-lp") === "failed"
          ) {
            setInlineSaveBadge("train-config-status", "dirty", "Rebuild LP dataset needed");
            showToast(
              "Use Rebuild LP Dataset to apply the selected view mode, backbone, and image size before training.",
              true
            );
            return false;
          }
          await saveTrainingForm(configPath, form, config);
          setInlineSaveBadge("train-config-status", "saved", "Training settings saved");

          if (remote) {
            const extraArgs = [
              isMv ? "--multiview" : "--singleview",
              "--n",
              String(nModels),
              "--max-epochs",
              String(maxEpochs),
            ];
            if (force || slots.length > 0) {
              extraArgs.push("--force");
              if (slots.length > 0) extraArgs.push(slots.join(","));
            }
            const sessionMode = document.getElementById("train-session-mode").value || null;
            const syncBefore = document.getElementById("train-sync-before").checked;

            const res = await apiPost("/api/compute/sessions/launch", {
              profile_id: profileId,
              steps: ["train"],
              config_path: configPath,
              session_mode: sessionMode,
              sync_before_submit: syncBefore,
              extra_cli_args: extraArgs,
              job_name: "bp_train",
            });
            showToast(`Submitted detached training session (${res.session.remote_job_id || res.session.session_id}).`);
            await refreshRemoteSessions({ refreshRemote: false });
            return true;
          }

          const res = await apiPost("/api/pipeline/run", {
            config_path: configPath,
            target_type: "step",
            target_name: "train",
            profile_id: "local",
            multiview: isMv,
            train_n: nModels,
            max_epochs: maxEpochs,
            force,
            slots: slots.length > 0 ? slots : null,
          });
          showToast("Started pose model training.");
          await focusJobInTerminal(res.job);
          return true;
        } catch (err) {
          showToast(`Training launch failed: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: remote ? "Submitting..." : "Starting..." }
    );
  });

  // Step 5: Track 3-way segmented controls, local runner, detached session & backlog loop
  document.querySelectorAll("[data-track-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.id === "btn-track-cluster" && trackMode !== "local") return;
      setTrackMode(btn.dataset.trackMode);
    });
  });

  document.getElementById("track-session-profile-select").addEventListener("change", () => {
    refreshStripConnectionBadge("track-session-profile-select", "track-session-conn-pill");
    syncHpcPrerequisiteGates();
  });
  document.getElementById("track-session-sync")?.addEventListener("change", syncHpcPrerequisiteGates);
  document.querySelectorAll(".track-remote-step-cb").forEach((cb) => {
    cb.addEventListener("change", syncHpcPrerequisiteGates);
  });
  document.getElementById("btn-track-session-connect").addEventListener("click", () => {
    quickConnectFromStrip("track-session-profile-select", "track-session-conn-pill");
  });
  document.getElementById("btn-track-session-manage-servers").addEventListener("click", openComputeProfilesModal);

  document.getElementById("backlog-profile-select").addEventListener("change", () => {
    cleanupAuditId = null;
    document.getElementById("btn-cleanup-confirm").disabled = true;
    renderRemoteSessionsCards();
    refreshStripConnectionBadge("backlog-profile-select", "backlog-conn-pill");
    syncHpcPrerequisiteGates();
  });
  document.getElementById("backlog-dry-run")?.addEventListener("change", syncHpcPrerequisiteGates);
  document.getElementById("btn-backlog-connect").addEventListener("click", () => {
    quickConnectFromStrip("backlog-profile-select", "backlog-conn-pill");
  });
  document.getElementById("btn-track-manage-servers").addEventListener("click", openComputeProfilesModal);

  document.getElementById("btn-track-refresh-sessions").addEventListener("click", openClusterJobs);

  document.getElementById("btn-submit-detached-track").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    const profileId = document.getElementById("track-session-profile-select").value || "local";
    if (profileId === "local") {
      showToast("Add or select a remote server profile first.", true);
      openComputeProfilesModal();
      return;
    }
    const chosenSteps = Array.from(document.querySelectorAll(".track-remote-step-cb:checked")).map((cb) => cb.value);
    if (chosenSteps.length === 0) {
      showToast("Select at least one tracking step to submit.", true);
      return;
    }
    const extraArgs = [];
    if (document.getElementById("track-remote-force").checked) {
      extraArgs.push("--force");
    }
    await runButtonAction(
      "btn-submit-detached-track",
      async () => {
        try {
          const res = await apiPost("/api/compute/sessions/launch", {
            profile_id: profileId,
            steps: chosenSteps,
            config_path: state.activeConfigPath,
            session_mode: document.getElementById("track-session-mode").value || null,
            sync_before_submit: document.getElementById("track-session-sync").checked,
            extra_cli_args: extraArgs,
            job_name: "bp_track",
          });
          showToast(`Submitted detached tracking session (${res.session.remote_job_id || res.session.session_id}).`);
          await refreshRemoteSessions({ refreshRemote: false });
          return true;
        } catch (err) {
          showToast(`Detached tracking launch failed: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Submitting..." }
    );
  });

  document.getElementById("btn-run-track-sequence").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace first.", true);
      return;
    }
    const configPath = state.activeConfigPath;
    const smooth = document.getElementById("cfg-lp-smooth");
    if (!smooth.reportValidity()) return;
    const smoothVal = smooth.value === "" ? 10.0 : smooth.valueAsNumber;
    const slots = Array.from(document.querySelectorAll(".track-slot-cb:checked")).map((cb) => Number(cb.value));

    await runButtonAction(
      "btn-run-track-sequence",
      async () => {
        try {
          await saveTrackingSmoothness(configPath, smoothVal);

          const res = await apiPost("/api/pipeline/run-sequence", {
            config_path: configPath,
            steps: ["predict", "eks", "eks2anipose"],
            profile_id: "local",
            force: document.getElementById("track-force").checked,
            slots: slots.length > 0 ? slots : null,
          });
          showToast("Started 2D prediction, Kalman smoothing, and 2D formatting.");
          await focusJobInTerminal(res.job);
          return true;
        } catch (err) {
          showToast(`Tracking launch failed: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Starting..." }
    );
  });

  document.querySelectorAll("[data-track-substep]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.activeConfigPath) return;
      const stepName = btn.dataset.trackSubstep;
      const slots = Array.from(document.querySelectorAll(".track-slot-cb:checked")).map((cb) => Number(cb.value));
      const configPath = state.activeConfigPath;
      const useSlots = ["predict", "eks"].includes(stepName) && slots.length > 0;
      await runButtonAction(
        btn,
        async () => {
          try {
            if (stepName === "eks") {
              const smooth = document.getElementById("cfg-lp-smooth");
              if (!smooth.reportValidity()) return false;
              await saveTrackingSmoothness(configPath, smooth.value === "" ? 10.0 : smooth.valueAsNumber);
            }
            const res = await apiPost("/api/pipeline/run", {
              config_path: configPath,
              target_type: "step",
              target_name: stepName,
              profile_id: "local",
              force: document.getElementById("track-force").checked,
              slots: useSlots ? slots : null,
            });
            showToast(`Started ${stepName}...`);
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
  });

  // HPC Backlog Loop & Remote Cleanup
  document.getElementById("backlog-limit-mode").addEventListener("change", (ev) => {
    const m = ev.target.value;
    document.getElementById("backlog-budget-row").classList.toggle("hidden", m !== "budget");
    document.getElementById("backlog-group-row").classList.toggle("hidden", m !== "group");
  });

  document.getElementById("btn-backlog-preview").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    await runButtonAction(
      "btn-backlog-preview",
      async () => {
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
          return true;
        } catch (err) {
          showToast(`Batch preview failed: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Previewing..." }
    );
  });

  document.getElementById("btn-backlog-start").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    await runButtonAction(
      "btn-backlog-start",
      async () => {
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
          return true;
        } catch (err) {
          showToast(`Could not start HPC batch loop: ${err.message}`, true);
          return false;
        }
      },
      { busyLabel: "Starting..." }
    );
  });

  document.getElementById("cleanup-session-select").addEventListener("change", () => {
    cleanupAuditId = null;
    document.getElementById("btn-cleanup-confirm").disabled = true;
    document.getElementById("btn-cleanup-discard").classList.add("hidden");
  });
  document.getElementById("btn-cleanup-dryrun").addEventListener("click", async () => {
    if (!state.activeConfigPath) return;
    const outBox = document.getElementById("cleanup-output-box");
    cleanupAuditId = null;
    document.getElementById("btn-cleanup-confirm").disabled = true;
    document.getElementById("btn-cleanup-discard").classList.add("hidden");
    outBox.classList.remove("hidden");
    outBox.textContent = "Checking remote trial directories for verified 3D trajectories...";
    try {
      const res = await apiPost("/api/hpc/cleanup", {
        config_path: state.activeConfigPath,
        profile_id: document.getElementById("backlog-profile-select").value,
        session_id: document.getElementById("cleanup-session-select").value || null,
        confirm_delete: false,
      });
      const dryBytes = res.would_free_bytes ?? res.freed_bytes ?? 0;
      const mb = (dryBytes / (1024 ** 2)).toFixed(2);
      const msg = res.error || res.message || "";
      const list = (res.files || []).join("\n") || "No eligible remote videos found.";
      outBox.textContent = `Audit complete: ${res.files ? res.files.length : 0} video(s) eligible (${mb} MiB)\n${msg ? msg + "\n" : ""}${list}`;
      if (res.error) showToast(res.error, "error");
      cleanupAuditId = res.audit_id || null;
      document.getElementById("btn-cleanup-confirm").disabled = !cleanupAuditId;
      document.getElementById("btn-cleanup-discard").classList.toggle("hidden", !res.pending_approval);
    } catch (err) {
      outBox.textContent = `Cleanup audit failed: ${err.message}`;
    }
  });

  document.getElementById("btn-cleanup-confirm").addEventListener("click", async () => {
    const outBox = document.getElementById("cleanup-output-box");
    outBox.classList.remove("hidden");
    const auditId = cleanupAuditId;
    cleanupAuditId = null;
    document.getElementById("btn-cleanup-discard").classList.add("hidden");
    document.getElementById("btn-cleanup-confirm").disabled = true;
    if (!auditId) return;
    try {
      const res = await apiPost("/api/hpc/cleanup", {
        config_path: state.activeConfigPath,
        profile_id: document.getElementById("backlog-profile-select").value,
        session_id: document.getElementById("cleanup-session-select").value || null,
        confirm_delete: true,
        audit_id: auditId,
      });
      if (!res.ok) {
        cleanupAuditId = res.audit_id || auditId;
        document.getElementById("btn-cleanup-discard").classList.toggle("hidden", !res.pending_approval);
        document.getElementById("btn-cleanup-confirm").disabled = false;
        const deleted = res.file_details?.filter(file => file.deleted).length || 0;
        const audit = res.log_file ? ` Audit: ${res.log_file}` : "";
        throw new Error(`${res.error || "Cleanup did not complete."} Deleted ${deleted} file(s).${audit}`);
      }
      const mb = (res.freed_bytes / (1024 ** 2)).toFixed(2);
      const deleted = res.file_details?.filter(file => file.deleted).length || 0;
      const absent = res.absent_after_attempt?.length || 0;
      outBox.textContent = `Removed ${deleted} verified remote video(s), freeing ${mb} MiB.` +
        (absent ? ` ${absent} already absent after an earlier deletion attempt.` : "");
      document.getElementById("btn-cleanup-confirm").disabled = true;
    } catch (err) {
      cleanupAuditId ||= auditId;
      document.getElementById("btn-cleanup-confirm").disabled = false;
      outBox.textContent = `Remote deletion failed: ${err.message}`;
    }
  });

  document.getElementById("btn-cleanup-discard").addEventListener("click", async () => {
    if (!cleanupAuditId) return;
    try {
      await apiPost("/api/hpc/cleanup", {
        config_path: state.activeConfigPath,
        profile_id: document.getElementById("backlog-profile-select").value,
        session_id: document.getElementById("cleanup-session-select").value || null,
        audit_id: cleanupAuditId,
        discard_approval: true,
      });
      cleanupAuditId = null;
      document.getElementById("btn-cleanup-discard").classList.add("hidden");
      document.getElementById("btn-cleanup-confirm").disabled = true;
      document.getElementById("cleanup-output-box").textContent = "Approval discarded. Run a fresh audit to continue.";
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Compute Profiles Modal controls (Connection, 2FA SSH Login & Remote Env Picker)
  document.getElementById("compute-profiles-sheet-mount")?.addEventListener("input", (ev) => {
    if (ev.target && ev.target.id !== "hpc-profile-select") {
      setInlineSaveBadge("prof-save-status", "dirty", "Unsaved edits");
    }
  });

  document.getElementById("hpc-profile-select").addEventListener("change", async (ev) => {
    selectedProfileId = ev.target.value;
    populateProfileForm(selectedProfileId);
    setInlineSaveBadge("prof-save-status", "saved", "Profile saved");
    await refreshScriptPreview();
    await checkModalProfileSessionStatus();
  });

  document.getElementById("btn-hpc-new-profile").addEventListener("click", () => {
    selectedProfileId = "";
    populateProfileForm("__new__");
    document.getElementById("prof-id").disabled = false;
    document.getElementById("prof-id").value = "slurm-cluster";
    document.getElementById("prof-name").value = "HPC Slurm Cluster";
    document.getElementById("prof-kind").value = "hpc";
    toggleProfileKindSections();
    renderModalSessionState(null);
    setInlineSaveBadge("prof-save-status", "dirty", "Unsaved new profile");
    refreshScriptPreview();
  });

  document.getElementById("prof-kind").addEventListener("change", () => {
    toggleProfileKindSections();
    refreshScriptPreview();
  });

  document.getElementById("btn-prof-connect").addEventListener("click", async () => {
    const prof = readProfileForm();
    if (prof.kind === "local" || !prof.host) {
      showToast("Enter an SSH host before connecting.", true);
      return;
    }
    const pid = prof.id || "remote-server";
    try {
      const saveRes = await apiPost("/api/compute/profiles", {
        config_path: state.activeConfigPath,
        profile: prof,
      });
      selectedProfileId = saveRes.saved_id || pid;
      hpcProfiles = saveRes.profiles || [];
      renderAllProfileDropdowns();

      const connRes = await apiPost(`/api/compute/profiles/${encodeURIComponent(selectedProfileId)}/connect`, {
        config_path: state.activeConfigPath,
        profile: prof,
      });
      sessionStatusByProfile[selectedProfileId] = connRes;
      renderModalSessionState(connRes);
      if (connRes.connected || connRes.multiplex_active) {
        showToast(`Connected multiplexed SSH session to ${prof.host}.`);
      } else if (connRes.auth_required) {
        showToast("Interactive 2FA / password required — copy the login command below.", true);
      }
    } catch (err) {
      showToast(`Could not connect SSH session: ${err.message}`, true);
    }
  });

  document.getElementById("btn-prof-disconnect").addEventListener("click", async () => {
    const prof = readProfileForm();
    if (!prof.id || prof.kind === "local") return;
    try {
      const res = await apiPost(`/api/compute/profiles/${encodeURIComponent(prof.id)}/disconnect`, {
        config_path: state.activeConfigPath,
        profile: prof,
      });
      showToast(res.message || "Closed multiplexed SSH socket.");
      await checkModalProfileSessionStatus();
    } catch (err) {
      showToast(`Disconnect error: ${err.message}`, true);
    }
  });

  document.getElementById("btn-copy-login-cmd").addEventListener("click", () => {
    const cmd = document.getElementById("prof-login-cmd").textContent.trim();
    copyTextToClipboard(cmd, "SSH login command");
  });

  document.getElementById("btn-prof-scan-envs").addEventListener("click", async () => {
    const prof = readProfileForm();
    if (prof.kind === "local" || !prof.host) {
      showToast("Configure an SSH or HPC host first.", true);
      return;
    }
    const scanBtn = document.getElementById("btn-prof-scan-envs");
    scanBtn.disabled = true;
    scanBtn.textContent = "Scanning...";
    try {
      const saveRes = await apiPost("/api/compute/profiles", {
        config_path: state.activeConfigPath,
        profile: prof,
      });
      const pid = saveRes.saved_id || prof.id;
      selectedProfileId = pid;
      hpcProfiles = saveRes.profiles || [];
      renderAllProfileDropdowns();

      const q = state.activeConfigPath ? `?config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
      const envRes = await apiGet(`/api/compute/profiles/${encodeURIComponent(pid)}/environments${q}`);
      if (!envRes.ok) {
        throw new Error(envRes.error || "Connect SSH session first to scan remote Conda environments.");
      }
      const envs = envRes.discovered_envs || [];
      const picker = document.getElementById("prof-remote-env-picker");
      picker.innerHTML = `<option value="">Select discovered remote Conda env (${envs.length})...</option>`;
      for (const e of envs) {
        const name = e.name || (e.prefix ? e.prefix.split("/").pop() : "");
        if (!name) continue;
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = `${name}${e.prefix ? " (" + e.prefix + ")" : ""}`;
        picker.appendChild(opt);
      }
      showToast(`Discovered ${envs.length} remote Conda environment(s).`);
    } catch (err) {
      showToast(`Remote scan failed: ${err.message}`, true);
    } finally {
      scanBtn.disabled = false;
      scanBtn.textContent = "Scan HPC Envs";
    }
  });

  document.getElementById("prof-remote-env-picker").addEventListener("change", (ev) => {
    const envName = ev.target.value;
    if (envName) {
      document.getElementById("prof-env-act").value = `conda activate ${envName}`;
      refreshScriptPreview();
    }
  });

  document.querySelectorAll(".preview-step-cb").forEach((cb) => {
    cb.addEventListener("change", refreshScriptPreview);
  });

  document.getElementById("btn-prof-preview-script").addEventListener("click", refreshScriptPreview);

  document.getElementById("btn-prof-save").addEventListener("click", async () => {
    const prof = readProfileForm();
    await runButtonAction(
      "btn-prof-save",
      async () => {
        try {
          const res = await apiPost("/api/compute/profiles", {
            config_path: state.activeConfigPath,
            profile: prof,
          });
          selectedProfileId = res.saved_id;
          setInlineSaveBadge("prof-save-status", "saved", "Profile saved");
          showToast(`Saved server profile '${prof.name}'.`);
          await reloadWorkspace();
          await refreshComputeProfilesModal();
          setInlineSaveBadge("prof-save-status", "saved", "Profile saved");
          return true;
        } catch (err) {
          showToast(`Could not save profile: ${err.message}`, true);
          return false;
        }
      },
      {
        busyLabel: "Saving...",
        doneLabel: "Saved",
        badgeId: "prof-save-status",
        savedBadgeText: "Profile saved",
      }
    );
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
      setInlineSaveBadge("prof-save-status", "saved", "Profile saved");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-prof-test").addEventListener("click", async () => {
    const out = document.getElementById("prof-test-output");
    out.textContent = "Testing SSH and scheduler connectivity...";
    await runButtonAction(
      "btn-prof-test",
      async () => {
        try {
          const res = await apiPost("/api/compute/test-profile", { profile: readProfileForm() });
          out.textContent = `${res.ok ? "Connected" : "Check Failed"}: ${res.message || ""} ${res.stdout ? "· " + res.stdout : ""}`;
          return Boolean(res.ok);
        } catch (err) {
          out.textContent = `Connection test error: ${err.message}`;
          return false;
        }
      },
      { busyLabel: "Testing..." }
    );
  });

  // Remote Log Viewer Modal controls
  document.getElementById("btn-refresh-remote-logs").addEventListener("click", fetchActiveRemoteSessionLogs);
  document.getElementById("btn-copy-tmux-attach").addEventListener("click", () => {
    const cmd = document.getElementById("remote-logs-attach-cmd").textContent.trim();
    copyTextToClipboard(cmd, "tmux attach command");
  });
}
