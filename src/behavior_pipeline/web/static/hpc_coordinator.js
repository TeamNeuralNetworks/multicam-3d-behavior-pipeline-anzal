import {
  apiDelete,
  apiGet,
  apiPost,
  escapeHtml,
  focusJobInTerminal,
  reloadWorkspace,
  showToast,
  state,
  statusPillClass,
} from "./app.js";

let hpcProfiles = [];
let selectedProfileId = "local";

export function initHpcCoordinator() {
  const mount = document.getElementById("hpc-coordinator-mount");
  mount.innerHTML = `
    <div class="view-header">
      <div>
        <h1>Compute Profiles &amp; Quota-Aware HPC Backlog Coordinator</h1>
        <p class="view-desc">Manage local, SSH workstation, and Slurm / SGE / PBS cluster execution profiles, preview batch submission scripts, and orchestrate iterative disk-budgeted 3D tracking cycles.</p>
      </div>
    </div>

    <div class="two-col-grid">
      <!-- Compute Profile Editor -->
      <div class="card">
        <div class="card-title-row">
          <h3>Compute Target Profiles</h3>
          <div class="inline-controls">
            <select id="hpc-profile-select"></select>
            <button id="btn-hpc-new-profile" class="btn btn-secondary btn-sm" type="button">New Profile</button>
          </div>
        </div>

        <div class="form-grid">
          <div class="form-row">
            <label>Profile ID</label>
            <input id="prof-id" type="text" placeholder="cluster-a100" />
          </div>
          <div class="form-row">
            <label>Display Name</label>
            <input id="prof-name" type="text" placeholder="University Slurm A100" />
          </div>
          <div class="form-row">
            <label>Execution Kind</label>
            <select id="prof-kind">
              <option value="local">Local Workstation</option>
              <option value="ssh">Remote SSH Workstation</option>
              <option value="hpc">HPC Cluster Scheduler</option>
            </select>
          </div>
        </div>

        <div id="prof-ssh-section" class="hidden">
          <div class="form-grid">
            <div class="form-row">
              <label>SSH Host</label>
              <input id="prof-host" type="text" placeholder="login.hpc.university.edu" />
            </div>
            <div class="form-row">
              <label>SSH User / Port</label>
              <div class="input-with-btn">
                <input id="prof-user" type="text" placeholder="researcher" />
                <input id="prof-port" type="number" class="input-xs" value="22" />
              </div>
            </div>
            <div class="form-row">
              <label>SSH Identity Key (Optional)</label>
              <input id="prof-key" type="text" placeholder="~/.ssh/id_ed25519" />
            </div>
          </div>

          <div class="form-grid">
            <div class="form-row">
              <label>Remote Data Root</label>
              <input id="prof-remote-data" type="text" placeholder="/scratch/user/behavior_data" />
            </div>
            <div class="form-row">
              <label>Remote Pipeline Repo Root</label>
              <input id="prof-remote-repo" type="text" placeholder="/home/user/behavior_pipeline" />
            </div>
            <div class="form-row">
              <label>Environment Activation Command</label>
              <input id="prof-env-act" type="text" placeholder="conda activate bp_lightning-pose-eks" />
            </div>
          </div>
        </div>

        <div id="prof-scheduler-section" class="hidden">
          <div class="form-grid">
            <div class="form-row">
              <label>Batch Scheduler</label>
              <select id="prof-scheduler">
                <option value="slurm">Slurm (sbatch)</option>
                <option value="sge">Sun Grid Engine (qsub)</option>
                <option value="pbs">PBS / Torque (qsub)</option>
                <option value="custom">Custom Template</option>
              </select>
            </div>
            <div class="form-row">
              <label>Partition / Queue</label>
              <input id="prof-partition" type="text" placeholder="gpu" />
            </div>
            <div class="form-row">
              <label>Account / Allocation</label>
              <input id="prof-account" type="text" placeholder="neuro_lab" />
            </div>
          </div>

          <div class="form-grid">
            <div class="form-row">
              <label>GPUs / Type</label>
              <div class="input-with-btn">
                <input id="prof-gpus" type="number" class="input-xs" min="0" value="1" />
                <input id="prof-gpu-type" type="text" placeholder="a100 (optional)" />
              </div>
            </div>
            <div class="form-row">
              <label>CPUs / RAM (GiB)</label>
              <div class="input-with-btn">
                <input id="prof-cpus" type="number" class="input-xs" min="1" value="8" />
                <input id="prof-mem" type="number" class="input-xs" min="4" value="32" />
              </div>
            </div>
            <div class="form-row">
              <label>Walltime Limit</label>
              <input id="prof-walltime" type="text" value="24:00:00" />
            </div>
          </div>

          <div class="form-grid">
            <div class="form-row">
              <label>Environment Modules (one per line)</label>
              <textarea id="prof-modules" rows="2" placeholder="cuda/12.1&#10;ffmpeg/6.0"></textarea>
            </div>
            <div class="form-row">
              <label>Extra Scheduler Directives (one per line)</label>
              <textarea id="prof-directives" rows="2" placeholder="#SBATCH --mail-type=END"></textarea>
            </div>
          </div>
        </div>

        <div class="inline-controls" style="margin-top: 10px;">
          <button id="btn-prof-save" class="btn btn-primary btn-sm" type="button">Save Profile</button>
          <button id="btn-prof-test" class="btn btn-secondary btn-sm" type="button">Test SSH &amp; Cluster</button>
          <button id="btn-prof-preview-script" class="btn btn-secondary btn-sm" type="button">Preview Scheduler Script</button>
          <button id="btn-prof-delete" class="btn btn-danger btn-sm" type="button">Delete</button>
        </div>

        <div id="prof-test-output" class="muted-note" style="margin-top: 8px;"></div>
      </div>

      <!-- Live Batch Submission Script Preview -->
      <div class="card">
        <div class="card-title-row">
          <h3>Generated Scheduler Script Preview</h3>
          <div class="inline-controls">
            <label class="checkbox-inline"><input type="checkbox" class="preview-step-cb" value="train" checked /> train</label>
            <label class="checkbox-inline"><input type="checkbox" class="preview-step-cb" value="predict" checked /> predict</label>
            <label class="checkbox-inline"><input type="checkbox" class="preview-step-cb" value="eks" checked /> eks</label>
            <label class="checkbox-inline"><input type="checkbox" class="preview-step-cb" value="eks2anipose" checked /> eks2anipose</label>
            <label class="checkbox-inline"><input type="checkbox" class="preview-step-cb" value="triangulate" /> triangulate</label>
          </div>
        </div>
        <pre id="hpc-script-preview" class="code-block">Select or configure a profile and click "Preview Scheduler Script".</pre>
      </div>
    </div>

    <div class="two-col-grid">
      <!-- Quota-Aware Backlog Coordinator -->
      <div class="card">
        <div class="card-title-row">
          <h3>Quota-Aware HPC Backlog Runner</h3>
          <span class="badge-subtle">Iterative Sync -&gt; Track -&gt; Pull -&gt; Cleanup</span>
        </div>

        <div class="form-grid">
          <div class="form-row">
            <label>Remote Target Profile</label>
            <select id="backlog-profile-select"></select>
          </div>
          <div class="form-row">
            <label>Batch Selection Policy</label>
            <select id="backlog-limit-mode">
              <option value="budget">Disk Quota Cap (--budget-gb)</option>
              <option value="group">Per-Experiment Cap (--per-group)</option>
              <option value="all">All Untracked Trials</option>
            </select>
          </div>
          <div class="form-row" id="backlog-budget-row">
            <label>Max Batch Upload Size (GiB)</label>
            <input id="backlog-budget-gb" type="number" step="0.5" min="0.1" value="50.0" />
          </div>
          <div class="form-row hidden" id="backlog-group-row">
            <label>Trials per Experiment Folder</label>
            <input id="backlog-per-group" type="number" min="1" value="5" />
          </div>
        </div>

        <div class="inline-controls" style="margin: 8px 0;">
          <label class="checkbox-inline">
            <input type="checkbox" id="backlog-dry-run" />
            <span>Dry-Run Cycle Only</span>
          </label>
          <label class="checkbox-inline">
            <input type="checkbox" id="backlog-auto-cleanup" />
            <span>Auto-Delete Remote Videos After Verified Local pose-3d</span>
          </label>
        </div>

        <div class="inline-controls">
          <button id="btn-backlog-preview" class="btn btn-secondary btn-sm" type="button">Preview Untracked Batch</button>
          <button id="btn-backlog-start" class="btn btn-primary btn-sm" type="button">Start Backlog Coordinator</button>
        </div>

        <div id="backlog-preview-box" class="muted-note" style="margin-top: 10px;"></div>

        <div class="table-wrap" style="margin-top: 10px;">
          <table class="data-table" id="backlog-runs-table">
            <thead>
              <tr>
                <th>Run ID</th>
                <th>Profile</th>
                <th>Tag</th>
                <th>Status</th>
                <th>Batches</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <!-- Safe Two-Step Remote Video Cleanup -->
      <div class="card">
        <div class="card-title-row">
          <h3>Remote Tracked Video Cleanup</h3>
          <span class="badge-subtle">pose-3d Verification Guard</span>
        </div>
        <p class="muted-note" style="margin-bottom: 10px;">
          Identifies top-level video files (<code>.mp4</code>, <code>.avi</code>, <code>.mkv</code>, <code>.mov</code>) inside remote trial folders that already contain a non-empty <code>pose-3d/&lt;tag&gt;/*.csv</code> output. Always execute a dry-run audit before confirming deletion.
        </p>
        <div class="inline-controls">
          <button id="btn-cleanup-dryrun" class="btn btn-secondary btn-sm" type="button">1. Dry-Run Cleanup Audit</button>
          <button id="btn-cleanup-confirm" class="btn btn-danger btn-sm" type="button" disabled>2. Confirm Delete Verified Videos</button>
        </div>
        <pre id="cleanup-output-box" class="code-block" style="margin-top: 10px; max-height: 220px;">No remote cleanup audit executed yet.</pre>
      </div>
    </div>
  `;

  bindHpcEvents();
}

export async function refreshHpcCoordinator() {
  try {
    const q = state.activeConfigPath ? `?config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
    const profResp = await apiGet(`/api/compute/profiles${q}`);
    hpcProfiles = profResp.profiles || [];
    renderProfileSelectors();
    populateProfileForm(selectedProfileId);
    await refreshScriptPreview();

    const runsResp = await apiGet("/api/hpc/backlog");
    renderBacklogRuns(runsResp.runs || []);
  } catch (err) {
    showToast(`Failed to load HPC coordinator: ${err.message}`, true);
  }
}

function renderProfileSelectors() {
  const sel = document.getElementById("hpc-profile-select");
  const backlogSel = document.getElementById("backlog-profile-select");
  sel.innerHTML = "";
  backlogSel.innerHTML = "";

  for (const p of hpcProfiles) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${p.name} (${p.kind.toUpperCase()})`;
    sel.appendChild(opt);

    const opt2 = opt.cloneNode(true);
    backlogSel.appendChild(opt2);
  }

  if (!hpcProfiles.some((p) => p.id === selectedProfileId)) {
    selectedProfileId = (hpcProfiles[0] && hpcProfiles[0].id) || "local";
  }
  sel.value = selectedProfileId;
  const nonLocal = hpcProfiles.find((p) => p.kind !== "local");
  backlogSel.value = nonLocal ? nonLocal.id : selectedProfileId;
}

function populateProfileForm(profileId) {
  const p = hpcProfiles.find((item) => item.id === profileId) || {
    id: "custom-hpc",
    name: "New HPC Cluster",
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
  const tbody = document.querySelector("#backlog-runs-table tbody");
  tbody.innerHTML = "";
  if (!runs || runs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted-note">No HPC backlog coordinator runs recorded yet.</td></tr>`;
    return;
  }
  for (const r of runs) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono-path">${escapeHtml(r.id)}</td>
      <td>${escapeHtml(r.profile_id)}</td>
      <td class="mono-path">${escapeHtml(r.model_tag || "")}</td>
      <td><span class="status-pill ${statusPillClass(r.status)}">${escapeHtml(r.status)}</span></td>
      <td>${r.batches_completed}</td>
      <td></td>
    `;
    if (r.status === "running") {
      const stopBtn = document.createElement("button");
      stopBtn.type = "button";
      stopBtn.className = "btn btn-danger btn-sm";
      stopBtn.textContent = "Stop";
      stopBtn.addEventListener("click", async () => {
        await apiPost(`/api/hpc/backlog/${encodeURIComponent(r.id)}/stop`, {});
        await refreshHpcCoordinator();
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
      showToast(`Saved compute profile '${selectedProfileId}'.`);
      await reloadWorkspace();
      await refreshHpcCoordinator();
    } catch (err) {
      showToast(`Profile save failed: ${err.message}`, true);
    }
  });

  document.getElementById("btn-prof-delete").addEventListener("click", async () => {
    const id = document.getElementById("prof-id").value.trim();
    if (!id || id === "local") return;
    try {
      const q = state.activeConfigPath ? `?config_path=${encodeURIComponent(state.activeConfigPath)}` : "";
      await apiDelete(`/api/compute/profiles/${encodeURIComponent(id)}${q}`);
      selectedProfileId = "local";
      showToast(`Deleted profile '${id}'.`);
      await reloadWorkspace();
      await refreshHpcCoordinator();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-prof-test").addEventListener("click", async () => {
    const out = document.getElementById("prof-test-output");
    out.textContent = "Running diagnostic connectivity check...";
    try {
      const res = await apiPost("/api/compute/test-profile", { profile: readProfileForm() });
      out.textContent = `[${res.ok ? "PASS" : "FAIL"}] ${res.message || ""} ${res.stdout ? "| " + res.stdout : ""}`;
    } catch (err) {
      out.textContent = `Diagnostic error: ${err.message}`;
    }
  });

  document.getElementById("backlog-limit-mode").addEventListener("change", (ev) => {
    const m = ev.target.value;
    document.getElementById("backlog-budget-row").classList.toggle("hidden", m !== "budget");
    document.getElementById("backlog-group-row").classList.toggle("hidden", m !== "group");
  });

  document.getElementById("btn-backlog-preview").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace config.yml first.", true);
      return;
    }
    try {
      const res = await apiPost("/api/hpc/backlog/preview", {
        config_path: state.activeConfigPath,
        ...getBacklogBudgetParams(),
      });
      const gib = (res.selected_bytes / (1024 ** 3)).toFixed(2);
      document.getElementById("backlog-preview-box").textContent =
        `Tag ${res.model_tag}: Selected ${res.selected.length} of ${res.total_untracked} untracked trial(s) (${gib} GiB; ${res.remaining} remaining for subsequent cycles).`;
    } catch (err) {
      showToast(`Backlog preview failed: ${err.message}`, true);
    }
  });

  document.getElementById("btn-backlog-start").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace config.yml first.", true);
      return;
    }
    try {
      const res = await apiPost("/api/hpc/backlog/start", {
        config_path: state.activeConfigPath,
        profile_id: document.getElementById("backlog-profile-select").value,
        dry_run: document.getElementById("backlog-dry-run").checked,
        auto_cleanup: document.getElementById("backlog-auto-cleanup").checked,
        ...getBacklogBudgetParams(),
      });
      showToast(`Started HPC backlog coordinator (${res.run.id}).`);
      await focusJobInTerminal(res.job);
      await refreshHpcCoordinator();
    } catch (err) {
      showToast(`Backlog launch failed: ${err.message}`, true);
    }
  });

  document.getElementById("btn-cleanup-dryrun").addEventListener("click", async () => {
    if (!state.activeConfigPath) {
      showToast("Open a workspace config.yml first.", true);
      return;
    }
    const outBox = document.getElementById("cleanup-output-box");
    outBox.textContent = "Inspecting remote trial directories for verified pose-3d CSVs...";
    try {
      const res = await apiPost("/api/hpc/cleanup", {
        config_path: state.activeConfigPath,
        profile_id: document.getElementById("backlog-profile-select").value,
        confirm_delete: false,
      });
      const dryBytes = res.would_free_bytes ?? res.freed_bytes ?? 0;
      const mb = (dryBytes / (1024 ** 2)).toFixed(2);
      const msg = res.error || res.message || "";
      const list = (res.files || []).join("\n") || "(No eligible remote videos found)";
      outBox.textContent = `[DRY-RUN] ${res.files ? res.files.length : 0} video(s) eligible (${mb} MiB)\n${msg}\n${list}`;
      document.getElementById("btn-cleanup-confirm").disabled = !(res.files && res.files.length > 0);
    } catch (err) {
      outBox.textContent = `Remote cleanup audit failed: ${err.message}`;
    }
  });

  document.getElementById("btn-cleanup-confirm").addEventListener("click", async () => {
    const outBox = document.getElementById("cleanup-output-box");
    try {
      const res = await apiPost("/api/hpc/cleanup", {
        config_path: state.activeConfigPath,
        profile_id: document.getElementById("backlog-profile-select").value,
        confirm_delete: true,
      });
      const mb = (res.freed_bytes / (1024 ** 2)).toFixed(2);
      outBox.textContent = `[DELETED] Removed ${(res.files || []).length} verified remote video(s), freeing ${mb} MiB.`;
      document.getElementById("btn-cleanup-confirm").disabled = true;
    } catch (err) {
      outBox.textContent = `Remote video deletion failed: ${err.message}`;
    }
  });
}
