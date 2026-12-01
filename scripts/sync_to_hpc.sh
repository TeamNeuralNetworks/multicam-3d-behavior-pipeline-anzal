#!/usr/bin/env bash
# sync_to_hpc.sh — copy annotated trials + pipeline artifacts to HPC
#
# Run after all local steps (build-secondary, build-lp) are complete.
#
# ONE-TIME SSH KEY SETUP (run these once in your terminal before using this script):
#   ssh-keygen -t ed25519 -f ~/.ssh/hpc_key -C "anzal@hpc"
#   ssh-copy-id -i ~/.ssh/hpc_key.pub akannamk@hpc-glogin.u-strasbg.fr
# After that, no password is ever needed again.
#
# Usage:
#   ./scripts/sync_to_hpc.sh
#   ./scripts/sync_to_hpc.sh --dry-run    # preview without transferring

set -euo pipefail

# ── Configure these for your HPC ─────────────────────────────────────────────
HPC_USER="akannamk"
HPC_HOST="hpc-glogin.u-strasbg.fr"
HPC_DATA_ROOT="/home2020/home/inci/akannamk/anthim_data"
SSH_KEY="$HOME/.ssh/hpc_key"
# ─────────────────────────────────────────────────────────────────────────────

LOCAL_DATA_ROOT="/mnt/c/Users/anzal.shahul/Documents/data/anthime_data"
LOCAL_PIPELINE_ROOT="/mnt/c/Users/anzal.shahul/Documents/Behavior_Pipeline_Multicam"
HPC_PIPELINE_ROOT="/home2020/home/inci/akannamk/Behavior_Pipeline_Multicam"
DLC_REF_LABELED_DATA="${LOCAL_DATA_ROOT}/projects/SideCam_DLC-unknown_scorer-2026-06-30/labeled-data"

# SSH ControlMaster: open one connection, all rsync calls reuse it.
SSH_SOCKET="/tmp/hpc_ctl_${HPC_USER}_$$"
SSH_OPTS=(-i "${SSH_KEY}" -o ControlMaster=auto -o ControlPath="${SSH_SOCKET}" -o ControlPersist=10m -o StrictHostKeyChecking=accept-new)
RSYNC_BASE=(-avz --progress --stats --partial --append-verify -e "ssh ${SSH_OPTS[*]}")

DRY_RUN=()
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=(--dry-run)
    echo "[dry-run] No files will be transferred."
fi

# Open the master connection once — password prompt here only (if key not set up)
echo "==> Opening SSH connection to ${HPC_HOST}..."
ssh "${SSH_OPTS[@]}" -nNf "${HPC_USER}@${HPC_HOST}"
trap 'ssh -S "${SSH_SOCKET}" -O exit "${HPC_USER}@${HPC_HOST}" 2>/dev/null || true' EXIT

# ── 1. Build trial file list from the DLC ref project labeled-data ───────────
# Ground truth: exactly the trials that were extracted (79 trials).
# labeled-data folders are named  hh-mm-ss_SideCam — strip the camera suffix
# to get the trial name, then find the matching full path under the run folder.
TRIAL_LIST=$(mktemp /tmp/hpc_trial_list.XXXXXX)
trap 'rm -f "$TRIAL_LIST"' EXIT

python3 - <<'PYEOF' > "$TRIAL_LIST"
import os
from pathlib import Path

local_data_root = Path("/mnt/c/Users/anzal.shahul/Documents/data/anthime_data")
run_root = local_data_root / "run_20260625_153823"
dlc_labeled = Path("/mnt/c/Users/anzal.shahul/Documents/data/anthime_data/projects/SideCam_DLC-unknown_scorer-2026-06-30/labeled-data")

trial_names = {d.name.split("_")[0] for d in dlc_labeled.iterdir() if d.is_dir()}

for dirpath, dirnames, filenames in os.walk(run_root):
    p = Path(dirpath)
    if p.name in trial_names and any(f.endswith(".mp4") for f in filenames):
        # path relative to local_data_root so rsync can mirror the structure
        print(str(p.relative_to(local_data_root)))
PYEOF

COUNT=$(wc -l < "$TRIAL_LIST")
echo "==> Syncing ${COUNT} trial directories to ${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}"

# ── 2. Trial videos ───────────────────────────────────────────────────────────
echo ""
echo "[1/3] Trial videos (${COUNT} trials, all camera views)..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    --recursive \
    --files-from="$TRIAL_LIST" \
    "${LOCAL_DATA_ROOT}/" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/"

# ── 3. Projects (DLC labeled-data + LP project) ───────────────────────────────
# dlc_source_videos are WSL-local symlinks; repath-dlc rebuilds them on HPC.
echo ""
echo "[2/3] Projects (DLC labeled frames + LP project)..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    --recursive \
    --exclude "dlc_source_videos/" \
    "${LOCAL_DATA_ROOT}/projects/" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/projects/"

# ── 4. Pipeline source code (carries all local fixes to HPC) ─────────────────
echo ""
echo "[3/5] Pipeline source code..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    --recursive \
    --exclude "__pycache__/" \
    --exclude "*.pyc" \
    --exclude ".git/" \
    --exclude "outputs/" \
    --exclude "pipeline_run.log" \
    "${LOCAL_PIPELINE_ROOT}/" \
    "${HPC_USER}@${HPC_HOST}:${HPC_PIPELINE_ROOT}/"

# ── 5. Calibration project (videos + config.toml for anipose calibrate) ──────
# Includes the converted MP4s — they're needed by anipose on HPC.
echo ""
echo "[4/5] Calibration videos and config.toml..."
if [[ -d "${LOCAL_DATA_ROOT}/calibration" ]]; then
    rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
        --recursive \
        "${LOCAL_DATA_ROOT}/calibration/" \
        "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/calibration/"
else
    echo "  (no calibration/ directory found locally — skipping)"
fi

# ── 6. Config + pipeline state ────────────────────────────────────────────────
echo ""
echo "[5/5] Config and pipeline state..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    "${LOCAL_DATA_ROOT}/config.yml" \
    "${LOCAL_DATA_ROOT}/pipeline_state.json" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/"

# ── 6. Post-transfer reminder ─────────────────────────────────────────────────
cat <<'MSG'

Transfer complete.

On HPC, reinstall the pipeline to pick up code changes:
  cd /home2020/home/inci/akannamk/Behavior_Pipeline_Multicam
  pip install -e .

Update paths in config.yml:
  paths:
    analysis_root: /home2020/home/inci/akannamk/anthim_data
    config_path:   /home2020/home/inci/akannamk/anthim_data/config.yml

Then fix DLC project paths for the new machine:
  behavior-pipeline step repath-dlc
MSG
