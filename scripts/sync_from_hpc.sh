#!/usr/bin/env bash
# sync_from_hpc.sh — pull trained models, predictions, and pipeline state back from HPC
#
# Run after HPC steps (train, predict, eks, eks2anipose, label-videos) complete.
#
# Usage:
#   ./scripts/sync_from_hpc.sh
#   ./scripts/sync_from_hpc.sh --dry-run    # preview without transferring

set -euo pipefail

# ── Configure these for your HPC ─────────────────────────────────────────────
HPC_USER="akannamk"
HPC_HOST="hpc-glogin.u-strasbg.fr"
HPC_DATA_ROOT="/home2020/home/inci/akannamk/anthim_data"
SSH_KEY="$HOME/.ssh/hpc_key"
# ─────────────────────────────────────────────────────────────────────────────

LOCAL_DATA_ROOT="/mnt/c/Users/anzal.shahul/Documents/data/anthime_data"

# SSH ControlMaster: single connection reused for all rsync pulls.
SSH_SOCKET="/tmp/hpc_ctl_${HPC_USER}_$$"
SSH_OPTS=(-i "${SSH_KEY}" -o ControlMaster=auto -o ControlPath="${SSH_SOCKET}" -o ControlPersist=10m -o StrictHostKeyChecking=accept-new)
RSYNC_BASE=(-avz --progress --stats --partial --append-verify -e "ssh ${SSH_OPTS[*]}")

DRY_RUN=()
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=(--dry-run)
    echo "[dry-run] No files will be transferred."
fi

echo "==> Opening SSH connection to ${HPC_HOST}..."
ssh "${SSH_OPTS[@]}" -nNf "${HPC_USER}@${HPC_HOST}"
trap 'ssh -S "${SSH_SOCKET}" -O exit "${HPC_USER}@${HPC_HOST}" 2>/dev/null || true' EXIT

# ── 1. Trained LP models (written by train step into projects/) ───────────────
# Only pull model weight files, not the full training data we already have.
echo ""
echo "[1/6] Trained LP models..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    --recursive \
    --exclude "labeled-data/" \
    --exclude "dlc_source_videos/" \
    --exclude "*.mp4" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/projects/" \
    "${LOCAL_DATA_ROOT}/projects/"

# ── 2. LP raw inference outputs (video_preds dirs, needed by EKS) ────────────
echo ""
echo "[2/6] LP raw prediction outputs..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    --recursive \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/outputs/" \
    "${LOCAL_DATA_ROOT}/outputs/"

# ── 3. Per-trial pipeline outputs (predictions CSVs, EKS, pose-2d, pose-3d) ──
# Excludes videos (already local from ingest) and large log/debug artifacts.
echo ""
echo "[3/6] Per-trial prediction CSVs, EKS, pose-2d H5s, pose-3d CSVs..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    --recursive \
    --exclude "*.mp4" \
    --exclude "*.avi" \
    --exclude "*.mkv" \
    --exclude "prediction_logs/" \
    --exclude "tb_logs/" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/run_*" \
    "${LOCAL_DATA_ROOT}/"

# ── 4. Calibration project (config.toml + calibration.toml for triangulate) ──
echo ""
echo "[4/6] Calibration files..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    --recursive \
    --exclude "calibration/*.mp4" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/calibration/" \
    "${LOCAL_DATA_ROOT}/calibration/"

# ── 5. config.yml — pull to a separate file, do NOT overwrite local config ────
# The HPC config.yml has HPC-specific paths (analysis_root, config_path, etc.)
# that are wrong on your local machine. We save it alongside for reference only.
echo ""
echo "[5/6] config.yml (saved as config.hpc.yml — does not overwrite local config)..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/config.yml" \
    "${LOCAL_DATA_ROOT}/config.hpc.yml"

# ── 6. Pipeline state (reflects which HPC steps completed) ───────────────────
echo ""
echo "[6/6] Pipeline state..."
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/pipeline_state.json" \
    "${LOCAL_DATA_ROOT}/pipeline_state.hpc.json"

echo ""
echo "Sync from HPC complete. Remote state saved to pipeline_state.hpc.json."
