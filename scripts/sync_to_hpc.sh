#!/usr/bin/env bash
# sync_to_hpc.sh — copy annotated trials + pipeline artifacts to HPC
#
# Run after all local steps (build-secondary, build-lp) are complete.
#
# Usage:
#   ./scripts/sync_to_hpc.sh
#   ./scripts/sync_to_hpc.sh --dry-run    # preview without transferring

set -euo pipefail

# ── Configure these for your HPC ─────────────────────────────────────────────
HPC_USER="anzal"
HPC_HOST="hpc.your-institution.edu"
HPC_DATA_ROOT="/scratch/data/anthime_data"
# ─────────────────────────────────────────────────────────────────────────────

LOCAL_DATA_ROOT="/mnt/c/Users/anzal.shahul/Documents/data/anthime_data"
DLC_REF_LABELED_DATA="${LOCAL_DATA_ROOT}/projects/SideCam_DLC-unknown_scorer-2026-06-30/labeled-data"
RSYNC_OPTS="-avz --progress --stats"

if [[ "${1:-}" == "--dry-run" ]]; then
    RSYNC_OPTS="${RSYNC_OPTS} --dry-run"
    echo "[dry-run] No files will be transferred."
fi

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
rsync $RSYNC_OPTS \
    --recursive \
    --files-from="$TRIAL_LIST" \
    "${LOCAL_DATA_ROOT}/" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/"

# ── 3. Projects (DLC labeled-data + LP project) ───────────────────────────────
# dlc_source_videos are WSL-local symlinks; repath-dlc rebuilds them on HPC.
echo ""
echo "[2/3] Projects (DLC labeled frames + LP project)..."
rsync $RSYNC_OPTS \
    --recursive \
    --exclude "dlc_source_videos/" \
    "${LOCAL_DATA_ROOT}/projects/" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/projects/"

# ── 4. Config + pipeline state ────────────────────────────────────────────────
echo ""
echo "[3/3] Config and pipeline state..."
rsync $RSYNC_OPTS \
    "${LOCAL_DATA_ROOT}/config.yml" \
    "${LOCAL_DATA_ROOT}/pipeline_state.json" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/"

# ── 5. Post-transfer reminder ─────────────────────────────────────────────────
cat <<'MSG'

Transfer complete.

Before running the pipeline on HPC, update paths in config.yml:
  paths:
    analysis_root: /scratch/data/anthime_data
    config_path:   /scratch/data/anthime_data/config.yml

Then fix DLC project paths for the new machine:
  behavior-pipeline repath-dlc
MSG
