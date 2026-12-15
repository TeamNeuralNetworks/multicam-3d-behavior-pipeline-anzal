#!/usr/bin/env bash
# sync_new_trials_to_hpc.sh — push ONLY trials that don't have 3D tracking yet
#
# Run this on your LOCAL workstation (not on HPC). It scans the local run
# folder(s) for trial directories that have no pose-3d/<tag> output locally
# (i.e. haven't come back from HPC as "tracked" yet), and rsyncs just those
# trial folders (videos + metadata) to HPC. Trials that already have local
# pose-3d output are skipped — HPC already finished them, no need to resend
# the video.
#
# This does NOT touch code, config, calibration, or projects/ — use the
# existing sync_to_hpc.sh for that. This script only moves new raw trial data.
#
# Usage:
#   ./scripts/sync_new_trials_to_hpc.sh [--tag default_sv] [--dry-run] [--budget-gb N] [--per-group N]
#
# --budget-gb caps how much gets selected to push in this run, stopping once
# adding the next trial (in on-disk day/experiment order) would exceed N GB.
# This fills sequentially — e.g. all of day 1, then day 2 — so early days get
# full coverage before later ones get anything.
#
# --per-group N instead picks the first N untracked trials from EVERY
# experiment folder (each day/experiment_* dir is a "group"), so every day
# and every experiment gets represented instead of exhausting the budget on
# the earliest days. Use this for a representative sample across the whole
# backlog. Mutually exclusive with --budget-gb.
#
# Either way, when remote free space is less than the full untracked backlog:
# push a budget-sized/per-group chunk, let HPC track it, free space with
# cleanup_hpc_videos.sh, then re-run for the rest (already-tracked trials are
# always skipped automatically).

set -euo pipefail

# ── Configure these for your HPC ─────────────────────────────────────────────
HPC_USER="akannamk"
HPC_HOST="hpc-glogin.u-strasbg.fr"
HPC_DATA_ROOT="/home2020/home/inci/akannamk/anthim_data"
SSH_KEY="$HOME/.ssh/hpc_key"
# ─────────────────────────────────────────────────────────────────────────────

LOCAL_DATA_ROOT="/mnt/c/Users/anzal.shahul/Documents/data/anthime_data"
MODEL_TAG="default_sv"

DRY_RUN=()
BUDGET_GB=""
PER_GROUP=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=(--dry-run); echo "[dry-run] No files will be transferred."; shift ;;
        --tag) MODEL_TAG="$2"; shift 2 ;;
        --tag=*) MODEL_TAG="${1#--tag=}"; shift ;;
        --budget-gb) BUDGET_GB="$2"; shift 2 ;;
        --budget-gb=*) BUDGET_GB="${1#--budget-gb=}"; shift ;;
        --per-group) PER_GROUP="$2"; shift 2 ;;
        --per-group=*) PER_GROUP="${1#--per-group=}"; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [[ -n "$BUDGET_GB" && -n "$PER_GROUP" ]]; then
    echo "ERROR: --budget-gb and --per-group are mutually exclusive." >&2
    exit 1
fi

SSH_SOCKET="/tmp/hpc_ctl_${HPC_USER}_$$"
SSH_OPTS=(-i "${SSH_KEY}" -o ControlMaster=auto -o ControlPath="${SSH_SOCKET}" -o ControlPersist=10m -o StrictHostKeyChecking=accept-new)
RSYNC_BASE=(-avz --progress --stats --partial --append-verify -e "ssh ${SSH_OPTS[*]}")

TRIAL_LIST=$(mktemp /tmp/hpc_untracked_trials.XXXXXX)
cleanup() {
    rm -f "$TRIAL_LIST"
    ssh -S "${SSH_SOCKET}" -O exit "${HPC_USER}@${HPC_HOST}" 2>/dev/null || true
}
trap cleanup EXIT

echo "==> Opening SSH connection to ${HPC_HOST}..."
ssh "${SSH_OPTS[@]}" -nNf "${HPC_USER}@${HPC_HOST}"

# ── 1. Find trial dirs with videos lacking verified local pose-3d output ──────
REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" python3 - "$LOCAL_DATA_ROOT" "$MODEL_TAG" "$BUDGET_GB" "$PER_GROUP" <<'PYEOF' > "$TRIAL_LIST"
import sys
from pathlib import Path

from behavior_pipeline.compute.ssh_sync import select_untracked_trials
from behavior_pipeline.core.config import load_config

local_data_root = Path(sys.argv[1]).resolve()
model_tag = sys.argv[2]
budget_gb = float(sys.argv[3]) if sys.argv[3] else None
per_group = int(sys.argv[4]) if sys.argv[4] else None

cfg = None
for candidate in (local_data_root / "config.yml", local_data_root.parent / "config.yml"):
    if candidate.is_file():
        cfg = load_config(candidate)
        if isinstance(cfg, dict):
            cfg.setdefault("paths", {})["config_path"] = str(candidate.resolve())
        break

result = select_untracked_trials(
    local_data_root,
    model_tag,
    budget_gb=budget_gb,
    per_group=per_group,
    cfg=cfg,
)
selected = result["selected"]
total_untracked = result["total_untracked"]
selected_bytes = result["selected_bytes"]
remaining = result["remaining"]

for p in selected:
    print(Path(p).resolve().relative_to(local_data_root).as_posix())

if per_group is not None:
    groups = {Path(p).parent for p in selected}
    print(
        f"==> Per-group {per_group}: selected {len(selected)}/{total_untracked} trials "
        f"across {len(groups)} experiment group(s) ({selected_bytes/1e9:.1f} GB).",
        file=sys.stderr,
    )
elif budget_gb is not None:
    print(
        f"==> Budget {sys.argv[3]} GB: selected {len(selected)}/{total_untracked} trials "
        f"({selected_bytes/1e9:.1f} GB). {remaining} trial(s) left for a later run.",
        file=sys.stderr,
    )
PYEOF

COUNT=$(wc -l < "$TRIAL_LIST")
echo "==> ${COUNT} untracked trial(s) found under ${LOCAL_DATA_ROOT}"

if [[ "$COUNT" -eq 0 ]]; then
    echo "Nothing to sync — every local trial already has pose-3d/${MODEL_TAG} output."
    exit 0
fi

echo "--- Trials to push ---"
cat "$TRIAL_LIST"
echo "----------------------"

# ── 2. Push just those trial folders (videos + metadata) ─────────────────────
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    --recursive \
    --files-from="$TRIAL_LIST" \
    "${LOCAL_DATA_ROOT}/" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/"

# ── 3. Refresh pipeline state + archive local config snapshot without clobbering remote config.yml ──
if [[ -f "${LOCAL_DATA_ROOT}/config.yml" ]]; then
    rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
        "${LOCAL_DATA_ROOT}/config.yml" \
        "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/config.local.yml"
    rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
        --ignore-existing \
        "${LOCAL_DATA_ROOT}/config.yml" \
        "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/config.yml"
fi
if [[ -f "${LOCAL_DATA_ROOT}/pipeline_state.json" ]]; then
    rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
        "${LOCAL_DATA_ROOT}/pipeline_state.json" \
        "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/pipeline_state.json"
fi

echo ""
echo "Done. On HPC, run 'predict' / 'eks' / 'eks2anipose' / 'triangulate' for the new trials."
echo "(Skip 'label-videos' — no overlay videos needed for inference.)"
