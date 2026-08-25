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

echo "==> Opening SSH connection to ${HPC_HOST}..."
ssh "${SSH_OPTS[@]}" -nNf "${HPC_USER}@${HPC_HOST}"
trap 'ssh -S "${SSH_SOCKET}" -O exit "${HPC_USER}@${HPC_HOST}" 2>/dev/null || true' EXIT

# ── 1. Find trial dirs with videos but no local pose-3d output for MODEL_TAG ──
TRIAL_LIST=$(mktemp /tmp/hpc_untracked_trials.XXXXXX)
trap 'rm -f "$TRIAL_LIST"' EXIT

python3 - "$LOCAL_DATA_ROOT" "$MODEL_TAG" "$BUDGET_GB" "$PER_GROUP" <<'PYEOF' > "$TRIAL_LIST"
import sys, os
from pathlib import Path
from collections import defaultdict

local_data_root = Path(sys.argv[1])
model_tag = sys.argv[2]
budget_gb = sys.argv[3]
per_group = sys.argv[4]
budget_bytes = float(budget_gb) * 1e9 if budget_gb else None
per_group_n = int(per_group) if per_group else None

RESERVED = {"pose-2d", "pose-3d", "predictions", "outputs",
            "labeled_videos", "projects", "comparisons", "calibration"}

def dir_size(p):
    total = 0
    for dirpath, _, filenames in os.walk(p):
        for f in filenames:
            try:
                total += (Path(dirpath) / f).stat().st_size
            except OSError:
                pass
    return total

candidates = []
for run_dir in sorted(local_data_root.glob("run_*")):
    if not run_dir.is_dir():
        continue
    for dirpath, dirnames, filenames in os.walk(run_dir):
        dirnames[:] = [d for d in dirnames if d not in RESERVED]
        p = Path(dirpath)
        has_video = any(f.lower().endswith((".mp4", ".avi", ".mkv")) for f in filenames)
        if not has_video:
            continue
        pose3d_dir = p / "pose-3d" / model_tag
        already_tracked = pose3d_dir.exists() and any(pose3d_dir.glob("*.csv"))
        if already_tracked:
            continue
        candidates.append(p)

if per_group_n is not None:
    # Group by immediate parent dir (the experiment_* folder), take the first
    # N chronologically-sorted trials from EVERY group so all days/experiments
    # are represented instead of exhausting later ones on the earliest days.
    groups = defaultdict(list)
    for p in candidates:
        groups[p.parent].append(p)
    selected = []
    for parent in sorted(groups):
        selected.extend(sorted(groups[parent])[:per_group_n])
    selected.sort()
    total_bytes = sum(dir_size(p) for p in selected)
    for p in selected:
        print(str(p.relative_to(local_data_root)))
    print(f"==> Per-group {per_group_n}: selected {len(selected)}/{len(candidates)} trials "
          f"across {len(groups)} experiment group(s) ({total_bytes/1e9:.1f} GB).",
          file=sys.stderr)
elif budget_bytes is None:
    for p in candidates:
        print(str(p.relative_to(local_data_root)))
else:
    cum = 0
    selected = 0
    for p in candidates:
        sz = dir_size(p)
        if cum + sz > budget_bytes:
            break
        cum += sz
        selected += 1
        print(str(p.relative_to(local_data_root)))
    remaining = len(candidates) - selected
    print(f"==> Budget {budget_gb} GB: selected {selected}/{len(candidates)} trials "
          f"({cum/1e9:.1f} GB). {remaining} trial(s) left for a later run.",
          file=sys.stderr)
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

# ── 3. Refresh config + pipeline state (small, always safe) ──────────────────
rsync "${RSYNC_BASE[@]}" "${DRY_RUN[@]}" \
    "${LOCAL_DATA_ROOT}/config.yml" \
    "${LOCAL_DATA_ROOT}/pipeline_state.json" \
    "${HPC_USER}@${HPC_HOST}:${HPC_DATA_ROOT}/"

echo ""
echo "Done. On HPC, run 'predict' / 'eks' / 'eks2anipose' / 'triangulate' for the new trials."
echo "(Skip 'label-videos' — no overlay videos needed for inference.)"
