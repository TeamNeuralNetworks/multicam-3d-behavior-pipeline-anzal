#!/usr/bin/env bash
# cleanup_hpc_videos.sh — delete raw camera videos on HPC for trials that are
# already fully tracked (have pose-3d output), to free disk space.
#
# SAFETY:
#   - Only ever operates under DATA_ROOT, hardcoded below to the HPC analysis
#     root. Refuses to run if that exact path doesn't exist on this machine.
#   - Only deletes files matching *.mp4 / *.avi / *.mkv sitting DIRECTLY in a
#     trial folder (maxdepth 1) — never recurses. labeled_videos/, pose-2d/,
#     pose-3d/, predictions/, outputs/ etc. are never touched.
#   - A trial is eligible only if pose-3d/<tag>/*.csv exists and is non-empty
#     for that trial, checked on THIS machine right now (not trusted from a
#     stale state file).
#   - Defaults to dry-run: it only lists what it WOULD delete. Deletion only
#     happens when you pass --yes.
#   - This script never touches LOCAL_DATA_ROOT and has no concept of it —
#     there is no path in this script that can reach your local machine.
#
# Usage (run ON HPC):
#   ./scripts/cleanup_hpc_videos.sh [--tag default_sv]          # dry run, lists candidates
#   ./scripts/cleanup_hpc_videos.sh [--tag default_sv] --yes    # actually deletes

set -euo pipefail

# ── Hardcoded: this script may ONLY delete under this exact path ─────────────
DATA_ROOT="/home2020/home/inci/akannamk/anthim_data"
MODEL_TAG="default_sv"
CONFIRM=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag) MODEL_TAG="$2"; shift 2 ;;
        --tag=*) MODEL_TAG="${1#--tag=}"; shift ;;
        --yes) CONFIRM=true; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -d "$DATA_ROOT" ]]; then
    echo "ERROR: DATA_ROOT ($DATA_ROOT) does not exist on this machine." >&2
    echo "This script only runs on HPC. Aborting." >&2
    exit 1
fi

TIMESTAMP=$(date +%Y%m%dT%H%M%S)
LOG_FILE="${DATA_ROOT}/cleanup_hpc_videos_${TIMESTAMP}.log"

echo "==> Data root : $DATA_ROOT"
echo "==> Model tag : $MODEL_TAG"
if [[ "$CONFIRM" == false ]]; then
    echo "==> DRY RUN — nothing will be deleted. Pass --yes to actually delete."
fi
echo "==> Log file  : $LOG_FILE"
echo ""

total_bytes=0
file_count=0
trial_count=0

while IFS= read -r -d '' pose3d_dir; do
    trial_dir=$(dirname "$(dirname "$pose3d_dir")")   # strip /pose-3d/<tag>

    has_csv=$(find "$pose3d_dir" -maxdepth 1 -name '*.csv' -size +0c | head -n1)
    [[ -z "$has_csv" ]] && continue

    videos=$(find "$trial_dir" -maxdepth 1 -type f \( -iname '*.mp4' -o -iname '*.avi' -o -iname '*.mkv' \))
    [[ -z "$videos" ]] && continue

    trial_count=$((trial_count + 1))
    echo "[$trial_dir]"
    while IFS= read -r vid; do
        size=$(stat -c%s "$vid")
        total_bytes=$((total_bytes + size))
        file_count=$((file_count + 1))
        size_mb=$(awk "BEGIN{printf \"%.1f\", $size/1048576}")
        printf "  %-90s %8s MB\n" "$vid" "$size_mb"
        echo "$vid" >> "$LOG_FILE"
        if [[ "$CONFIRM" == true ]]; then
            rm -f -- "$vid"
        fi
    done <<< "$videos"
done < <(find "$DATA_ROOT" -type d -path "*/pose-3d/${MODEL_TAG}" -print0)

total_gb=$(awk "BEGIN{printf \"%.2f\", $total_bytes/1073741824}")
echo ""
echo "==> ${trial_count} tracked trial(s), ${file_count} video file(s), ${total_gb} GB total"
if [[ "$CONFIRM" == true ]]; then
    echo "==> Deleted. Full list of removed files: $LOG_FILE"
else
    echo "==> Dry run only — nothing deleted. Re-run with --yes to delete."
    echo "==> Preview list saved to: $LOG_FILE"
fi
