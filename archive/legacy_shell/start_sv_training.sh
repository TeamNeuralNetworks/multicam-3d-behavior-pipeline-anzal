#!/usr/bin/env bash
# =============================================================================
# start_sv_training.sh
# Launches single-view LP training inside a persistent tmux session so it
# survives SSH disconnects and can be re-attached at any time.
#
# Usage (from repo root):
#   bash scripts/start_sv_training.sh
#
# Re-attach later:
#   tmux attach -t sv_training
#
# Watch log without attaching:
#   tail -f run_singleview.log
# =============================================================================

SESSION="sv_training"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.."; pwd)"
LOGFILE="$REPO/run_singleview.log"

# ── If session already exists, just attach to it ──────────────────────────────
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session '$SESSION' already exists."
    echo "  Re-attach:  tmux attach -t $SESSION"
    echo "  Watch log:  tail -f $LOGFILE"
    echo ""
    echo "Current log tail:"
    tail -5 "$LOGFILE" 2>/dev/null
    exit 0
fi

# ── Create new detached tmux session and run the pipeline inside it ───────────
echo "Creating tmux session '$SESSION' and launching SV training..."
tmux new-session -d -s "$SESSION" -x 220 -y 50

# Send the full pipeline command into the tmux session
# launch_sv_training.sh activates conda + sets CUDA_VISIBLE_DEVICES=0
tmux send-keys -t "$SESSION" \
    "cd '$REPO' && bash scripts/launch_sv_training.sh 2>&1 | tee '$LOGFILE'; echo '=== SV PIPELINE FINISHED at \$(date) ===' | tee -a '$LOGFILE'" \
    Enter

echo ""
echo "✅  SV training started in tmux session '$SESSION'"
echo ""
echo "  Attach to watch live:  tmux attach -t $SESSION"
echo "  Detach (inside tmux):  Ctrl+B, then D"
echo "  Watch log only:        tail -f $LOGFILE"
echo ""
echo "Current status (first output in ~10s):"
sleep 3
tail -3 "$LOGFILE" 2>/dev/null
