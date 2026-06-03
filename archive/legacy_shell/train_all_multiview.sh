#!/usr/bin/env bash
# =============================================================================
# run_all_multiview.sh
# Train LP Multiview models for ALL 4 quality sets sequentially on GPU 0.
#
# Usage (from repo root, inside the 'lp' conda env):
#   conda activate lp
#   bash scripts/train_all_multiview.sh 2>&1 | tee run_multiview.log
# =============================================================================
set -euo pipefail

# Increase file descriptor limit for PyTorch multiprocessing
ulimit -n 65535 || true

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

ROOTS=("cfr_15_GOP_30" "cfr_17_GOP_30" "cfr_15_4exp" "test_raw")

# Force litpose to use GPU 1 since GPU 0 is currently occupied by another user
export CUDA_VISIBLE_DEVICES=1

echo "=================================================="
echo "  Multiview LP Training — All Quality Sets"
echo "  Repo: $REPO"
echo "  Sets: ${ROOTS[*]}"
echo "  GPU:  1"
echo "  Start: $(date)"
echo "=================================================="

for root in "${ROOTS[@]}"; do
    echo ""
    echo "=================================================="
    echo "  >>> Multiview Training: $root  ($(date))"
    echo "=================================================="

    CONFIG_PATH="projects/multiview/LP_Multiview_${root}/config.yaml"
    OUTPUT_DIR="projects/multiview/LP_Multiview_${root}/outputs"
    
    if [ ! -f "$CONFIG_PATH" ]; then
        echo "  [WARNING] Config not found: $CONFIG_PATH. Skipping."
        continue
    fi
    
    mkdir -p "$OUTPUT_DIR"
    
    # Run litpose directly on the generated multiview config
    litpose train "$CONFIG_PATH" --output_dir "$OUTPUT_DIR"
    
    echo "  <<< Done Multiview Training: $root  ($(date)) >>>"
done

echo ""
echo "=================================================="
echo "  ALL MULTIVIEW SETS COMPLETE."
echo "  Finish: $(date)"
echo "=================================================="
