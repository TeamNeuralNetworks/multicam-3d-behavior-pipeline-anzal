#!/usr/bin/env bash
# =============================================================================
# run_all_quality_sets.sh
# Run LP training → predict → EKS → EKS→H5 → label-videos
# for ALL 4 quality sets sequentially, auto-selecting the freest GPU.
#
# Usage (from repo root, inside the 'lp' conda env):
#   conda activate lp
#   bash scripts/run_all_quality_sets.sh 2>&1 | tee run_all.log
# =============================================================================
# Note: -e removed so predict/eks failures dont abort the whole loop.
# Train failures ARE fatal (we want to know if training breaks).
set -uo pipefail

# Increase file descriptor limit for PyTorch multiprocessing
ulimit -n 65535 || true

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

ROOTS=("cfr_15_GOP_30" "cfr_17_GOP_30" "cfr_15_4exp" "test_raw")

echo "=================================================="
echo "  LP Full Pipeline — All Quality Sets"
echo "  Repo: $REPO"
echo "  Sets: ${ROOTS[*]}"
echo "  Start: $(date)"
echo "=================================================="

for root in "${ROOTS[@]}"; do
    echo ""
    echo "=================================================="
    echo "  >>> Quality set: $root  ($(date))"
    echo "=================================================="

    # Update active_analysis_root in config.yml (Linux sed in-place)
    sed -i "s|active_analysis_root:.*|active_analysis_root: \"$root\"|" config.yml
    echo "  config.yml → active_analysis_root: $root"

    # Show which GPU will be used
    nvidia-smi --query-gpu=index,name,memory.free,memory.total,utilization.gpu \
               --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' '{printf "  GPU %s | %s | free:%s/%s MiB | util:%s%%\n",$1,$2,$3,$4,$5}' || true

    # train — the orchestrator skips any camera that already has a
    # completed train_status.json (status=COMPLETED, completed==total).
    # To force a retrain of a specific camera, delete its:
    #   projects/LP_<Cam>_<root>/outputs/train_status.json
    echo ""
    echo "  --- Step: train ($root) ---"
    python run_pipeline.py step train --force

    # predict / eks / eks2anipose / label-videos (non-fatal — log and continue)
    echo ""
    echo "  --- Step: predict ($root) ---"
    python run_pipeline.py step predict --force \
        && echo "  [OK] predict ($root)" \
        || echo "  [WARN] predict ($root) failed"

    echo ""
    echo "  --- Step: eks ($root) ---"
    python run_pipeline.py step eks --force \
        && echo "  [OK] eks ($root)" \
        || echo "  [WARN] eks ($root) failed"

    echo ""
    echo "  --- Step: eks2anipose ($root) ---"
    python run_pipeline.py step eks2anipose --force \
        && echo "  [OK] eks2anipose ($root)" \
        || echo "  [WARN] eks2anipose ($root) failed"

    echo ""
    echo "  --- Step: label-videos ($root) ---"
    python run_pipeline.py step label-videos --force \
        && echo "  [OK] label-videos ($root)" \
        || echo "  [WARN] label-videos ($root) failed"

    echo "  <<< Done: $root  ($(date)) >>>"
done

# Restore preferred active root
sed -i 's|active_analysis_root:.*|active_analysis_root: "cfr_15_GOP_30"|' config.yml
echo ""
echo "=================================================="
echo "  ALL SETS COMPLETE.  Active root restored to cfr_15_GOP_30"
echo "  Finish: $(date)"
echo "=================================================="

# Run comparison plots for SideCam across all sets
echo ""
echo "  --- Generating trajectory comparison plots ---"
python run_pipeline.py compare-trajectories \
    --csvs \
        "$(ls projects/LP_SideCam_cfr_15_GOP_30/outputs/*/*/video_preds/SideCam_eks.csv 2>/dev/null | head -1)" \
        "$(ls projects/LP_SideCam_cfr_17_GOP_30/outputs/*/*/video_preds/SideCam_eks.csv 2>/dev/null | head -1)" \
        "$(ls projects/LP_SideCam_cfr_15_4exp/outputs/*/*/video_preds/SideCam_eks.csv 2>/dev/null | head -1)" \
        "$(ls projects/LP_SideCam_test_raw/outputs/*/*/video_preds/SideCam_eks.csv 2>/dev/null | head -1)" \
    --labels cfr15_gop30 cfr17_gop30 cfr15_4exp test_raw \
    --output projects/comparison_plots/ \
    2>/dev/null || echo "  (comparison plot skipped – some CSVs missing)"

echo "Done."
