#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

echo "=================================================="
echo "  LP Full Pipeline — Quality Set: cfr_15_4exp"
echo "  Start: $(date)"
echo "=================================================="

# Ensure the config points to the right root
sed -i 's|active_analysis_root:.*|active_analysis_root: "cfr_15_4exp"|' config.yml

echo ""
echo "  --- Step: train (cfr_15_4exp) ---"
python run_pipeline.py step train --force

echo ""
echo "  --- Step: predict (cfr_15_4exp) ---"
python run_pipeline.py step predict --force \
    && echo "  [OK] predict (cfr_15_4exp)" \
    || echo "  [WARN] predict (cfr_15_4exp) failed"

echo ""
echo "  --- Step: eks (cfr_15_4exp) ---"
python run_pipeline.py step eks --force \
    && echo "  [OK] eks (cfr_15_4exp)" \
    || echo "  [WARN] eks (cfr_15_4exp) failed"

echo ""
echo "  --- Step: eks2anipose (cfr_15_4exp) ---"
python run_pipeline.py step eks2anipose --force \
    && echo "  [OK] eks2anipose (cfr_15_4exp)" \
    || echo "  [WARN] eks2anipose (cfr_15_4exp) failed"

echo ""
echo "  --- Step: label-videos (cfr_15_4exp) ---"
python run_pipeline.py step label-videos --force \
    && echo "  [OK] label-videos (cfr_15_4exp)" \
    || echo "  [WARN] label-videos (cfr_15_4exp) failed"

echo "  <<< Done: cfr_15_4exp  ($(date)) >>>"
