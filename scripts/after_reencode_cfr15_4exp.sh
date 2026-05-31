#!/usr/bin/env bash
# =============================================================================
# after_reencode_cfr15_4exp.sh
# Waits for SideCam/MirrorSideCam re-encode to complete, then runs
# predict → EKS → label-videos for cfr_15_4exp singleview + multiview.
#
# Run in tmux: conda activate lp && bash scripts/after_reencode_cfr15_4exp.sh
# =============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

BASE="$REPO/projects"
SIDE_SRC="$BASE/LP_SideCam_cfr_15_4exp/videos/SideCam.mp4"
MIRROR_SRC="$BASE/LP_MirrorSideCam_cfr_15_4exp/videos/MirrorSideCam.mp4"

echo "[after_reencode] Waiting for re-encode to complete..."
while true; do
    # Check: no _reencode.mp4 in-progress files AND both source files are > 500MB (fully written)
    side_tmp=$(ls "$BASE/LP_SideCam_cfr_15_4exp/videos/SideCam_reencode.mp4" 2>/dev/null || true)
    mirror_tmp=$(ls "$BASE/LP_MirrorSideCam_cfr_15_4exp/videos/MirrorSideCam_reencode.mp4" 2>/dev/null || true)
    if [ -z "$side_tmp" ] && [ -z "$mirror_tmp" ]; then
        # Check final files are present and have reasonable size (> 400MB)
        side_size=$(stat -c%s "$SIDE_SRC" 2>/dev/null || echo 0)
        mirror_size=$(stat -c%s "$MIRROR_SRC" 2>/dev/null || echo 0)
        if [ "$side_size" -gt 419430400 ] && [ "$mirror_size" -gt 419430400 ]; then
            # Verify they are now clean yuv420p (no full-range flag)
            side_pix=$(ffprobe -v error -select_streams v:0 -show_entries stream=pix_fmt -of csv=p=0 "$SIDE_SRC" 2>/dev/null)
            mirror_pix=$(ffprobe -v error -select_streams v:0 -show_entries stream=pix_fmt -of csv=p=0 "$MIRROR_SRC" 2>/dev/null)
            if [ "$side_pix" = "yuv420p" ] && [ "$mirror_pix" = "yuv420p" ]; then
                echo "[after_reencode] Re-encode complete: SideCam=$side_pix MirrorSideCam=$mirror_pix"
                break
            fi
        fi
    fi
    echo "[after_reencode] Still waiting... (side_tmp='$side_tmp' mirror_tmp='$mirror_tmp')"
    sleep 30
done

echo ""
echo "[after_reencode] === Step: predict cfr_15_4exp ==="
# Restore active root
sed -i 's|active_analysis_root:.*|active_analysis_root: "cfr_15_4exp"|' config.yml

# Run SV predict (will skip FaceCam + FrontCam which already have predictions)
python run_pipeline.py step predict \
    && echo "[OK] predict cfr_15_4exp" \
    || echo "[WARN] predict cfr_15_4exp had errors (check log)"

echo ""
echo "[after_reencode] === Step: MV predict cfr_15_4exp ==="
MV_OUT="$BASE/multiview/LP_Multiview_cfr_15_4exp/outputs"
MV_VID="$BASE/multiview/LP_Multiview_cfr_15_4exp/videos"
litpose predict "$MV_OUT" "$MV_VID" \
    && echo "[OK] MV predict cfr_15_4exp" \
    || echo "[WARN] MV predict cfr_15_4exp failed"

echo ""
echo "[after_reencode] === Step: EKS cfr_15_4exp ==="
python run_pipeline.py step eks \
    && echo "[OK] SV EKS cfr_15_4exp" \
    || echo "[WARN] SV EKS cfr_15_4exp had errors"

# Multiview EKS (orchestrator eks step only handles singleview)
python3 -c "
import sys; sys.path.insert(0, '.')
from pathlib import Path
from pipeline import eks_smoother as eks
mv_preds = Path('projects/multiview/LP_Multiview_cfr_15_4exp/outputs/video_preds')
for stem in ['default_Face', 'default_Front', 'default_Mirror', 'default_Side']:
    raw = mv_preds / f'{stem}.csv'
    out = mv_preds / f'{stem}_eks.csv'
    if raw.exists() and not out.exists():
        eks.smooth_pose_csv(str(raw), str(out), smooth_param=0.01)
        print(f'EKS done: {out.name}')
    elif out.exists():
        print(f'EKS already done: {out.name}')
    else:
        print(f'WARNING: raw CSV missing: {raw}')
print('Multiview EKS complete')
"

echo ""
echo "[after_reencode] === Step: label-videos cfr_15_4exp ==="
python run_pipeline.py step label-videos --force \
    && echo "[OK] SV label-videos cfr_15_4exp" \
    || echo "[WARN] SV label-videos cfr_15_4exp failed"

# Multiview overlays for cfr_15_4exp
python scripts/render_multiview_overlays.py cfr_15_4exp 2>&1 \
    && echo "[OK] MV overlays cfr_15_4exp" \
    || echo "[WARN] MV overlays cfr_15_4exp failed"

echo ""
echo "[after_reencode] ALL DONE for cfr_15_4exp ($(date))"
