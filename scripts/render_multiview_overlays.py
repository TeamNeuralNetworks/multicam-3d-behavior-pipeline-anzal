#!/usr/bin/env python3
"""
Render overlay labeled videos for multiview LP projects.
Handles all quality sets that have predictions + EKS CSV files.
Run in lp env: conda activate lp && python scripts/render_multiview_overlays.py
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline import postprocess as _post

# Maps: view name → camera name (for source video lookup via symlink OR singleview project)
VIEW_TO_CAM = {
    "default_Face":   "FaceCam",
    "default_Front":  "FrontCam",
    "default_Mirror": "MirrorSideCam",
    "default_Side":   "SideCam",
}

ALL_SETS = ["cfr_15_GOP_30", "cfr_17_GOP_30", "cfr_15_4exp", "test_raw"]

def run_overlays_for_set(quality_set: str):
    base = REPO / "projects" / "multiview" / f"LP_Multiview_{quality_set}"
    video_dir = base / "videos"
    preds_dir = base / "outputs" / "video_preds"
    out_dir   = base / "labeled_videos"

    if not preds_dir.exists():
        print(f"  [{quality_set}] No video_preds dir — skipping.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    for view, cam in VIEW_TO_CAM.items():
        video_src = video_dir / f"{view}.mp4"
        if not video_src.exists():
            print(f"  [{quality_set}] Source video missing: {video_src} — skipping {view}")
            continue

        raw_csv = preds_dir / f"{view}.csv"
        eks_csv = preds_dir / f"{view}_eks.csv"

        if raw_csv.exists():
            out_raw = out_dir / f"{view}_{quality_set}_raw_labeled.mp4"
            if not out_raw.exists():
                print(f"  [{quality_set}] Rendering RAW overlay: {view} ...")
                _post.overlay_labels(
                    video_path=video_src,
                    csv_path=raw_csv,
                    output_path=out_raw,
                    likelihood_threshold=0.6,
                    dot_radius=6,
                    show_labels=True,
                )
                print(f"  [{quality_set}] RAW done: {out_raw.name}")
            else:
                print(f"  [{quality_set}] RAW already exists: {out_raw.name}")
        else:
            print(f"  [{quality_set}] RAW CSV missing for {view} — skipping")

        if eks_csv.exists():
            out_eks = out_dir / f"{view}_{quality_set}_eks_labeled.mp4"
            if not out_eks.exists():
                print(f"  [{quality_set}] Rendering EKS overlay: {view} ...")
                _post.overlay_labels(
                    video_path=video_src,
                    csv_path=eks_csv,
                    output_path=out_eks,
                    likelihood_threshold=0.6,
                    dot_radius=6,
                    show_labels=True,
                )
                print(f"  [{quality_set}] EKS done: {out_eks.name}")
            else:
                print(f"  [{quality_set}] EKS already exists: {out_eks.name}")
        else:
            print(f"  [{quality_set}] EKS CSV missing for {view} — skipping")

if __name__ == "__main__":
    # Optionally restrict to specific quality sets passed as CLI arguments
    sets_to_run = sys.argv[1:] if len(sys.argv) > 1 else ALL_SETS
    for qs in sets_to_run:
        print(f"\n=== Multiview overlays: {qs} ===")
        run_overlays_for_set(qs)
    print("\nAll multiview overlays done.")
