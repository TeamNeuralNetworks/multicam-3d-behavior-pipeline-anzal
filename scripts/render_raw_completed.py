import sys
import json
from pathlib import Path

# Add repo root to sys.path so we can import pipeline.postprocess
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.postprocess import overlay_labels

def main():
    repo_root = Path(__file__).resolve().parent.parent
    projects_root = repo_root / "projects"
    
    # We only render Single-View completed models (since Multiview labels videos differently or doesn't use the standard pipeline overlay directly)
    for status_file in projects_root.glob("LP_*/outputs/train_status.json"):
        # Check if completed
        try:
            with open(status_file, "r") as f:
                data = json.load(f)
            if data.get("status") != "COMPLETED":
                continue
            progress = data.get("progress", {})
            completed = progress.get("completed", 0)
            total = progress.get("total", -1)
            if total <= 0 or completed < total:
                continue
        except Exception:
            continue
            
        proj_dir = status_file.parent.parent
        proj_name = proj_dir.name # e.g. LP_FrontCam_cfr_15_GOP_30
        
        # Parse camera and active root
        parts = proj_name.split("_")
        if len(parts) < 3:
            continue
        cam = parts[1] # FrontCam
        active_root = "_".join(parts[2:]) # cfr_15_GOP_30
        
        video_src = proj_dir / "videos" / f"{cam}.mp4"
        if not video_src.exists():
            continue
            
        # Find raw csv
        outputs_root = proj_dir / "outputs"
        csv_candidates = sorted(outputs_root.rglob(f"video_preds/{cam}.csv"), key=lambda p: p.stat().st_mtime)
        if not csv_candidates:
            print(f"Skipping {proj_name}: No raw CSV found.")
            continue
            
        raw_csv = csv_candidates[-1]
        
        out_dir = proj_dir / "labeled_videos"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{cam}_{active_root}_raw_labeled.mp4"
        
        if out_path.exists():
            print(f"Skipping {proj_name}: {out_path.name} already exists.")
            continue
            
        print(f"Rendering raw video for {proj_name}...")
        print(f"  CSV: {raw_csv}")
        print(f"  Out: {out_path}")
        
        overlay_labels(
            video_path=video_src,
            csv_path=raw_csv,
            output_path=out_path,
            likelihood_threshold=0.6,
            dot_radius=6,
            show_labels=True,
        )

if __name__ == "__main__":
    main()
