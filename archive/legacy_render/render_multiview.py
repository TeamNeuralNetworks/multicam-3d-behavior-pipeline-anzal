import sys
import json
from pathlib import Path

# Add repo root to sys.path so we can import pipeline
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.postprocess import overlay_labels
from pipeline.eks_smoother import smooth_pose_csv

def main():
    repo_root = Path(__file__).resolve().parent.parent
    projects_root = repo_root / "projects"
    multiview_dir = projects_root / "multiview"
    
    # Check all multiview models that are COMPLETED
    for status_file in multiview_dir.glob("LP_Multiview_*/outputs/train_status.json"):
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
        proj_name = proj_dir.name # e.g. LP_Multiview_cfr_15_GOP_30
        
        # Parse active root
        # LP_Multiview_cfr_15_GOP_30 -> cfr_15_GOP_30
        active_root = proj_name.replace("LP_Multiview_", "")
        
        preds_dir = proj_dir / "outputs" / "video_preds"
        if not preds_dir.exists():
            continue
            
        out_dir = proj_dir / "labeled_videos"
        out_dir.mkdir(parents=True, exist_ok=True)
        
        # Multiview names its views: default_Face, default_Front, default_Mirror, default_Side
        view_map = {
            "default_Face": "FaceCam",
            "default_Front": "FrontCam",
            "default_Mirror": "MirrorSideCam",
            "default_Side": "SideCam"
        }
        
        for view_csv_name, real_cam_name in view_map.items():
            raw_csv = preds_dir / f"{view_csv_name}.csv"
            if not raw_csv.exists():
                print(f"Skipping {proj_name}/{real_cam_name}: {raw_csv.name} not found")
                continue
                
            video_src = projects_root / f"LP_{real_cam_name}_{active_root}" / "videos" / f"{real_cam_name}.mp4"
            if not video_src.exists():
                print(f"Skipping {proj_name}/{real_cam_name}: source video {video_src} not found")
                continue
                
            # 1. Smooth the CSV using smooth_param = 1.0
            eks_csv = raw_csv.with_name(f"{view_csv_name}_eks.csv")
            print(f"\n[{proj_name}] Smoothing {real_cam_name} with smooth_param=1.0...")
            smooth_pose_csv(input_csv=raw_csv, output_csv=eks_csv, smooth_param=1.0)
            
            # 2. Render Raw Video
            out_path_raw = out_dir / f"{real_cam_name}_raw_labeled.mp4"
            if not out_path_raw.exists():
                print(f"[{proj_name}] Rendering RAW video for {real_cam_name}...")
                overlay_labels(
                    video_path=video_src,
                    csv_path=raw_csv,
                    output_path=out_path_raw,
                    likelihood_threshold=0.6,
                    dot_radius=6,
                    show_labels=True,
                )
            
            # 3. Render EKS Video
            out_path_eks = out_dir / f"{real_cam_name}_eks_labeled.mp4"
            print(f"[{proj_name}] Rendering EKS video for {real_cam_name}...")
            overlay_labels(
                video_path=video_src,
                csv_path=eks_csv,
                output_path=out_path_eks,
                likelihood_threshold=0.6,
                dot_radius=6,
                show_labels=True,
            )

if __name__ == "__main__":
    main()
