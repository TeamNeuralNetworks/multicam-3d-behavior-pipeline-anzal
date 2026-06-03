import sys
import json
from pathlib import Path

# Add repo root to sys.path so we can import pipeline
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.postprocess import overlay_labels
from pipeline.eks_smoother import smooth_pose_csv

def is_completed(status_file):
    if not status_file.exists():
        return False
    try:
        with open(status_file, "r") as f:
            data = json.load(f)
        if data.get("status") != "COMPLETED":
            return False
        progress = data.get("progress", {})
        completed = progress.get("completed", 0)
        total = progress.get("total", -1)
        if total > 0 and completed >= total:
            return True
        return False
    except Exception:
        return False

def main():
    repo_root = Path(__file__).resolve().parent.parent
    projects_root = repo_root / "projects"
    multiview_root = projects_root / "multiview"
    
    qualities = ["cfr_15_GOP_30", "cfr_17_GOP_30", "cfr_15_4exp", "test_raw"]
    cameras = ["FaceCam", "FrontCam", "MirrorSideCam", "SideCam"]
    
    for q in qualities:
        # ==========================================
        # 1. PROCESS SINGLE-VIEW MODELS
        # ==========================================
        for cam in cameras:
            proj_name = f"LP_{cam}_{q}"
            proj_dir = projects_root / proj_name
            status_file = proj_dir / "outputs" / "train_status.json"
            
            if is_completed(status_file):
                preds_dir = proj_dir / "outputs" / "video_preds"
                raw_csv = preds_dir / f"{cam}.csv"
                if not raw_csv.exists():
                    continue
                
                video_src = proj_dir / "videos" / f"{cam}.mp4"
                if not video_src.exists():
                    continue
                
                out_dir = proj_dir / "labeled_videos_custom"
                out_dir.mkdir(parents=True, exist_ok=True)
                
                eks_csv = raw_csv.with_name(f"{cam}_eks.csv")
                
                out_path_raw = out_dir / f"{cam}_raw_labeled.mp4"
                out_path_eks = out_dir / f"{cam}_eks_labeled.mp4"
                
                if not out_path_eks.exists() or not out_path_raw.exists():
                    print(f"\n[SINGLE-VIEW] {proj_name}")
                    print(f"  Smoothing with smooth_param=1.0...")
                    smooth_pose_csv(input_csv=raw_csv, output_csv=eks_csv, smooth_param=1.0)
                    
                    if not out_path_raw.exists():
                        print(f"  Rendering RAW video...")
                        overlay_labels(video_path=video_src, csv_path=raw_csv, output_path=out_path_raw, likelihood_threshold=0.6, dot_radius=6, show_labels=True)
                    
                    if not out_path_eks.exists():
                        print(f"  Rendering EKS video...")
                        overlay_labels(video_path=video_src, csv_path=eks_csv, output_path=out_path_eks, likelihood_threshold=0.6, dot_radius=6, show_labels=True)

        # ==========================================
        # 2. PROCESS MULTIVIEW MODELS
        # ==========================================
        mv_proj_name = f"LP_Multiview_{q}"
        mv_proj_dir = multiview_root / mv_proj_name
        mv_status_file = mv_proj_dir / "outputs" / "train_status.json"
        
        if is_completed(mv_status_file):
            preds_dir = mv_proj_dir / "outputs" / "video_preds"
            out_dir = mv_proj_dir / "labeled_videos_custom"
            out_dir.mkdir(parents=True, exist_ok=True)
            
            view_map = {
                "default_Face": "FaceCam",
                "default_Front": "FrontCam",
                "default_Mirror": "MirrorSideCam",
                "default_Side": "SideCam"
            }
            
            for view_csv_name, real_cam_name in view_map.items():
                raw_csv = preds_dir / f"{view_csv_name}.csv"
                if not raw_csv.exists():
                    continue
                    
                video_src = projects_root / f"LP_{real_cam_name}_{q}" / "videos" / f"{real_cam_name}.mp4"
                if not video_src.exists():
                    continue
                    
                eks_csv = raw_csv.with_name(f"{view_csv_name}_eks.csv")
                
                out_path_raw = out_dir / f"{real_cam_name}_raw_labeled.mp4"
                out_path_eks = out_dir / f"{real_cam_name}_eks_labeled.mp4"
                
                if not out_path_eks.exists() or not out_path_raw.exists():
                    print(f"\n[MULTIVIEW] {mv_proj_name} - View: {real_cam_name}")
                    print(f"  Smoothing with smooth_param=1.0...")
                    smooth_pose_csv(input_csv=raw_csv, output_csv=eks_csv, smooth_param=1.0)
                    
                    if not out_path_raw.exists():
                        print(f"  Rendering RAW video...")
                        overlay_labels(video_path=video_src, csv_path=raw_csv, output_path=out_path_raw, likelihood_threshold=0.6, dot_radius=6, show_labels=True)
                    
                    if not out_path_eks.exists():
                        print(f"  Rendering EKS video...")
                        overlay_labels(video_path=video_src, csv_path=eks_csv, output_path=out_path_eks, likelihood_threshold=0.6, dot_radius=6, show_labels=True)

if __name__ == "__main__":
    main()
