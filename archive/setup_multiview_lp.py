#!/usr/bin/env python3
import os
import shutil
import yaml
from pathlib import Path

def main():
    repo_root = Path("/home2020/home/inci/akannamk/multicam_tracking")
    projects_root = repo_root / "projects"
    multiview_root = projects_root / "multiview"
    
    quality_sets = ["cfr_15_GOP_30", "cfr_17_GOP_30", "cfr_15_4exp", "test_raw"]
    cameras = ["FaceCam", "FrontCam", "SideCam", "MirrorSideCam"]
    ref_camera = "SideCam"

    multiview_root.mkdir(parents=True, exist_ok=True)

    for qs in quality_sets:
        print(f"\nSetting up Multiview LP for quality set: {qs}")
        mv_dir = multiview_root / f"LP_Multiview_{qs}"
        mv_dir.mkdir(parents=True, exist_ok=True)
        
        videos_dir = mv_dir / "videos"
        videos_dir.mkdir(exist_ok=True)
        
        labeled_dir_root = mv_dir / "labeled-data"
        labeled_dir_root.mkdir(exist_ok=True)

        # We need a base config to start from. SideCam is reference.
        base_config_path = projects_root / f"LP_{ref_camera}_{qs}" / "config.yaml"
        if not base_config_path.exists():
            print(f"  [ERROR] Base config not found: {base_config_path}")
            continue

        with open(base_config_path, "r") as f:
            cfg = yaml.safe_load(f)

        for cam in cameras:
            src_lp_dir = projects_root / f"LP_{cam}_{qs}"
            
            # Symlink video
            src_vid = src_lp_dir / "videos" / f"{cam}.mp4"
            dst_vid = videos_dir / f"{cam}.mp4"
            if src_vid.exists() and not dst_vid.exists():
                os.symlink(src_vid, dst_vid)
                print(f"  Symlinked video: {cam}")

            # Copy CSV
            src_csv = src_lp_dir / f"CollectedData_{cam}.csv"
            dst_csv = mv_dir / f"CollectedData_{cam}.csv"
            if src_csv.exists():
                shutil.copy2(src_csv, dst_csv)
                print(f"  Copied CSV: {cam}")

            # Symlink labeled frames
            src_lbl = src_lp_dir / "labeled-data" / cam
            dst_lbl = labeled_dir_root / cam
            dst_lbl.mkdir(exist_ok=True)
            if src_lbl.exists():
                for frame in src_lbl.glob("img*.png"):
                    dst_frame = dst_lbl / frame.name
                    if not dst_frame.exists():
                        os.symlink(frame, dst_frame)
                print(f"  Symlinked labeled frames for: {cam}")

        # Update Config
        cfg["data"]["data_dir"] = str(mv_dir)
        cfg["data"]["video_dir"] = str(videos_dir)
        cfg["data"]["csv_file"] = [f"CollectedData_{cam}.csv" for cam in cameras]
        
        # Add cameras block for multiview
        cfg["cameras"] = {
            cam: {
                "videos": [f"{cam}.mp4"],
                "labeled_data": [f"labeled-data/{cam}"],
                "is_reference": cam == ref_camera
            }
            for cam in cameras
        }

        # Enable Multiview and Temporal PCA
        cfg["model"]["losses_to_use"] = ["pca_multiview", "temporal"]
        cfg["eval"]["test_videos_directory"] = str(videos_dir)

        dst_config_path = mv_dir / "config.yaml"
        with open(dst_config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        
        print(f"  Created Multiview Config: {dst_config_path}")

if __name__ == "__main__":
    main()
