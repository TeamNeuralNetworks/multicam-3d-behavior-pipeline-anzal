#!/usr/bin/env python3
import os
import yaml
from pathlib import Path

def main():
    projects_root = Path("projects/multiview")
    # Mapping of old camera names to safe suffixes
    cam_to_view = {
        "FaceCam": "Face",
        "FrontCam": "Front",
        "SideCam": "Side",
        "MirrorSideCam": "Mirror"
    }

    for proj in projects_root.glob("LP_Multiview_*"):
        print(f"Applying substring bypass for {proj.name}...")
        
        config_path = proj / "config.yaml"
        if not config_path.exists():
            continue
            
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
            
        for cam, view in cam_to_view.items():
            videos_dir = proj / "videos"
            
            # Possible old video names
            old_vid1 = videos_dir / f"{cam}.mp4"
            old_vid2 = videos_dir / f"default_{cam}.mp4"
            new_vid = videos_dir / f"default_{view}.mp4"
            
            # Rename symlink to safe view name
            if old_vid1.exists() and not new_vid.exists():
                old_vid1.rename(new_vid)
            elif old_vid2.exists() and not new_vid.exists():
                old_vid2.rename(new_vid)
                
            # Update config cameras block
            if cam in cfg.get("cameras", {}):
                cfg["cameras"][cam]["videos"] = [f"default_{view}.mp4"]
                
        # Update view_names list
        cfg["data"]["view_names"] = ["Face", "Front", "Side", "Mirror"]
                
        with open(config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

if __name__ == "__main__":
    main()
