#!/usr/bin/env python3
import os
import yaml
from pathlib import Path

def main():
    projects_root = Path("projects/multiview")
    cameras = ["FaceCam", "FrontCam", "SideCam", "MirrorSideCam"]

    for proj in projects_root.glob("LP_Multiview_*"):
        print(f"Fixing video names for {proj.name}...")
        
        config_path = proj / "config.yaml"
        if not config_path.exists():
            continue
            
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
            
        for cam in cameras:
            old_vid = proj / "videos" / f"{cam}.mp4"
            new_vid = proj / "videos" / f"default_{cam}.mp4"
            
            # Rename symlink if it exists under old name
            if old_vid.exists() and not new_vid.exists():
                old_vid.rename(new_vid)
                
            # Update config
            if cam in cfg.get("cameras", {}):
                cfg["cameras"][cam]["videos"] = [f"default_{cam}.mp4"]
                
        with open(config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

if __name__ == "__main__":
    main()
