#!/usr/bin/env python3
import os
import yaml
import glob
from pathlib import Path

def main():
    projects_root = Path("projects/multiview")
    cameras = ["FaceCam", "FrontCam", "SideCam", "MirrorSideCam"]

    for proj in projects_root.glob("LP_Multiview_*"):
        print(f"Fixing {proj.name}...")
        
        # 1. Update config.yaml
        config_path = proj / "config.yaml"
        if not config_path.exists():
            continue
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
            
        for cam in cameras:
            old_folder = proj / "labeled-data" / cam
            new_folder = proj / "labeled-data" / f"default_{cam}"
            
            # Rename folder if old exists
            if old_folder.exists() and not new_folder.exists():
                old_folder.rename(new_folder)
            
            # 2. Update CSV file contents
            csv_path = proj / f"CollectedData_{cam}.csv"
            if csv_path.exists():
                with open(csv_path, "r") as f:
                    csv_data = f.read()
                # Replace paths
                csv_data = csv_data.replace(f"labeled-data/{cam}/", f"labeled-data/default_{cam}/")
                with open(csv_path, "w") as f:
                    f.write(csv_data)
            
            # 3. Update config labeled_data
            if cam in cfg.get("cameras", {}):
                cfg["cameras"][cam]["labeled_data"] = [f"labeled-data/default_{cam}"]
                
        with open(config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

if __name__ == "__main__":
    main()
