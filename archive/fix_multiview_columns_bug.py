#!/usr/bin/env python3
import yaml
from pathlib import Path

def main():
    projects_root = Path("projects/multiview")

    for proj in projects_root.glob("LP_Multiview_*"):
        print(f"Applying mirrored_column_matches fix for {proj.name}...")
        
        config_path = proj / "config.yaml"
        if not config_path.exists():
            continue
            
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
            
        # Set mirrored_column_matches to [0, 1, 2] (all 3 keypoints)
        if "data" in cfg:
            cfg["data"]["mirrored_column_matches"] = [0, 1, 2]
                
        with open(config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

if __name__ == "__main__":
    main()
