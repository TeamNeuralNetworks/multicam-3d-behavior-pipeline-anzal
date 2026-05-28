#!/usr/bin/env python3
import yaml
from pathlib import Path

def bump_batch_size(config_path, new_batch_size):
    if not config_path.exists():
        return
        
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    updated = False
    if "training" in cfg:
        cfg["training"]["train_batch_size"] = new_batch_size
        cfg["training"]["val_batch_size"] = new_batch_size
        cfg["training"]["test_batch_size"] = new_batch_size
        updated = True
        
    if "dali" in cfg and "context" in cfg["dali"] and "train" in cfg["dali"]["context"]:
        cfg["dali"]["context"]["train"]["batch_size"] = new_batch_size
        updated = True
            
    if updated:
        with open(config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print(f"Bumped {config_path.parent.name} batch size to {new_batch_size}")

def main():
    # 1. Update all single-view projects
    projects_root = Path("projects")
    for config_path in projects_root.glob("LP_*/config.yaml"):
        bump_batch_size(config_path, 4)
        
    # 2. Update all multi-view projects
    multiview_root = Path("projects/multiview")
    for config_path in multiview_root.glob("LP_Multiview_*/config.yaml"):
        bump_batch_size(config_path, 4)

if __name__ == "__main__":
    main()
