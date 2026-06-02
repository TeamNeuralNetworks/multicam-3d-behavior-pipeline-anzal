import yaml
import json
from pathlib import Path

def update_configs():
    repo = Path(__file__).resolve().parent.parent
    projects = list(repo.glob("projects/LP_*")) + list(repo.glob("projects/multiview/LP_*"))
    
    updated_count = 0
    skipped_count = 0
    
    for proj_dir in projects:
        cfg_path = proj_dir / "config.yaml"
        status_path = proj_dir / "outputs" / "train_status.json"
        
        if not cfg_path.exists():
            continue
            
        # Check if already completed
        if status_path.exists():
            try:
                with open(status_path, "r") as f:
                    status_data = json.load(f)
                if status_data.get("status") == "COMPLETED":
                    progress = status_data.get("progress", {})
                    if progress.get("completed", 0) >= progress.get("total", 1):
                        skipped_count += 1
                        print(f"Skipping {proj_dir.name} (Already completed)")
                        continue
            except Exception:
                pass
                
        # Open and update config
        with open(cfg_path, "r") as f:
            data = yaml.safe_load(f)
            
        if "training" not in data:
            data["training"] = {}
            
        # Increase batch size for speed
        data["training"]["train_batch_size"] = 16
        data["training"]["val_batch_size"] = 16
        data["training"]["test_batch_size"] = 16
        
        # Turn on early stopping
        data["training"]["early_stopping"] = True
        data["training"]["early_stop_patience"] = 15
        
        with open(cfg_path, "w") as f:
            yaml.dump(data, f, sort_keys=False)
            
        updated_count += 1
        print(f"Updated {proj_dir.name} -> Batch: 16, EarlyStop: True")
        
    print(f"\nDone! Updated {updated_count} configs. Skipped {skipped_count} completed models.")

if __name__ == "__main__":
    update_configs()
