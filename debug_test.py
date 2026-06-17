import sys
from pathlib import Path
import json

def _is_training_complete(output_dir: Path) -> bool:
    print(f"Checking {output_dir}")
    status_file = output_dir / "train_status.json"
    print(f"Status file exists: {status_file.exists()}")
    if status_file.exists():
        try:
            with status_file.open(encoding="utf-8") as fh:
                data = json.load(fh)
            print(f"Data: {data}")
            if data.get("status") != "COMPLETED":
                return False
            progress = data.get("progress", {})
            completed = progress.get("completed", 0)
            total     = progress.get("total", -1)
            res = total > 0 and completed >= total
            print(f"Result: {res}")
            return res
        except Exception as e:
            print(f"Exception: {e}")
            return False

    res2 = ((output_dir / "config.yaml").exists() and any(output_dir.rglob("*.ckpt")))
    print(f"Fallback res: {res2}")
    if not res2:
        return False
    return True

tmp_path = Path("/tmp/pytest-mock-dir")
projects_root = tmp_path / "projects"
outputs_root = tmp_path / "outputs"
model_dir = outputs_root / "default" / "single" / "model_0" / "MirrorSideCam"
model_dir.mkdir(parents=True, exist_ok=True)
(model_dir / "config.yaml").write_text("data:\n  keypoint_names: [a]\n", encoding="utf-8")
(model_dir / "train_status.json").write_text(
    '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
    encoding="utf-8",
)
(model_dir / "model.ckpt").touch()

_is_training_complete(model_dir)

