#!/usr/bin/env bash
# Preview deletions on HPC. Pass --yes and a mounted local copy to delete.
set -euo pipefail

DATA_ROOT="/home2020/home/inci/akannamk/anthim_data"
MODEL_TAG="default_sv"
LOCAL_COPY=""
CONFIRM=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag) MODEL_TAG="${2:?Missing model tag}"; shift 2 ;;
        --tag=*) MODEL_TAG="${1#--tag=}"; shift ;;
        --local-copy) LOCAL_COPY="${2:?Missing local-copy path}"; shift 2 ;;
        --yes) CONFIRM=true; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" python3 - "$DATA_ROOT" "$MODEL_TAG" "$CONFIRM" "$LOCAL_COPY" <<'PY'
import json
from pathlib import Path
import sys

from behavior_pipeline.compute.ssh_sync import (
    _cleanup_audit, validate_model_tag, verify_cleanup_download,
)
from behavior_pipeline.core.config import load_config, resolve_paths

root = Path(sys.argv[1]).resolve()
tag = validate_model_tag(sys.argv[2])
delete = sys.argv[3] == "true"
preview = _cleanup_audit(root, tag, None, None, {}, False)
if delete and preview["ok"] and preview["files"]:
    if not sys.argv[4]:
        sys.exit("--yes requires --local-copy pointing to the downloaded workspace.")
    local = Path(sys.argv[4]).resolve(strict=True)
    if local == root or root in local.parents or local in root.parents:
        sys.exit("The downloaded workspace must be separate from the remote data root.")
    cfg = None
    workspace_paths = None
    for candidate in (local / "config.yml", local.parent / "config.yml"):
        if candidate.is_file():
            cfg = load_config(candidate)
            if isinstance(cfg, dict):
                cfg.setdefault("paths", {})["config_path"] = str(candidate.resolve())
            workspace_paths = resolve_paths(cfg)
            break
    verified = verify_cleanup_download(
        local, tag, preview["outputs"], cfg=cfg, workspace_paths=workspace_paths
    )
    if verified != preview["outputs"]:
        sys.exit("Downloaded 3D results are missing, invalid, or differ from the remote files.")
    approved = {
        row["path"]: {key: value for key, value in row.items() if key != "deleted"}
        for row in preview["file_details"]
    }
    preview = _cleanup_audit(root, tag, None, approved, verified, True)
print(json.dumps(preview, indent=2))
sys.exit(0 if preview["ok"] else 1)
PY
