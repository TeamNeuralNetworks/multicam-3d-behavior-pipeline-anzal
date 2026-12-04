"""Input identities for pipeline artifacts, including resolved project links."""

from functools import lru_cache
import json
from pathlib import Path

from behavior_pipeline.utils.file_io import file_digest


@lru_cache(maxsize=1024)
def _digest(path: Path, size: int, modified: int, changed: int) -> str:
    return file_digest(path)


def input_identity(path: Path, *, snapshot: Path | None = None) -> dict:
    source = snapshot or path
    status = source.stat()
    identity = {
        "path": str(path.absolute()),
        "resolved_path": str(path.resolve()),
        "size": status.st_size,
        "mtime_ns": status.st_mtime_ns,
    }
    if path.suffix.lower() not in {".mp4", ".avi", ".mkv", ".mov"}:
        identity["sha256"] = _digest(source, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
    return identity


def metadata_path(artifact: Path) -> Path:
    return artifact.with_suffix(".metadata.json")


def freshness(artifact: Path, cfg: dict, checked: dict | None = None) -> str:
    """Report input changes and keep historical artifacts visible."""
    checked = {} if checked is None else checked
    if artifact in checked:
        return checked[artifact]
    checked[artifact] = "unknown"
    try:
        record = json.loads(metadata_path(artifact).read_text(encoding="utf-8"))
        inputs = record["inputs"]
        if not inputs:
            return "unknown"
        result = "current"
        scope = record.get("trial_scope")
        if scope:
            from behavior_pipeline.utils.path_utils import get_configured_trial_dirs

            root = Path(scope["root"])
            if root.is_dir():
                current_trials = get_configured_trial_dirs(root, cfg, strict=False)
                if {str(path.resolve()) for path in current_trials} != set(scope["trials"]):
                    result = "stale"
            else:
                result = "unknown"
        for key, expected in record.get("config_inputs", {}).items():
            value = cfg
            for part in key.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if expected != value:
                result = "stale"
        for entry in inputs:
            source = Path(entry["path"])
            if not source.exists():
                if source.parent.exists():
                    result = "stale"
                elif result == "current":
                    result = "unknown"
                continue
            if str(source.resolve()) != entry["resolved_path"]:
                result = "stale"
                continue
            status = source.stat()
            if status.st_size != entry["size"]:
                result = "stale"
            elif "sha256" in entry and _digest(source, status.st_size, status.st_mtime_ns,
                                                 status.st_ctime_ns) != entry["sha256"]:
                result = "stale"
            elif "sha256" not in entry and status.st_mtime_ns != entry["mtime_ns"]:
                result = "stale"
            if metadata_path(source).exists() and freshness(source, cfg, checked) == "stale":
                result = "stale"
        if record.get("output_sha256"):
            status = artifact.stat()
            digest = _digest(artifact, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
            if digest != record["output_sha256"]:
                result = "stale"
    except (OSError, KeyError, TypeError, ValueError):
        return "unknown"
    checked[artifact] = result
    return result
