"""Input identities for pipeline artifacts, including resolved project links."""

from functools import lru_cache
import json
from pathlib import Path, PurePosixPath

from behavior_pipeline.utils.file_io import atomic_destination, file_digest, locked_path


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
    if snapshot is not None or path.suffix.lower() not in {".mp4", ".avi", ".mkv", ".mov"}:
        identity["sha256"] = _digest(source, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
    return identity


def metadata_path(artifact: Path) -> Path:
    return artifact.with_suffix(".metadata.json")


def record_workspace_locations(paths: dict, remote_root: str) -> None:
    """Keep provenance paths usable after pulling an isolated workspace."""
    registry = paths["analysis_root"] / ".bp_runs" / "provenance-paths.json"
    with locked_path(registry):
        locations = load_workspace_locations(paths["analysis_root"])
        local = {
            "": paths["analysis_root"], "projects": paths["projects_root"],
            "dlc_projects": paths.get("dlc_projects_root") or paths["projects_root"],
            "models": paths["model_dir"], "calibration": paths["calibration_root"],
        }
        for suffix, target in local.items():
            remote = f"{remote_root}/{suffix}".rstrip("/")
            locations[remote] = str(target.resolve())
        with atomic_destination(registry) as staged:
            staged.write_text(json.dumps(locations, indent=2), encoding="utf-8")


def load_workspace_locations(analysis_root: Path) -> dict[str, str]:
    registry = analysis_root / ".bp_runs" / "provenance-paths.json"
    if not registry.is_file():
        return {}
    return json.loads(registry.read_text(encoding="utf-8"))


def _relocated(value: str, locations: dict[str, str]) -> Path:
    for source in sorted(locations, key=len, reverse=True):
        if value == source or value.startswith(source + "/"):
            return Path(locations[source], *PurePosixPath(value[len(source):].lstrip("/")).parts)
    return Path(value)


def freshness(artifact: Path, cfg: dict, checked: dict | None = None, *,
              locations: dict[str, str] | None = None, workspace_paths: dict | None = None) -> str:
    """Report input changes and keep historical artifacts visible."""
    checked = {} if checked is None else checked
    locations = locations or {}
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

            root = _relocated(scope["root"], locations)
            if root.is_dir():
                current_trials = get_configured_trial_dirs(root, cfg, strict=False)
                expected_trials = {_relocated(path, locations).resolve() for path in scope["trials"]}
                if {path.resolve() for path in current_trials} != expected_trials:
                    result = "stale"
            else:
                result = "unknown"
        for name, expected in record.get("workspace_inputs", {}).items():
            current = (workspace_paths or {}).get(name)
            if current is not None and Path(current).resolve() != _relocated(expected, locations).resolve():
                result = "stale"
        labels = record.get("dlc_labels")
        if labels:
            from behavior_pipeline.pipeline.lp_builder import dlc_label_folders

            config = _relocated(labels["config"], locations)
            if config.is_file():
                root = _relocated(scope["root"], locations) if scope else None
                trials = [_relocated(path, locations) for path in scope["trials"]] if scope else None
                folders = dlc_label_folders(config, trials, root, explicit=labels.get("explicit", False))
                listed = {next(iter(sorted(folder.glob("CollectedData_*.csv")))).relative_to(config.parent).as_posix()
                          for folder in folders}
                if listed != set(labels["files"]):
                    result = "stale"
        checkpoint = record.get("checkpoint_selection")
        if checkpoint:
            model_logs = _relocated(checkpoint["model_logs"], locations)
            chosen = _relocated(checkpoint["checkpoint"], locations).resolve()
            versions = {}
            for candidate in model_logs.glob("version_*/checkpoints/*.ckpt"):
                version = candidate.parent.parent.name.removeprefix("version_")
                if version.isdecimal():
                    versions.setdefault(int(version), set()).add(candidate.resolve())
            recorded_latest = {_relocated(path, locations).resolve()
                               for path in checkpoint.get("latest_at_prediction", [])}
            if versions and versions[max(versions)] != (recorded_latest or {chosen}):
                result = "stale"
        for key, expected in record.get("config_inputs", {}).items():
            value = cfg
            for part in key.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if value is None:
                value = record.get("config_defaults", {}).get(key)
            if expected != value:
                result = "stale"
        for entry in inputs:
            source = _relocated(entry["path"], locations)
            if not source.exists():
                if source.parent.exists():
                    result = "stale"
                elif result == "current":
                    result = "unknown"
                continue
            recorded_target = _relocated(entry["resolved_path"], locations)
            if (source.resolve() != recorded_target if str(recorded_target) == entry["resolved_path"]
                    else source.resolve() != recorded_target.resolve()):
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
            if metadata_path(source).exists() and freshness(source, cfg, checked, locations=locations, workspace_paths=workspace_paths) == "stale":
                result = "stale"
        if record.get("output_sha256"):
            status = artifact.stat()
            digest = _digest(artifact, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
            if digest != record["output_sha256"]:
                result = "stale"
    except (OSError, KeyError, TypeError, ValueError, StopIteration):
        return "unknown"
    checked[artifact] = result
    return result
