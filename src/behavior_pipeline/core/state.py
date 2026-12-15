import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

from .config import ALL_STEPS, PHASE_STEPS
from behavior_pipeline.utils.file_io import atomic_destination, locked_path

logger = logging.getLogger(__name__)

STATE_FILENAME = "pipeline_state.json"
STATE_VERSION  = 1

def _state_path(repo_root: Path) -> Path:
    return repo_root / STATE_FILENAME

def load_state(repo_root: Path) -> dict:
    """Load or initialise the step-state manifest."""
    path = _state_path(repo_root)
    if path.exists():
        try:
            with path.open(encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("version") != STATE_VERSION:
                logger.warning("State file version mismatch – reinitialising.")
                return _blank_state()
            return data
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("State file unreadable (%s) – reinitialising.", e)
            return _blank_state()
    return _blank_state()

def _blank_state() -> dict:
    return {
        "version": STATE_VERSION,
        "steps": {step: {"status": "pending", "ts": None} for step in ALL_STEPS},
    }

def _publish_state(path: Path, state: dict) -> None:
    with atomic_destination(path) as staged:
        staged.write_text(json.dumps(state, indent=2), encoding="utf-8")


def save_state(state: dict, repo_root: Path) -> None:
    path = _state_path(repo_root).resolve()
    with locked_path(path):
        _publish_state(path, state)


def record_steps(repo_root: Path, *, scopes: dict[str, list[str]] | None = None, **statuses: str) -> dict:
    """Commit only the supplied results to the latest shared state."""
    path = _state_path(repo_root).resolve()
    with locked_path(path):
        if path.exists():
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
                if state.get("version") != STATE_VERSION or not isinstance(state.get("steps"), dict):
                    raise ValueError(f"Unrecognized pipeline state format at {path}")
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning("Reinitializing unreadable pipeline state at %s (%s).", path, exc)
                state = _blank_state()
        else:
            state = _blank_state()
        for step, status in statuses.items():
            mark_step(state, step, status)
            if scopes and step in scopes:
                state["steps"][step]["trial_scope"] = scopes[step]
        _publish_state(path, state)
    return state


def reconcile_hpc_state(analysis_root: Path) -> list[str]:
    """Fill pending remote step records from the legacy pull, preserving local results."""
    local_path = _state_path(analysis_root).resolve()
    remote_path = analysis_root / "pipeline_state.hpc.json"
    remote = json.loads(remote_path.read_text(encoding="utf-8"))
    if remote.get("version") != STATE_VERSION or not isinstance(remote.get("steps"), dict):
        raise ValueError(f"Unrecognized pipeline state format at {remote_path}")
    allowed = {"build-lp", *PHASE_STEPS["hpc"], *PHASE_STEPS["3d"]}
    with locked_path(local_path):
        local = json.loads(local_path.read_text(encoding="utf-8")) if local_path.exists() else _blank_state()
        if local.get("version") != STATE_VERSION or not isinstance(local.get("steps"), dict):
            raise ValueError(f"Unrecognized pipeline state format at {local_path}")
        imported = []
        for step, result in remote["steps"].items():
            step_name = step.split(":", 1)[0]
            if step_name not in allowed or not isinstance(result, dict) or result.get("status") != "done":
                continue
            if (local["steps"].get(step) or {}).get("status", "pending") != "pending":
                continue
            local["steps"][step] = result.copy()
            imported.append(step)
        if imported:
            _publish_state(local_path, local)
    return imported


def mark_step(state: dict, step: str, status: str) -> None:
    state["steps"].setdefault(step, {})["status"] = status
    state["steps"][step]["ts"] = datetime.now(tz=timezone.utc).isoformat()

def step_done(state: dict, step: str) -> bool:
    return state["steps"].get(step, {}).get("status") == "done"

def print_state(state: dict) -> None:
    print("\nPipeline step status:")
    for phase, steps in PHASE_STEPS.items():
        print(f"\n  [{phase.upper()} phase]")
        for s in steps:
            info = state["steps"].get(s, {})
            status = info.get("status", "pending")
            ts     = info.get("ts") or ""
            icon = {"done": "✓", "failed": "✗", "pending": "·"}.get(status, "?")
            print(f"    {icon} {s:20s}  {status:8s}  {ts[:19]}")

def _sentinel_exists(step: str, paths: dict, cfg: dict) -> bool:
    """Return True if the expected output artefact for *step* already exists."""
    projects = paths["projects_root"]
    analysis = paths["analysis_root"]
    cameras  = cfg.get("cameras", [])
    ref_cam  = cfg.get("reference_camera", cameras[0] if cameras else "SideCam")

    sentinels: Dict[str, Path | None] = {
        "ingest":          analysis / "outputs" / "hardware_analysis" / ".ingest_complete",
        "preflight":       None,          # no output file; re-run is cheap
        "dlc-setup":       None,          # designed to safely append frames to existing global projects
        "dlc-label":       None,          # interactive; state file governs
        "extract-outliers":None,
        "build-secondary": None,          # presence of secondary projects
        "label-face":           None,
        "label-front":          None,
        "label-mirrorside":     None,
        "build-lp":             None,
        "train":           None,
        "predict":         None,
        "eks":             None,
        "eks2anipose":     None,
        "label-videos":    None,
        "calibrate":       paths["calibration_root"] / "calibration.toml",
        "triangulate":     None,
        "visualize-3d":    None,
    }
    s = sentinels.get(step)
    return bool(s is not None and s.exists())
