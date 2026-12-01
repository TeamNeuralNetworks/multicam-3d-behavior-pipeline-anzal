import json
import logging
import os
import tempfile
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

try:
    import fasteners
except ImportError:  # pragma: no cover
    fasteners = None

from .config import ALL_STEPS, PHASE_STEPS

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

def save_state(state: dict, repo_root: Path) -> None:
    path = _state_path(repo_root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning("Could not create state directory %s (%s) — state not saved.", path.parent, exc)
        return
    lock_ctx = (
        fasteners.InterProcessLock(f"{path}.lock")
        if fasteners is not None
        else nullcontext()
    )
    with lock_ctx:
        # Write atomically: serialise to a sibling temp file then rename over the
        # real path.  A plain open("w") truncates before writing, so a kill/crash
        # mid-write leaves a zero-byte (invalid JSON) state file.  rename() is
        # atomic on POSIX; on Windows it replaces atomically from Python 3.3+.
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".state_tmp_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state, fh, indent=2)
            Path(tmp).replace(path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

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
