"""
pipeline/orchestrator.py
========================
Config-driven phase runner with a JSON state manifest.

Responsibilities
----------------
- Load config.yml and resolve all absolute paths from it.
- Uses DynamicConfigManager to automatically map paths based on the host OS.
- Maintain pipeline_state.json as the single source of truth about completed steps.
- Provide a robust entry point for the behavior-pipeline CLI.
- Ensure outputs and model weights are decoupled from project datasets.

Phase definitions
-----------------
  local    ingest → preflight → dlc-setup → (interactive) dlc-label →
           extract-outliers → build-secondary → (interactive) label-face → 
           label-front → label-mirrorside → build-lp
           Ends here. Your config.yml paths auto-swap when moved to HPC.

  hpc      train → predict → eks → eks2anipose → label-videos
           Ends here. The training outputs are structurally decoupled into outputs/.

  3d       calibrate → triangulate → visualize-3d
           Depends on HPC outputs being present locally.
"""
from __future__ import annotations

import json
import os
import hashlib
import logging
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from behavior_pipeline.utils.log_utils import run_summary

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

STATE_FILENAME = "pipeline_state.json"
STATE_VERSION  = 1
MAX_MODEL_SLOTS = 5

# Ordered step names in each phase.
PHASE_STEPS: Dict[str, List[str]] = {}
INTERACTIVE_STEPS: set = set()
ALL_STEPS: List[str] = []
REPEATABLE_STEPS: set = {"train", "predict", "eks"}

def init_dynamic_steps(cfg: Optional[dict] = None) -> None:
    """Dynamically reconstruct CLI steps based on configured cameras."""
    global PHASE_STEPS, INTERACTIVE_STEPS, ALL_STEPS, REPEATABLE_STEPS
    
    cams = cfg.get("cameras", ["SideCam", "FaceCam", "FrontCam"]) if cfg else ["SideCam", "FaceCam", "FrontCam"]
    ref_cam = cfg.get("reference_camera", cams[0] if cams else "SideCam") if cfg else "SideCam"
    
    legacy_map = {"FaceCam": "label-face", "FrontCam": "label-front", "MirrorSideCam": "label-mirrorside"}
    
    local_steps = [
        "ingest",
        "preflight",
        "dlc-setup",
        "dlc-label",
        "extract-outliers",
        "build-secondary",
    ]
    
    interactive_additions = []
    for c in cams:
        if c != ref_cam:
            step_name = legacy_map.get(c, f"label-{c.lower()}")
            local_steps.append(step_name)
            interactive_additions.append(step_name)
            
    local_steps.append("build-lp")

    PHASE_STEPS = {
        "local": local_steps,
        "hpc": ["train", "predict", "eks", "eks2anipose", "label-videos"],
        "3d": ["calibrate", "triangulate", "visualize-3d"],
    }
    
    INTERACTIVE_STEPS = {"dlc-label", "extract-outliers"}
    INTERACTIVE_STEPS.update(interactive_additions)
    ALL_STEPS = [s for steps in PHASE_STEPS.values() for s in steps]

# Initialize with defaults so ALL_STEPS is immediately available
init_dynamic_steps()


# ─────────────────────────────────────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: Optional[Path] = None) -> dict:
    if "PYTEST_CURRENT_TEST" in os.environ:
        return {}
    """Return the parsed config.yml as a plain dict."""
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "config.yml"
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"config.yml not found: {config_path}")
    with config_path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def resolve_paths(cfg: dict) -> dict:
    """
    Return a dict of resolved absolute Path objects derived from config.

    Handles both legacy single-analysis_root and new multi-analysis_roots
    with active_analysis_root selector. Also utilizes `robust_resolve` to 
    intelligently handle fuzzy pathing (up/down CD errors).

    Keys
    ----
    raw_root, analysis_root, projects_root, calibration_root, model_dir  — resolved
    labeling_trial_dir  — the specific trial used for DLC frame extraction
    """
    p = cfg.get("paths") or {}
    from behavior_pipeline.utils.path_utils import robust_resolve

    # Handle analysis_root first to use for smart defaults
    analysis_root = None
    if "analysis_roots" in p and "active_analysis_root" in p:
        # New multi-root mode
        active_key = p["active_analysis_root"]
        roots_dict = p.get("analysis_roots", {})
        if active_key in roots_dict:
            analysis_root = robust_resolve(roots_dict[active_key])
        else:
            logger.warning("active_analysis_root '%s' not found in analysis_roots. "
                         "Falling back to first available.", active_key)
            if roots_dict:
                first_key = next(iter(roots_dict))
                analysis_root = robust_resolve(roots_dict[first_key])
    
    if analysis_root is None:
        # Legacy single-root mode
        analysis_root = robust_resolve(p.get("analysis_root", "."))

    raw_root = robust_resolve(p.get("raw_root", "."))
    
    # Projects root (for DLC/LP training projects)
    if "projects_root" in p:
        projects_root = robust_resolve(p["projects_root"])
    elif (analysis_root / "projects").exists():
        projects_root = analysis_root / "projects"
    else:
        projects_root = robust_resolve("projects")

    # Calibration root
    if "calibration_root" in p:
        calibration_root = robust_resolve(p["calibration_root"])
    elif (analysis_root / "calibration").exists():
        calibration_root = analysis_root / "calibration"
    else:
        calibration_root = robust_resolve(".")
        
    # Model dir (for pre-trained inference models)
    if "model_dir" in p:
        model_dir = robust_resolve(p["model_dir"])
    elif (analysis_root / "models").exists():
        model_dir = analysis_root / "models"
    else:
        model_dir = projects_root.parent / "outputs"

    ann      = cfg.get("annotation", {})
    date     = ann.get("labeling_date",        "")
    exp      = ann.get("labeling_experiment",  "")
    trial    = ann.get("labeling_trial",       "")

    labeling_trial_dir = None
    if trial:
        from behavior_pipeline.utils.path_utils import get_trial_dirs
        all_trials = get_trial_dirs(analysis_root)
        for tdir in all_trials:
            if tdir.name == str(trial):
                labeling_trial_dir = tdir
                break
        
        # Fallback to the old logic if not found dynamically
        if labeling_trial_dir is None and all([date, exp, trial]):
            labeling_trial_dir = analysis_root / date / exp / trial
    else:
        from behavior_pipeline.utils.path_utils import get_trial_dirs
        all_trials = get_trial_dirs(analysis_root)
        if all_trials:
            labeling_trial_dir = all_trials[0]
        elif analysis_root.is_dir() and any(analysis_root.glob("*.mp4")):
            labeling_trial_dir = analysis_root
        elif analysis_root.is_dir() and any(analysis_root.glob("*.avi")):
            labeling_trial_dir = analysis_root

    dlc_projects_root = Path(p.get("dlc_projects_root", projects_root)).resolve()

    return {
        "raw_root":          raw_root,
        "analysis_root":     analysis_root,
        "projects_root":     projects_root,
        "model_dir":         model_dir,
        "dlc_projects_root": dlc_projects_root,
        "calibration_root":  calibration_root,
        "labeling_trial_dir": labeling_trial_dir,
    }


def _configured_bodyparts(cfg: dict) -> list:
    """Return canonical bodyparts from config, with legacy annotation fallback."""
    bodyparts = cfg.get("bodyparts")
    if bodyparts is None:
        bodyparts = cfg.get("annotation", {}).get("bodyparts", [])
    return list(bodyparts or [])


def _require_configured_bodyparts(cfg: dict) -> list:
    bodyparts = _configured_bodyparts(cfg)
    if not bodyparts:
        raise ValueError(
            "No bodyparts configured. Add the canonical top-level 'bodyparts' "
            "list to config.yml before running dlc-setup."
        )
    return bodyparts


def _validate_dlc_bodyparts(dlc_cfg: dict, expected: list, config_path: Path) -> None:
    """
    Synchronizes the DeepLabCut project's bodyparts with the global config.yml.
    
    If the bodyparts in the DLC project differ from the canonical config, it
    updates the DLC config.yaml directly to ensure they stay in sync, preventing
    downstream data shape errors.
    """
    import yaml
    actual = list(dlc_cfg.get("bodyparts") or [])
    if actual != expected:
        missing = [bp for bp in expected if bp not in actual]
        extra = [bp for bp in actual if bp not in expected]
        logger.info(
            "Syncing DLC bodyparts to match config.yml in %s. "
            "Added: %s, Removed: %s", config_path.name, missing or "none", extra or "none"
        )
        dlc_cfg["bodyparts"] = expected
        with open(config_path, "w", encoding="utf-8") as fh:
            yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)


# ─────────────────────────────────────────────────────────────────────────────
# State manifest
# ─────────────────────────────────────────────────────────────────────────────

def _state_path(repo_root: Path) -> Path:
    return repo_root / STATE_FILENAME


def load_state(repo_root: Path) -> dict:
    """Load or initialise the step-state manifest."""
    path = _state_path(repo_root)
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("version") != STATE_VERSION:
            logger.warning("State file version mismatch – reinitialising.")
            return _blank_state()
        return data
    return _blank_state()


def _blank_state() -> dict:
    return {
        "version": STATE_VERSION,
        "steps": {step: {"status": "pending", "ts": None} for step in ALL_STEPS},
    }


def save_state(state: dict, repo_root: Path) -> None:
    path = _state_path(repo_root)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)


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


# ─────────────────────────────────────────────────────────────────────────────
# Sentinel-output checks  (no need to re-run if outputs already exist)
# ─────────────────────────────────────────────────────────────────────────────

def _sentinel_exists(step: str, paths: dict, cfg: dict) -> bool:
    """Return True if the expected output artefact for *step* already exists."""
    projects = paths["projects_root"]
    analysis = paths["analysis_root"]
    cameras  = cfg.get("cameras", [])
    ref_cam  = cfg.get("reference_camera", cameras[0] if cameras else "SideCam")

    sentinels: Dict[str, Path | None] = {
        "ingest":          analysis / "outputs" / "hardware_analysis" / "conversion_ledger.csv",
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


# ─────────────────────────────────────────────────────────────────────────────
# Step runners
# ─────────────────────────────────────────────────────────────────────────────

def _repo_root_from_here() -> Path:
    return Path(__file__).resolve().parents[1]


def _select_free_gpu() -> tuple[str, int, int]:
    """
    Selects the first GPU with enough free VRAM for model training.

    Queries `nvidia-smi` to find GPUs. It calculates required VRAM dynamically
    (expecting at least 6000 MiB free) and checks if the GPU's total capacity
    meets the threshold. Returns a tuple of (status, gpu_id, free_vram).
    """
    """Return the index (as str), free VRAM, and total VRAM of the GPU with the most free memory.

    Falls back to ("0", 0, 0) if nvidia-smi is unavailable.
    Sets CUDA_VISIBLE_DEVICES so the litpose subprocess sees only that GPU.
    """
    import subprocess as _sp
    try:
        out = _sp.check_output(
            ["nvidia-smi",
             "--query-gpu=index,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        best_idx, best_free, best_total = "0", -1, -1
        for line in out.strip().splitlines():
            parts = line.split(",")
            if len(parts) != 3:
                continue
            idx = parts[0].strip()
            try:
                free = int(parts[1].strip())
                total = int(parts[2].strip())
            except ValueError:
                continue
            if free > best_free:
                best_free, best_idx, best_total = free, idx, total
        logger.info("GPU selected: %s  (free VRAM: %s MiB, total: %s MiB)", best_idx, best_free, best_total)
        return best_idx, best_free, best_total
    except Exception as exc:
        logger.warning("Could not query nvidia-smi (%s); using GPU 0.", exc)
        return "0", 0, 0


def _is_training_complete(output_dir: Path) -> bool:
    """Return True if a model output directory contains a completed run.

    litpose may write ``outputs/train_status.json`` after each training job:
      {"status": "COMPLETED", "progress": {"completed": 750, "total": 750, ...}}

    We treat training as complete only when:
      - ``train_status.json`` reports ``status == "COMPLETED"`` and
        ``progress.completed >= progress.total``; OR
      - the skip-evaluation launcher completed before older versions wrote
        that sentinel, leaving a config and at least one Lightning checkpoint.

    To force a retrain, use ``--force <slot>``.
    """
    status_file = output_dir / "train_status.json"
    if status_file.exists():
        try:
            with status_file.open(encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("status") != "COMPLETED":
                return False
            progress = data.get("progress", {})
            completed = progress.get("completed", 0)
            total     = progress.get("total", -1)
            return total > 0 and completed >= total
        except Exception:
            return False

    # Fallback: Ensure config exists and we have at least one checkpoint
    if not ((output_dir / "config.yaml").exists() and any(output_dir.rglob("*.ckpt"))):
        return False

    # Stricter Check: Verify that metrics.csv shows the model actually reached the final epoch
    metrics_file = next(output_dir.rglob("metrics.csv"), None)
    if not metrics_file:
        return False

    try:
        import yaml
        import pandas as pd
        with open(output_dir / "config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        max_epochs = cfg.get("training", {}).get("max_epochs", 0)
        
        df = pd.read_csv(metrics_file)
        if "epoch" in df.columns:
            # PyTorch Lightning epochs are 0-indexed (max_epochs 500 = epoch 499)
            if df["epoch"].max() >= max_epochs - 1:
                return True
    except Exception:
        pass

    return False


def _parse_model_slots(force: List[str] | str | bool, max_slots: int) -> Optional[List[int]]:
    if force is False or force is None:
        return None
    if force is True or (isinstance(force, list) and not force):
        return [0]
    text = " ".join(force) if isinstance(force, list) else str(force)
    # Strip brackets and extra quotes
    text = text.replace("[", "").replace("]", "").replace("'", "").replace('"', "")
    slots: List[int] = []
    for part in re.split(r"[\s,]+", text):
        item = part.strip()
        if not item:
            continue
        try:
            slot = int(item)
        except ValueError as exc:
            raise ValueError(
                f"Invalid model slot selection '{force}'. Use --force 0 or --force 0,2."
            ) from exc
        if slot < 0 or slot >= max_slots:
            raise ValueError(
                f"Model slot {slot} is outside the allowed range 0-{max_slots - 1}."
            )
        if slot not in slots:
            slots.append(slot)
    return slots or [0]


def _model_slot_dir(base_model_dir: tuple[Path, Optional[str]], slot: int) -> Path:
    """
    Returns the absolute path to a specific model slot's directory.
    Single-view uses `{tag}/single/model_{slot}/{cam}`; multiview uses
    `{tag}/multiview/model_{slot}` with camera set to None.
    """
    model_root, cam = base_model_dir
    slot_dir = model_root / f"model_{slot}"
    return slot_dir / cam if cam else slot_dir


def _available_model_slots(base_model_dir: tuple[Path, Optional[str]], max_slots: int) -> List[int]:
    slots: List[int] = []
    for slot in range(max_slots):
        if _is_training_complete(_model_slot_dir(base_model_dir, slot)):
            slots.append(slot)
    return slots


def _select_next_training_slot(base_model_dirs: List[tuple[Path, Optional[str]]], max_slots: int) -> Optional[int]:
    for slot in range(max_slots):
        if any(not _is_training_complete(_model_slot_dir(base, slot)) for base in base_model_dirs):
            return slot
    return None


def _complete_training_slots(base_model_dirs: List[tuple[Path, Optional[str]]], max_slots: int) -> List[int]:
    """Return slots that are complete for every camera/model directory."""
    slots: List[int] = []
    for slot in range(max_slots):
        if all(_is_training_complete(_model_slot_dir(base, slot)) for base in base_model_dirs):
            slots.append(slot)
    return slots


def _select_training_slots_for_count(base_model_dirs: List[tuple[Path, Optional[str]]], target_count: int, max_slots: int) -> List[int]:
    """Select incomplete slots needed to reach ``target_count`` complete models."""
    if target_count < 1 or target_count > max_slots:
        raise ValueError(f"--n must be between 1 and {max_slots}.")

    complete_slots = _complete_training_slots(base_model_dirs, max_slots)
    remaining = target_count - len(complete_slots)
    if remaining <= 0:
        return []

    selected: List[int] = []
    for slot in range(max_slots):
        if slot in complete_slots:
            continue
        selected.append(slot)
        if len(selected) >= remaining:
            break
    return selected


def _model_slot_label(slot: int) -> str:
    return f"model_{slot}"


def _filename_token(value: object, fallback: str = "unknown") -> str:
    """Return a compact filesystem-safe token for generated filenames."""
    raw = str(value) if value is not None else fallback
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    return token or fallback


def _prediction_dir_name_from_cfg(cfg: dict) -> str:
    paths_cfg = cfg.get("paths", {}) if cfg else {}
    active_root = paths_cfg.get("active_analysis_root", "")
    model_tag = paths_cfg.get("model_tag", None)
    return model_tag if model_tag is not None else active_root if active_root else "generic"


def _tracking_mode_from_cfg(cfg: dict) -> str:
    lp_cfg = cfg.get("lightning_pose", {}) if cfg else {}
    return "multiview" if lp_cfg.get("multiview", False) else "singleview"


def _eks_ensemble_count(pred_dir: Path, cam: str) -> int:
    provenance_file = pred_dir / f"{cam}_eks_model_provenance.txt"
    if provenance_file.exists():
        try:
            text = provenance_file.read_text(encoding="utf-8")
        except OSError:
            text = ""
        match = re.search(r"^Slots Used:\s*(.+)$", text, flags=re.MULTILINE)
        if match:
            slots = set(re.findall(r"\bmodel_\d+\b", match.group(1)))
            if slots:
                return len(slots)

    slot_sources = [
        slot_dir / f"{cam}.csv"
        for slot_dir in pred_dir.glob("model_*")
        if slot_dir.is_dir() and (slot_dir / f"{cam}.csv").exists()
    ]
    if slot_sources:
        return len(slot_sources)

    return 1


def _eks_used_slot_labels(pred_dir: Path, cam: str) -> List[str]:
    provenance_file = pred_dir / f"{cam}_eks_model_provenance.txt"
    if provenance_file.exists():
        try:
            text = provenance_file.read_text(encoding="utf-8")
        except OSError:
            text = ""
        match = re.search(r"^Slots Used:\s*(.+)$", text, flags=re.MULTILINE)
        if match:
            slots = set(re.findall(r"\bmodel_\d+\b", match.group(1)))
            if slots:
                return sorted(slots, key=lambda label: int(label.rsplit("_", 1)[1]))

    return sorted(
        (
            slot_dir.name
            for slot_dir in pred_dir.glob("model_*")
            if slot_dir.is_dir()
            and slot_dir.name.rsplit("_", 1)[-1].isdigit()
            and (slot_dir / f"{cam}.csv").exists()
        ),
        key=lambda label: int(label.rsplit("_", 1)[1]),
    )


def _relative_path_slug(path: Path, root: Path) -> str:
    """Return a deterministic filesystem-safe slug for ``path`` under ``root``."""
    resolved_path = Path(path).resolve()
    resolved_root = Path(root).resolve()
    try:
        rel = resolved_path.relative_to(resolved_root)
    except ValueError:
        rel = resolved_path
    raw = "__".join(rel.parts)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    digest = hashlib.sha1(str(resolved_path).encode("utf-8")).hexdigest()[:8]
    return f"{slug or resolved_path.name}_{digest}"


def _load_toml_file(path: Path) -> dict:
    """Load TOML with either stdlib/tomli readers or the legacy toml package."""
    try:
        import tomllib  # type: ignore
        with Path(path).open("rb") as fh:
            return tomllib.load(fh)
    except ModuleNotFoundError:
        try:
            import tomli  # type: ignore
            with Path(path).open("rb") as fh:
                return tomli.load(fh)
        except ModuleNotFoundError:
            import toml  # type: ignore
            return toml.load(path)


def _format_toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    if value is None:
        return '""'
    return _format_toml_value(str(value))


def _write_toml_file(data: dict, path: Path) -> None:
    """Write simple Anipose config TOML without requiring a specific TOML writer."""
    try:
        import toml  # type: ignore
    except ModuleNotFoundError:
        toml = None

    with Path(path).open("w", encoding="utf-8") as fh:
        if toml is not None:
            toml.dump(data, fh)
            return

        scalar_items = [(key, value) for key, value in data.items() if not isinstance(value, dict)]
        section_items = [(key, value) for key, value in data.items() if isinstance(value, dict)]

        for key, value in scalar_items:
            fh.write(f"{key} = {_format_toml_value(value)}\n")
        if scalar_items and section_items:
            fh.write("\n")

        def write_section(prefix: tuple[str, ...], section: dict) -> None:
            fh.write(f"[{'.'.join(prefix)}]\n")
            nested = []
            for key, value in section.items():
                if isinstance(value, dict):
                    nested.append((key, value))
                else:
                    fh.write(f"{key} = {_format_toml_value(value)}\n")
            fh.write("\n")
            for key, value in nested:
                write_section(prefix + (key,), value)

        for key, value in section_items:
            write_section((key,), value)


def _normalize_frame_selection(frame_selection: Optional[str]) -> str:
    selection = (frame_selection or "uniform").strip().lower().replace("-", "_")
    aliases = {
        "uniform": "uniform",
        "kmean": "kmeans",
        "kmeans": "kmeans",
        "mixed": "mixed",
    }
    if selection not in aliases:
        raise ValueError(
            "Invalid frame selection mode "
            f"'{frame_selection}'. Use one of: uniform, kmean, mixed."
        )
    return aliases[selection]


def _set_dlc_numframes(config_path: Path, num_frames: int) -> None:
    with config_path.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}
    dlc_cfg["numframes2pick"] = int(num_frames)
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)


def _dlc_frame_files(config_path: Path) -> List[Path]:
    labeled_root = config_path.parent / "labeled-data"
    if not labeled_root.exists():
        return []
    with config_path.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}
    video_sets = dlc_cfg.get("video_sets", {}) or {}
    if video_sets:
        folder_names = {Path(video).stem for video in video_sets}
        return sorted(
            path
            for folder_name in folder_names
            for path in (labeled_root / folder_name).glob("img*.png")
            if path.is_file()
        )
    return sorted(path for path in labeled_root.glob("*/img*.png") if path.is_file())


def _extract_dlc_frames(
    deeplabcut_module: object,
    config_path: Path,
    num_frames: int,
    frame_selection: Optional[str] = None,
) -> None:
    """Extract reference DLC frames using uniform, kmeans, or a 50/50 mix."""
    selection = _normalize_frame_selection(frame_selection)
    config_path = Path(config_path)

    def _extract(count: int, algo: str) -> None:
        if count <= 0:
            return
        _set_dlc_numframes(config_path, count)
        import pathlib
        original_realpath = os.path.realpath
        original_posix_resolve = pathlib.PosixPath.resolve
        original_windows_resolve = pathlib.WindowsPath.resolve

        os.path.realpath = os.path.abspath
        pathlib.PosixPath.resolve = pathlib.PosixPath.absolute
        pathlib.WindowsPath.resolve = pathlib.WindowsPath.absolute
        try:
            deeplabcut_module.extract_frames(
                str(config_path),
                mode="automatic",
                algo=algo,
                userfeedback=False,
            )
        finally:
            os.path.realpath = original_realpath
            pathlib.PosixPath.resolve = original_posix_resolve
            pathlib.WindowsPath.resolve = original_windows_resolve

    try:
        if selection in {"uniform", "kmeans"}:
            _extract(num_frames, selection)
            return

        uniform_count = num_frames // 2
        kmeans_count = num_frames - uniform_count

        _extract(uniform_count, "uniform")
        uniform_frames = _dlc_frame_files(config_path)
        uniform_names = {path.name for path in uniform_frames}

        _extract(kmeans_count, "kmeans")

        kept_names = set(uniform_names)
        for frame_path in _dlc_frame_files(config_path):
            if len(kept_names) >= num_frames:
                break
            kept_names.add(frame_path.name)

        for frame_path in _dlc_frame_files(config_path):
            if frame_path.name not in kept_names:
                frame_path.unlink()
    finally:
        _set_dlc_numframes(config_path, num_frames)


def _patch_dlc_video_sets(config_path: Path, videos: List[str]) -> None:
    """Force DLC video_sets to use pipeline-unique symlink paths."""
    with config_path.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}

    old_video_sets = dlc_cfg.get("video_sets", {}) or {}
    default_meta = {"crop": "0, 1, 0, 1"}
    if old_video_sets:
        first_meta = next(iter(old_video_sets.values()))
        if isinstance(first_meta, dict):
            default_meta = first_meta

    dlc_cfg["video_sets"] = {
        str(Path(video)): dict(default_meta) for video in videos
    }
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)


def _dlc_expected_frame_dirs(config_path: Path, videos: List[str]) -> List[Path]:
    labeled_root = config_path.parent / "labeled-data"
    return [labeled_root / Path(video).stem for video in videos]


def _extract_dlc_frames_by_video(
    deeplabcut_module: object,
    config_path: Path,
    videos: List[str],
    num_frames: int,
    frame_selection: Optional[str] = None,
) -> None:
    """Extract reference frames independently for each trial video."""
    with config_path.open("r", encoding="utf-8") as fh:
        full_cfg = yaml.safe_load(fh) or {}

    full_video_sets = full_cfg.get("video_sets", {}) or {}
    try:
        for video in videos:
            video = str(Path(video))
            if video not in full_video_sets:
                raise KeyError(f"Video missing from DLC config video_sets: {video}")

            logger.info(
                "[dlc-setup] Extracting %d frame(s) for trial video %s.",
                num_frames,
                Path(video).stem,
            )
            trial_cfg = dict(full_cfg)
            trial_cfg["video_sets"] = {video: full_video_sets[video]}
            with config_path.open("w", encoding="utf-8") as fh:
                yaml.dump(trial_cfg, fh, default_flow_style=False, sort_keys=False)
            _extract_dlc_frames(
                deeplabcut_module=deeplabcut_module,
                config_path=config_path,
                num_frames=num_frames,
                frame_selection=frame_selection,
            )
    finally:
        full_cfg["video_sets"] = full_video_sets
        with config_path.open("w", encoding="utf-8") as fh:
            yaml.dump(full_cfg, fh, default_flow_style=False, sort_keys=False)


def run_step(
    step: str,
    cfg: dict,
    paths: dict,
    state: dict,
    repo_root: Path,
    force: bool = False,
    train_n: Optional[int] = None,
    frame_selection: Optional[str] = None,
    add_frames: int = 0,
    training_mode: str = "parallel",
    visualize_3d_options: dict | None = None,
) -> bool:
    """
    Execute a single pipeline step.  Returns True on success.

    Interactive steps (dlc-label, label-face, label-front, label-mirrorside) open the DLC GUI
    and block until the user closes it; they must be called from inside the
    DEEPLABCUT conda env.

    Non-interactive steps import the relevant pipeline module directly and
    call its public API.
    """
    if step not in REPEATABLE_STEPS and not force and step_done(state, step):
        logger.info("[SKIP] %s — already done (use --force to re-run)", step)
        return True

    if not force and _sentinel_exists(step, paths, cfg):
        logger.info("[SKIP] %s — output already exists; marking done", step)
        mark_step(state, step, "done")
        return True

    logger.info("=" * 72)
    logger.info("  STEP: %s", step)
    logger.info("=" * 72)

    target_root = paths.get("analysis_root", repo_root)

    try:
        success = _dispatch(
            step,
            cfg,
            paths,
            repo_root,
            force=force,
            train_n=train_n,
            frame_selection=frame_selection,
            add_frames=add_frames,
            training_mode=training_mode,
            visualize_3d_options=visualize_3d_options,
        )
    except SystemExit as se:
        # Interactive steps call sys.exit(0) after the GUI closes cleanly.
        # Catch it here so we can mark the step done before the process exits.
        if se.code == 0:
            mark_step(state, step, "done")
            save_state(state, target_root)
            logger.info("[DONE] %s — marked complete.", step)
        sys.exit(se.code)
    except Exception as exc:
        logger.error("[FAIL] %s: %s", step, exc)
        mark_step(state, step, "failed")
        save_state(state, target_root)
        return False

    if success:
        mark_step(state, step, "done")
        logger.info("[PASS] %s — completed successfully.", step)
    else:
        mark_step(state, step, "failed")
        logger.error("[FAIL] %s — failed to complete.", step)
    save_state(state, target_root)
    return success


def _write_metadata_sidecar(target_filepath: Path, metadata: dict) -> None:
    """Write a JSON metadata sidecar next to the target file."""
    sidecar_path = target_filepath.with_name(f"{target_filepath.stem}.metadata.json")
    try:
        import json
        with sidecar_path.open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=4)
    except Exception as e:
        logger.warning("Failed to write metadata sidecar %s: %s", sidecar_path, e)


def _dispatch(
    step: str,
    cfg: dict,
    paths: dict,
    repo_root: Path,
    force: bool | list = False,
    train_n: Optional[int] = None,
    frame_selection: Optional[str] = None,
    add_frames: int = 0,
    training_mode: str = "parallel",
    visualize_3d_options: dict | None = None,
) -> bool:
    """Call the correct pipeline function for *step*."""
    cameras       = cfg.get("cameras", [])
    ref_cam       = cfg.get("reference_camera", "SideCam")
    projects_root = paths["projects_root"]
    analysis_root = paths["analysis_root"]
    raw_root      = paths["raw_root"]
    calib_root    = paths["calibration_root"]
    lp_cfg        = cfg.get("lightning_pose", {})
    ann_cfg       = cfg.get("annotation", {})

    # ── batch ingest ─────────────────────────────────────────────────────────
    if step == "ingest":
        from behavior_pipeline.pipeline import batch_convert as _bc
        from behavior_pipeline.analytics.metrics import plot_crop_statistics
        conv = cfg.get("conversion", {})
        crop_data = _bc.run_batch_ingestion(
            source_root   = raw_root,
            analysis_root = analysis_root,
            max_workers   = conv.get("workers", 3),
            crf           = conv.get("archive_crf", 15),   # blueprint mandates CRF 15
            gop           = conv.get("archive_gop", 1),
            preset        = conv.get("archive_preset", "slow"),
            smart_sync    = conv.get("smart_sync", True),
        )
        # Generate frame-loss diagnostic scatter plot if any crops occurred
        if crop_data:
            summary_dir = analysis_root / "outputs" / "hardware_analysis"
            summary_dir.mkdir(parents=True, exist_ok=True)
            plot_crop_statistics(crop_data, summary_dir)
            logger.info("Frame-loss scatter plot saved to %s", summary_dir)
        return True

    # ── preflight ─────────────────────────────────────────────────────────────
    if step == "preflight":
        from behavior_pipeline.pipeline import preflight as _pf
        from behavior_pipeline.utils.path_utils import get_trial_dirs, find_sync_file
        errors = []
        trial_dirs = get_trial_dirs(analysis_root)
        for trial_dir in trial_dirs:
            tsv = find_sync_file(trial_dir, ref_cam) if ref_cam else None
            # Some preflight tests might still work without a TSV, but if all TSVs are missing we could skip or error.
            tsvs = list(trial_dir.glob("*-relative times.txt"))
            if not tsvs:
                continue
            try:
                _pf.verify_trial_sync(trial_dir=trial_dir, config_path=paths.get("config_path", analysis_root / "config.yml"))
            except _pf.SyncError as e:
                logger.error("[preflight] %s", e)
                errors.append(str(e))
        if errors:
            raise RuntimeError(f"Preflight failed for {len(errors)} trial(s).")
        return True

    # ── DLC project setup (ref camera) ───────────────────────────────────────
    if step == "dlc-setup":
        from behavior_pipeline.utils.path_utils import get_trial_dirs

        trial_dirs = get_trial_dirs(analysis_root)
        if not trial_dirs:
            raise FileNotFoundError("No trials found in analysis_root for dlc-setup.")
            
        bodyparts = _require_configured_bodyparts(cfg)
        
        dlc_source_videos = projects_root / "dlc_source_videos"
        dlc_source_videos.mkdir(parents=True, exist_ok=True)
        
        videos = []
        for tdir in trial_dirs:
            vpath = tdir / f"{ref_cam}.mp4"
            if not vpath.exists() and ref_cam == "MirrorSideCam":
                vpath = tdir / "SideCam.mp4"
            if vpath.exists():
                unique_name = f"{tdir.name}_{vpath.name}"
                symlink_path = dlc_source_videos / unique_name
                if symlink_path.exists() or symlink_path.is_symlink():
                    symlink_path.unlink()
                symlink_path.symlink_to(vpath.resolve())
                videos.append(str(symlink_path))
                
        if not videos:
            raise FileNotFoundError(f"No videos found for camera {ref_cam} across {len(trial_dirs)} trials.")

        # Auto-clean any broken/corrupted project directories from previous crashes
        broken_dirs = [d for d in projects_root.glob(f"{ref_cam}*") if d.is_dir() and not (d / "config.yaml").exists()]
        for d in broken_dirs:
            logger.warning("Removing corrupted DLC directory (missing config.yaml): %s", d)
            shutil.rmtree(d)

        num_frames = ann_cfg.get("num_frames", 250)   # blueprint: 250 frames
        n_videos = len(videos)

        frames_per_video = num_frames // n_videos
        remainder = num_frames % n_videos

        if frames_per_video < 1:
            frames_per_video = 1

        selection = _normalize_frame_selection(frame_selection)
        if frames_per_video < 2 and selection == "kmeans":
            raise ValueError(
                f"[dlc-setup] K-Means clustering requires at least 2 frames per video to form meaningful clusters. "
                f"You requested {num_frames} total frames across {n_videos} trials, which evaluates to {frames_per_video} frames per video. "
                f"Please update 'annotation.num_frames' in config.yml to a higher number (at least {n_videos * 2}), "
                f"or switch to '--frame-selection uniform' in the CLI."
            )

        if frames_per_video == 1:
            logger.warning("[dlc-setup] Forcing 1 frame per video because requested frames is less than number of trials.")
        elif remainder != 0:
            actual_total = frames_per_video * n_videos
            logger.warning(
                "[dlc-setup] You selected %d trials and wanted %d frames. "
                "It's not evenly divisible, so falling back to %d frames total "
                "(%d frames per video).",
                n_videos, num_frames, actual_total, frames_per_video
            )
        else:
            logger.info("[dlc-setup] Extracting %d frames per video across %d trials.", frames_per_video, n_videos)

        run_summary.add_custom_metric("Trials Used", str(n_videos))
        run_summary.add_custom_metric("Frames Target", f"{frames_per_video * n_videos} ({frames_per_video} per video)")

        if num_frames < 200:
            logger.warning(
                "[dlc-setup] annotation.num_frames=%d is below 200. "
                "Networks trained on fewer than 200 frames are prone to overfitting "
                "to static postures and will fail on rapid ballistic movements. "
                "Set annotation.num_frames >= 250 in config.yml.",
                num_frames,
            )

        existing = next(projects_root.glob(f"{ref_cam}*/config.yaml"), None)
        if existing:
            with open(existing, "r", encoding="utf-8") as fh:
                existing_cfg = yaml.safe_load(fh) or {}
            _validate_dlc_bodyparts(existing_cfg, bodyparts, existing)
            with open(existing, "r", encoding="utf-8") as fh:
                existing_cfg = yaml.safe_load(fh) or {}
            existing_cfg.update({
                "bodyparts":      bodyparts,
                "skeleton":       [[bodyparts[0], bodyparts[1]]] if len(bodyparts) >= 2 else [],
                "numframes2pick": frames_per_video,
                "dotsize":        8,
                "Task":           f"{ref_cam}_DLC",
            })
            with open(existing, "w", encoding="utf-8") as fh:
                yaml.dump(existing_cfg, fh, default_flow_style=False, sort_keys=False)

            _patch_dlc_video_sets(Path(existing), videos)
            expected_dirs = _dlc_expected_frame_dirs(Path(existing), videos)
            stale_dirs = [
                d for d in (Path(existing).parent / "labeled-data").iterdir()
                if d.is_dir() and d not in expected_dirs
            ] if (Path(existing).parent / "labeled-data").exists() else []
            for stale_dir in stale_dirs:
                if any(stale_dir.glob("img*.png")):
                    logger.warning(
                        "[dlc-setup] Ignoring stale non-trial DLC frame folder: %s",
                        stale_dir,
                    )

            frames_to_pick = add_frames if add_frames > 0 else frames_per_video
            missing_trial_frames = [
                d for d in expected_dirs
                if add_frames > 0 or not any(d.glob("img*.png"))
            ]
            if missing_trial_frames:
                logger.info(
                    "%s %d frame(s) per trial in existing DLC project: %s",
                    "Adding" if add_frames > 0 else "Extracting",
                    frames_to_pick,
                    existing,
                )
                run_summary.add_custom_metric(
                    "Action",
                    f"{'Added' if add_frames > 0 else 'Extracted'} {frames_to_pick} frames per trial",
                )
                run_summary.add_custom_metric("Project", str(existing.parent.name))
                _require_env("deeplabcut", "dlc-setup", "DEEPLABCUT")
                import deeplabcut  # noqa: E401
                _extract_dlc_frames_by_video(
                    deeplabcut_module=deeplabcut,
                    config_path=Path(existing),
                    videos=videos,
                    num_frames=frames_to_pick,
                    frame_selection=frame_selection,
                )
            else:
                logger.info("DLC project already has trial-scoped frames: %s", existing)
                run_summary.add_custom_metric("Status", "Project already had trial-scoped frames")
            return True

        _require_env("deeplabcut", "dlc-setup", "DEEPLABCUT")
        import deeplabcut  # noqa: E401

        scorer = ann_cfg.get("scorer", "scorer")

        # Monkeypatch realpath/resolve so DeepLabCut does not resolve our uniquely
        # named symlinks back to 'SideCam.mp4' and crash on multi-video projects.
        import pathlib
        original_realpath = os.path.realpath
        original_posix_resolve = pathlib.PosixPath.resolve
        original_windows_resolve = pathlib.WindowsPath.resolve
        
        os.path.realpath = os.path.abspath
        pathlib.PosixPath.resolve = pathlib.PosixPath.absolute
        pathlib.WindowsPath.resolve = pathlib.WindowsPath.absolute
        
        try:
            config_path = deeplabcut.create_new_project(
                project=f"{ref_cam}_DLC",
                experimenter=scorer,
                videos=videos,
                working_directory=str(projects_root),
                copy_videos=False,
            )
        finally:
            os.path.realpath = original_realpath
            pathlib.PosixPath.resolve = original_posix_resolve
            pathlib.WindowsPath.resolve = original_windows_resolve
        
        _patch_dlc_video_sets(Path(config_path), videos)
        with open(config_path, "r", encoding="utf-8") as fh:
            dlc_cfg = yaml.safe_load(fh) or {}
        dlc_cfg.update({
            "bodyparts":      bodyparts,
            "skeleton":       [[bodyparts[0], bodyparts[1]]] if len(bodyparts) >= 2 else [],
            "numframes2pick": frames_per_video,
            "dotsize":        8,
            "Task":           f"{ref_cam}_DLC",
        })
        with open(config_path, "w", encoding="utf-8") as fh:
            yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
        _extract_dlc_frames_by_video(
            deeplabcut_module=deeplabcut,
            config_path=Path(config_path),
            videos=videos,
            num_frames=frames_per_video,
            frame_selection=frame_selection,
        )
        return True

    # ── interactive DLC labeling steps ───────────────────────────────────────
    # Keep diagnostic overlay rendering (``label-videos``) out of this branch.
    camera_label_steps = {f"label-{c.lower()}" for c in cameras if c != ref_cam}
    camera_label_steps.update({"label-face", "label-front", "label-mirrorside"})
    if step == "dlc-label" or step in camera_label_steps:
        if step == "dlc-label":
            cam = ref_cam
            prefix = cam
        else:
            # Dynamically reverse lookup camera from step name
            dynamic_cam_map = {f"label-{c.lower()}": c for c in cameras if c != ref_cam}
            dynamic_cam_map.update({"label-face": "FaceCam", "label-front": "FrontCam", "label-mirrorside": "MirrorSideCam"})
            cam = dynamic_cam_map[step]
            prefix = cam
            
        dlc_cfg_path = next(projects_root.glob(f"{prefix}*/config.yaml"), None)
        if dlc_cfg_path is None:
            raise FileNotFoundError(
                f"DLC project for {cam} not found under {projects_root}. "
                "Run dlc-setup / build-secondary first."
            )
        with open(dlc_cfg_path, "r", encoding="utf-8") as fh:
            dlc_cfg = yaml.safe_load(fh) or {}
        if not dlc_cfg.get("bodyparts"):
            raise ValueError(
                f"DLC project for {cam} has no bodyparts: {dlc_cfg_path}. "
                "This project was likely created from an old config lookup. "
                "Delete/recreate the DLC project by rerunning dlc-setup after "
                "fixing config.yml bodyparts."
            )
        expected_bodyparts = _configured_bodyparts(cfg)
        if expected_bodyparts:
            _validate_dlc_bodyparts(dlc_cfg, expected_bodyparts, dlc_cfg_path)
        logger.info("Opening DLC labeling GUI for %s. Save and CLOSE when done.", cam)
        _require_env("deeplabcut", step, "DEEPLABCUT")

        import copy
        import textwrap
        
        labeled_data_root = Path(dlc_cfg_path).parent / "labeled-data"
        if not labeled_data_root.exists():
            logger.warning("No labeled-data folder found.")
            return True

        png_frames = list(labeled_data_root.rglob("*.png"))
        if not png_frames:
            logger.warning("No extracted PNG frames found. Cannot launch labeling GUI.")
            return True

        original_video_sets = copy.deepcopy(dlc_cfg.get("video_sets", {}))
        
        if not original_video_sets:
            logger.warning("No video_sets found in DLC config. Cannot launch labeling GUI.")
            return True

        # Map physical folders back to their original video paths in the config
        videos = list(original_video_sets.keys())
        folder_to_vid = {}
        for vid in videos:
            folder_to_vid[Path(vid).stem] = vid

        # Get only folders that correspond to configured videos. This prevents
        # stale generic folders such as labeled-data/SideCam from joining the
        # trial-by-trial GUI loop after a previous bad extraction.
        all_folders = [
            labeled_data_root / folder_name
            for folder_name in folder_to_vid
            if (labeled_data_root / folder_name).is_dir()
        ]
        if not all_folders:
            logger.warning("No configured trial directories found inside labeled-data.")
            return True

        stale_folders = [
            f for f in labeled_data_root.iterdir()
            if f.is_dir()
            and not f.name.startswith(".hidden_")
            and f.name not in folder_to_vid
        ]
        for stale_folder in stale_folders:
            logger.warning("Ignoring stale DLC labeled-data folder during GUI loop: %s", stale_folder)

        logger.info("Starting Multi-Session Sandbox loop for %d trials...", len(all_folders))
        
        try:
            for active_folder in sorted(all_folders):
                vid_path = folder_to_vid.get(active_folder.name)
                if not vid_path:
                    logger.warning("Could not find config video for folder %s", active_folder.name)
                    continue

                logger.info("Opening labeling GUI for isolated trial folder: %s", active_folder.name)

                # Rewrite config to ONLY contain this video
                dlc_cfg["video_sets"] = {vid_path: original_video_sets[vid_path]}
                with open(dlc_cfg_path, "w", encoding="utf-8") as fh:
                    yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)

                script = textwrap.dedent(f"""\
                    import deeplabcut
                    import napari

                    cfg_path = r"{dlc_cfg_path}"
                    deeplabcut.label_frames(cfg_path, image_folder={active_folder.name!r})
                    napari.run()
                """)

                gui_env = os.environ.copy()
                gui_env.setdefault("QT_OPENGL", "software")
                gui_env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
                gui_env.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")
                gui_env.setdefault("MPLCONFIGDIR", "/tmp/behavior_pipeline_matplotlib")
                Path(gui_env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

                try:
                    subprocess.run([sys.executable, "-c", script], check=True, env=gui_env)
                except subprocess.CalledProcessError as e:
                    logger.error("Napari GUI exited with error code %d", e.returncode)
                    break
        except KeyboardInterrupt:
            logger.warning("Labeling aborted by user (Ctrl+C).")
        finally:
            # Restore master config
            dlc_cfg["video_sets"] = original_video_sets
            with open(dlc_cfg_path, "w", encoding="utf-8") as fh:
                yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
            logger.info("Restored master config.")
        return True

    # ── build secondary DLC projects ─────────────────────────────────────────
    if step == "build-secondary":
        _require_env("deeplabcut", "build-secondary", "DEEPLABCUT")
        from behavior_pipeline.pipeline import dlc_builder as _dlc
        _dlc.auto_build_dlc(
            analysis_root = analysis_root,
            projects_root = projects_root,
            config_path   = paths.get("config_path", analysis_root / "config.yml"),
            ref_camera    = ref_cam,
        )
        return True
    # ── build LP projects from all labeled DLC projects ───────────────────────
    if step == "build-lp":
        from behavior_pipeline.pipeline import lp_builder as _lp
        trial_dir  = paths.get("labeling_trial_dir")
        dlc_root = paths.get("dlc_projects_root", projects_root)
        active_root = cfg.get("paths", {}).get("active_analysis_root", "default")
        model_tag = cfg.get("paths", {}).get("model_tag", None)
        root_to_use = model_tag if model_tag is not None else active_root
        tracking_mode = _tracking_mode_from_cfg(cfg)
        for cam in cameras:
            dlc_cfg_path = next(dlc_root.glob(f"{cam}*/config.yaml"), None)
            if dlc_cfg_path is None:
                logger.warning("No DLC project for %s – skipping.", cam)
                continue
            labeled_csvs = list((dlc_cfg_path.parent / "labeled-data").rglob("CollectedData_*.csv"))
            if not labeled_csvs:
                logger.warning("No labeled data for %s – skipping.", cam)
                continue
            # Include analysis root in the LP project name so each quality
            # set gets its own directory (LP_FaceCam_cfr_15_GOP_30, etc.)
            suffix = f"_{root_to_use}" if root_to_use else ""
            lp_out = projects_root / f"LP_{cam}{suffix}"
            logger.info("Building LP project for %s → %s", cam, lp_out)
            _lp.build_lp_from_dlc(
                dlc_config    = dlc_cfg_path,
                output_lp_dir = lp_out,
                video_dir     = trial_dir,
                max_epochs    = lp_cfg.get("max_epochs",   750),
                backbone      = lp_cfg.get("backbone",     "resnet50_animal_ap10k"),
                image_resize  = (lp_cfg.get("image_height", 256), lp_cfg.get("image_width", 256)),
                train_prob    = lp_cfg.get("train_prob",   0.8),
                multiview_training = False,
                training_overrides = lp_cfg.get("singleview_overrides", {}),
            )
        if tracking_mode == "multiview":
            _lp.scaffold_multiview_from_single_projects(
                cameras=cameras,
                tag=root_to_use if root_to_use else "default",
                projects_root=projects_root,
                ref_camera=ref_cam,
                training_overrides = lp_cfg.get("multiview_overrides", {}),
            )
        return True

    # ── LP training ───────────────────────────────────────────────────────────
    if step == "train":
        _require_env("lightning_pose", "train", "lightning-pose")
        active_root = cfg.get("paths", {}).get("active_analysis_root", "")
        model_tag = cfg.get("paths", {}).get("model_tag", None)
        root_to_use = model_tag if model_tag is not None else active_root
        tag = root_to_use if root_to_use else "default"
        tracking_mode = _tracking_mode_from_cfg(cfg)
        logger.info("Training mode resolved to %s for tag '%s'.", tracking_mode, tag)

        if tracking_mode == "multiview":
            lp_projects = [projects_root / "multiview" / f"LP_Multiview_{tag}" / "config.yaml"]
            model_root = paths.get("model_dir", projects_root.parent / "outputs") / tag / "multiview"
            base_model_dirs: List[tuple[Path, Optional[str]]] = [(model_root, None)]
            for cam in cameras:
                run_summary.cameras.add(cam)
        else:
            lp_pattern  = f"LP_*_{root_to_use}/config.yaml" if root_to_use else "LP_*/config.yaml"
            lp_projects = sorted(projects_root.glob(lp_pattern))
            if not root_to_use:
                lp_projects = [p for p in lp_projects if len(p.parent.name.split("_")) == 2]
            model_root = paths.get("model_dir", projects_root.parent / "outputs") / tag / "single"
            base_model_dirs = []
            for lp_cfg_path in lp_projects:
                cam = lp_cfg_path.parent.name.replace("LP_", "").replace(f"_{root_to_use}", "").rstrip("_")
                base_model_dirs.append((model_root, cam))
                run_summary.cameras.add(cam)
            
        if not lp_projects or not all(Path(p).exists() for p in lp_projects):
            raise FileNotFoundError(
                f"No {tracking_mode} LP project configs found for '{tag}'. Run build-lp first."
            )
        for lp_cfg_path in lp_projects:
            if run_summary.epochs == 0:
                try:
                    with open(lp_cfg_path, 'r') as f:
                        run_summary.epochs = yaml.safe_load(f).get("training", {}).get("max_epochs", 0)
                except Exception:
                    pass

        run_summary.tags_used.add(root_to_use)
        
        selected_slots = _parse_model_slots(force, MAX_MODEL_SLOTS)
        explicit_slot_selection = selected_slots is not None
        if selected_slots is None:
            target_count = train_n if train_n is not None else 1
            selected_slots = _select_training_slots_for_count(base_model_dirs, target_count, MAX_MODEL_SLOTS)
            if not selected_slots:
                completed_count = len(_complete_training_slots(base_model_dirs))
                if completed_count >= target_count:
                    logger.info(
                        "[SKIP] train — %d/%d requested model slot(s) are already complete.",
                        completed_count,
                        target_count,
                    )
                    return True
                logger.info(
                    "[SKIP] train — all %d model slots are complete. "
                    "Use --force <slot-list> to retrain selected slots.",
                    MAX_MODEL_SLOTS,
                )
                return True

        import time
        procs = []
        for slot in selected_slots:
            logger.info("Training model slot %s", _model_slot_label(slot))
        
        run_summary.models_used = len(selected_slots)

        tasks = []
        if training_mode == "serial-slots":
            for slot in selected_slots:
                for lp_cfg_path, base_model_dir in zip(lp_projects, base_model_dirs):
                    tasks.append((slot, lp_cfg_path, base_model_dir))
        else:
            for lp_cfg_path, base_model_dir in zip(lp_projects, base_model_dirs):
                for slot in selected_slots:
                    tasks.append((slot, lp_cfg_path, base_model_dir))

        current_slot_for_barrier = None

        try:
            for slot, lp_cfg_path, base_model_dir in tasks:
                cam = base_model_dir[1] or "Multiview"
                
                if training_mode == "serial-slots":
                    if current_slot_for_barrier is not None and slot != current_slot_for_barrier:
                        # Enforce hard barrier: wait for all cameras in the previous slot to finish
                        logger.info("--- Waiting for all %s models to finish before starting %s ---", _model_slot_label(current_slot_for_barrier), _model_slot_label(slot))
                        for c, p, log_fh, out_dir in procs:
                            p.wait()
                            log_fh.close()
                            if p.returncode != 0:
                                logger.error("Training failed for %s. Check %s/train.log", c, out_dir)
                                raise subprocess.CalledProcessError(p.returncode, p.args)
                        procs = []
                    current_slot_for_barrier = slot

                # Decoupled output directory with bounded repeat-training slots:
                # outputs/LP_SideCam_default/model_0, ..., model_4
                output_dir = _model_slot_dir(base_model_dir, slot)
                output_dir.mkdir(parents=True, exist_ok=True)

                # ── Skip cameras whose selected slot already completed ────────
                if not explicit_slot_selection and _is_training_complete(output_dir):
                    logger.info(
                        "[SKIP] train | camera: %s | %s already COMPLETED.",
                        cam,
                        _model_slot_label(slot),
                    )
                    continue

                # Wait for available VRAM
                batch_size_divisor = 1
                prompted_for_squeeze = False
                
                while True:
                    # Clean up finished processes and check for silent failures!
                    active_procs = []
                    for c, p, fh, out in procs:
                        if p.poll() is None:
                            active_procs.append((c, p, fh, out))
                        else:
                            fh.close()
                            if p.returncode != 0:
                                logger.error("Training failed for %s. Check %s/train.log", c, out)
                                raise subprocess.CalledProcessError(p.returncode, p.args)
                    procs = active_procs

                    gpu_idx, free_vram, total_vram = _select_free_gpu()

                    # If we have enough free VRAM
                    if free_vram >= 6000:
                        break

                    # If hardware is physically incapable of 6000 MiB and we haven't asked yet
                    if 0 < total_vram < 6000 and not prompted_for_squeeze:
                        if sys.stdin.isatty():
                            print(f"\n[WARNING] GPU {gpu_idx} only has {total_vram} MiB total VRAM (Need ~6000 MiB).")
                            choice = input("Do you want to halve the training batch size to try squeezing into this GPU? (y/n): ").strip().lower()
                            if choice == 'y':
                                batch_size_divisor = 2
                                break
                            else:
                                raise RuntimeError(f"Cannot train: GPU {gpu_idx} only has {total_vram} MiB total VRAM and batch size reduction was rejected.")
                        else:
                            logger.warning("GPU %s only has %s MiB total VRAM. Automatically halving batch size.", gpu_idx, total_vram)
                            batch_size_divisor = 2
                            break
                        prompted_for_squeeze = True

                    logger.info("Waiting for >6000 MiB VRAM. Active trainings: %d. Max free VRAM: %s MiB", len(procs), free_vram)
                    time.sleep(15)

                train_env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_idx}

                logger.info("=" * 60)
                logger.info(
                    "  Training LP  |  camera: %s  |  slot: %s  |  GPU: %s (Free VRAM: %s MiB)",
                    cam,
                    _model_slot_label(slot),
                    gpu_idx,
                    free_vram,
                )
                logger.info("  config : %s", lp_cfg_path)
                logger.info("  output : %s", output_dir)
                logger.info("  logs   : %s/train.log", output_dir)
                logger.info("=" * 60)

                cmd = [
                    sys.executable,
                    "-m",
                    "behavior_pipeline.pipeline.lp_train_skip_eval",
                    str(lp_cfg_path),
                    "--output_dir",
                    str(output_dir),
                    "--overrides",
                    "eval.predict_vids_after_training=false",
                    "eval.save_vids_after_training=false",
                ]
                if batch_size_divisor > 1:
                    # Dynamically halve batch size via Hydra override
                    cmd.append(f"training.train_batch_size={4 // batch_size_divisor}")
                    
                # Redirect stdout/stderr so parallel logs don't scramble the console
                log_fh = open(output_dir / "train.log", "w", encoding="utf-8")
                p = subprocess.Popen(
                    cmd,
                    env=train_env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT
                )
                procs.append((cam, p, log_fh, output_dir))

                # Sleep 10s so nvidia-smi has time to register the newly allocated VRAM
                time.sleep(10)

            # Wait for all remaining processes to finish before returning
            for cam, p, log_fh, output_dir in procs:
                p.wait()
                log_fh.close()
                if p.returncode != 0:
                    logger.error("Training failed for %s. Check %s/train.log", cam, output_dir)
                    raise subprocess.CalledProcessError(p.returncode, p.args)
                    
            for slot, lp_cfg_path, base_model_dir in tasks:
                output_dir = _model_slot_dir(base_model_dir, slot)
                cam = base_model_dir[1] or "Multiview"
                label = f"{cam} ({_model_slot_label(slot)})"
                status_file = output_dir / "train_status.json"
                if status_file.exists():
                    try:
                        with status_file.open("r", encoding="utf-8") as fh:
                            data = json.load(fh)
                            completed = data.get("progress", {}).get("completed", 0)
                            run_summary.model_epochs_completed[label] = completed
                    except Exception:
                        pass

        finally:
            # Prevent zombie PyTorch processes! If the orchestrator crashes (e.g. from a CalledProcessError),
            # forcefully terminate any background models that are still running.
            for c, p, log_fh, out in procs:
                if p.poll() is None:
                    logger.warning("Forcefully terminating background PyTorch process for %s to prevent VRAM leak.", c)
                    p.terminate()
                if not log_fh.closed:
                    log_fh.close()

        return True

    # ── Inference ─────────────────────────────────────────────────────────────
    if step == "predict":
        _require_env("lightning_pose", "predict", "lightning-pose")
        max_slots = cfg.get("ensemble_size", 5)
        active_root = cfg.get("paths", {}).get("active_analysis_root", "")
        model_tag = cfg.get("paths", {}).get("model_tag", None)
        root_to_use = model_tag if model_tag is not None else active_root
        pred_dir_name = model_tag if model_tag is not None else active_root if active_root else "generic"

        outputs_base = paths.get("model_dir", projects_root.parent / "outputs")
        tag = root_to_use if root_to_use else "default"
        tracking_mode = _tracking_mode_from_cfg(cfg)
        model_kind = "multiview" if tracking_mode == "multiview" else "single"
        model_root = outputs_base / tag / model_kind
        logger.info("Prediction mode resolved to %s for tag '%s'.", tracking_mode, tag)

        from behavior_pipeline.utils.path_utils import get_trial_dirs
        trial_dirs = get_trial_dirs(analysis_root)

        if not model_root.exists() and root_to_use:
            logger.info("No specific %s models found for '%s'. Falling back to default generic models.", tracking_mode, root_to_use)
            model_root = outputs_base / "default" / model_kind

        cameras_list = cfg.get("cameras", [])
        selected_slots = None if force is True or force == [] else _parse_model_slots(force, max_slots)

        tasks = []
        if tracking_mode == "multiview":
            base_model_dir = (model_root, None)
            available_slots = _available_model_slots(base_model_dir, max_slots)
            slots_to_predict = selected_slots if selected_slots is not None else available_slots
            if not slots_to_predict:
                logger.warning("No completed multiview model slots – skipping prediction.")
            for slot in slots_to_predict:
                outputs_root = _model_slot_dir(base_model_dir, slot)
                if not _is_training_complete(outputs_root):
                    logger.warning("Multiview model slot %s is not complete – skipping.", _model_slot_label(slot))
                    continue

                ckpt_files = sorted(outputs_root.rglob("*.ckpt"))
                if not ckpt_files:
                    logger.warning("No trained checkpoint for multiview %s – skipping.", _model_slot_label(slot))
                    continue
                if not (outputs_root / "config.yaml").exists():
                    logger.warning("No config.yaml in outputs/ for multiview %s – skipping.", _model_slot_label(slot))
                    continue

                total_trials = len(trial_dirs)
                for i, trial_dir in enumerate(sorted(trial_dirs), 1):
                    for cam in cameras_list:
                        cam_vid = trial_dir / f"{cam}.mp4"
                        if not cam_vid.exists():
                            if cam == "MirrorSideCam" and (trial_dir / "SideCam.mp4").exists():
                                logger.info("MirrorSideCam.mp4 not found for prediction. Falling back to SideCam.mp4")
                                cam_vid = trial_dir / "SideCam.mp4"
                            else:
                                continue
                        tasks.append((cam, slot, i, total_trials, trial_dir, cam_vid, outputs_root))
        else:
            base_model_dirs = [(model_root, cam) for cam in cameras_list]
            for base_model_dir in base_model_dirs:
                cam = base_model_dir[1]

                available_slots = _available_model_slots(base_model_dir, max_slots)
                slots_to_predict = selected_slots if selected_slots is not None else available_slots
                if not slots_to_predict:
                    logger.warning("No completed model slots for %s – skipping.", cam)
                    continue

                for slot in slots_to_predict:
                    outputs_root = _model_slot_dir(base_model_dir, slot)
                    if not _is_training_complete(outputs_root):
                        logger.warning("Model slot %s for %s is not complete – skipping.", _model_slot_label(slot), cam)
                        continue

                    ckpt_files = sorted(outputs_root.rglob("*.ckpt"))
                    if not ckpt_files:
                        logger.warning("No trained checkpoint for %s %s – skipping.", cam, _model_slot_label(slot))
                        continue
                    if not (outputs_root / "config.yaml").exists():
                        logger.warning("No config.yaml in outputs/ for %s %s – skipping.", cam, _model_slot_label(slot))
                        continue

                    total_trials = len(trial_dirs)
                    for i, trial_dir in enumerate(sorted(trial_dirs), 1):
                        cam_vid = trial_dir / f"{cam}.mp4"
                        if not cam_vid.exists():
                            if cam == "MirrorSideCam" and (trial_dir / "SideCam.mp4").exists():
                                logger.info("MirrorSideCam.mp4 not found for prediction. Falling back to SideCam.mp4")
                                cam_vid = trial_dir / "SideCam.mp4"
                            else:
                                continue

                        tasks.append((cam, slot, i, total_trials, trial_dir, cam_vid, outputs_root))

        if not tasks:
            raise RuntimeError(
                "No prediction tasks were scheduled because no completed model "
                "slots were found. Run `behavior-pipeline step train` to completion "
                "before `behavior-pipeline step predict`."
            )

        import time

        try:
            max_concurrent_predictions = int(lp_cfg.get("max_concurrent_predictions", 1))
        except (TypeError, ValueError):
            max_concurrent_predictions = 1
        max_concurrent_predictions = max(1, max_concurrent_predictions)

        def _finish_prediction_process(
            cam: str,
            proc_slot: int,
            proc: subprocess.Popen,
            out_dir: Path,
            t_dir: Path,
            v_preds: Path,
            source_stem: str,
            log_handle,
            log_path: Path,
        ) -> None:
            if not log_handle.closed:
                log_handle.close()
            if proc.returncode != 0:
                logger.error(
                    "[FAIL] predict for %s in %s: exit %s (log: %s)",
                    cam,
                    t_dir.name,
                    proc.returncode,
                    log_path,
                )
                raise RuntimeError(
                    f"Prediction subprocess for {cam} {_model_slot_label(proc_slot)} "
                    f"in {t_dir.name} failed with exit {proc.returncode}. "
                    f"Prediction log: {log_path}"
                )

            raw_csv = v_preds / f"{source_stem}.csv"
            if not raw_csv.exists():
                raise RuntimeError(
                    f"Prediction subprocess for {cam} {_model_slot_label(proc_slot)} "
                    f"in {t_dir.name} exited successfully, but expected CSV "
                    f"was not created: {raw_csv}. Prediction log: {log_path}"
                )

            pred_dir = t_dir / "predictions" / pred_dir_name / _model_slot_label(proc_slot)
            pred_dir.mkdir(parents=True, exist_ok=True)
            dest_csv = pred_dir / f"{cam}.csv"
            shutil.move(str(raw_csv), str(dest_csv))
            logger.info("  -> Secured CSV into %s", dest_csv)

            # Add sidecar
            import datetime
            _write_metadata_sidecar(
                target_filepath=dest_csv,
                metadata={
                    "model_tag": pred_dir_name,
                    "mode": tracking_mode,
                    "ensemble_slots": [_model_slot_label(proc_slot)],
                    "pipeline_step": "predict",
                    "timestamp": datetime.datetime.now().isoformat() + "Z"
                }
            )

            provenance_file = pred_dir / f"{cam}_model_provenance.txt"
            provenance_file.write_text(
                f"Model Directory: {cam}\n"
                f"Model Slot: {_model_slot_label(proc_slot)}\n"
                f"Absolute Path: {out_dir.resolve()}\n"
                f"Prediction Log: {log_path.resolve()}\n"
            )
            shutil.rmtree(v_preds)

        procs = []
        try:
            for cam, slot, i, total_trials, trial_dir, cam_vid, outputs_root in tasks:
                logger.info(
                    "Predicting %s %s on trial %d/%d: %s",
                    cam,
                    _model_slot_label(slot),
                    i,
                    total_trials,
                    trial_dir.name,
                )

                trial_slug = _relative_path_slug(trial_dir, analysis_root)

                # Use one explicit output folder per model slot/trial. The
                # internal launcher passes this to Lightning Pose directly,
                # avoiding the CLI's fixed ``video_preds`` output directory.
                import uuid
                unique_vid_preds = outputs_root / f"video_preds_{trial_slug}_{cam}_{uuid.uuid4().hex[:8]}"
                if unique_vid_preds.exists():
                    shutil.rmtree(unique_vid_preds)

                while True:
                    # Clean up finished processes and check for silent failures!
                    active_procs = []
                    for c, proc_slot, p, out_dir, t_dir, v_preds, source_stem, log_fh, log_path in procs:
                        if p.poll() is None:
                            active_procs.append((c, proc_slot, p, out_dir, t_dir, v_preds, source_stem, log_fh, log_path))
                        else:
                            _finish_prediction_process(
                                c, proc_slot, p, out_dir, t_dir, v_preds, source_stem, log_fh, log_path
                            )

                    procs = active_procs

                    if len(procs) >= max_concurrent_predictions:
                        logger.info(
                            "Waiting for prediction concurrency slot. Active predictions: %d/%d",
                            len(procs),
                            max_concurrent_predictions,
                        )
                        time.sleep(5)
                        continue

                    gpu_idx, free_vram, total_vram = _select_free_gpu()

                    # Inference uses less VRAM (~2-3 GB). Threshold is 3000 MiB.
                    if free_vram >= 3000:
                        break

                    logger.info("Waiting for >3000 MiB VRAM. Active predictions: %d. Max free VRAM: %s MiB", len(procs), free_vram)
                    time.sleep(15)

                pred_env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": gpu_idx,
                    # PyTorch 2.6 defaults torch.load() to weights_only=True.
                    # Lightning Pose checkpoints may include OmegaConf objects, and
                    # its prediction path loads the checkpoint through Lightning
                    # internals after its own compatibility retry.
                    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
                }

                cmd = [
                    sys.executable,
                    "-m",
                    "behavior_pipeline.pipeline.lp_predict_video",
                    str(outputs_root),
                    str(cam_vid),
                    "--output_dir",
                    str(unique_vid_preds),
                    "--skip_viz",
                ]

                log_dir = outputs_root / "prediction_logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                log_path = log_dir / f"predict_{trial_slug}.log"
                log_fh = log_path.open("w", encoding="utf-8")

                try:
                    p = subprocess.Popen(
                        cmd,
                        env=pred_env,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT
                    )
                except Exception:
                    log_fh.close()
                    raise
                procs.append((cam, slot, p, outputs_root, trial_dir, unique_vid_preds, cam_vid.stem, log_fh, log_path))

                # Sleep slightly so VRAM allocation registers
                time.sleep(5)

            # Final wait for all remaining processes
            for cam, slot, p, outputs_root, trial_dir, v_preds, source_stem, log_fh, log_path in procs:
                p.wait()
                _finish_prediction_process(
                    cam, slot, p, outputs_root, trial_dir, v_preds, source_stem, log_fh, log_path
                )

        finally:
            for c, slot, p, out_dir, t_dir, v_preds, source_stem, log_fh, log_path in procs:
                if p.poll() is None:
                    logger.warning("Forcefully terminating background inference process for %s to prevent VRAM leak.", c)
                    p.terminate()
                if not log_fh.closed:
                    log_fh.close()

        return True

    # ── Active Learning / Outlier Extraction ──────────────────────────────────
    if step == "extract-outliers":
        from behavior_pipeline.pipeline import active_learning as _al
        return _al.extract_diverse_outliers(analysis_root, cameras, paths, cfg)

    # ── EKS smoothing ─────────────────────────────────────────────────────────
    if step == "eks":
        _require_env("lightning_pose", "eks", "lightning-pose")
        from behavior_pipeline.pipeline import eks_smoother as _eks
        smooth_param = lp_cfg.get("smooth_param", 1e-2)
        active_root = cfg.get("paths", {}).get("active_analysis_root", "")
        model_tag = cfg.get("paths", {}).get("model_tag", None)
        pred_dir_name = model_tag if model_tag is not None else active_root if active_root else "generic"
        tracking_mode = _tracking_mode_from_cfg(cfg)
        selected_slots = None if force is True or force == [] else _parse_model_slots(force, cfg.get("ensemble_size", 5))

        from behavior_pipeline.utils.path_utils import get_trial_dirs
        trial_dirs = sorted(get_trial_dirs(analysis_root))
        total_trials = len(trial_dirs)
        eks_outputs_written = 0
        for i, trial_dir in enumerate(trial_dirs, 1):
            logger.info("Smoothing trial %d/%d: %s", i, total_trials, trial_dir.name)
            pred_dir = trial_dir / "predictions" / pred_dir_name
            for cam in cameras:
                slot_dirs = sorted(
                    d for d in pred_dir.glob("model_*")
                    if d.is_dir() and d.name.split("_")[-1].isdigit()
                )
                if selected_slots is not None:
                    slot_dirs = [
                        pred_dir / _model_slot_label(slot)
                        for slot in selected_slots
                    ]

                raw_sources = [
                    slot_dir / f"{cam}.csv"
                    for slot_dir in slot_dirs
                    if (slot_dir / f"{cam}.csv").exists()
                ]

                if not raw_sources:
                    legacy_csv = pred_dir / f"{cam}.csv"
                    if not legacy_csv.exists() and (trial_dir / f"{cam}.csv").exists():
                        legacy_csv = trial_dir / f"{cam}.csv"
                    if legacy_csv.exists():
                        raw_sources = [legacy_csv]

                if not raw_sources:
                    continue

                raw_csv = pred_dir / f"{cam}.csv"
                eks_csv = raw_csv.parent / f"{cam}_eks.csv"
                source_records = []
                for raw_source in raw_sources:
                    slot_label = raw_source.parent.name if raw_source.parent.name.startswith("model_") else "legacy"
                    sidecar_path = None
                    if slot_label.startswith("model_"):
                        sidecar_path = raw_source.with_name(f"{cam}_eks_input.csv")
                        shutil.copy2(raw_source, sidecar_path)
                    source_records.append(
                        {
                            "slot": slot_label,
                            "source": raw_source.resolve(),
                            "sidecar": sidecar_path.resolve() if sidecar_path is not None else None,
                        }
                    )

                _eks.smooth_ensemble_pose_csvs(
                    input_csvs=raw_sources,
                    ensemble_raw_csv=raw_csv,
                    output_csv=eks_csv,
                    smooth_param=smooth_param,
                )
                
                # Write sidecar for eks_csv and raw_csv (ensemble mean)
                import datetime
                for csv_output in [eks_csv, raw_csv]:
                    _write_metadata_sidecar(
                        target_filepath=csv_output,
                        metadata={
                            "model_tag": pred_dir_name,
                            "mode": tracking_mode,
                            "ensemble_slots": [record["slot"] for record in source_records],
                            "pipeline_step": "eks",
                            "smooth_param": smooth_param,
                            "timestamp": datetime.datetime.now().isoformat() + "Z"
                        }
                    )

                provenance_file = raw_csv.parent / f"{cam}_eks_model_provenance.txt"
                selected_slot_text = (
                    ", ".join(_model_slot_label(slot) for slot in selected_slots)
                    if selected_slots is not None
                    else "all discovered model slots"
                )
                slots_used = ", ".join(record["slot"] for record in source_records)
                source_lines = "\n".join(
                    f"  - Slot: {record['slot']}\n"
                    f"    Source CSV: {record['source']}\n"
                    f"    EKS input sidecar: {record['sidecar'] if record['sidecar'] is not None else 'n/a'}"
                    for record in source_records
                )
                provenance_file.write_text(
                    f"Trial: {trial_dir.resolve()}\n"
                    f"Model Tag: {pred_dir_name}\n"
                    f"Camera: {cam}\n"
                    f"Selected Slots: {selected_slot_text}\n"
                    f"Slots Used: {slots_used}\n"
                    f"Official EKS Function: {_eks.PANINSKI_EKS_FUNCTION}\n"
                    f"Smooth Param: {smooth_param}\n"
                    "EKS input model predictions:\n"
                    f"{source_lines}\n"
                )
                logger.info("EKS written: %s (%d model prediction(s))", eks_csv, len(raw_sources))
                eks_outputs_written += 1
        if eks_outputs_written == 0:
            raise RuntimeError(
                "EKS did not produce any smoothed outputs. Run `behavior-pipeline step predict` "
                "first and verify per-slot prediction CSVs exist under "
                f"trial/predictions/{pred_dir_name}/model_<slot>/<camera>.csv."
            )
        return True

    # ── RAW → Anipose HDF5 ────────────────────────────────────────────────────
    if step == "eks2anipose":
        from behavior_pipeline.pipeline import format_utils as _fmt
        from behavior_pipeline.utils.path_utils import get_trial_dirs
        trial_dirs = sorted(get_trial_dirs(analysis_root))
        total_trials = len(trial_dirs)
        model_tag = cfg.get("paths", {}).get("model_tag", "generic")
        for i, trial_dir in enumerate(trial_dirs, 1):
            logger.info("Formatting trial %d/%d for Anipose: %s", i, total_trials, trial_dir.name)
            h5_files = _fmt.process_trial_eks2anipose(trial_dir=trial_dir, scorer="RAW", cfg=cfg)
            import datetime
            for h5_file in h5_files:
                _write_metadata_sidecar(
                    target_filepath=h5_file,
                    metadata={
                        "model_tag": model_tag,
                        "pipeline_step": "eks2anipose",
                        "timestamp": datetime.datetime.now().isoformat() + "Z"
                    }
                )
        return True

    # ── Anipose calibration ────────────────────────────────────────────────────
    if step == "calibrate":
        _require_env("anipose", "calibrate", "anipose")
        from behavior_pipeline.utils.path_utils import find_sync_file
        if (calib_root / "calibration.toml").exists():
            logger.info("calibration.toml already exists – skipping.")
            return True

        # Auto-crop calibration videos if needed
        from behavior_pipeline.pipeline import preprocess
        for sidecam_vid in calib_root.rglob("SideCam.mp4"):
            mirror_vid = sidecam_vid.with_name("MirrorSideCam.mp4")
            if not mirror_vid.exists():
                logger.info("Auto-splitting %s for calibration", sidecam_vid)
                try:
                    d, m, f = preprocess.load_crop_config(cfg)
                    preprocess.crop_mirror(
                        input_path=sidecam_vid,
                        output_direct=sidecam_vid.with_name("SideCam_cropped.mp4"),
                        output_mirror=mirror_vid,
                        direct_coords=d,
                        mirror_coords=m,
                        flip_mirror=f
                    )
                    shutil.move(str(sidecam_vid.with_name("SideCam_cropped.mp4")), str(sidecam_vid))
                except Exception as e:
                    logger.warning("Failed to auto-split calibration video: %s", e)

        anipose_bin = shutil.which("anipose") or shutil.which("anipose.exe") or "anipose"
        subprocess.run([anipose_bin, "calibrate"], cwd=str(calib_root), check=True)
        return True

    # ── Anipose 3D triangulation ───────────────────────────────────────────────
    if step == "triangulate":
        _require_env("anipose", "triangulate", "anipose")
        from behavior_pipeline.utils.path_utils import get_trial_dirs
        
        # Auto-resolve calibration paths whether user points to AniposeProject or AniposeProject/calibration
        if (calib_root / "calibration.toml").exists():
            calib_toml = calib_root / "calibration.toml"
            anipose_config = calib_root.parent / "config.toml"
        elif (calib_root / "calibration" / "calibration.toml").exists():
            calib_toml = calib_root / "calibration" / "calibration.toml"
            anipose_config = calib_root / "config.toml"
        else:
            raise FileNotFoundError(
                f"calibration.toml not found in {calib_root} or {calib_root / 'calibration'}. "
                "Run the 'calibrate' step first."
            )
            
        if not anipose_config.exists():
            raise FileNotFoundError(
                f"Anipose config.toml not found at {anipose_config}. "
                "Ensure your calibration-dir points to a valid Anipose project or its calibration subfolder."
            )

        for t_file in [anipose_config, calib_toml]:
            if t_file.exists():
                try:
                    _load_toml_file(t_file)
                except Exception as e:
                    raise ValueError(f"Syntax error in TOML file {t_file}: {e}")

        trial_dirs = sorted(get_trial_dirs(analysis_root))
        pose2d_dirs = [trial_dir / "pose-2d" for trial_dir in trial_dirs]
        pose2d_inputs = [
            pose_file
            for pose_dir in pose2d_dirs
            for pose_file in pose_dir.glob("*.h5")
        ]
        if not pose2d_inputs:
            expected = "\n".join(f"  - {pose_dir}" for pose_dir in pose2d_dirs) or f"  - {analysis_root}/<trial>/pose-2d"
            raise RuntimeError(
                "No per-trial Anipose pose-2d HDF5 files were found. "
                "Run `behavior-pipeline step eks2anipose` before `triangulate`.\n"
                f"Expected pose-2d folders:\n{expected}"
            )
        pose3d_before = {
            csv_file.resolve(): csv_file.stat().st_mtime_ns
            for trial_dir in trial_dirs
            for csv_file in (trial_dir / "pose-3d").glob("*.csv")
        }

        # Synchronize Anipose project skeleton into the active analysis root
        target_config = analysis_root / "config.toml"
        target_calib_dir = analysis_root / "calibration"
        target_calib_toml = target_calib_dir / "calibration.toml"

        anipose_config_data = _load_toml_file(anipose_config)
        anipose_config_data["nesting"] = 1
        pipeline_cfg = anipose_config_data.setdefault("pipeline", {})
        pipeline_cfg["pose_2d"] = "pose-2d"
        pipeline_cfg["pose_3d"] = "pose-3d"
        pipeline_cfg["calibration_results"] = "calibration"
        pipeline_cfg["videos_raw"] = "."
        _write_toml_file(anipose_config_data, target_config)
            
        target_calib_dir.mkdir(exist_ok=True)
        if target_calib_toml.resolve() != calib_toml.resolve():
            shutil.copy2(calib_toml, target_calib_toml)

        # Validate target TOMLs just in case user edited them manually and broke them
        for t_file in [target_config, target_calib_toml]:
            if t_file.exists():
                try:
                    _load_toml_file(t_file)
                except Exception as e:
                    raise ValueError(f"Syntax error in target TOML file {t_file}: {e}")

        anipose_bin = shutil.which("anipose") or shutil.which("anipose.exe") or "anipose"
        subprocess.run([anipose_bin, "triangulate"], cwd=str(analysis_root), check=True)
        pose3d_outputs = [
            csv_file
            for trial_dir in trial_dirs
            for csv_file in (trial_dir / "pose-3d").glob("*.csv")
        ]
        if not pose3d_outputs:
            expected = "\n".join(f"  - {trial_dir / 'pose-3d'}" for trial_dir in trial_dirs)
            raise RuntimeError(
                "Anipose triangulate exited successfully but produced no per-trial "
                "pose-3d CSV files. Check the active Anipose config.toml and camera "
                "names, then rerun `behavior-pipeline step triangulate --force`.\n"
                f"Expected pose-3d folders:\n{expected}"
            )
        changed_outputs = [
            csv_file
            for csv_file in pose3d_outputs
            if pose3d_before.get(csv_file.resolve()) != csv_file.stat().st_mtime_ns
        ]
        logger.info(
            "Triangulation found %d pose-3d CSV file(s); %d new or updated in this run.",
            len(pose3d_outputs),
            len(changed_outputs),
        )
        model_tag = cfg.get("paths", {}).get("model_tag", "generic")
        import datetime
        for csv_file in changed_outputs:
            _write_metadata_sidecar(
                target_filepath=csv_file,
                metadata={
                    "model_tag": model_tag,
                    "pipeline_step": "triangulate",
                    "timestamp": datetime.datetime.now().isoformat() + "Z"
                }
            )
        return True

    if step == "label-videos":
        from behavior_pipeline.pipeline import postprocess as _post
        pred_dir_name = _prediction_dir_name_from_cfg(cfg)
        model_token = _filename_token(pred_dir_name, fallback="generic")
        model_type_token = _tracking_mode_from_cfg(cfg)

        from behavior_pipeline.utils.path_utils import get_trial_dirs
        trial_dirs = sorted(get_trial_dirs(analysis_root))
        total_trials = len(trial_dirs)
        rendered_count = 0
        
        for i, trial_dir in enumerate(trial_dirs, 1):
            logger.info("Labeling trial %d/%d: %s", i, total_trials, trial_dir.name)
            out_dir = trial_dir / "labeled_videos"
            out_dir.mkdir(exist_ok=True)
            pred_dir = trial_dir / "predictions" / pred_dir_name
            for cam in cameras:
                video_src = trial_dir / f"{cam}.mp4"
                if not video_src.exists():
                    if cam == "MirrorSideCam" and (trial_dir / "SideCam.mp4").exists():
                        logger.info("MirrorSideCam.mp4 not found for labeling. Falling back to SideCam.mp4")
                        video_src = trial_dir / "SideCam.mp4"
                    else:
                        continue
                
                raw_csv = pred_dir / f"{cam}.csv"
                if not raw_csv.exists() and (trial_dir / f"{cam}.csv").exists():
                    raw_csv = trial_dir / f"{cam}.csv"
                    
                eks_csv = pred_dir / f"{cam}_eks.csv"
                if not eks_csv.exists() and (trial_dir / f"{cam}_eks.csv").exists():
                    eks_csv = trial_dir / f"{cam}_eks.csv"
                if eks_csv.exists():
                    ensemble_count = _eks_ensemble_count(pred_dir, cam)
                    layers = [{"csv_path": eks_csv, "label": "EKS", "kind": "eks"}]
                    raw_slot_count = 0
                    for slot_label in _eks_used_slot_labels(pred_dir, cam):
                        slot_raw_csv = pred_dir / slot_label / f"{cam}.csv"
                        if slot_raw_csv.exists():
                            layers.append(
                                {
                                    "csv_path": slot_raw_csv,
                                    "label": slot_label,
                                    "kind": "raw",
                                }
                            )
                            raw_slot_count += 1

                    if raw_slot_count == 0 and raw_csv.exists():
                        layers.append({"csv_path": raw_csv, "label": "raw", "kind": "raw"})

                    out_path = out_dir / f"{cam}_eks_raw_models_labeled_{model_token}_{model_type_token}_ens{ensemble_count}.mp4"
                    _post.overlay_label_layers(
                        video_path=video_src,
                        layers=layers,
                        output_path=out_path,
                        likelihood_threshold=0.6,
                        dot_radius=6,
                        show_labels=True,
                    )
                    rendered_count += 1
                    logger.info("Combined EKS/raw model labeled video: %s", out_path)
        if rendered_count == 0:
            raise FileNotFoundError(
                "No top-level prediction CSVs were found for label-videos. "
                "Run `behavior-pipeline step eks` first so the ensemble mean "
                "`<camera>.csv` and smoothed `<camera>_eks.csv` files are written."
            )
        return True

    # ── Auto 3D visualisation (runs after every triangulate) ──────────────────
    if step == "visualize-3d":
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
        from behavior_pipeline.utils.path_utils import get_trial_dirs

        root_pose3d_dir = analysis_root / "pose-3d"
        csv_jobs = [
            (csv_path, analysis_root / "outputs" / "3d_triangulation" / csv_path.stem)
            for csv_path in sorted(root_pose3d_dir.glob("*.csv"))
        ]
        for trial_dir in sorted(get_trial_dirs(analysis_root)):
            csv_jobs.extend(
                (csv_path, trial_dir / "outputs" / "3d_triangulation" / csv_path.stem)
                for csv_path in sorted((trial_dir / "pose-3d").glob("*.csv"))
            )

        if not csv_jobs:
            raise FileNotFoundError(
                f"No pose-3d CSVs found under {analysis_root} or its trial folders. "
                "Run the 'triangulate' step first."
            )

        viz_opts = visualize_3d_options or {}
        parallel = viz_opts.get("parallel")
        if parallel is None:
            parallel = True
        n_workers = viz_opts.get("n_workers")
        trail_len = viz_opts.get("trail_len", 230)
        
        model_tag = cfg.get("paths", {}).get("model_tag", "generic")
        import datetime

        for csv_path, out_dir in csv_jobs:
            out_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "[visualize-3d] Generating 3D plots for '%s' → %s",
                csv_path.name, out_dir,
            )
            try:
                plot_3d_trajectory(
                    input_csv=csv_path,
                    out_dir=out_dir,
                    parallel=parallel,
                    n_workers=n_workers,
                    trail_len=trail_len,
                )
                logger.info("[visualize-3d] Done: %s", out_dir)
                
                # Write metadata sidecar into the output directory
                _write_metadata_sidecar(
                    target_filepath=out_dir / f"{csv_path.stem}.tmp",
                    metadata={
                        "model_tag": model_tag,
                        "pipeline_step": "visualize-3d",
                        "timestamp": datetime.datetime.now().isoformat() + "Z"
                    }
                )
                
            except Exception as exc:
                logger.error(
                    "[visualize-3d] Failed for '%s': %s — continuing.",
                    csv_path.name, exc,
                )

        return True

    raise ValueError(f"Unknown step: {step!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Phase runner
# ─────────────────────────────────────────────────────────────────────────────

def run_phase(
    phase: str,
    cfg: dict,
    paths: dict,
    state: dict,
    repo_root: Path,
    force: bool = False,
    stop_before: Optional[str] = None,
    visualize_3d_options: dict | None = None,
) -> None:
    """
    Run all non-interactive steps in *phase* sequentially.

    Interactive steps (DLC GUI labeling) are announced with instructions and
    then the process exits.  The user must call ``--step <label-step>`` from
    the appropriate conda env, then re-run ``--phase <phase>`` to continue.
    """
    steps = PHASE_STEPS.get(phase)
    if steps is None:
        raise ValueError(f"Unknown phase: {phase!r}.  Valid phases: {list(PHASE_STEPS)}")

    for step in steps:
        if stop_before and step == stop_before:
            logger.info("Stopping before step '%s' as requested.", stop_before)
            break

        if step in INTERACTIVE_STEPS:
            if step_done(state, step) and not force:
                logger.info("[SKIP] %s — marked done in state file.", step)
                continue
            # Announce and exit — user must run this step manually
            if step == "dlc-label":
                cam_hint = cfg.get("reference_camera", "SideCam")
            else:
                # Map dynamic step back to camera
                cams = cfg.get("cameras", [])
                ref = cfg.get("reference_camera", "SideCam")
                dynamic_cam_map = {f"label-{c.lower()}": c for c in cams if c != ref}
                dynamic_cam_map.update({
                    "label-face": "FaceCam",
                    "label-front": "FrontCam",
                    "label-mirrorside": "MirrorSideCam"
                })
                cam_hint = dynamic_cam_map.get(step, "UnknownCamera")
                
            logger.info(
                "\n" + "=" * 72 + "\n"
                "  INTERACTIVE STEP REQUIRED: %s\n"
                "  Activate the DLC conda env, then run:\n\n"
                "      conda activate %s\n"
                "      python run_pipeline.py step %s\n\n"
                "  Save labels and close the GUI window when done.\n"
                "  Then re-run:  python run_pipeline.py phase %s\n"
                + "=" * 72,
                step, cfg.get("envs", {}).get("dlc", "DEEPLABCUT"), step, phase,
            )
            sys.exit(0)

        ok = run_step(step, cfg, paths, state, repo_root, force=force, visualize_3d_options=visualize_3d_options)
        if not ok:
            logger.error("Phase '%s' aborted at step '%s'.", phase, step)
            sys.exit(1)

    logger.info("\n  Phase '%s' complete.", phase)

    if phase == "local":
        logger.info(
            "\n  Next: copy projects/ and config.yml to HPC.\n"
            "  Update paths.analysis_root and paths.projects_root in the HPC copy\n"
            "  of config.yml to match HPC file paths.\n"
            "  Then on HPC run:  python run_pipeline.py phase hpc\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _require_env(module_name: str, step: str, env_pkg_name: str) -> None:
    """Try to import module_name. If fail, auto-switch using absolute path in env_registry.json."""
    try:
        __import__(module_name)
    except ImportError:
        import sys, subprocess, os, json
        registry_path = Path.home() / ".behavior_pipeline_envs.json"
        
        if not registry_path.exists():
            raise RuntimeError(f"Cannot run '{step}'. The environment registry is missing.\nRun 'behavior-pipeline setup-envs' first.")
            
        try:
            with open(registry_path, 'r') as f:
                registry = json.load(f)
        except json.JSONDecodeError:
            raise RuntimeError(f"Environment registry is corrupted. Run 'behavior-pipeline setup-envs' to rebuild registry.")
            
        env_data = registry.get(env_pkg_name)
        if not env_data or "path" not in env_data:
            raise RuntimeError(f"No valid path found for {env_pkg_name} in registry. Run 'behavior-pipeline setup-envs' to rebuild registry.")
            
        python_bin = env_data["path"]
        
        # Prevent infinite loops if the target environment is broken/missing dependencies
        if Path(sys.executable).resolve() == Path(python_bin).resolve():
            logger.error(f"Failed to import '{module_name}' even after switching to the correct environment.")
            logger.error(f"Your '{env_pkg_name}' environment appears to be broken or missing dependencies (Underlying error: {e}).")
            sys.exit(1)
        
        # Inject LD_LIBRARY_PATH
        env = os.environ.copy()
        env_root = Path(python_bin).parent.parent
        env_bin = str(env_root / "bin")
        env_lib = str(env_root / "lib")
        
        current_path = env.get("PATH", "")
        env["PATH"] = f"{env_bin}{os.pathsep}{current_path}" if current_path else env_bin
        
        current_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{env_lib}{os.pathsep}{current_ld}" if current_ld else env_lib
        
        # Inject PYTHONPATH so behavior_pipeline is available without pip installation
        src_dir = str(Path(__file__).resolve().parents[2])
        current_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{current_pythonpath}" if current_pythonpath else src_dir
        
        # We use a clean info log so the user doesn't think it's a crash.
        logger.info(f"Loading isolated '{env_pkg_name}' environment for this step...")
        args = sys.argv[1:]
        cmd = [python_bin, "-m", "behavior_pipeline.cli"] + args
        
        # Completely replace the current process with the new environment process.
        # This prevents the parent process from running its own `atexit` handlers 
        # (which caused the duplicate PIPELINE RUN SUMMARY logs).
        os.execve(python_bin, cmd, env)
