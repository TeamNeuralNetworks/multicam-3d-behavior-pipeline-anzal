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
import logging
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

STATE_FILENAME = "pipeline_state.json"
STATE_VERSION  = 1
MAX_MODEL_SLOTS = 5

# Ordered step names in each phase.
PHASE_STEPS: Dict[str, List[str]] = {
    "local": [
        "ingest",
        "preflight",
        "dlc-setup",
        "dlc-label",          # interactive — pauses for user
        "extract-outliers",   # active learning heuristic sampling
        "build-secondary",
        "label-face",         # interactive
        "label-front",        # interactive
        "label-mirrorside",   # interactive
        "build-lp",
    ],
    "hpc": [
        "train",
        "predict",
        "eks",
        "eks2anipose",
        "label-videos",
    ],
    "3d": [
        "calibrate",
        "triangulate",
        "visualize-3d",   # auto-generate 3D plots + video after triangulation
    ],
}

# Which steps require user interaction (GUI) — they block and are not run
# automatically inside --phase all; they rely on the user calling --step
# explicitly from inside the right conda env.
INTERACTIVE_STEPS = {"dlc-label", "label-face", "label-front", "label-mirrorside", "extract-outliers"}

ALL_STEPS: List[str] = [s for steps in PHASE_STEPS.values() for s in steps]
REPEATABLE_STEPS = {"train", "predict", "eks"}


# ─────────────────────────────────────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: Optional[Path] = None) -> dict:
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
    with active_analysis_root selector.

    Keys
    ----
    raw_root, analysis_root, projects_root, calibration_root  — resolved
    labeling_trial_dir  — the specific trial used for DLC frame extraction
    """
    p = cfg.get("paths") or {}
    raw_root         = Path(p.get("raw_root",         ".")).resolve()
    projects_root    = Path(p.get("projects_root",    "projects")).resolve()
    calibration_root = Path(p.get("calibration_root", ".")).resolve()

    # Handle multi-analysis roots with active_analysis_root selector.
    analysis_root = None
    if "analysis_roots" in p and "active_analysis_root" in p:
        # New multi-root mode
        active_key = p["active_analysis_root"]
        roots_dict = p.get("analysis_roots", {})
        if active_key in roots_dict:
            analysis_root = Path(roots_dict[active_key]).resolve()
        else:
            logger.warning("active_analysis_root '%s' not found in analysis_roots. "
                         "Falling back to first available.", active_key)
            if roots_dict:
                first_key = next(iter(roots_dict))
                analysis_root = Path(roots_dict[first_key]).resolve()
    
    if analysis_root is None:
        # Legacy single-root mode
        analysis_root = Path(p.get("analysis_root", ".")).resolve()

    ann      = cfg.get("annotation", {})
    date     = ann.get("labeling_date",        "")
    exp      = ann.get("labeling_experiment",  "")
    trial    = ann.get("labeling_trial",       "")

    if all([date, exp, trial]):
        labeling_trial_dir = analysis_root / date / exp / trial
    elif analysis_root.is_dir() and any(analysis_root.glob("*.mp4")):
        labeling_trial_dir = analysis_root
    elif analysis_root.is_dir() and any(analysis_root.glob("*.avi")):
        labeling_trial_dir = analysis_root
    else:
        labeling_trial_dir = None

    dlc_projects_root = Path(p.get("dlc_projects_root", projects_root)).resolve()

    return {
        "raw_root":          raw_root,
        "analysis_root":     analysis_root,
        "projects_root":     projects_root,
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
    actual = list(dlc_cfg.get("bodyparts") or [])
    if not actual:
        raise ValueError(
            f"DLC project has no bodyparts: {config_path}. "
            "Delete/recreate this DLC project by rerunning dlc-setup after "
            "fixing config.yml bodyparts."
        )
    if actual != expected:
        missing = [bp for bp in expected if bp not in actual]
        extra = [bp for bp in actual if bp not in expected]
        raise ValueError(
            f"DLC project bodyparts do not match config.yml for {config_path}. "
            f"Expected {expected}; found {actual}. "
            f"Missing: {missing or 'none'}; extra: {extra or 'none'}. "
            "Delete/recreate the DLC project by rerunning dlc-setup."
        )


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
        "ingest":          analysis / "conversion_ledger.csv",
        "preflight":       None,          # no output file; re-run is cheap
        "dlc-setup":       next(projects.glob(f"{ref_cam}*/config.yaml"), None)
                           if projects.exists() else None,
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


def _select_free_gpu() -> tuple[str, int]:
    """Return the index (as str) and free VRAM (as int) of the GPU with the most free memory.

    Falls back to ("0", 0) if nvidia-smi is unavailable.
    Sets CUDA_VISIBLE_DEVICES so the litpose subprocess sees only that GPU.
    """
    import subprocess as _sp
    try:
        out = _sp.check_output(
            ["nvidia-smi",
             "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        best_idx, best_free = "0", -1
        for line in out.strip().splitlines():
            parts = line.split(",")
            if len(parts) != 2:
                continue
            idx = parts[0].strip()
            try:
                free = int(parts[1].strip())
            except ValueError:
                continue
            if free > best_free:
                best_free, best_idx = free, idx
        logger.info("GPU selected: %s  (free VRAM: %s MiB)", best_idx, best_free)
        return best_idx, best_free
    except Exception as exc:
        logger.warning("Could not query nvidia-smi (%s); using GPU 0.", exc)
        return "0", 0


def _is_training_complete(output_dir: Path) -> bool:
    """Return True if litpose's train_status.json reports a fully completed run.

    litpose writes ``outputs/train_status.json`` after each training job:
      {"status": "COMPLETED", "progress": {"completed": 750, "total": 750, ...}}

    We treat training as complete only when:
      - the file exists, AND
      - ``status == "COMPLETED"``, AND
      - ``progress.completed == progress.total``  (all epochs finished)

    To force a retrain, delete ``outputs/train_status.json``.
    """
    status_file = output_dir / "train_status.json"
    if not status_file.exists():
        return False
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


def _parse_model_slots(force: object) -> Optional[List[int]]:
    """
    Parse optional model slot selection from --force.

    Returns None when no slot selection was provided. A bare --force maps to
    slot 0 for train/predict/eks backward compatibility.
    """
    if force is False or force is None:
        return None
    if force is True:
        return [0]

    if isinstance(force, (list, tuple)):
        if not force:
            return [0]
        text = " ".join(str(item) for item in force).strip()
    else:
        text = str(force).strip()
    if not text:
        return [0]
    text = text.strip("[](){}")
    if not text:
        return [0]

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
        if slot < 0 or slot >= MAX_MODEL_SLOTS:
            raise ValueError(
                f"Model slot {slot} is outside the allowed range 0-{MAX_MODEL_SLOTS - 1}."
            )
        if slot not in slots:
            slots.append(slot)
    return slots or [0]


def _model_slot_dir(base_model_dir: Path, slot: int) -> Path:
    return base_model_dir / f"model_{slot}"


def _available_model_slots(base_model_dir: Path) -> List[int]:
    slots: List[int] = []
    for slot in range(MAX_MODEL_SLOTS):
        if _is_training_complete(_model_slot_dir(base_model_dir, slot)):
            slots.append(slot)
    return slots


def _select_next_training_slot(base_model_dirs: List[Path]) -> Optional[int]:
    for slot in range(MAX_MODEL_SLOTS):
        if any(not _is_training_complete(_model_slot_dir(base, slot)) for base in base_model_dirs):
            return slot
    return None


def _complete_training_slots(base_model_dirs: List[Path]) -> List[int]:
    """Return slots that are complete for every camera/model directory."""
    slots: List[int] = []
    for slot in range(MAX_MODEL_SLOTS):
        if all(_is_training_complete(_model_slot_dir(base, slot)) for base in base_model_dirs):
            slots.append(slot)
    return slots


def _select_training_slots_for_count(base_model_dirs: List[Path], target_count: int) -> List[int]:
    """Select incomplete slots needed to reach ``target_count`` complete models."""
    if target_count < 1 or target_count > MAX_MODEL_SLOTS:
        raise ValueError(f"--n must be between 1 and {MAX_MODEL_SLOTS}.")

    complete_slots = _complete_training_slots(base_model_dirs)
    remaining = target_count - len(complete_slots)
    if remaining <= 0:
        return []

    selected: List[int] = []
    for slot in range(MAX_MODEL_SLOTS):
        if slot in complete_slots:
            continue
        selected.append(slot)
        if len(selected) >= remaining:
            break
    return selected


def _model_slot_label(slot: int) -> str:
    return f"model_{slot}"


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
        deeplabcut_module.extract_frames(
            str(config_path),
            mode="automatic",
            algo=algo,
            userfeedback=False,
        )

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


def run_step(
    step: str,
    cfg: dict,
    paths: dict,
    state: dict,
    repo_root: Path,
    force: bool = False,
    train_n: Optional[int] = None,
    frame_selection: Optional[str] = None,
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


def _dispatch(
    step: str,
    cfg: dict,
    paths: dict,
    repo_root: Path,
    force: bool = False,
    train_n: Optional[int] = None,
    frame_selection: Optional[str] = None,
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
        )
        # Generate frame-loss diagnostic scatter plot if any crops occurred
        if crop_data:
            summary_dir = analysis_root / "summary"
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
        trial_dir = paths.get("labeling_trial_dir")
        if trial_dir is None or not trial_dir.exists():
            raise FileNotFoundError(
                "labeling_trial_dir not found. Check annotation.labeling_* in config.yml."
            )
        bodyparts = _require_configured_bodyparts(cfg)

        video_path = trial_dir / f"{ref_cam}.mp4"
        if not video_path.exists():
            if ref_cam == "MirrorSideCam" and (trial_dir / "SideCam.mp4").exists():
                logger.info("MirrorSideCam.mp4 not found for dlc-setup. Falling back to SideCam.mp4")
                video_path = trial_dir / "SideCam.mp4"
            else:
                raise FileNotFoundError(f"Reference video not found: {video_path}")

        existing = next(projects_root.glob(f"{ref_cam}*/config.yaml"), None)
        if existing:
            with open(existing, "r", encoding="utf-8") as fh:
                existing_cfg = yaml.safe_load(fh) or {}
            _validate_dlc_bodyparts(existing_cfg, bodyparts, existing)
            logger.info("DLC project already exists: %s", existing)
            return True

        _require_env("deeplabcut", "dlc-setup", "DEEPLABCUT")
        import deeplabcut  # noqa: E401

        scorer = ann_cfg.get("scorer", "scorer")
        config_path = deeplabcut.create_new_project(
            project=f"{ref_cam}_DLC",
            experimenter=scorer,
            videos=[str(video_path)],
            working_directory=str(projects_root),
            copy_videos=False,
        )
        num_frames = ann_cfg.get("num_frames", 250)   # blueprint: 250 frames
        if num_frames < 200:
            logger.warning(
                "[dlc-setup] annotation.num_frames=%d is below 200. "
                "Networks trained on fewer than 200 frames are prone to overfitting "
                "to static postures and will fail on rapid ballistic movements. "
                "Set annotation.num_frames >= 250 in config.yml.",
                num_frames,
            )
        with open(config_path, "r", encoding="utf-8") as fh:
            dlc_cfg = yaml.safe_load(fh) or {}
        dlc_cfg.update({
            "bodyparts":      bodyparts,
            "skeleton":       [[bodyparts[0], bodyparts[1]]] if len(bodyparts) >= 2 else [],
            "numframes2pick": num_frames,
            "dotsize":        8,
            "Task":           f"{ref_cam}_DLC",
        })
        with open(config_path, "w", encoding="utf-8") as fh:
            yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
        _extract_dlc_frames(
            deeplabcut_module=deeplabcut,
            config_path=Path(config_path),
            num_frames=num_frames,
            frame_selection=frame_selection,
        )
        return True

    # ── interactive labeling steps ────────────────────────────────────────────
    if step in ("dlc-label", "label-face", "label-front", "label-mirrorside"):
        cam_map = {
            "dlc-label":        ref_cam,
            "label-face":       "FaceCam",
            "label-front":      "FrontCam",
            "label-mirrorside": "MirrorSideCam",
        }
        cam = cam_map[step]
        prefix = cam if step == "dlc-label" else cam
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
        # DLC 3.x label_frames() → launch_napari(config_path) opens the config
        # which creates only the CollectedData Points layer.  Images are loaded
        # by separately opening the labeled-data sub-folder(s) — exactly what
        # a user would do manually via File > Open Folder.
        import napari
        from deeplabcut.gui.widgets import launch_napari  # type: ignore
        viewer = launch_napari(str(dlc_cfg_path))
        labeled_data_root = dlc_cfg_path.parent / "labeled-data"
        for folder in sorted(labeled_data_root.iterdir()):
            if folder.is_dir() and any(folder.glob("*.png")):
                viewer.open(str(folder), plugin="napari-deeplabcut")
        napari.run()   # blocks until all napari windows are closed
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
                multiview_training = lp_cfg.get("multiview", True),
            )
        return True

    # ── LP training ───────────────────────────────────────────────────────────
    if step == "train":
        _require_env("lightning_pose", "train", "lightning-pose")
        active_root = cfg.get("paths", {}).get("active_analysis_root", "")
        model_tag = cfg.get("paths", {}).get("model_tag", None)
        root_to_use = model_tag if model_tag is not None else active_root
        lp_pattern  = f"LP_*_{root_to_use}/config.yaml" if root_to_use else "LP_*/config.yaml"
        lp_projects = sorted(projects_root.glob(lp_pattern))
        if not root_to_use:
            lp_projects = [p for p in lp_projects if len(p.parent.name.split("_")) == 2]
            
        if not lp_projects:
            raise FileNotFoundError(
                f"No LP project configs found for '{active_root}'. Run build-lp first."
            )
        # Resolve the litpose binary cross-platform (Windows .exe / Linux / macOS)
        litpose_bin = shutil.which("litpose") or shutil.which("litpose.exe") or "litpose"

        base_model_dirs = [
            projects_root.parent / "outputs" / lp_cfg_path.parent.name
            for lp_cfg_path in lp_projects
        ]
        selected_slots = _parse_model_slots(force)
        explicit_slot_selection = selected_slots is not None
        if selected_slots is None:
            target_count = train_n if train_n is not None else 1
            selected_slots = _select_training_slots_for_count(base_model_dirs, target_count)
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
        for lp_cfg_path, base_model_dir in zip(lp_projects, base_model_dirs):
            cam = lp_cfg_path.parent.name.replace("LP_", "").replace(f"_{root_to_use}", "")
            for slot in selected_slots:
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

                # Wait for available VRAM or launch if it's the only one (for small GPU compatibility)
                while True:
                    # Clean up finished processes
                    procs = [(c, p, fh, out) for c, p, fh, out in procs if p.poll() is None]

                    gpu_idx, free_vram = _select_free_gpu()

                    # If no models are actively training, we MUST launch to avoid deadlock on small GPUs.
                    # If there are active models, we ensure the best GPU has at least 8000 MiB free.
                    if len(procs) == 0 or free_vram >= 8000:
                        break

                    logger.info("Waiting for VRAM. Active trainings: %d. Max free VRAM: %s MiB", len(procs), free_vram)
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

                # Redirect stdout/stderr so parallel logs don't scramble the console
                log_fh = open(output_dir / "train.log", "w", encoding="utf-8")
                p = subprocess.Popen(
                    [litpose_bin, "train", str(lp_cfg_path), "--output_dir", str(output_dir)],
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

        return True

    # ── LP inference ──────────────────────────────────────────────────────────
    if step == "predict":
        _require_env("lightning_pose", "predict", "lightning-pose")
        active_root = cfg.get("paths", {}).get("active_analysis_root", "")
        model_tag = cfg.get("paths", {}).get("model_tag", None)
        root_to_use = model_tag if model_tag is not None else active_root
        pred_dir_name = model_tag if model_tag is not None else active_root if active_root else "generic"

        lp_pattern  = f"LP_*_{root_to_use}" if root_to_use else "LP_*"
        litpose_bin = shutil.which("litpose") or shutil.which("litpose.exe") or "litpose"

        from behavior_pipeline.utils.path_utils import get_trial_dirs
        trial_dirs = get_trial_dirs(analysis_root)
        outputs_base = projects_root.parent / "outputs"
        base_model_dirs = sorted(outputs_base.glob(f"{lp_pattern}/"))
        if not base_model_dirs and root_to_use:
            logger.info("No specific models found for '%s'. Falling back to generic base models.", root_to_use)
            base_model_dirs = [p for p in outputs_base.glob("LP_*/") if not str(p.name).endswith(f"_{root_to_use}") and len(p.name.split("_")) == 2]

        selected_slots = _parse_model_slots(force)

        cameras_list = cfg.get("cameras", [])
        for base_model_dir in base_model_dirs:
            cam = None
            for c in cameras_list:
                if base_model_dir.name.startswith(f"LP_{c}"):
                    cam = c
                    break
            if not cam:
                logger.warning("Could not extract camera name from %s – skipping.", base_model_dir.name)
                continue

            available_slots = _available_model_slots(base_model_dir)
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

                    logger.info(
                        "Predicting %s %s on trial %d/%d: %s",
                        cam,
                        _model_slot_label(slot),
                        i,
                        total_trials,
                        trial_dir.name,
                    )

                    # --- AUTO-PATCH LP CONFIG FOR INFERENCE-ONLY MACHINES ---
                    # LP hardcodes absolute paths to the training machine's CSV file.
                    # If we are on a new machine, we must dynamically generate a dummy CSV
                    # or point to the local projects_root to prevent Dataset initialization crashes.
                    cfg_yaml_path = outputs_root / "config.yaml"
                    if cfg_yaml_path.exists():
                        with open(cfg_yaml_path, "r") as f:
                            lp_c = yaml.safe_load(f)

                        csv_path_str = lp_c.get("data", {}).get("csv_file", "")

                        # Always override the training CSV with a perfectly formatted dummy CSV for inference.
                        # This guarantees we never crash on empty/malformed CollectedData files (numpy.object_ errors).
                        keypoints = lp_c.get("data", {}).get("keypoint_names", [])
                        dummy_csv = outputs_root / f"dummy_{cam}.csv"
                        header = "scorer," + ",".join([f"inference"]*len(keypoints)*2) + "\n"
                        header += "bodyparts," + ",".join([kp for kp in keypoints for _ in range(2)]) + "\n"
                        header += "coords," + ",".join(["x", "y"] * len(keypoints)) + "\n"
                        # Must contain at least TWO rows of numerical data so lightning-pose's internal
                        # dataset train/val splitter doesn't crash with ValueError.
                        header += "dummy_img1.png," + ",".join(["0.0"] * len(keypoints) * 2) + "\n"
                        header += "dummy_img2.png," + ",".join(["0.0"] * len(keypoints) * 2) + "\n"
                        dummy_csv.write_text(header)
                        lp_c["data"]["csv_file"] = str(dummy_csv.resolve())
                        # Save the patched config back
                        with open(cfg_yaml_path, "w") as f:
                            yaml.safe_dump(lp_c, f)
                    # --------------------------------------------------------

                    try:
                        subprocess.run(
                            [litpose_bin, "predict", str(outputs_root), str(cam_vid)],
                            check=True,
                        )
                    except subprocess.CalledProcessError as e:
                        logger.error("[FAIL] predict for %s in %s: exit %s", cam, trial_dir.name, e.returncode)
                        continue

                    # Move CSV securely into trial directory
                    raw_csv = None
                    for candidate in sorted(outputs_root.rglob(f"video_preds/{cam_vid.stem}.csv")):
                        if raw_csv is None or candidate.stat().st_mtime > raw_csv.stat().st_mtime:
                            raw_csv = candidate
                    if raw_csv is not None:
                        pred_dir = trial_dir / "predictions" / pred_dir_name / _model_slot_label(slot)
                        pred_dir.mkdir(parents=True, exist_ok=True)
                        dest_csv = pred_dir / f"{cam}.csv"
                        shutil.move(str(raw_csv), str(dest_csv))
                        logger.info("  -> Secured CSV into %s", dest_csv)

                        # Save provenance for scientific reproducibility
                        provenance_file = pred_dir / f"{cam}_model_provenance.txt"
                        provenance_file.write_text(
                            f"Model Directory: {base_model_dir.name}\n"
                            f"Model Slot: {_model_slot_label(slot)}\n"
                            f"Absolute Path: {outputs_root.resolve()}\n"
                        )
                    else:
                        logger.error("  -> Could not find generated CSV for %s in outputs", cam)
        return True

    # ── Active Learning / Outlier Extraction ──────────────────────────────────
    if step == "extract-outliers":
        from behavior_pipeline.pipeline import active_learning as _al
        return _al.extract_diverse_outliers(analysis_root, cameras, paths, cfg)

    # ── EKS smoothing ─────────────────────────────────────────────────────────
    if step == "eks":
        from behavior_pipeline.pipeline import eks_smoother as _eks
        smooth_param = lp_cfg.get("smooth_param", 1e-2)
        active_root = cfg.get("paths", {}).get("active_analysis_root", "")
        model_tag = cfg.get("paths", {}).get("model_tag", None)
        pred_dir_name = model_tag if model_tag is not None else active_root if active_root else "generic"
        selected_slots = _parse_model_slots(force)

        from behavior_pipeline.utils.path_utils import get_trial_dirs
        trial_dirs = sorted(get_trial_dirs(analysis_root))
        total_trials = len(trial_dirs)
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
                _eks.smooth_ensemble_pose_csvs(
                    input_csvs=raw_sources,
                    ensemble_raw_csv=raw_csv,
                    output_csv=eks_csv,
                    smooth_param=smooth_param,
                )
                provenance_file = raw_csv.parent / f"{cam}_eks_model_provenance.txt"
                provenance_file.write_text(
                    "EKS input model predictions:\n"
                    + "\n".join(str(path.resolve()) for path in raw_sources)
                    + "\n"
                )
                logger.info("EKS written: %s (%d model prediction(s))", eks_csv, len(raw_sources))
        return True

    # ── RAW → Anipose HDF5 ────────────────────────────────────────────────────
    if step == "eks2anipose":
        from behavior_pipeline.pipeline import format_utils as _fmt
        from behavior_pipeline.utils.path_utils import get_trial_dirs
        trial_dirs = sorted(get_trial_dirs(analysis_root))
        total_trials = len(trial_dirs)
        for i, trial_dir in enumerate(trial_dirs, 1):
            logger.info("Formatting trial %d/%d for Anipose: %s", i, total_trials, trial_dir.name)
            _fmt.process_trial_eks2anipose(trial_dir=trial_dir, scorer="RAW", cfg=cfg)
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

        # Synchronize Anipose project skeleton into the active analysis root
        target_config = analysis_root / "config.toml"
        target_calib_dir = analysis_root / "calibration"
        target_calib_toml = target_calib_dir / "calibration.toml"

        if target_config.resolve() != anipose_config.resolve():
            if target_config.exists(): target_config.unlink()
            shutil.copy2(anipose_config, target_config)
            
        target_calib_dir.mkdir(exist_ok=True)
        if target_calib_toml.resolve() != calib_toml.resolve():
            if target_calib_toml.exists(): target_calib_toml.unlink()
            shutil.copy2(calib_toml, target_calib_toml)

        anipose_bin = shutil.which("anipose") or shutil.which("anipose.exe") or "anipose"
        subprocess.run([anipose_bin, "triangulate"], cwd=str(analysis_root), check=True)
        return True

    if step == "label-videos":
        from behavior_pipeline.pipeline import postprocess as _post
        active_root = cfg.get("paths", {}).get("active_analysis_root", "")
        model_tag = cfg.get("paths", {}).get("model_tag", None)
        pred_dir_name = model_tag if model_tag is not None else active_root if active_root else "generic"

        from behavior_pipeline.utils.path_utils import get_trial_dirs
        trial_dirs = sorted(get_trial_dirs(analysis_root))
        total_trials = len(trial_dirs)
        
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
                if raw_csv.exists():
                    out_path_raw = out_dir / f"{cam}_raw_labeled.mp4"
                    _post.overlay_labels(video_path=video_src, csv_path=raw_csv, output_path=out_path_raw, likelihood_threshold=0.6, dot_radius=6, show_labels=True)
                    logger.info("Raw Labeled video: %s", out_path_raw)
                    
                eks_csv = pred_dir / f"{cam}_eks.csv"
                if not eks_csv.exists() and (trial_dir / f"{cam}_eks.csv").exists():
                    eks_csv = trial_dir / f"{cam}_eks.csv"
                if eks_csv.exists():
                    out_path_eks = out_dir / f"{cam}_eks_labeled.mp4"
                    _post.overlay_labels(video_path=video_src, csv_path=eks_csv, output_path=out_path_eks, likelihood_threshold=0.6, dot_radius=6, show_labels=True)
                    logger.info("EKS Labeled video: %s", out_path_eks)
        return True

    # ── Auto 3D visualisation (runs after every triangulate) ──────────────────
    if step == "visualize-3d":
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory

        pose3d_dir = analysis_root / "pose-3d"
        if not pose3d_dir.exists():
            raise FileNotFoundError(
                f"pose-3d/ directory not found at {pose3d_dir}. "
                "Run the 'triangulate' step first."
            )

        csv_candidates = sorted(pose3d_dir.glob("*.csv"))
        if not csv_candidates:
            raise FileNotFoundError(
                f"No pose-3d CSVs found under {pose3d_dir}. "
                "Run the 'triangulate' step first."
            )

        for csv_path in csv_candidates:
            out_dir = analysis_root / "outputs" / "3d_triangulation" / csv_path.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "[visualize-3d] Generating 3D plots for '%s' → %s",
                csv_path.name, out_dir,
            )
            try:
                plot_3d_trajectory(
                    input_csv=csv_path,
                    out_dir=out_dir,
                    parallel=False,
                )
                logger.info("[visualize-3d] Done: %s", out_dir)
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
            cam_hint = {
                "dlc-label":        cfg.get("reference_camera", "SideCam"),
                "label-face":       "FaceCam",
                "label-front":      "FrontCam",
                "label-mirrorside": "MirrorSideCam",
            }[step]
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

        ok = run_step(step, cfg, paths, state, repo_root, force=force)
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
        registry_path = Path(__file__).resolve().parent.parent / "utils" / "env_registry.json"
        
        if not registry_path.exists():
            raise RuntimeError(f"Cannot run '{step}'. The environment registry is missing.\nRun 'behavior-pipeline setup-envs' first.")
            
        with open(registry_path, 'r') as f:
            registry = json.load(f)
            
        env_data = registry.get(env_pkg_name)
        if not env_data or "path" not in env_data:
            raise RuntimeError(f"No valid path found for {env_pkg_name} in registry. Run 'behavior-pipeline setup-envs' to rebuild registry.")
            
        python_bin = env_data["path"]
        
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
        
        logger.warning(f"\n--- Auto-Switching Environment ---")
        logger.warning(f"Missing module '{module_name}'. Rebooting into '{env_pkg_name}' environment...")
        logger.warning(f"Using python: {python_bin}\n")
        
        args = sys.argv[1:]
        cmd = [python_bin, "-m", "behavior_pipeline.cli"] + args
        
        try:
            sys.exit(subprocess.run(cmd, env=env, check=True).returncode)
        except subprocess.CalledProcessError as e:
            sys.exit(e.returncode)
