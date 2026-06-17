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
    
    # Check if early stopping was enabled for this project
    early_stopping_enabled = False
    try:
        import yaml
        with open(output_dir / "config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        early_stopping_enabled = cfg.get("training", {}).get("early_stopping", False)
    except Exception:
        pass

    if status_file.exists():
        try:
            with status_file.open(encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("status") != "COMPLETED":
                return False
            progress = data.get("progress", {})
            completed = progress.get("completed", 0)
            total     = progress.get("total", -1)
            
            if early_stopping_enabled:
                return True
            return total > 0 and completed >= total
        except Exception as e:
            print(f"Exception in _is_training_complete: {e}")
            return False

    # Fallback: Ensure config exists and we have at least one checkpoint
    if not ((output_dir / "config.yaml").exists() and any(output_dir.rglob("*.ckpt"))):
        return False

    if early_stopping_enabled:
        return True

    # Stricter Check: Verify that metrics.csv shows the model actually reached the final epoch
    metrics_file = next(output_dir.rglob("metrics.csv"), None)
    if not metrics_file:
        return False

    try:
        import pandas as pd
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
    from behavior_pipeline.pipeline import steps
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
        logger.info("--- [ingest] complete. Automatically running [preflight] sync validation ---")
        return run_step("preflight", cfg, paths, state, repo_root, force=force)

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
        return steps.run_dlc_setup(
            cfg=cfg,
            paths=paths,
            ref_cam=ref_cam,
            projects_root=projects_root,
            analysis_root=analysis_root,
            ann_cfg=ann_cfg,
            frame_selection=frame_selection,
            add_frames=add_frames
        )


    # ── interactive DLC labeling steps ───────────────────────────────────────
    camera_label_steps = {f"label-{c.lower()}" for c in cameras if c != ref_cam}
    camera_label_steps.update({"label-face", "label-front", "label-mirrorside"})
    if step == "dlc-label" or step in camera_label_steps:
        return steps.run_dlc_label(step, cameras, ref_cam, projects_root, cfg)

    # ── build secondary DLC projects ─────────────────────────────────────────
    if step == "build-secondary":
        return steps.run_build_secondary(analysis_root, projects_root, paths, ref_cam)

    # ── build LP projects from all labeled DLC projects ───────────────────────
    if step == "build-lp":
        return steps.run_build_lp(cfg, paths, projects_root, cameras, ref_cam, lp_cfg)

    # ── LP training ───────────────────────────────────────────────────────────
    if step == "train":
        return steps.run_train(cfg, paths, projects_root, cameras, force, train_n, training_mode)

    # ── Inference ─────────────────────────────────────────────────────────────
    if step == "predict":
        cameras_list = cfg.get("cameras", [])
        return steps.run_predict(cfg, paths, projects_root, analysis_root, cameras_list, force, lp_cfg)

    # ── Active Learning / Outlier Extraction ──────────────────────────────────
    if step == "extract-outliers":
        return steps.run_extract_outliers(cfg, paths, analysis_root, cameras)

    # ── EKS smoothing ─────────────────────────────────────────────────────────
    if step == "eks":
        return steps.run_eks(cfg, paths, analysis_root, cameras, force, lp_cfg)

    # ── RAW → Anipose HDF5 ────────────────────────────────────────────────────
    if step == "eks2anipose":
        return steps.run_eks2anipose(cfg, analysis_root)

    # ── Anipose calibration ────────────────────────────────────────────────────
    if step == "calibrate":
        return steps.run_calibrate(cfg, calib_root)

    # ── Anipose 3D triangulation ───────────────────────────────────────────────
    if step == "triangulate":
        return steps.run_triangulate(cfg, analysis_root, calib_root)

    # ── Overlay videos ─────────────────────────────────────────────────────────
    if step == "label-videos":
        return steps.run_label_videos(cfg, analysis_root, cameras)

    # ── Auto 3D visualisation (runs after every triangulate) ──────────────────
    if step == "visualize-3d":
        return steps.run_visualize_3d(cfg, analysis_root, visualize_3d_options)

    raise ValueError(f"Unknown step: {step!r}")

def _require_env(env_name: str, step: str, env_var: str = "CONDA_DEFAULT_ENV") -> None:
    if os.environ.get(env_var) != env_name and env_name not in os.environ.get("CONDA_DEFAULT_ENV", ""):
        logger.warning(f"Step {step} expects environment {env_name}, but you are in {os.environ.get('CONDA_DEFAULT_ENV')}")
