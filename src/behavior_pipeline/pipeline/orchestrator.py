"""
pipeline/orchestrator.py
========================
Config-driven phase runner with a JSON state manifest.

Responsibilities
----------------
- Load config.yml and resolve all absolute paths from it.
- Maintain  pipeline_state.json  (in the repo root) as the single source of
  truth about which steps have been completed.
- Expose ``run_phase(phase)`` and ``run_step(step)`` so that run_pipeline.py
  can call them from its ``--phase`` / ``--step`` subcommands.
- Never re-run a step whose sentinel output already exists (unless ``--force``).

State file format (pipeline_state.json)
----------------------------------------
{
  "version": 1,
  "steps": {
    "ingest":         {"status": "done",    "ts": "2026-05-08T10:01:23"},
    "preflight":      {"status": "done",    "ts": "2026-05-08T10:05:11"},
    "dlc-setup":      {"status": "done",    "ts": "..."},
    "dlc-label":      {"status": "pending", "ts": null},
    ...
  }
}

Status values: "pending" | "done" | "failed"

Phase definitions
-----------------
  local    ingest → preflight → dlc-setup → (interactive) dlc-label →
           build-secondary → (interactive) label-face → label-front →
           label-mirrorside → build-lp
           Ends here.  Transfer projects/ + config.yml to HPC; edit paths_root
           values in the HPC copy of config.yml then run --phase hpc.

  hpc      train → predict → eks → eks2anipose
           Ends here.  Copy outputs back.

  3d       calibrate → triangulate
           Depends on HPC outputs being present locally.
"""
from __future__ import annotations

import json
import os
import logging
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

# Ordered step names in each phase.
PHASE_STEPS: Dict[str, List[str]] = {
    "local": [
        "ingest",
        "preflight",
        "dlc-setup",
        "dlc-label",          # interactive — pauses for user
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
INTERACTIVE_STEPS = {"dlc-label", "label-face", "label-front", "label-mirrorside"}

ALL_STEPS: List[str] = [s for steps in PHASE_STEPS.values() for s in steps]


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
    p = cfg.get("paths", {})
    raw_root         = Path(p.get("raw_root",         ".")).resolve()
    projects_root    = Path(p.get("projects_root",    ".")).resolve()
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

    labeling_trial_dir = analysis_root / date / exp / trial if all([date, exp, trial]) else None

    return {
        "raw_root":          raw_root,
        "analysis_root":     analysis_root,
        "projects_root":     projects_root,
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
        "ingest":          analysis / "conversion_ledger.csv",
        "preflight":       None,          # no output file; re-run is cheap
        "dlc-setup":       next(projects.glob(f"{ref_cam}*/config.yaml"), None)
                           if projects.exists() else None,
        "dlc-label":       None,          # interactive; state file governs
        "build-secondary": None,          # presence of secondary projects
        "label-face":           None,
        "label-front":          None,
        "label-mirrorside":     None,
        "build-lp":             None,
        "train":           None,
        "predict":         None,
        "eks":             None,
        "eks2anipose":     None,
        "calibrate":       paths["calibration_root"] / "calibration.toml",
        "triangulate":     None,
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


def run_step(
    step: str,
    cfg: dict,
    paths: dict,
    state: dict,
    repo_root: Path,
    force: bool = False,
) -> bool:
    """
    Execute a single pipeline step.  Returns True on success.

    Interactive steps (dlc-label, label-face, label-front, label-mirrorside) open the DLC GUI
    and block until the user closes it; they must be called from inside the
    DEEPLABCUT conda env.

    Non-interactive steps import the relevant pipeline module directly and
    call its public API.
    """
    if not force and step_done(state, step):
        logger.info("[SKIP] %s — already done (use --force to re-run)", step)
        return True

    if not force and _sentinel_exists(step, paths, cfg):
        logger.info("[SKIP] %s — output already exists; marking done", step)
        mark_step(state, step, "done")
        return True

    logger.info("=" * 72)
    logger.info("  STEP: %s", step)
    logger.info("=" * 72)

    try:
        success = _dispatch(step, cfg, paths, repo_root)
    except SystemExit as se:
        # Interactive steps call sys.exit(0) after the GUI closes cleanly.
        # Catch it here so we can mark the step done before the process exits.
        if se.code == 0:
            mark_step(state, step, "done")
            save_state(state, repo_root)
            logger.info("[DONE] %s — marked complete.", step)
        sys.exit(se.code)
    except Exception as exc:
        logger.error("[FAIL] %s: %s", step, exc)
        mark_step(state, step, "failed")
        save_state(state, repo_root)
        return False

    if success:
        mark_step(state, step, "done")
    else:
        mark_step(state, step, "failed")
    save_state(state, repo_root)
    return success


def _dispatch(step: str, cfg: dict, paths: dict, repo_root: Path) -> bool:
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
        from pipeline import batch_convert as _bc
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
            summary_dir = repo_root / "outputs" / "summary"
            summary_dir.mkdir(parents=True, exist_ok=True)
            plot_crop_statistics(crop_data, summary_dir)
            logger.info("Frame-loss scatter plot saved to %s", summary_dir)
        return True

    # ── preflight ─────────────────────────────────────────────────────────────
    if step == "preflight":
        from pipeline import preflight as _pf
        errors = []
        for trial_dir in sorted(analysis_root.rglob("*-*-*")):  # HH-MM-SS dirs
            if not trial_dir.is_dir():
                continue
            tsvs = list(trial_dir.glob("*-relative times.txt"))
            if not tsvs:
                continue
            try:
                _pf.verify_trial_sync(trial_dir=trial_dir, config_path=repo_root / "config.yml")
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
        _require_env("deeplabcut", "dlc-setup", "DEEPLABCUT")
        import deeplabcut, yaml as _yaml  # noqa: E401

        video_path = trial_dir / f"{ref_cam}.mp4"
        if not video_path.exists():
            if ref_cam == "MirrorSideCam" and (trial_dir / "SideCam.mp4").exists():
                logger.info("MirrorSideCam.mp4 not found for dlc-setup. Falling back to SideCam.mp4")
                video_path = trial_dir / "SideCam.mp4"
            else:
                raise FileNotFoundError(f"Reference video not found: {video_path}")

        existing = next(projects_root.glob(f"{ref_cam}*/config.yaml"), None)
        if existing:
            logger.info("DLC project already exists: %s", existing)
            return True

        scorer = ann_cfg.get("scorer", "scorer")
        config_path = deeplabcut.create_new_project(
            project=f"{ref_cam}_DLC",
            experimenter=scorer,
            videos=[str(video_path)],
            working_directory=str(projects_root),
            copy_videos=False,
        )
        bodyparts  = ann_cfg.get("bodyparts", [])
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
            dlc_cfg = _yaml.safe_load(fh)
        dlc_cfg.update({
            "bodyparts":      bodyparts,
            "skeleton":       [[bodyparts[0], bodyparts[1]]] if len(bodyparts) >= 2 else [],
            "numframes2pick": num_frames,
            "dotsize":        8,
            "Task":           f"{ref_cam}_DLC",
        })
        with open(config_path, "w", encoding="utf-8") as fh:
            _yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
        deeplabcut.extract_frames(str(config_path), mode="automatic", algo="uniform", userfeedback=False)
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
        _require_env("deeplabcut", step, "DEEPLABCUT")
        import deeplabcut

        prefix = cam if step == "dlc-label" else cam
        dlc_cfg_path = next(projects_root.glob(f"{prefix}*/config.yaml"), None)
        if dlc_cfg_path is None:
            raise FileNotFoundError(
                f"DLC project for {cam} not found under {projects_root}. "
                "Run dlc-setup / build-secondary first."
            )
        logger.info("Opening DLC labeling GUI for %s. Save and CLOSE when done.", cam)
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
        from pipeline import dlc_builder as _dlc
        _dlc.auto_build_dlc(
            analysis_root = projects_root,
            config_path   = repo_root / "config.yml",
            ref_camera    = ref_cam,
        )
        return True

    # ── build LP projects from all labeled DLC projects ───────────────────────
    if step == "build-lp":
        from pipeline import lp_builder as _lp
        trial_dir  = paths.get("labeling_trial_dir")
        active_root = cfg.get("paths", {}).get("active_analysis_root", "default")
        for cam in cameras:
            dlc_cfg_path = next(projects_root.glob(f"{cam}*/config.yaml"), None)
            if dlc_cfg_path is None:
                logger.warning("No DLC project for %s – skipping.", cam)
                continue
            labeled_csvs = list((dlc_cfg_path.parent / "labeled-data").rglob("CollectedData_*.csv"))
            if not labeled_csvs:
                logger.warning("No labeled data for %s – skipping.", cam)
                continue
            # Include analysis root in the LP project name so each quality
            # set gets its own directory (LP_FaceCam_cfr_15_GOP_30, etc.)
            lp_out = projects_root / f"LP_{cam}_{active_root}"
            logger.info("Building LP project for %s → %s", cam, lp_out)
            _lp.build_lp_from_dlc(
                dlc_config    = dlc_cfg_path,
                output_lp_dir = lp_out,
                video_dir     = trial_dir,
                max_epochs    = lp_cfg.get("max_epochs",   750),
                backbone      = lp_cfg.get("backbone",     "resnet50_animal_ap10k"),
                image_resize  = (lp_cfg.get("image_height", 256), lp_cfg.get("image_width", 256)),
                train_prob    = lp_cfg.get("train_prob",   0.8),
            )
        return True

    # ── LP training ───────────────────────────────────────────────────────────
    if step == "train":
        _require_env("lightning_pose", "train", "lp")
        active_root = cfg.get("paths", {}).get("active_analysis_root", "")
        lp_pattern  = f"LP_*_{active_root}/config.yaml" if active_root else "LP_*/config.yaml"
        lp_projects = sorted(projects_root.glob(lp_pattern))
        if not lp_projects:
            raise FileNotFoundError(
                f"No LP project configs found for '{active_root}'. Run build-lp first."
            )
        # Resolve the litpose binary cross-platform (Windows .exe / Linux / macOS)
        litpose_bin = shutil.which("litpose") or shutil.which("litpose.exe") or "litpose"
        
        import time
        procs = []
        for lp_cfg_path in lp_projects:
            cam = lp_cfg_path.parent.name.replace("LP_", "").replace(f"_{active_root}", "")
            output_dir = lp_cfg_path.parent / "outputs"
            output_dir.mkdir(exist_ok=True)

            # ── Skip cameras whose training already completed ──────────────────
            # litpose writes outputs/train_status.json with {"status": "COMPLETED",
            # "progress": {"completed": N, "total": N}} when training finishes.
            # We read this to avoid retraining models that already ran to completion.
            if _is_training_complete(output_dir):
                logger.info(
                    "[SKIP] train | camera: %s | train_status.json shows COMPLETED "
                    "(all epochs done). Delete outputs/train_status.json to force retrain.",
                    cam,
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
            logger.info("  Training LP  |  camera: %s  |  GPU: %s (Free VRAM: %s MiB)", cam, gpu_idx, free_vram)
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
        _require_env("lightning_pose", "predict", "lp")
        active_root = cfg.get("paths", {}).get("active_analysis_root", "")
        lp_pattern  = f"LP_*_{active_root}" if active_root else "LP_*"
        litpose_bin = shutil.which("litpose") or shutil.which("litpose.exe") or "litpose"
        
        trial_dirs = set()
        for mp4_file in analysis_root.rglob("*.mp4"):
            trial_dirs.add(mp4_file.parent)
            
        for lp_project in sorted(projects_root.glob(f"{lp_pattern}/")):
            cam = lp_project.name.replace("LP_", "").replace(f"_{active_root}", "")
            outputs_root = lp_project / "outputs"
            if not outputs_root.exists():
                logger.warning("No outputs/ dir for %s – skipping.", cam)
                continue
            ckpt_files = sorted(outputs_root.rglob("*.ckpt"))
            if not ckpt_files:
                logger.warning("No trained checkpoint for %s – skipping.", cam)
                continue
            if not (outputs_root / "config.yaml").exists():
                logger.warning("No config.yaml in outputs/ for %s – skipping.", cam)
                continue

            for trial_dir in sorted(trial_dirs):
                cam_vid = trial_dir / f"{cam}.mp4"
                if not cam_vid.exists():
                    if cam == "MirrorSideCam" and (trial_dir / "SideCam.mp4").exists():
                        logger.info("MirrorSideCam.mp4 not found for prediction. Falling back to SideCam.mp4")
                        cam_vid = trial_dir / "SideCam.mp4"
                    else:
                        continue
                    
                logger.info("Predicting %s on trial: %s", cam, trial_dir.name)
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
                for candidate in sorted(outputs_root.rglob(f"video_preds/{cam}.csv")):
                    if raw_csv is None or candidate.stat().st_mtime > raw_csv.stat().st_mtime:
                        raw_csv = candidate
                if raw_csv is not None:
                    dest_csv = trial_dir / f"{cam}.csv"
                    shutil.move(str(raw_csv), str(dest_csv))
                    logger.info("  -> Secured CSV into %s", dest_csv)
                else:
                    logger.error("  -> Could not find generated CSV for %s in outputs", cam)
        return True

    # ── Active Learning / Outlier Extraction ──────────────────────────────────
    if step == "extract-outliers":
        threshold = cfg.get("outlier_threshold", 0.6)
        max_frames = cfg.get("outlier_max_frames", 100)
        import pandas as pd
        import numpy as np
        import cv2
        
        trial_dirs = set(mp4_file.parent for mp4_file in analysis_root.rglob("*.mp4"))
        
        for trial_dir in sorted(trial_dirs):
            logger.info("Extracting outliers from %s", trial_dir)
            bad_frames = set()
            
            # Find low likelihood frames
            for cam in cameras:
                csv_path = trial_dir / f"{cam}.csv"
                if not csv_path.exists():
                    continue
                df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
                if "likelihood" not in df.columns.get_level_values(2):
                    continue
                likelihoods = df.xs("likelihood", level=2, axis=1)
                mask = (likelihoods < threshold).any(axis=1)
                bad_idx = df.index[mask].tolist()
                bad_frames.update(bad_idx)
            
            bad_frames = sorted(list(bad_frames))
            if not bad_frames:
                logger.info("  No outliers found (likelihood < %s)", threshold)
                continue
                
            logger.info("  Found %d total bad frames. Sampling %d max.", len(bad_frames), max_frames)
            
            # Diversity sampling using reference camera coordinates
            ref_csv = trial_dir / f"{cfg.get('reference_camera', cameras[0])}.csv"
            if ref_csv.exists() and len(bad_frames) > max_frames:
                df = pd.read_csv(ref_csv, header=[0, 1, 2], index_col=0)
                X = df.loc[bad_frames].xs("x", level=2, axis=1).values
                Y = df.loc[bad_frames].xs("y", level=2, axis=1).values
                coords = np.hstack([X, Y])
                coords = np.nan_to_num(coords)
                
                try:
                    from sklearn.cluster import KMeans
                    kmeans = KMeans(n_clusters=max_frames, random_state=42, n_init=10)
                    kmeans.fit(coords)
                    selected_frames = []
                    for center in kmeans.cluster_centers_:
                        dists = np.linalg.norm(coords - center, axis=1)
                        idx = np.argmin(dists)
                        selected_frames.append(bad_frames[idx])
                    selected_frames = sorted(list(set(selected_frames)))
                except ImportError:
                    logger.warning("scikit-learn not found. Falling back to uniform temporal sampling.")
                    idx = np.linspace(0, len(bad_frames)-1, max_frames).astype(int)
                    selected_frames = [bad_frames[i] for i in idx]
            else:
                selected_frames = bad_frames[:max_frames]
                
            # Extract these frames from all cameras
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for cam in cameras:
                vid_path = trial_dir / f"{cam}.mp4"
                if not vid_path.exists():
                    if cam == "MirrorSideCam" and (trial_dir / "SideCam.mp4").exists():
                        vid_path = trial_dir / "SideCam.mp4" # fallback
                    else:
                        continue
                
                out_dir = paths["projects_root"] / f"{cam}_DLC" / "labeled-data" / f"outliers_{timestamp}"
                out_dir.mkdir(parents=True, exist_ok=True)
                
                cap = cv2.VideoCapture(str(vid_path))
                extracted = 0
                for fidx in selected_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                    ret, frame = cap.read()
                    if ret:
                        cv2.imwrite(str(out_dir / f"img{fidx:05d}.png"), frame)
                        extracted += 1
                cap.release()
                logger.info("  Extracted %d frames for %s into %s", extracted, cam, out_dir.name)
                
        logger.warning("\n==================================================================")
        logger.warning("OUTLIER EXTRACTION COMPLETE!")
        logger.warning("You must now open DeepLabCut GUI and label these new frames.")
        logger.warning("Run: behavior-pipeline step dlc-label (and label-face, etc.)")
        logger.warning("NOTE: Your old labels are perfectly safe! DLC will just add these new folders to the GUI.")
        logger.warning("==================================================================\n")
        return True

    # ── EKS smoothing ─────────────────────────────────────────────────────────
    if step == "eks":
        from pipeline import eks_smoother as _eks
        smooth_param = lp_cfg.get("smooth_param", 1e-2)
        trial_dirs = set()
        for mp4_file in analysis_root.rglob("*.mp4"):
            trial_dirs.add(mp4_file.parent)
        for trial_dir in sorted(trial_dirs):
            for cam in cameras:
                raw_csv = trial_dir / f"{cam}.csv"
                if not raw_csv.exists():
                    continue
                eks_csv = trial_dir / f"{cam}_eks.csv"
                _eks.smooth_pose_csv(input_csv=raw_csv, output_csv=eks_csv, smooth_param=smooth_param)
                logger.info("EKS written: %s", eks_csv)
        return True

    # ── RAW → Anipose HDF5 ────────────────────────────────────────────────────
    if step == "eks2anipose":
        from pipeline import format_utils as _fmt
        trial_dirs = set()
        for mp4_file in analysis_root.rglob("*.mp4"):
            trial_dirs.add(mp4_file.parent)
        for trial_dir in sorted(trial_dirs):
            logger.info("Formatting trial %s for Anipose", trial_dir.name)
            _fmt.process_trial_eks2anipose(trial_dir=trial_dir, scorer="RAW", cfg=cfg)
        return True

    # ── Anipose calibration ────────────────────────────────────────────────────
    if step == "calibrate":
        _require_env("anipose", "calibrate", "anipose")
        if (calib_root / "calibration.toml").exists():
            logger.info("calibration.toml already exists – skipping.")
            return True

        # Auto-crop calibration videos if needed
        from pipeline import preprocess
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
                    import shutil
                    shutil.move(str(sidecam_vid.with_name("SideCam_cropped.mp4")), str(sidecam_vid))
                except Exception as e:
                    logger.warning("Failed to auto-split calibration video: %s", e)

        anipose_bin = shutil.which("anipose") or shutil.which("anipose.exe") or "anipose"
        subprocess.run([anipose_bin, "calibrate"], cwd=str(calib_root), check=True)
        return True

    # ── Anipose 3D triangulation ───────────────────────────────────────────────
    if step == "triangulate":
        _require_env("anipose", "triangulate", "anipose")
        if not (calib_root / "calibration.toml").exists():   # Bug B1 fixed
            raise FileNotFoundError(
                f"calibration.toml not found at {calib_root / 'calibration.toml'}. "
                "Run the 'calibrate' step first."
            )
        anipose_bin = shutil.which("anipose") or shutil.which("anipose.exe") or "anipose"
        subprocess.run([anipose_bin, "triangulate"], cwd=str(repo_root), check=True)
        return True

    # ── Labeled video overlays (raw and EKS predictions) ─────────────
    if step == "label-videos":
        from pipeline import postprocess as _post
        trial_dirs = set()
        for mp4_file in analysis_root.rglob("*.mp4"):
            trial_dirs.add(mp4_file.parent)
        for trial_dir in sorted(trial_dirs):
            out_dir = trial_dir / "labeled_videos"
            out_dir.mkdir(exist_ok=True)
            for cam in cameras:
                video_src = trial_dir / f"{cam}.mp4"
                if not video_src.exists():
                    continue
                raw_csv = trial_dir / f"{cam}.csv"
                if raw_csv.exists():
                    out_path_raw = out_dir / f"{cam}_raw_labeled.mp4"
                    _post.overlay_labels(video_path=video_src, csv_path=raw_csv, output_path=out_path_raw, likelihood_threshold=0.6, dot_radius=6, show_labels=True)
                    logger.info("Raw Labeled video: %s", out_path_raw)
                eks_csv = trial_dir / f"{cam}_eks.csv"
                if eks_csv.exists():
                    out_path_eks = out_dir / f"{cam}_eks_labeled.mp4"
                    _post.overlay_labels(video_path=video_src, csv_path=eks_csv, output_path=out_path_eks, likelihood_threshold=0.6, dot_radius=6, show_labels=True)
                    logger.info("EKS Labeled video: %s", out_path_eks)
        return True

    # ── Auto 3D visualisation (runs after every triangulate) ──────────────────
    if step == "visualize-3d":
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory

        pose3d_dir = repo_root / "pose-3d"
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
            out_dir = repo_root / "outputs" / "3d_triangulation" / csv_path.stem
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
        
        logger.warning(f"\n--- Auto-Switching Environment ---")
        logger.warning(f"Missing module '{module_name}'. Rebooting into '{env_pkg_name}' environment...")
        logger.warning(f"Using python: {python_bin}\n")
        
        args = sys.argv[1:]
        cmd = [python_bin, "-m", "behavior_pipeline.cli"] + args
        
        try:
            sys.exit(subprocess.run(cmd, env=env, check=True).returncode)
        except subprocess.CalledProcessError as e:
            sys.exit(e.returncode)
