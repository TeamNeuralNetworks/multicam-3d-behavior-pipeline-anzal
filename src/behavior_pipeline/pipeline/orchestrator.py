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

from behavior_pipeline.core import config
from behavior_pipeline.core.config import PHASE_STEPS, INTERACTIVE_STEPS, REPEATABLE_STEPS, TAG_STEPS, ALL_STEPS, init_dynamic_steps, load_config, resolve_paths, camera_label_step_names
from behavior_pipeline.core.state import step_done, mark_step, save_state, _sentinel_exists, load_state, print_state
from behavior_pipeline.core.env import _require_env
from behavior_pipeline.core.hardware import (
    _model_slot_label, _parse_model_slots, _is_training_complete, _model_slot_dir,
    _available_model_slots, _select_next_training_slot, _complete_training_slots,
    _select_free_gpu, _select_training_slots_for_count
)
from behavior_pipeline.core.utils import _filename_token, _prediction_dir_name_from_cfg, _tracking_mode_from_cfg, _relative_path_slug, _write_metadata_sidecar, probe_write_access

__all__ = [
    'run_step', 'run_phase', '_dispatch', '_write_metadata_sidecar', '_require_env',
    'init_dynamic_steps', 'load_config', 'resolve_paths', 'PHASE_STEPS',
    'INTERACTIVE_STEPS', 'REPEATABLE_STEPS', 'TAG_STEPS', 'ALL_STEPS', '_parse_model_slots',
    '_is_training_complete', '_available_model_slots', '_select_next_training_slot',
    '_complete_training_slots', '_select_free_gpu', '_select_training_slots_for_count',
    '_sentinel_exists', '_model_slot_label', '_filename_token',
    '_prediction_dir_name_from_cfg', '_tracking_mode_from_cfg', '_relative_path_slug'
]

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


def _add_ingest_metrics(summary, ingest_stats: dict, crop_data: list) -> None:
    """Populate run_summary with per-camera ingest counts and crop breakdown."""
    from collections import Counter
    total     = ingest_stats.get("total", 0)
    completed = ingest_stats.get("completed", 0)
    failed    = ingest_stats.get("failed", 0)
    elapsed   = ingest_stats.get("wall_elapsed", 0)
    per_cam   = ingest_stats.get("per_cam_files", {})

    if per_cam:
        cam_str = "  " + ",  ".join(f"{c}: {n}" for c, n in sorted(per_cam.items()))
        summary.add_custom_metric("Files converted", f"{completed}/{total}\n{cam_str}")
    elif total:
        summary.add_custom_metric("Files converted", f"{completed}/{total}")

    if failed:
        summary.add_custom_metric("Failed / skipped", str(failed))

    if crop_data:
        by_cam = Counter(r["camera_name"] for r in crop_data)
        crop_str = ",  ".join(f"{c}: {n} trial(s)" for c, n in sorted(by_cam.items()))
        summary.add_custom_metric("Auto-cropped", f"{len(crop_data)} total  ({crop_str})")

    if elapsed:
        h, rem = divmod(int(elapsed), 3600)
        m, s   = divmod(rem, 60)
        summary.add_custom_metric("Wall time", f"{h:02d}h {m:02d}m {s:02d}s")

    summary.mark_populated()


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

STATE_FILENAME = "pipeline_state.json"
STATE_VERSION  = 1
MAX_MODEL_SLOTS = 5


def run_phase(
    phase: str,
    cfg: dict,
    paths: dict,
    state: dict,
    repo_root: Path,
    force: bool | list = False,
    stop_before: Optional[str] = None,
    visualize_3d_options: dict | None = None,
) -> None:
    """
    Run all non-interactive steps in *phase* sequentially.

    Interactive steps (DLC GUI labeling) are announced with instructions and
    then the process exits with code 0 so the operator can execute the GUI
    step manually and resume the phase afterward.
    """
    steps_in_phase = PHASE_STEPS.get(phase)
    if steps_in_phase is None:
        raise ValueError(f"Unknown phase: {phase!r}. Valid phases: {list(PHASE_STEPS)}")

    cams = cfg.get("cameras", [])
    ref_cam = cfg.get("reference_camera", cams[0] if cams else "SideCam")
    alias_groups: Dict[str, List[str]] = {}
    alias_to_cam: Dict[str, str] = {}
    for c in cams:
        if c != ref_cam:
            aliases = camera_label_step_names(c)
            alias_groups[c] = aliases
            for alias in aliases:
                alias_to_cam[alias] = c

    handled_cams: set[str] = set()

    for step in steps_in_phase:
        if stop_before and step == stop_before:
            logger.info("Stopping before step '%s' as requested.", stop_before)
            break

        # Standalone migration/bootstrap helpers are only run explicitly via `step`.
        if step == "repath-dlc":
            continue
        if step == "adopt" and (
            step_done(state, "ingest") or _sentinel_exists("ingest", paths, cfg)
        ):
            logger.info("[SKIP] adopt — ingest already complete.")
            continue
        if step == "extract-outliers":
            analysis_root = paths.get("analysis_root")
            has_preds = bool(analysis_root and Path(analysis_root).exists() and any(Path(analysis_root).rglob("predictions/*/*.csv")))
            if not has_preds:
                logger.info("[SKIP] extract-outliers — no predictions found yet.")
                continue

        if step in INTERACTIVE_STEPS and step != "extract-outliers":
            if step in alias_to_cam:
                cam_name = alias_to_cam[step]
                if cam_name in handled_cams:
                    continue
                handled_cams.add(cam_name)
                if not force and any(step_done(state, a) for a in alias_groups[cam_name]):
                    logger.info("[SKIP] %s — marked done in state file.", step)
                    continue
            else:
                if step_done(state, step) and not force:
                    logger.info("[SKIP] %s — marked done in state file.", step)
                    continue

            dlc_env = cfg.get("envs", {}).get("dlc", "bp_deeplabcut")
            logger.info(
                "\n" + "=" * 72 + "\n"
                "  INTERACTIVE STEP REQUIRED: %s\n"
                "  Run the interactive labeling step on a machine with a display:\n\n"
                "      conda activate %s\n"
                "      behavior-pipeline step %s\n\n"
                "  Save labels and close the GUI window when done.\n"
                "  Then re-run:  behavior-pipeline phase %s\n"
                + "=" * 72,
                step, dlc_env, step, phase,
            )
            sys.exit(0)

        ok = run_step(
            step,
            cfg,
            paths,
            state,
            repo_root,
            force=force,
            visualize_3d_options=visualize_3d_options,
        )
        if not ok:
            logger.error("Phase '%s' aborted at step '%s'.", phase, step)
            sys.exit(1)

    logger.info("\n  Phase '%s' complete.", phase)

    if phase == "local":
        logger.info(
            "\n  Next: synchronize projects/ and data to HPC if using split workflow,\n"
            "  then run:  behavior-pipeline phase hpc\n"
        )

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
    train_views: str | None = None,
    train_max_epochs: int | None = None,
) -> bool:
    """
    Execute a single pipeline step.  Returns True on success.

    Interactive steps (dlc-label, label-face, label-front, label-mirrorside) open the DLC GUI
    and block until the user closes it; they must be called from inside the
    DEEPLABCUT conda env.

    Non-interactive steps import the relevant pipeline module directly and
    call its public API.
    """
    # Reset the summary for this step so the printed box reflects only this step.
    run_summary.reset(step)

    # Tag-dependent steps must be re-run when the active prediction tag changes,
    # so their state key is "{step}:{tag}" rather than just "{step}".
    _tag = _prediction_dir_name_from_cfg(cfg) if step in TAG_STEPS else ""
    state_key = f"{step}:{_tag}" if _tag else step

    if step not in REPEATABLE_STEPS and not force and step_done(state, state_key):
        logger.info("[SKIP] %s — already done (use --force to re-run)", step)
        return True

    if not force and _sentinel_exists(step, paths, cfg):
        logger.info("[SKIP] %s — output already exists; marking done", step)
        mark_step(state, state_key, "done")
        return True

    logger.info("=" * 72)
    logger.info("  STEP: %s", step)
    logger.info("=" * 72)

    target_root = paths.get("analysis_root", repo_root)

    # Steps that read trial data require the analysis root to exist.
    # Catch a missing/unmounted directory early with a clear message.
    _needs_analysis_root = step not in {"ingest", "adopt", "calibrate", "repath-dlc"}
    if _needs_analysis_root and not Path(target_root).is_dir():
        raise FileNotFoundError(
            f"[{step}] Analysis root does not exist: {target_root}\n"
            "Run 'behavior-pipeline ingest' first, or check that the drive is mounted "
            "and 'paths.active_analysis_root' in config.yml points to the correct directory."
        )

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
            train_views=train_views,
            train_max_epochs=train_max_epochs,
        )
    except SystemExit as se:
        # Interactive steps call sys.exit(0) after the GUI closes cleanly.
        # Catch it here so we can mark the step done before the process exits.
        if se.code == 0:
            mark_step(state, state_key, "done")
            save_state(state, target_root)
            logger.info("[DONE] %s — marked complete.", step)
        sys.exit(se.code)
    except Exception as exc:
        logger.error("[FAIL] %s: %s", step, exc)
        mark_step(state, state_key, "failed")
        save_state(state, target_root)
        run_summary.print_summary()
        return False

    if success:
        mark_step(state, state_key, "done")
        logger.info("[PASS] %s — completed successfully.", step)
    else:
        mark_step(state, state_key, "failed")
        logger.error("[FAIL] %s — failed to complete.", step)
    save_state(state, target_root)
    run_summary.print_summary()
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
    train_views: str | None = None,
    train_max_epochs: int | None = None,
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

    # ── adopt (bootstrap from pre-converted MP4s) ────────────────────────────
    if step == "adopt":
        from behavior_pipeline.pipeline.adopt import run_adopt
        # If config points at an empty/missing folder, look for a sibling run_*
        # directory that actually has data and redirect there automatically.
        if not analysis_root.exists() or not any(analysis_root.rglob("*.mp4")):
            parent = analysis_root.parent
            candidates = sorted(
                (p for p in parent.glob("run_*") if p.is_dir() and p != analysis_root),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for cand in candidates:
                if (cand / "outputs" / "hardware_analysis" / ".ingest_complete").exists() or any(cand.rglob("*.mp4")):
                    logger.warning(
                        "[adopt] Configured root '%s' has no MP4 data — "
                        "redirecting to '%s' which contains real data.",
                        analysis_root, cand,
                    )
                    analysis_root = cand
                    break
        analysis_root.mkdir(parents=True, exist_ok=True)
        repo_root_path = repo_root if isinstance(repo_root, Path) else Path(repo_root)
        cameras_override = cfg.get("cameras") or None
        ref_cam_override = cfg.get("reference_camera") or None
        adopt_stats = run_adopt(
            input_root       = analysis_root,
            repo_root        = repo_root_path,
            cameras_override = cameras_override if cameras_override else None,
            ref_cam_override = ref_cam_override if ref_cam_override else None,
            force            = bool(force),
        )
        run_summary.add_custom_metric("Trials found",   str(adopt_stats["trials_total"]))
        run_summary.add_custom_metric("Trials OK",      str(adopt_stats["trials_ok"]))
        if adopt_stats["trials_flagged"]:
            run_summary.add_custom_metric(
                "Trials flagged",
                f"{adopt_stats['trials_flagged']} (.preflight_failed — excluded from DLC)",
            )
        run_summary.add_custom_metric("MP4s probed",    str(adopt_stats["mp4s_total"]))
        if adopt_stats["mp4s_corrupt"]:
            run_summary.add_custom_metric("MP4s corrupt", str(adopt_stats["mp4s_corrupt"]))
        run_summary.add_custom_metric(
            "Cameras",
            ", ".join(adopt_stats["cameras_detected"]) or "(none detected)",
        )
        run_summary.add_custom_metric("config.yml", "written" if adopt_stats["config_written"] else "already exists")
        run_summary.add_custom_metric("Ledger",     "written" if adopt_stats["ledger_written"] else "already exists")
        if adopt_stats["trials_flagged"]:
            logger.warning(
                "[adopt] %d trial(s) flagged — inspect .preflight_failed in each trial "
                "directory for details.", adopt_stats["trials_flagged"],
            )
        logger.info(
            "[adopt] Done. You can now run: step preflight, step dlc-setup, "
            "step build-lp, and all downstream steps."
        )
        return True

    # ── repath-dlc (fix DLC project paths after copying to a new machine) ────
    if step == "repath-dlc":
        from behavior_pipeline.pipeline.steps.dlc import run_repath_dlc
        stats = run_repath_dlc(projects_root)
        run_summary.add_custom_metric("Projects fixed",   str(stats["projects_fixed"]))
        run_summary.add_custom_metric("Projects skipped", str(stats["projects_skipped"]))
        if stats["errors"]:
            for err in stats["errors"]:
                logger.error("[repath-dlc] %s", err)
            run_summary.add_custom_metric("Errors", str(len(stats["errors"])))
        logger.info(
            "[repath-dlc] Done. project_path and video_sets updated in all DLC projects. "
            "You can now run: step dlc-label"
        )
        run_summary.mark_populated()
        return True

    # ── batch ingest ─────────────────────────────────────────────────────────
    if step == "ingest":
        from behavior_pipeline.pipeline import batch_convert as _bc
        from behavior_pipeline.analytics.metrics import plot_crop_statistics
        analysis_root.mkdir(parents=True, exist_ok=True)
        probe_write_access(analysis_root)
        conv = cfg.get("conversion", {})
        crop_data, ingest_stats = _bc.run_batch_ingestion(
            source_root   = raw_root,
            analysis_root = analysis_root,
            max_workers   = conv.get("workers", 3),
            crf           = conv.get("archive_crf", 15),   # blueprint mandates CRF 15
            gop           = conv.get("archive_gop", 1),
            preset        = conv.get("archive_preset", "slow"),
            force         = bool(force),
            smart_sync    = conv.get("smart_sync", True),
            ref_cam       = ref_cam,
            cfg           = cfg,
        )
        # Generate frame-loss diagnostic scatter plot if any crops occurred
        if crop_data:
            summary_dir = analysis_root / "outputs" / "hardware_analysis"
            summary_dir.mkdir(parents=True, exist_ok=True)
            try:
                plot_crop_statistics(crop_data, summary_dir)
                logger.info("Frame-loss scatter plot saved to %s", summary_dir)
            except Exception as _plot_exc:
                logger.warning("Frame-loss plot failed (non-fatal): %s", _plot_exc)
        _add_ingest_metrics(run_summary, ingest_stats, crop_data)
        logger.info("--- [ingest] complete. Automatically running [preflight] sync validation ---")
        return _dispatch("preflight", cfg, paths, repo_root, force=force)

    # ── preflight ─────────────────────────────────────────────────────────────
    if step == "preflight":
        from behavior_pipeline.pipeline import preflight as _pf
        from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, get_trial_dirs
        errors = []
        skipped = 0
        if force:
            for _t in get_trial_dirs(analysis_root):
                try:
                    (_t / ".preflight_failed").unlink(missing_ok=True)
                except OSError:
                    pass
        trial_dirs = get_configured_trial_dirs(analysis_root, cfg)
        if not trial_dirs:
            logger.warning("[preflight] No trial dirs found — nothing was validated.")
            return True
        config_path = (
            paths.get("config_path")
            or cfg.get("paths", {}).get("config_path")
            or analysis_root / "config.yml"
        )
        for trial_dir in trial_dirs:
            # Check for H7 sentinel — TSV copy failed during ingest
            failed_sentinel = trial_dir / ".preflight_failed"
            if failed_sentinel.exists():
                sentinel_msg = failed_sentinel.read_text(encoding="utf-8", errors="replace").strip()
                logger.error(
                    "[preflight] Trial '%s' has .preflight_failed from ingest: %s",
                    trial_dir.name, sentinel_msg,
                )
                errors.append(
                    f"Trial '{trial_dir.name}': ingest TSV copy failure "
                    f"(see .preflight_failed — fix the underlying error and re-run ingest)"
                )
                skipped += 1
                continue
            tsvs = list(trial_dir.glob("*-relative times.txt"))
            if not tsvs:
                logger.warning(
                    "[preflight] Trial '%s' has no sync TSV files — skipping.",
                    trial_dir.name,
                )
                skipped += 1
                continue
            try:
                _pf.verify_trial_sync(trial_dir=trial_dir, config_path=config_path)
            except (_pf.SyncError, _pf.IngestError) as e:
                logger.error("[preflight] %s", e)
                errors.append(str(e))
            except Exception as e:
                logger.error("[preflight] Unexpected error for trial '%s': %s", trial_dir.name, e)
                try:
                    (trial_dir / ".preflight_failed").touch()
                except OSError:
                    pass
                errors.append(f"Trial '{trial_dir.name}': {e}")
        if skipped:
            logger.warning(
                "[preflight] Skipped %d/%d trial(s) with missing or failed TSVs.",
                skipped, len(trial_dirs),
            )
        validated = len(trial_dirs) - skipped - len(errors)
        run_summary.add_custom_metric(
            "Trials validated",
            f"{max(validated, 0)}/{len(trial_dirs)}",
        )
        if skipped:
            run_summary.add_custom_metric("Trials skipped (no TSV)", str(skipped))
        if errors:
            run_summary.add_custom_metric("Trials with sync errors", str(len(errors)))
            raise RuntimeError(f"Preflight failed for {len(errors)} trial(s).")
        if skipped == len(trial_dirs):
            raise RuntimeError(
                f"Preflight: all {len(trial_dirs)} trial(s) were skipped — no sync TSV files "
                "found in any trial directory. Run ingest first, or check that the Bonsai/Spinnaker "
                "timestamp files were copied correctly."
            )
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
            add_frames=add_frames,
            force=bool(force),
        )


    # ── interactive DLC labeling steps ───────────────────────────────────────
    camera_label_steps = {
        alias
        for c in cameras
        if c != ref_cam
        for alias in camera_label_step_names(c)
    }
    if step == "dlc-label" or step in camera_label_steps:
        return steps.run_dlc_label(step, cameras, ref_cam, projects_root, cfg)

    # ── build secondary DLC projects ─────────────────────────────────────────
    if step == "build-secondary":
        return steps.run_build_secondary(analysis_root, projects_root, paths, ref_cam, cfg, force=bool(force))

    # ── build LP projects from all labeled DLC projects ───────────────────────
    if step == "build-lp":
        return steps.run_build_lp(cfg, paths, projects_root, cameras, ref_cam, lp_cfg, force=bool(force))

    # ── LP training ───────────────────────────────────────────────────────────
    if step == "train":
        return steps.run_train(cfg, paths, projects_root, cameras, force, train_n, training_mode,
                               views=train_views, max_epochs=train_max_epochs)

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
        return steps.run_calibrate(cfg, calib_root, analysis_root=analysis_root, force=bool(force))

    # ── Anipose 3D triangulation ───────────────────────────────────────────────
    if step == "triangulate":
        return steps.run_triangulate(cfg, analysis_root, calib_root, force=bool(force))

    # ── Overlay videos ─────────────────────────────────────────────────────────
    if step == "label-videos":
        lv_n_workers = (visualize_3d_options or {}).get("n_workers")
        return steps.run_label_videos(
            cfg, analysis_root, cameras,
            force=bool(force),
            n_workers=lv_n_workers,
        )

    # ── Auto 3D visualisation (runs after every triangulate) ──────────────────
    if step == "visualize-3d":
        return steps.run_visualize_3d(cfg, analysis_root, visualize_3d_options)

    raise ValueError(f"Unknown step: {step!r}")
