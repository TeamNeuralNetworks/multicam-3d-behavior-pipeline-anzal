"""
adopt — Bootstrap an analysis root from pre-converted MP4s.

Public API
----------
    run_adopt(input_root, repo_root, cameras_override, ref_cam_override, force)
        Full bootstrap: probe → validate → scaffold.
        Returns a stats dict summarising what was found and created.

Sub-modules
-----------
    probe     — ffprobe utilities: discover trials, measure frame counts
    validate  — per-trial frame consistency check, .preflight_failed sentinel
    scaffold  — write ledger, .ingest_complete, config.yml, pipeline_state.json
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .probe    import probe_mp4, probe_all_trials, discover_trials, detect_cameras, pick_reference, _MAX_PROBE_WORKERS
from .validate import validate_trial
from .scaffold import (
    build_ledger_rows,
    write_ledger,
    write_ingest_sentinel,
    bootstrap_config,
    mark_ingest_done,
)

logger = logging.getLogger(__name__)

__all__ = ["run_adopt"]


def run_adopt(
    input_root: Path,
    repo_root: Path,
    cameras_override: Optional[List[str]] = None,
    ref_cam_override: Optional[str] = None,
    force: bool = False,
) -> dict:
    """
    Bootstrap *input_root* from pre-converted MP4s.

    Runs in four phases:
      1. Probe  — discover trial dirs, ffprobe every MP4
      2. Validate — flag corrupt / mismatched trials with .preflight_failed
      3. Scaffold — write ledger, sentinels, config.yml, pipeline_state.json
      4. Report  — return a stats dict for the CLI summary box

    Parameters
    ----------
    input_root:
        The analysis root that contains trial directories with MP4 files.
    repo_root:
        Repo root used to locate config_template.yml.
    cameras_override:
        If provided, use these camera names instead of auto-detecting.
    ref_cam_override:
        If provided, use this as the reference camera.
    force:
        Overwrite existing config.yml, ledger, and .ingest_complete.

    Returns
    -------
    dict with keys:
        trials_total, trials_ok, trials_flagged,
        mp4s_total, mp4s_corrupt,
        cameras_detected, config_written, ledger_written
    """
    input_root = Path(input_root).resolve()

    stats: dict = {
        "trials_total":     0,
        "trials_ok":        0,
        "trials_flagged":   0,
        "mp4s_total":       0,
        "mp4s_corrupt":     0,
        "cameras_detected": [],
        "config_written":   False,
        "ledger_written":   False,
    }

    # ── Phase 1: discover trials ──────────────────────────────────────────────
    trials = discover_trials(input_root)
    if not trials:
        logger.warning("[adopt] No trial directories with MP4s found under: %s", input_root)
        return stats

    from behavior_pipeline.utils.file_io import probe_publication

    for folder in (input_root, input_root / "outputs" / "hardware_analysis",
                   *(trial for trial, _ in trials)):
        try:
            probe_publication(folder)
        except OSError as exc:
            raise PermissionError(f"Adopt needs write access to {folder}: {exc}") from exc

    stats["trials_total"] = len(trials)
    logger.info("[adopt] Found %d trial dir(s) under %s", len(trials), input_root)

    # ── Determine camera list ─────────────────────────────────────────────────
    all_cameras: List[str] = cameras_override or detect_cameras(trials)
    ref_cam: str = ref_cam_override or pick_reference(all_cameras)

    # Guard: ref_cam must be in the final camera list or config.yml will be
    # invalid and preflight will raise ValueError on load.
    if ref_cam not in all_cameras:
        fallback = all_cameras[0]
        logger.warning(
            "[adopt] Reference camera '%s' not found in camera list %s — "
            "falling back to '%s'.", ref_cam, all_cameras, fallback,
        )
        ref_cam = fallback

    stats["cameras_detected"] = all_cameras
    logger.info("[adopt] Cameras: %s  |  Reference: %s", all_cameras, ref_cam)

    # ── Phase 2a: probe all MP4s in parallel ─────────────────────────────────
    logger.info("[adopt] Probing %d trial(s) in parallel (up to %d workers)…",
                len(trials), _MAX_PROBE_WORKERS)
    all_probe_results = probe_all_trials(trials)

    # ── Phase 2b: validate per trial (sequential — fast, no I/O) ─────────────
    trials_probe: List[Tuple[Path, Dict[str, Path], Dict[str, Tuple[int, float]]]] = []

    for trial_dir, cam_mp4s in trials:
        probe_results = all_probe_results[trial_dir]
        for frames, _size in probe_results.values():
            stats["mp4s_total"] += 1
            if frames <= 0:
                stats["mp4s_corrupt"] += 1

        ok, _ = validate_trial(
            trial_dir,
            cam_mp4s,
            probe_results,
            ref_cam,
            force=force,
            expected_cameras=all_cameras,
        )
        if ok:
            stats["trials_ok"] += 1
        else:
            stats["trials_flagged"] += 1

        trials_probe.append((trial_dir, cam_mp4s, probe_results))

    # ── Phase 3: scaffold ─────────────────────────────────────────────────────
    ledger_dir = input_root / "outputs" / "hardware_analysis"

    ledger_rows = build_ledger_rows(trials_probe, ref_cam)
    stats["ledger_written"] = write_ledger(ledger_dir, ledger_rows, force=force)
    write_ingest_sentinel(ledger_dir, force=force)
    stats["config_written"] = bootstrap_config(input_root, repo_root, all_cameras, ref_cam, force=force)
    mark_ingest_done(input_root)

    return stats
