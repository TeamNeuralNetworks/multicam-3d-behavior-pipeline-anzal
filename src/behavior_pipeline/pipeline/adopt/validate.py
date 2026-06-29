"""
validate.py — Per-trial MP4 validation for the adopt step.

Checks each trial for corrupt MP4s and cross-camera frame count mismatches.
Writes a .preflight_failed sentinel when issues are found so downstream steps
(dlc-setup, build-lp, predict, etc.) automatically exclude the bad trial —
exactly the same gating mechanism used by a real ingest + preflight run.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# Frames delta within this limit is treated as an expected tail-crop difference
# (matching ingest auto-crop behaviour) rather than a sync mismatch.
FRAME_MISMATCH_TOLERANCE: int = 5


def validate_trial(
    trial_dir: Path,
    cam_mp4s: Dict[str, Path],
    probe_results: Dict[str, Tuple[int, float, float]],
    ref_cam: str,
    force: bool = False,
) -> Tuple[bool, List[str]]:
    """
    Validate one trial's MP4s and write / clear the .preflight_failed sentinel.

    Parameters
    ----------
    trial_dir:
        The trial directory being validated.
    cam_mp4s:
        Mapping of camera name → MP4 path for this trial.
    probe_results:
        Pre-computed probe output: {camera: (frame_count, fps, size_mb)}.
        frame_count == -1 means the probe failed (corrupt/unreadable file).
    ref_cam:
        Reference camera name (used only for delta computation in reporting).
    force:
        When True, clears any existing .preflight_failed before re-validating.

    Returns
    -------
    ok : bool
        True when no issues were found and the trial is safe to use.
    issues : list[str]
        Human-readable descriptions of every problem detected.
    """
    issues: List[str] = []

    # ── Corrupt / unreadable check ────────────────────────────────────────────
    for cam in cam_mp4s:
        frames, _fps, _size = probe_results.get(cam, (-1, 0.0, 0.0))
        if frames < 0:
            issues.append(f"{cam}: unreadable (ffprobe failed) — likely corrupt")
            logger.warning("  [CORRUPT]  %s — %s", trial_dir.name, cam)
        elif frames == 0:
            issues.append(f"{cam}: zero frames")
            logger.warning("  [EMPTY]    %s — %s", trial_dir.name, cam)
        else:
            logger.debug("  [OK]       %s — %s: %d frames", trial_dir.name, cam, frames)

    # ── Frame-count consistency across cameras ────────────────────────────────
    valid: Dict[str, int] = {
        cam: probe_results[cam][0]
        for cam in probe_results
        if probe_results[cam][0] > 0
    }
    if len(valid) >= 2:
        min_frames = min(valid.values())
        max_frames = max(valid.values())
        delta = max_frames - min_frames
        if delta > FRAME_MISMATCH_TOLERANCE:
            detail = ", ".join(f"{c}={n}" for c, n in sorted(valid.items()))
            issues.append(
                f"frame count mismatch across cameras (delta={delta} frames): {detail} — "
                "videos may be unsynced; re-export with sync or run ingest with smart-sync"
            )
            logger.warning(
                "  [MISMATCH] %s — delta=%d frames: %s",
                trial_dir.name, delta, detail,
            )
        elif delta > 0:
            logger.info(
                "  [TRIM OK]  %s — %d-frame tail diff (within %d-frame tolerance, "
                "treated as auto-crop)", trial_dir.name, delta, FRAME_MISMATCH_TOLERANCE,
            )

    # ── Write / clear .preflight_failed ──────────────────────────────────────
    sentinel = trial_dir / ".preflight_failed"
    if issues:
        if force:
            sentinel.unlink(missing_ok=True)
        if not sentinel.exists():
            msg = (
                f"[adopt] Trial '{trial_dir.name}' flagged during adoption:\n"
                + "\n".join(f"  • {i}" for i in issues)
            )
            try:
                sentinel.write_text(msg, encoding="utf-8")
            except OSError as exc:
                logger.warning("  Could not write .preflight_failed for %s: %s", trial_dir.name, exc)
        return False, issues
    else:
        sentinel.unlink(missing_ok=True)
        return True, []
