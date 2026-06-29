"""
probe.py — ffprobe utilities for the adopt step.

Discovers trial directories and measures MP4 properties (frame count, file
size) without decoding video.  All functions here are pure I/O with no
side effects on the filesystem.

Probing is parallelised with a thread pool so large datasets finish in
seconds rather than minutes.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# Maximum concurrent ffprobe processes.  Probing is I/O-bound so a generous
# limit is safe; cap at 16 to avoid hammering network / NAS mounts.
_MAX_PROBE_WORKERS = min(16, (os.cpu_count() or 4) + 4)


def probe_mp4(mp4: Path) -> Tuple[int, float]:
    """
    Return (frame_count, size_mb) for *mp4*.

    Uses ffprobe packet counting — reads the container index only, no decode.
    Returns frame_count=-1 if the probe fails (corrupt / unreadable file).
    """
    from behavior_pipeline.pipeline.batch_convert import count_frames
    frame_count = count_frames(mp4)
    size_mb = mp4.stat().st_size / (1024 * 1024) if mp4.exists() else 0.0
    return frame_count, size_mb


def probe_all_trials(
    trials: List[Tuple[Path, Dict[str, Path]]],
) -> Dict[Path, Dict[str, Tuple[int, float]]]:
    """
    Probe every MP4 in *trials* in parallel.

    Returns {trial_dir: {camera_name: (frame_count, size_mb)}}.
    All ffprobe calls are submitted to a thread pool so the total wall time
    is dominated by the slowest single probe rather than their sum.
    """
    # Build a flat list of (trial_dir, cam, mp4) tasks
    tasks: List[Tuple[Path, str, Path]] = [
        (trial_dir, cam, mp4)
        for trial_dir, cam_mp4s in trials
        for cam, mp4 in cam_mp4s.items()
    ]

    results: Dict[Path, Dict[str, Tuple[int, float]]] = {
        trial_dir: {} for trial_dir, _ in trials
    }

    with ThreadPoolExecutor(max_workers=_MAX_PROBE_WORKERS) as pool:
        future_to_task = {
            pool.submit(probe_mp4, mp4): (trial_dir, cam)
            for trial_dir, cam, mp4 in tasks
        }
        for future in as_completed(future_to_task):
            trial_dir, cam = future_to_task[future]
            try:
                results[trial_dir][cam] = future.result()
            except Exception as exc:
                logger.warning("[adopt] Probe failed for %s/%s: %s", trial_dir.name, cam, exc)
                results[trial_dir][cam] = (-1, 0.0)

    return results


def discover_trials(root: Path) -> List[Tuple[Path, Dict[str, Path]]]:
    """
    Walk *root* and return [(trial_dir, {camera_name: mp4_path})] for every
    valid trial directory that contains at least one MP4 file.

    Uses the same discovery logic as the rest of the pipeline so reserved
    directories (labeled_videos, outputs, etc.) are automatically excluded.
    """
    from behavior_pipeline.utils.path_utils import get_trial_dirs
    result = []
    for tdir in get_trial_dirs(root):
        cams: Dict[str, Path] = {mp4.stem: mp4 for mp4 in sorted(tdir.glob("*.mp4"))}
        if cams:
            result.append((tdir, cams))
    return result


def detect_cameras(trials: List[Tuple[Path, Dict[str, Path]]]) -> List[str]:
    """
    Infer camera names from MP4 filenames across all trials.

    Returns cameras sorted by frequency of appearance (most common first),
    then alphabetically for stability when counts are equal.
    """
    from collections import Counter
    counts: Counter = Counter()
    for _, cams in trials:
        counts.update(cams.keys())
    return [cam for cam, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]


def pick_reference(cameras: List[str]) -> str:
    """
    Choose a default reference camera from *cameras*.

    Prefers 'SideCam' (case-insensitive); falls back to the first camera.
    """
    for cam in cameras:
        if cam.lower() == "sidecam":
            return cam
    return cameras[0] if cameras else "SideCam"
