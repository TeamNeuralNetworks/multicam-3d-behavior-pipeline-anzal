"""
probe.py — ffprobe utilities for the adopt step.

Discovers trial directories and measures MP4 properties (frame count, fps,
file size) without decoding video.  All functions here are pure I/O with no
side effects on the filesystem.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def probe_mp4(mp4: Path) -> Tuple[int, float, float]:
    """
    Return (frame_count, fps, size_mb) for *mp4*.

    Uses ffprobe packet counting — fast and accurate for H.264 containers.
    Returns frame_count=-1 if the probe fails (corrupt / unreadable file).
    fps and size_mb are 0.0 on failure.
    """
    from behavior_pipeline.pipeline.batch_convert import count_frames, FFPROBE

    frame_count = count_frames(mp4)
    size_mb = mp4.stat().st_size / (1024 * 1024) if mp4.exists() else 0.0

    fps = 0.0
    try:
        result = subprocess.run(
            [FFPROBE, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate",
             "-of", "json", str(mp4)],
            capture_output=True, text=True, timeout=30,
        )
        data = json.loads(result.stdout)
        rate_str = data["streams"][0]["r_frame_rate"]  # e.g. "30/1"
        num, den = rate_str.split("/")
        if float(den):
            fps = float(num) / float(den)
    except Exception:
        pass

    return frame_count, fps, size_mb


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
