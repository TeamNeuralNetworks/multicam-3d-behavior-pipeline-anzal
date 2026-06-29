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
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# Hard ceiling for SSD / network filesystems.
_MAX_PROBE_WORKERS = min(16, (os.cpu_count() or 4) + 4)
# Conservative limit for rotational HDDs — enough for slight parallelism
# without triggering read-head thrashing on a single spindle.
_HDD_PROBE_WORKERS = 8


def _is_rotational(path: Path) -> bool:
    """
    Return True if *path* lives on a rotational (spinning) HDD.

    Reads /sys/block/<dev>/queue/rotational on Linux.
    Returns False for network / virtual filesystems (NFS, BeeGFS, CIFS,
    tmpfs) — these are identified positively by their non-/dev/ device
    path and are safe to parallelise.
    Returns True (conservative / HDD) for anything else that cannot be
    identified: df unavailable, sysfs missing (LVM, dm-*, macOS, Windows,
    software RAID).  Better to under-use an SSD than to thrash an HDD.
    """
    try:
        result = subprocess.run(
            ["df", "--output=source", str(path)],
            capture_output=True, text=True, timeout=5,
        )
        device = result.stdout.strip().splitlines()[-1].strip()
        # Network / virtual filesystems don't map to a block device —
        # we know they are safe to parallelise so return False explicitly.
        if not device.startswith("/dev/"):
            return False
        # Strip partition suffix: /dev/sda1 → sda, /dev/nvme0n1p1 → nvme0n1
        base = re.sub(r"p?\d+$", "", Path(device).name)
        rotational = Path(f"/sys/block/{base}/queue/rotational")
        if rotational.exists():
            return rotational.read_text().strip() == "1"
        # sysfs entry absent (LVM, dm-*, software RAID) — unknown, be conservative
        logger.debug("[adopt] Cannot determine rotational status for %s — assuming HDD.", base)
        return True
    except Exception as exc:
        logger.debug("[adopt] Disk-type detection failed (%s) — assuming HDD.", exc)
        return True


def _workers_for_path(path: Path) -> int:
    """
    Return a safe ffprobe worker count for the filesystem that hosts *path*.

    HDD (rotational=1): _HDD_PROBE_WORKERS — limits seek thrashing on a spindle.
    SSD / NVMe / network FS: up to _MAX_PROBE_WORKERS.
    """
    if _is_rotational(path):
        logger.debug(
            "[adopt] Rotational disk detected for %s — "
            "capping probe workers at %d to avoid seek thrashing.",
            path, _HDD_PROBE_WORKERS,
        )
        return _HDD_PROBE_WORKERS
    return _MAX_PROBE_WORKERS


def probe_mp4(mp4: Path) -> Tuple[int, float]:
    """
    Return (frame_count, size_mb) for *mp4*.

    Reads nb_frames from the MP4 stream header — instant, no file scan.
    Falls back to packet counting only if the header field is missing/zero.
    Returns frame_count=-1 if all probes fail.
    """
    from behavior_pipeline.pipeline.batch_convert import FFPROBE, _run, count_frames
    import json as _json
    size_mb = mp4.stat().st_size / (1024 * 1024) if mp4.exists() else 0.0
    # Fast path: read nb_frames from the container index (no full file scan)
    try:
        cmd = [FFPROBE, "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=nb_frames", "-of", "json", str(mp4)]
        result = _run(cmd, timeout=30)
        data = _json.loads(result.stdout)
        n = int(data["streams"][0].get("nb_frames", 0) or 0)
        if n > 0:
            return n, size_mb
    except Exception:
        pass
    # Slow fallback: full packet count (handles containers without nb_frames)
    return count_frames(mp4), size_mb


def probe_all_trials(
    trials: List[Tuple[Path, Dict[str, Path]]],
) -> Dict[Path, Dict[str, Tuple[int, float]]]:
    """
    Probe every MP4 in *trials* in parallel.

    Returns {trial_dir: {camera_name: (frame_count, size_mb)}}.

    Worker count is auto-tuned to the underlying storage:
    - SSD / NVMe / network FS: up to _MAX_PROBE_WORKERS concurrent probes.
    - Rotational HDD: capped at _HDD_PROBE_WORKERS to avoid seek thrashing.
      Tasks are also sorted by path so the read head moves sequentially
      rather than jumping between random file locations.
    """
    # Flat task list: (trial_dir, camera_name, mp4_path)
    tasks: List[Tuple[Path, str, Path]] = [
        (trial_dir, cam, mp4)
        for trial_dir, cam_mp4s in trials
        for cam, mp4 in cam_mp4s.items()
    ]

    if not tasks:
        return {trial_dir: {} for trial_dir, _ in trials}

    # Detect storage type from the first MP4's parent directory
    workers = _workers_for_path(tasks[0][2].parent)

    # On rotational disks sort by absolute path to approximate sequential
    # physical access order and minimise read-head travel.
    if workers == _HDD_PROBE_WORKERS:
        tasks.sort(key=lambda t: str(t[2]))

    results: Dict[Path, Dict[str, Tuple[int, float]]] = {
        trial_dir: {} for trial_dir, _ in trials
    }

    with ThreadPoolExecutor(max_workers=workers) as pool:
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
