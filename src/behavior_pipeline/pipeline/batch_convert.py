#!/usr/bin/env python3
"""
batch_convert.py  –  Single-Stage Parallel Video Conversion Pipeline
=====================================================================

PURPOSE
-------
Batch-convert 3-camera 8-bit grayscale MJPEG .avi recordings to
H.264 MP4 files optimised for behavioural pose-estimation workflows
(DeepLabCut, Lightning Pose, Anipose):

  AVI (MJPEG)  →  MP4 (H.264 CRF 10)   ← converted master

DIRECTORY LAYOUT REQUIRED
--------------------------
  source_root / YYYY-MM-DD / Experiment_Name / Trial_Name / *.avi

  The date folder MUST match the regex ``^\\d{4}-\\d{2}-\\d{2}$``.
  Folders that violate this convention are logged and skipped.

OUTPUTS
-------
  converted_root / YYYY-MM-DD / Experiment / Trial /
      <stem>.mp4          – H.264 converted file (~40-50% smaller than MJPEG AVI)
      *.txt / *.mat       – copied verbatim

CSV LEDGER
----------
  converted_root/conversion_ledger.csv  – one row per .avi, written immediately
  after each file finishes (crash-safe).

PUBLIC API
----------
  run_batch_ingestion(source_root, analysis_root,
                      max_workers, crf, gop)
      Main entry point: walk the directory tree and convert in parallel.

All other symbols are internal helpers prefixed with ``_`` or named in
UPPER_CASE (module-level constants).
"""

# ── Standard Library ──────────────────────────────────────────────────────────
import csv
import json
from dataclasses import asdict
import inspect
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from behavior_pipeline.pipeline.ingest_adapters import (
    DEFAULT_VIDEO_EXTENSIONS,
    SyncSpec,
    discover_flexible_trials,
    find_sync_sidecar,
    match_camera_from_stem,
    parse_sync_table,
)

from behavior_pipeline.utils.file_io import (
    atomic_destination, file_digest, locked_path, publish_copy, replace_preserving_access,
)

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS  (module-level; not user-editable globals)
# ══════════════════════════════════════════════════════════════════════════════

LEDGER_FILENAME: str = "conversion_ledger.csv"

# Regex that date-level directory names MUST match: YYYY-MM-DD
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Exact column order in the CSV ledger
LEDGER_COLUMNS: list[str] = [
    "Source_AVI",
    "Converted_MP4",
    "Camera_Name",
    "AVI_Frames",
    "MP4_Frames",
    "Frame_Mismatch",              # AVI_Frames − MP4_Frames  (0 = perfect)
    "Trial_Cam_Mismatch",          # this cam's frames − cam-0 baseline frames
    "AVI_Size_MB",
    "MP4_Size_MB",
    "Total_Process_Time_Seconds",
    "CRF",
]

# Sentinel object that signals the CSV writer thread to shut down cleanly
_LEDGER_POISON: object = object()

# ══════════════════════════════════════════════════════════════════════════════
#  WINDOWS SUBPROCESS FLAG
# ══════════════════════════════════════════════════════════════════════════════

# Prevent FFmpeg from opening a new console window on Windows
_POPEN_FLAGS: dict = {}
if sys.platform == "win32":
    _POPEN_FLAGS["creationflags"] = subprocess.CREATE_NO_WINDOW


# ══════════════════════════════════════════════════════════════════════════════
#  FFMPEG / FFPROBE DISCOVERY
# ══════════════════════════════════════════════════════════════════════════════

def _find_tool(name: str) -> str:
    """
    Locate *name* (``"ffmpeg"`` or ``"ffprobe"``) across PATH, the active Conda
    environment prefix, ``imageio-ffmpeg`` (``ffmpeg`` only), and HPC modules.

    Returns the resolved executable path, or *name* as a last-resort fallback
    (subprocess will raise FileNotFoundError if the tool is genuinely absent).
    """
    # Step 1 – check PATH
    found_on_path = shutil.which(name)
    if found_on_path:
        return found_on_path

    # Step 1b – check active Python / Conda environment bin directories
    # (critical when behavior-pipeline is invoked directly by interpreter path
    # inside Slurm, systemd, or non-interactive SSH shells without conda activate)
    py_dir = Path(sys.executable).resolve().parent
    conda_pref = os.environ.get("CONDA_PREFIX", "").strip()
    candidate_dirs = [py_dir, py_dir / "Library" / "bin"]
    if conda_pref:
        cp = Path(conda_pref)
        candidate_dirs.extend([cp / "bin", cp / "Library" / "bin"])
    suffixes = ("", ".exe") if os.name == "nt" else ("",)
    for cdir in candidate_dirs:
        for sfx in suffixes:
            cand = cdir / f"{name}{sfx}"
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)

    # Step 2 – imageio-ffmpeg bundle (ships ffmpeg only, NOT ffprobe)
    if name == "ffmpeg":
        try:
            import imageio_ffmpeg  # type: ignore

            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
            if ffmpeg_path and Path(ffmpeg_path).is_file():
                return ffmpeg_path
        except Exception:
            pass

    # Step 3 – HPC environment-modules install path
    # Covers systems where `module load ffmpeg` places the binary under
    # /usr/local/ffmpeg/<version>.*/bin/ (e.g. Lido3 HPC cluster).
    for candidate in sorted(Path("/usr/local/ffmpeg").glob(f"*/bin/{name}"), reverse=True):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    # Last resort – return name and let subprocess raise FileNotFoundError
    return name


resolve_fftool = _find_tool
FFMPEG:  str = _find_tool("ffmpeg")
FFPROBE: str = _find_tool("ffprobe")


# ══════════════════════════════════════════════════════════════════════════════
#  LOW-LEVEL SUBPROCESS HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _run(cmd: list[str], *, timeout: int = 7200) -> subprocess.CompletedProcess:
    """
    Execute *cmd* as a subprocess, capturing stdout+stderr.

    Raises:
        subprocess.CalledProcessError – on non-zero exit code
        subprocess.TimeoutExpired    – if *timeout* seconds elapse
    """
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        check=True,
        **_POPEN_FLAGS,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  FFPROBE  – FRAME COUNTING
# ══════════════════════════════════════════════════════════════════════════════

def probe_frames_fast(video_path: Path) -> int:
    """Return frame count using the container header (instant).

    Reads ``nb_frames`` from the MP4 stream metadata — no packet scanning
    required.  Falls back to ``count_frames`` only when the header field is
    absent or zero (rare for pipeline-produced MP4s).

    Returns -1 if both approaches fail.
    """
    cmd = [
        FFPROBE,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames",
        "-of", "json",
        str(video_path),
    ]
    try:
        result = _run(cmd, timeout=30)
        data = json.loads(result.stdout)
        n = int(data["streams"][0].get("nb_frames", 0) or 0)
        if n > 0:
            return n
    except Exception:
        pass
    return count_frames(video_path)


def count_frames(video_path: Path) -> int:
    """Return the exact frame count by scanning every packet in the container.

    Accurate but slow for large files — prefer ``probe_frames_fast`` when a
    quick readability check is sufficient and the MP4 was produced by this
    pipeline (nb_frames is always written to the header by ffmpeg).

    Returns -1 if the probe fails for any reason.
    """
    cmd = [
        FFPROBE,
        "-v", "error",
        "-select_streams", "v:0",
        "-count_packets",
        "-show_entries", "stream=nb_read_packets",
        "-of", "json",
        str(video_path),
    ]
    try:
        result = _run(cmd, timeout=300)
        data = json.loads(result.stdout)
        return int(data["streams"][0]["nb_read_packets"])
    except Exception as exc:
        logger.warning("ffprobe failed for %s: %s", video_path.name, exc)
        return -1


# ══════════════════════════════════════════════════════════════════════════════
#  FFMPEG  – AVI → H.264 MP4
# ══════════════════════════════════════════════════════════════════════════════

def convert_avi_to_mp4(
    src_avi: Path, dst_mp4: Path, crf: int, gop: int, pix_fmt: str,
    preset: str = "slow",
    end_frame: Optional[int] = None,
    frame_mapping: Optional[List[int]] = None,
    target_fps: Optional[float] = None,
) -> None:
    """
    Re-encode MJPEG .avi directly to H.264 .mp4.

    Parameters
    ----------
    end_frame : int, optional
        If supplied, only the first *end_frame* frames are encoded.  Used to
        auto-crop cameras that recorded more frames than the shortest camera in
        the trial, enforcing equal-length streams for synchronised playback and
        pose estimation.  Implemented via ``-vframes N`` placed immediately
        before the output path so the source AVI is never modified.
    frame_mapping : List[int], optional
        If supplied, the exact frame indices to extract from the source video, 
        used for smart TSV-based temporal synchronization. Bypasses end_frame.
    target_fps : float, optional
        If supplied, forcefully sets the output container framerate. This ensures
        all cameras in a trial play back at identical speeds regardless of their
        hardware source variance.

    Notes
    -----
    A high-quality H.264 encode (CRF 15 / preset slow, all-keyframe ``-g 1``)
    is visually indistinguishable from the MJPEG source, produces files
    significantly smaller than the original AVI, and is decodable by any tool
    that supports H.264.
    """
    if frame_mapping is not None:
        if len(frame_mapping) == 0:
            raise ValueError(
                f"frame_mapping for {src_avi.name} is empty — no frames fall within "
                "the master time window. Check that the hardware TSV time ranges "
                "for this trial overlap correctly."
            )

        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("opencv-python is required for --smart-sync. Install it via `pip install opencv-python-headless`") from exc

        cap = cv2.VideoCapture(str(src_avi))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {src_avi} with OpenCV")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = target_fps if target_fps is not None else (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        
        cmd = [
            FFMPEG, "-y",
            "-nostdin",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-crf", str(crf),
            "-preset", preset,
            "-g", str(gop),
            "-pix_fmt", pix_fmt,
            "-an",
            "-movflags", "+faststart",
            str(dst_mp4)
        ]
        
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        
        current_idx = -1
        ret = True
        frame = None
        
        try:
            for target_idx in frame_mapping:
                while current_idx < target_idx and ret:
                    ret, frame = cap.read()
                    current_idx += 1
                if not ret:
                    raise RuntimeError(f"Source ended before mapped frame {target_idx}: {src_avi}")

                if frame is not None and proc.stdin:
                    proc.stdin.write(frame.tobytes())
        except Exception as exc:
            logger.warning(
                "  [PIPE]  Frame write failed at index %d for %s: %s — aborting pipe",
                target_idx, src_avi.name, exc,
            )
            raise
        finally:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

            cap.release()
            
            # communicate() tries to flush stdin, which crashes if we already closed it.
            # Since we manage stdin manually, we must use wait() and read() instead.
            try:
                proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            
            stderr = proc.stderr.read() if proc.stderr else b""
            
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg failed with code {proc.returncode}:\n{stderr.decode(errors='replace')}")
        return

    cmd = [
        FFMPEG,
        "-y",
        "-nostdin",
        "-i", str(src_avi),
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", preset,
        "-g", str(gop),
        "-pix_fmt", pix_fmt,
        "-fps_mode", "passthrough",
        "-an",
        "-movflags", "+faststart",
    ]
    if end_frame is not None:
        # -vframes must come BEFORE the output path
        cmd += ["-vframes", str(end_frame)]
    cmd.append(str(dst_mp4))
    _run(cmd)





# ══════════════════════════════════════════════════════════════════════════════
#  UTILITY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def size_mb(path: Path) -> float:
    """Return file size in megabytes, or -1.0 if the file does not exist."""
    try:
        return path.stat().st_size / (1024 ** 2)
    except OSError:
        return -1.0


def mirror_aux_files(
    trial_src: Path,
    trial_dst: Path,
    sync_spec: Optional[SyncSpec] = None,
) -> None:
    """
    Copy auxiliary metadata and synchronization sidecar files from *trial_src*
    into *trial_dst*. Files that already exist in the destination are skipped.

    Uses shutil.copyfile (content only) rather than shutil.copy2 because
    metadata preservation fails on WSL->Windows NTFS mounts with
    OSError: [Errno 22] Invalid argument.

    If any hardware synchronization sidecar file fails to copy, a
    ``.preflight_failed`` sentinel is written to *trial_dst* so that the
    preflight step detects the missing input instead of silently continuing.
    """
    patterns: list[str] = ["*.txt", "*.mat"]
    if sync_spec is not None and sync_spec.mode == "generic_table":
        patterns.extend(["*.tsv", "*.csv"])
        if sync_spec.pattern and not any(
            tok in sync_spec.pattern for tok in ("{camera}", "{cam}", "{camera_name}")
        ):
            if sync_spec.pattern not in patterns:
                patterns.append(sync_spec.pattern)

    ignored_names = {LEDGER_FILENAME, "sync_drift_report.csv"}
    seen_files: set[Path] = set()

    def _is_critical_sync_file(file_path: Path) -> bool:
        if file_path.name.endswith("-relative times.txt"):
            return True
        if sync_spec is not None and sync_spec.mode == "generic_table":
            return file_path.suffix.lower() in (".csv", ".tsv", ".txt")
        return False

    for pattern in patterns:
        for aux_file in trial_src.glob(pattern):
            if not aux_file.is_file() or aux_file in seen_files or aux_file.name in ignored_names:
                continue
            seen_files.add(aux_file)
            dst_path = trial_dst / aux_file.name
            if not dst_path.exists() or (_is_critical_sync_file(aux_file)
                                         and file_digest(aux_file) != file_digest(dst_path)):
                try:
                    publish_copy(aux_file, dst_path)
                    logger.info("    [AUX]  Copied %s -> %s", aux_file.name, trial_dst)
                except OSError as exc:
                    logger.error("    [AUX]  Failed to copy %s: %s", aux_file.name, exc)
                    if _is_critical_sync_file(aux_file):
                        from behavior_pipeline.pipeline.preflight import _mark_failed

                        _mark_failed(trial_dst)
                        raise OSError(f"Could not publish required timestamp file {dst_path}: {exc}") from exc


def derive_camera_name(
    stem: str,
    camera_names: Optional[Sequence[str]] = None,
) -> str:
    """
    Extract a normalised camera identifier from a filename stem.

    When *camera_names* is supplied, matches against those configured camera
    identifiers first using token boundaries before falling back to legacy
    heuristic matching.
    """
    if camera_names:
        matched = match_camera_from_stem(stem, camera_names)
        if matched is not None:
            return matched

    match = re.search(
        r"((?:Mirror)?(?:Side|Face|Front|Top|Bottom|Left|Right)Cam\d*|cam[-_]?\d+)",
        stem,
        re.IGNORECASE,
    )
    if match:
        token = match.group(1)
        if re.match(r"^cam[-_]?\d+$", token, re.IGNORECASE):
            return token.lower()
        return token
    return stem


# ══════════════════════════════════════════════════════════════════════════════
#  THREAD-SAFE CSV LEDGER WRITER
# ══════════════════════════════════════════════════════════════════════════════

class LedgerWriter:
    """
    Crash-safe, thread-safe CSV ledger.

    A single background daemon thread owns the file handle and performs all
    write operations.  Worker threads submit completed rows to a Queue.
    This eliminates file-lock issues on Windows and guarantees rows are never
    interleaved by concurrent writes.

    Usage::
        writer = LedgerWriter(ledger_path)
        writer.start()
        writer.submit(row_dict)  # call from any thread
        writer.stop()            # blocks until queue is drained
    """

    def __init__(self, ledger_path: Path) -> None:
        self._path = ledger_path
        self._queue: queue.Queue = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._dropped: int = 0

    def start(self) -> None:
        """Initialise the ledger file and launch the writer thread."""
        if not self._path.exists():
            with locked_path(self._path):
                if not self._path.exists():
                    with self._path.open("w", newline="", encoding="utf-8") as fh:
                        csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS).writeheader()
            logger.info("Ledger created: %s", self._path)
        else:
            logger.info("Appending to existing ledger: %s", self._path)

        self._thread = threading.Thread(
            target=self._writer_loop,
            name="LedgerWriterThread",
            daemon=True,
        )
        self._thread.start()

    def submit(self, row: dict) -> None:
        """Enqueue *row* for writing.  Non-blocking; safe to call from any thread."""
        if self._thread is not None:
            self._queue.put(row)

    def stop(self) -> None:
        """Drain the queue and shut down the writer thread gracefully."""
        self._queue.put(_LEDGER_POISON)
        if self._thread is not None:
            self._thread.join()
        if self._dropped:
            logger.warning(
                "LedgerWriter: %d ledger row(s) were dropped due to write errors — "
                "conversion_ledger.csv may be incomplete",
                self._dropped,
            )

    def _writer_loop(self) -> None:
        """Consume rows from the queue and append them to the CSV file."""
        while True:
            item = self._queue.get()
            if item is _LEDGER_POISON:
                break
            try:
                with locked_path(self._path), self._path.open("a", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
                    writer.writerow(item)
                    fh.flush()
            except OSError as e:
                self._dropped += 1
                logger.warning("LedgerWriter: could not write row for %s (%s) — ledger entry skipped",
                               item.get("Source_AVI", "?"), e)


# ══════════════════════════════════════════════════════════════════════════════
#  WORKER FUNCTION  –  processes a single .avi file end-to-end
# ══════════════════════════════════════════════════════════════════════════════

def process_one_avi(
    src_avi: Path,
    dst_mp4: Path,
    baseline_frames: int,
    ledger: LedgerWriter,
    crf: int,
    gop: int,
    preset: str = "slow",
    end_frame: Optional[int] = None,
    force: bool = False,
    frame_mapping: Optional[List[int]] = None,
    target_fps: Optional[float] = None,
    avi_frame_count: int = -1,
) -> str:
    """
    Convert one source .avi to H.264 MP4.

    Parameters
    ----------
    src_avi          : absolute path to the source MJPEG .avi
    dst_mp4          : absolute path for the H.264 .mp4 output
    baseline_frames  : frame count of the reference camera in this trial
    ledger           : shared LedgerWriter instance (thread-safe)
    crf              : H.264 CRF; 15 = high quality, noticeably smaller than MJPEG
    gop              : H.264 GOP; 1 = all-keyframe (no B-frame temporal smearing)
    preset           : H.264 preset; "slow" = better compression at cost of CPU time
    end_frame        : if set, encode only this many frames (auto-crop for sync)
    target_fps       : if set, forcefully override output FPS
    avi_frame_count  : pre-probed frame count of the source AVI (-1 = unknown);
                       used by the smart skip check to validate existing MP4s

    Returns
    -------
    A human-readable status string logged by the main thread.
    """
    cam_name = derive_camera_name(src_avi.stem)
    label    = f"{src_avi.parent.name}/{src_avi.name}"

    # ── Smart skip / frame-count validation ──────────────────────────────────
    # expected: the exact frame count the output MP4 should contain.
    #   - end_frame        if this trial was auto-cropped for sync alignment
    #   - avi_frame_count  if no crop was applied (pre-probed in discover_trial_tasks)
    #
    # Re-encode only when something is actually wrong with the existing file.
    # A matching frame count means the file is good — preserve it even when
    # --force was requested.  This protects fully-functional videos from being
    # needlessly re-encoded during partial-failure re-runs.
    if dst_mp4.exists() and dst_mp4.stat().st_size > 0:
        if force or frame_mapping is not None:
            logger.info("  [FORCE] %s — re-encoding unconditionally.", dst_mp4.name)
        else:
            mp4_n    = count_frames(dst_mp4)
            expected = end_frame if end_frame is not None else avi_frame_count

            if mp4_n <= 0:
                logger.warning(
                    "  [CORRUPT] %s — ffprobe returned %d frames (unreadable) — re-converting",
                    dst_mp4.name, mp4_n,
                )
            elif expected > 0 and mp4_n != expected:
                logger.warning(
                    "  [STALE]  %s — MP4 has %d frames, expected %d — re-converting",
                    dst_mp4.name, mp4_n, expected,
                )
            elif expected <= 0:
                logger.warning(
                    "  [SKIP?]  %s — existing MP4 has %d frames but source frame count "
                    "is unknown (ffprobe failed on source AVI); skipping stale validation. "
                    "Use --force to re-encode unconditionally.",
                    dst_mp4.name, mp4_n,
                )
                return f"[SKIP] {label}  →  already complete ({mp4_n} frames, unverified)"
            else:
                return f"[SKIP] {label}  →  already complete ({mp4_n} frames)"

    # ── Pre-conversion: count source frames and measure file size ─────────────
    logger.info("  [PROBE] Counting frames: %s …", src_avi.name)
    avi_frames = count_frames(src_avi)
    avi_size   = size_mb(src_avi)
    trial_cam_mismatch = (avi_frames - baseline_frames) if baseline_frames >= 0 else -1

    # ── Highly-visible crop notice ─────────────────────────────────────────────
    if end_frame is not None and avi_frames >= 0:
        lost = avi_frames - end_frame
        logger.warning(
            "\n  ┌─ AUTO-CROP ─────────────────────────────────────────────────\n"
            "  │  Camera  : %s\n"
            "  │  Trial   : %s\n"
            "  │  Source  : %d frames\n"
            "  │  Encoded : %d frames  (keeping)\n"
            "  │  Dropped : %d frames  (tail-cropped for sync)\n"
            "  │  Source AVI is UNTOUCHED — only the H.264 output is trimmed.\n"
            "  └─────────────────────────────────────────────────────────────",
            cam_name, src_avi.parent.name,
            avi_frames, end_frame, lost,
        )

    t_start = time.perf_counter()
    mp4_ok    = False
    error_msg: str = ""

    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    crop_tag = f" [CROPPED to {end_frame} frames]" if end_frame is not None else ""
    logger.info("  [CV]   %s  →  %s  (H.264 CRF %d)%s …",
                src_avi.name, dst_mp4.name, crf, crop_tag)

    # Write to a temp file on the native Linux filesystem first so FFmpeg never
    # touches the /mnt/c/ mount mid-encode. Only move to dst_mp4 on success,
    # keeping the destination clean if anything goes wrong.
    tmp_fd, tmp_path_str = tempfile.mkstemp(suffix=".mp4", prefix="bp_conv_")
    os.close(tmp_fd)
    tmp_path = Path(tmp_path_str)
    _tmp_to_clean: Optional[Path] = tmp_path  # set to None when ownership is transferred
    try:
        convert_avi_to_mp4(src_avi, tmp_path, crf, gop, "yuv420p", preset, end_frame, frame_mapping=frame_mapping, target_fps=target_fps)
        encoded_frames = count_frames(tmp_path)
        expected = len(frame_mapping) if frame_mapping is not None else (end_frame or avi_frames)
        if encoded_frames <= 0 or (expected > 0 and encoded_frames != expected):
            raise RuntimeError(f"Encode contains {encoded_frames} frames, expected {expected}: {tmp_path}")
        try:
            try:
                replace_preserving_access(tmp_path, dst_mp4)
                _tmp_to_clean = None
            except OSError:
                # A cross-filesystem content copy still publishes from a sibling file.
                publish_copy(tmp_path, dst_mp4)
        except OSError as exc:
            _tmp_to_clean = None
            raise RuntimeError(
                f"Could not publish encode to {dst_mp4}: {exc}. Valid encode preserved at: {tmp_path}"
            ) from exc
        mp4_ok = True
        logger.info("  [CV OK]  %s  done", dst_mp4.name)
    except subprocess.CalledProcessError as exc:
        error_msg = f"FFmpeg error:\n{exc.stderr[-2000:]}"
        logger.error("  [CV FAIL]  %s: %s", label, error_msg)
    except subprocess.TimeoutExpired:
        error_msg = "FFmpeg timed out"
        logger.error("  [CV FAIL]  %s: %s", label, error_msg)
    except Exception as exc:
        import traceback
        error_msg = f"Unexpected error: {exc}\n{traceback.format_exc()}"
        logger.error("  [CV FAIL]  %s: %s", label, error_msg)
    finally:
        if _tmp_to_clean is not None:
            try:
                _tmp_to_clean.unlink(missing_ok=True)
            except OSError:
                pass

    elapsed = time.perf_counter() - t_start

    # ── Post-conversion auditing ──────────────────────────────────────────────
    mp4_frames     = encoded_frames if mp4_ok else -1
    frame_mismatch = (avi_frames - mp4_frames) if (mp4_ok and avi_frames >= 0 and mp4_frames >= 0) else -1
    mp4_size       = size_mb(dst_mp4) if mp4_ok else -1.0

    # ── Build and submit the ledger row ───────────────────────────────────────
    def _fmt_size(v: float) -> str:
        return f"{v:.3f}" if v >= 0 else "ERROR"

    row: dict = {
        "Source_AVI":                 str(src_avi),
        "Converted_MP4":              str(dst_mp4),
        "Camera_Name":                cam_name,
        "AVI_Frames":                 avi_frames if avi_frames >= 0 else "ERROR",
        "MP4_Frames":                 mp4_frames if mp4_frames >= 0 else "ERROR",
        "Frame_Mismatch":             frame_mismatch if frame_mismatch >= 0 else "ERROR",
        "Trial_Cam_Mismatch":         trial_cam_mismatch if trial_cam_mismatch >= 0 else "ERROR",
        "AVI_Size_MB":                _fmt_size(avi_size),
        "MP4_Size_MB":                _fmt_size(mp4_size),
        "Total_Process_Time_Seconds": f"{elapsed:.2f}",
        "CRF":                        crf,
    }
    ledger.submit(row)

    status = "OK" if mp4_ok else "FAILED"
    return (
        f"[{status}] {label}  |  "
        f"frames AVI={avi_frames} MP4={mp4_frames}  |  "
        f"mismatch={frame_mismatch}  |  "
        f"time={elapsed:.1f}s"
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SMART SYNC HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _parse_tsv(tsv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        tsv_path, sep=r"\s+", header=None, names=["frame_index", "relative_time", "system_time"],
        dtype={"frame_index": int, "relative_time": float, "system_time": str}, engine="python"
    )
    try:
        df["system_time"] = df["system_time"].astype(float)
    except (ValueError, TypeError):
        df["system_time"] = pd.to_datetime(df["system_time"], format="%d-%m-%Y;%H:%M:%S.%f").astype("int64") / 1e9
    return df

def _normalize_video_extensions(video_extensions: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for ext in video_extensions:
        norm = str(ext).strip().lower()
        if not norm:
            continue
        if not norm.startswith("."):
            norm = f".{norm}"
        if norm not in out:
            out.append(norm)
    return tuple(out) or (".avi",)


def _list_trial_videos(
    trial_src: Path,
    video_extensions: Sequence[str] = (".avi",),
    camera_names: Optional[Sequence[str]] = None,
) -> list[Path]:
    exts = _normalize_video_extensions(video_extensions)
    videos: list[Path] = []
    for entry in sorted(trial_src.iterdir()):
        if not entry.is_file() or entry.name.startswith(".") or entry.name.startswith("bp_conv_"):
            continue
        if entry.suffix.lower() not in exts:
            continue
        if camera_names and match_camera_from_stem(entry.stem, camera_names) is None:
            continue
        videos.append(entry)
    return videos


def ordered_timestamp_values(table: pd.DataFrame, source: Path) -> np.ndarray:
    """Return one timestamp per recorded frame in acquisition order."""
    frame_ids = table["frame_index"].to_numpy()
    times = table["system_time"].to_numpy(dtype=float)
    if (not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(frame_ids) <= 0) or np.any(np.diff(times) <= 0)):
        raise ValueError(f"Frame IDs and timestamps must be strictly increasing in {source}.")
    return times


def probe_video_timeline(path: Path) -> tuple[np.ndarray, float]:
    """Read presentation time in decode order and the nominal average frame rate."""
    from fractions import Fraction

    result = _run([
        FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_streams",
        "-show_entries", "frame=best_effort_timestamp_time:stream=avg_frame_rate",
        "-of", "json", str(path),
    ], timeout=300)
    data = json.loads(result.stdout)
    times = np.asarray([float(frame["best_effort_timestamp_time"]) for frame in data["frames"]])
    fps = float(Fraction(data["streams"][0]["avg_frame_rate"]))
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or fps <= 0:
        raise ValueError(f"Invalid presentation timeline in {path}.")
    return times, fps


def calculate_frame_mapping(
    trial_src: Path,
    baseline_file: Path,
    sync_spec: Optional[SyncSpec] = None,
    video_extensions: Sequence[str] = (".avi",),
    camera_names: Optional[Sequence[str]] = None,
) -> Dict[Path, List[int]]:
    """
    Parse synchronization sidecar files to produce a nearest-neighbor frame
    mapping for each camera aligned to the master time axis of *baseline_file*.
    Returns a dictionary mapping each video path to source frame indices.
    """
    spec = sync_spec if sync_spec is not None else SyncSpec()
    if spec.mode == "video_only":
        logger.info(
            "[SMART SYNC] Sync mode is 'video_only' for trial %s; "
            "skipping timestamp resampling in favour of frame-count alignment.",
            trial_src.name,
        )
        return {}

    baseline_cam = derive_camera_name(baseline_file.stem, camera_names=camera_names)
    baseline_sidecar = find_sync_sidecar(trial_src, baseline_cam, spec, camera_names)
    if baseline_sidecar is None:
        logger.warning(
            "[SMART SYNC] Baseline sync sidecar missing for '%s' in trial %s -- "
            "cannot build frame mapping.",
            baseline_cam,
            trial_src.name,
        )
        return {}

    try:
        base_df = parse_sync_table(baseline_sidecar, spec)
    except Exception as exc:
        logger.warning("Failed to parse baseline sync table %s: %s", baseline_sidecar.name, exc)
        return {}

    master_times = ordered_timestamp_values(base_df, baseline_sidecar)
    mappings: Dict[Path, List[int]] = {}

    video_files = _list_trial_videos(
        trial_src, video_extensions=video_extensions, camera_names=camera_names
    )
    seen_sidecars = {baseline_sidecar.resolve(): baseline_cam}
    for vid in video_files:
        if vid == baseline_file:
            mappings[vid] = list(range(len(master_times)))
            continue

        cam = derive_camera_name(vid.stem, camera_names=camera_names)
        sidecar_path = find_sync_sidecar(trial_src, cam, spec, camera_names)
        if sidecar_path is None:
            logger.warning(
                "[SMART SYNC] Sync sidecar missing for camera '%s' in trial %s -- "
                "this camera will use standard tail-crop instead of smart sync.",
                cam,
                trial_src.name,
            )
            continue
        resolved_sidecar = sidecar_path.resolve()
        if resolved_sidecar in seen_sidecars and seen_sidecars[resolved_sidecar] != cam:
            raise ValueError(
                f"{cam} and {seen_sidecars[resolved_sidecar]} use the same timestamp sidecar."
            )
        seen_sidecars[resolved_sidecar] = cam

        try:
            target_df = parse_sync_table(sidecar_path, spec)
        except Exception as exc:
            logger.warning("Failed to parse sync table %s: %s", sidecar_path.name, exc)
            return {}

        target_times = ordered_timestamp_values(target_df, sidecar_path)

        indices = np.searchsorted(target_times, master_times)
        indices = np.clip(indices, 0, len(target_times) - 1)

        left_indices = np.clip(indices - 1, 0, len(target_times) - 1)

        diff_right = np.abs(target_times[indices] - master_times)
        diff_left = np.abs(target_times[left_indices] - master_times)

        closest = np.where(diff_left <= diff_right + 1e-12, left_indices, indices)
        residual = np.abs(target_times[closest] - master_times)
        if np.any(residual > spec.tolerance_s + 1e-12):
            raise ValueError(
                f"Smart-sync residual for {vid.name} exceeds {spec.tolerance_ms:g} ms "
                f"(maximum {residual.max() * 1000:.3f} ms)."
            )
        mappings[vid] = closest.tolist()

    return mappings


def verified_smart_sync(
    trial_dir: Path, cameras: list[str], spec: SyncSpec, reference_camera: str,
) -> bool:
    """Check that the marker describes the published MP4s and current timestamp tables."""
    try:
        record = json.loads((trial_dir / ".smart_sync_applied").read_text(encoding="utf-8"))
        if record["spec"] != asdict(spec) or record["reference"] != reference_camera or not cameras:
            return False
        for camera in cameras:
            entry = record["cameras"][camera]
            if Path(entry["video"]).name != entry["video"] or not entry.get("frame_mapping"):
                return False
            video = trial_dir / entry["video"]
            sidecar = find_sync_sidecar(trial_dir, camera, spec, cameras)
            if (not sidecar or sidecar.name != entry["sidecar"]
                    or file_digest(sidecar) != entry["timestamps_sha256"]
                    or file_digest(video) != entry["video_sha256"]):
                return False
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def _record_smart_sync(tasks: list[dict], spec: SyncSpec) -> None:
    marker = tasks[0]["dst_mp4"].parent / ".smart_sync_applied"
    record = {"spec": asdict(spec), "reference": tasks[0].get("reference_camera"), "cameras": {}}
    cameras = [task["camera_name"] for task in tasks]
    for task in tasks:
        if task.get("frame_mapping") is None:
            continue
        camera = task["camera_name"]
        video = task["dst_mp4"]
        source = find_sync_sidecar(task["src_avi"].parent, camera, spec, cameras)
        copied = find_sync_sidecar(video.parent, camera, spec, cameras)
        if not source or not copied or file_digest(source) != file_digest(copied):
            raise ValueError(f"Smart-sync timestamp input differs from published table for {video}")
        record["cameras"][camera] = {
            "sidecar": copied.name, "timestamps_sha256": file_digest(copied),
            "video": video.name, "video_sha256": file_digest(video),
            "frame_mapping": task["frame_mapping"],
        }
    with atomic_destination(marker) as staged:
        staged.write_text(json.dumps(record), encoding="utf-8")


def discover_trial_tasks(
    trial_src: Path,
    trial_converted: Path,
    smart_sync: bool = False,
    ref_cam: Optional[str] = None,
    video_extensions: Sequence[str] = (".avi",),
    sync_spec: Optional[SyncSpec] = None,
    camera_names: Optional[Sequence[str]] = None,
) -> list[dict]:
    """
    Inspect one Trial folder and return a list of conversion task descriptors.

    Each descriptor contains all parameters needed by ``process_one_avi()``.
    The inter-camera baseline frame count is computed by probing all source
    video files sequentially before any parallel tasks are submitted.

    Where cameras have unequal frame counts the MINIMUM frame count across all
    cameras is calculated and passed as ``end_frame`` so every H.264 output is
    trimmed to the same length (time-synchronised). Source videos are never
    modified; only the output MP4s are cropped.

    Returns an empty list if no matching video files are found in *trial_src*.
    """
    avi_files = _list_trial_videos(
        trial_src, video_extensions=video_extensions, camera_names=camera_names
    )
    if not avi_files:
        return []

    logger.info("\n[TRIAL] %s  (%d video file(s))", trial_src, len(avi_files))

    if ref_cam:
        baseline_file = next(
            (
                f
                for f in avi_files
                if derive_camera_name(f.stem, camera_names=camera_names).lower() == ref_cam.lower()
            ),
            avi_files[0],
        )
    else:
        baseline_file = avi_files[0]
    logger.info("  Baseline camera: %s", baseline_file.name)

    cam_frame_counts: dict[Path, int] = {}
    for avi in avi_files:
        n = count_frames(avi)
        cam_frame_counts[avi] = n
        logger.info("  Pre-flight frames: %s -> %d", avi.name, n)

    if sync_spec is not None and sync_spec.mode == "video_only" and len(set(cam_frame_counts.values())) > 1:
        raise ValueError(f"{trial_src} has unequal source frame counts in video_only mode. Synchronize before ingest.")
    baseline_frames = cam_frame_counts[baseline_file]

    valid_counts = [n for n in cam_frame_counts.values() if n >= 0]
    min_frames = min(valid_counts) if valid_counts else -1

    has_mismatch = any(n != min_frames for n in cam_frame_counts.values() if n >= 0)
    if has_mismatch:
        logger.warning(
            "\n  [FRAME MISMATCH IN TRIAL: %s]",
            trial_src.name,
        )
        for avi, n_frames in cam_frame_counts.items():
            cam = derive_camera_name(avi.stem, camera_names=camera_names)
            if n_frames < 0:
                logger.warning("    %-18s  ffprobe failed -- skipping crop", cam)
            elif n_frames == min_frames:
                logger.warning("    %-18s  %6d frames  [SHORTEST -- reference]", cam, n_frames)
            else:
                lost = n_frames - min_frames
                logger.warning(
                    "    %-18s  %6d frames  -> will CROP %d tail frames to sync",
                    cam,
                    n_frames,
                    lost,
                )
        logger.warning("  [Sync target: %d frames]", min_frames)
    else:
        for avi, n_frames in cam_frame_counts.items():
            if avi == baseline_file:
                logger.info("    %s: %d frames  [BASELINE]", avi.name, n_frames)
            else:
                logger.info("    %s: %d frames  (delta %+d)", avi.name, n_frames, n_frames - baseline_frames)

    trial_converted.mkdir(parents=True, exist_ok=True)
    mirror_aux_files(trial_src, trial_converted, sync_spec=sync_spec)

    (trial_converted / ".smart_sync_applied").unlink(missing_ok=True)
    frame_mappings = {}
    master_fps = None
    if smart_sync and (sync_spec is None or sync_spec.mode != "video_only"):
        logger.info("  [SMART SYNC] Attempting to calculate hardware timestamp frame mappings...")
        frame_mappings = calculate_frame_mapping(
            trial_src,
            baseline_file,
            sync_spec=sync_spec,
            video_extensions=video_extensions,
            camera_names=camera_names,
        )
        for source in frame_mappings:
            cam = derive_camera_name(source.stem, camera_names=camera_names)
            spec = sync_spec or SyncSpec()
            sidecar = find_sync_sidecar(trial_src, cam, spec, camera_names)
            if len(parse_sync_table(sidecar, spec)) != cam_frame_counts[source]:
                raise ValueError(f"Timestamp rows do not match source frames for {source}.")
        if frame_mappings:
            logger.info("  [SMART SYNC] Mapping computed; resampling dropped frames via OpenCV pipe.")
            import cv2
            cap = cv2.VideoCapture(str(baseline_file))
            if cap.isOpened():
                master_fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            if master_fps:
                logger.info("  [SMART SYNC] Forcing container FPS to baseline master FPS: %.2f", master_fps)
        else:
            logger.warning("  [SMART SYNC] Could not map sync sidecars; falling back to tail-crop.")

    tasks: list[dict] = []
    for avi in avi_files:
        dst_mp4 = trial_converted / (avi.stem + ".mp4")
        n_frames = cam_frame_counts[avi]
        mapping = frame_mappings.get(avi)
        needs_crop = mapping is None and n_frames > min_frames >= 0
        lost_frames = n_frames - len(set(mapping)) if mapping is not None else (n_frames - min_frames if needs_crop else 0)
        tasks.append({
            "src_avi": avi,
            "dst_mp4": dst_mp4,
            "baseline_frames": baseline_frames,
            "end_frame": min_frames if needs_crop else None,
            "avi_frames": n_frames,
            "frame_mapping": frame_mappings.get(avi),
            "reference_camera": derive_camera_name(baseline_file.stem, camera_names=camera_names),
            "target_fps": master_fps,
            "trial_name": trial_src.name,
            "camera_name": derive_camera_name(avi.stem, camera_names=camera_names),
            "lost_frames": lost_frames,
        })

    return tasks


# ══════════════════════════════════════════════════════════════════════════════
#  SANITY CHECKS
# ══════════════════════════════════════════════════════════════════════════════

def _check_fftools() -> None:
    """Verify that ffmpeg (with libx264) and ffprobe are accessible; exit immediately if not."""
    global FFMPEG, FFPROBE
    if FFMPEG == "ffmpeg" or not Path(FFMPEG).is_file():
        FFMPEG = _find_tool("ffmpeg")
    if FFPROBE == "ffprobe" or not Path(FFPROBE).is_file():
        FFPROBE = _find_tool("ffprobe")

    for tool_name, tool_path in (("ffmpeg", FFMPEG), ("ffprobe", FFPROBE)):
        try:
            subprocess.run(
                [tool_path, "-version"],
                capture_output=True,
                check=True,
                **_POPEN_FLAGS,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            logger.critical(
                "'%s' not found or not executable.\n"
                "  Install both ffmpeg and ffprobe (with libx264) inside your Linux / WSL2 environment:\n"
                "    Conda (Linux / HPC / WSL2, no sudo required): conda install -c conda-forge ffmpeg -y\n"
                "    Ubuntu / WSL2 (system-wide):                  sudo apt update && sudo apt install -y ffmpeg\n"
                "    HPC cluster environment module:               module load ffmpeg\n"
                "  (Note: 'pip install imageio-ffmpeg' does NOT include ffprobe and is not sufficient.)",
                tool_name,
            )
            sys.exit(1)

    try:
        enc_proc = subprocess.run(
            [FFMPEG, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
            **_POPEN_FLAGS,
        )
        if (
            enc_proc.returncode == 0
            and "Encoders:" in (enc_proc.stdout or "")
            and "libx264" not in (enc_proc.stdout or "")
        ):
            logger.critical(
                "'ffmpeg' at '%s' was compiled without the GPL 'libx264' H.264 encoder.\n"
                "  Reinstall FFmpeg from conda-forge:\n"
                "    conda install -c conda-forge ffmpeg -y",
                FFMPEG,
            )
            sys.exit(1)
    except OSError:
        pass

    logger.info("ffmpeg  -> %s", FFMPEG)
    logger.info("ffprobe -> %s", FFPROBE)


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API  –  callable by run_pipeline.py
# ══════════════════════════════════════════════════════════════════════════════

def _resolve_source_roots(source_root: Union[Path, Sequence[Path]]) -> List[Path]:
    if isinstance(source_root, (str, Path)):
        roots = [Path(source_root).resolve()]
    else:
        roots = [Path(root).resolve() for root in source_root]
    if not roots:
        logger.critical("No source roots supplied.")
        sys.exit(1)
    return roots


def _source_namespace(root: Path, used_names: Dict[str, int]) -> str:
    base = root.name or "dropzone"
    count = used_names.get(base, 0)
    used_names[base] = count + 1
    return base if count == 0 else f"{base}_{count + 1}"


def run_batch_ingestion(
    source_root: Union[Path, Sequence[Path]],
    analysis_root: Path,
    max_workers: int,
    crf: int = 15,
    gop: int = 1,
    preset: str = "slow",
    force: bool = False,
    smart_sync: bool = False,
    ref_cam: Optional[str] = None,
    video_extensions: Optional[Sequence[str]] = None,
    flexible_layout: bool = False,
    require_date_hierarchy: Optional[bool] = None,
    sync_spec: Optional[Union[SyncSpec, dict, str]] = None,
    camera_names: Optional[Sequence[str]] = None,
    cfg: Optional[dict] = None,
    restrict_trials: bool = False,
) -> tuple:
    """
    Walk *source_root* and convert source recordings to H.264 MP4.

    Supports both legacy ``YYYY-MM-DD / Experiment / Trial / *.avi`` directory
    hierarchies and flexible arbitrary-depth multi-extension ingestion
    (``.avi``, ``.mp4``, ``.mkv``, ``.mov``) with configurable ``SyncSpec``
    synchronization modes (``bonsai_tsv``, ``generic_table``, ``video_only``).
    """
    source_roots  = _resolve_source_roots(source_root)
    analysis_root = Path(analysis_root).resolve()
    multi_source  = len(source_roots) > 1

    conv_cfg = (cfg.get("conversion") or {}) if isinstance(cfg, dict) else {}
    resolved_sync_spec: Optional[SyncSpec] = None
    if isinstance(sync_spec, SyncSpec):
        resolved_sync_spec = sync_spec
    elif sync_spec is not None:
        resolved_sync_spec = SyncSpec.from_cfg({"sync": sync_spec})
    elif isinstance(cfg, dict) and ("sync" in cfg or "sync" in conv_cfg):
        resolved_sync_spec = SyncSpec.from_cfg(cfg)

    use_flexible = bool(
        flexible_layout
        or conv_cfg.get("flexible_layout", False)
        or video_extensions is not None
        or "video_extensions" in conv_cfg
        or require_date_hierarchy is not None
        or "require_date_hierarchy" in conv_cfg
    )

    if video_extensions is not None:
        resolved_exts = _normalize_video_extensions(video_extensions)
    elif conv_cfg.get("video_extensions"):
        resolved_exts = _normalize_video_extensions(conv_cfg["video_extensions"])
    elif flexible_layout or conv_cfg.get("flexible_layout", False):
        resolved_exts = DEFAULT_VIDEO_EXTENSIONS
    else:
        resolved_exts = (".avi",)

    resolved_cameras: Optional[List[str]] = None
    if camera_names is not None:
        resolved_cameras = list(camera_names)
    elif isinstance(cfg, dict) and cfg.get("cameras"):
        resolved_cameras = list(cfg["cameras"])

    logger.info("=" * 72)
    logger.info("  Parallel Video Conversion Pipeline")
    logger.info("  Source (%s)  ->  MP4 (H.264 CRF %d / preset %s)", ", ".join(resolved_exts), crf, preset)
    logger.info("=" * 72)
    if multi_source:
        logger.info("  source_roots  : %d", len(source_roots))
        for root in source_roots:
            logger.info("    - %s", root)
    else:
        logger.info("  source_root   : %s", source_roots[0])
    logger.info("  analysis_root : %s", analysis_root)
    logger.info("  max_workers   : %d", max_workers)
    logger.info("  crf           : %d", crf)
    logger.info("  gop           : %d  (all-keyframe)", gop)
    logger.info("  preset        : %s", preset)
    logger.info("  pix_fmt       : yuv420p (fixed)")
    logger.info("=" * 72)

    for root in source_roots:
        if not root.exists():
            logger.critical("source_root does not exist: %s", root)
            sys.exit(1)

    _check_fftools()

    analysis_root.mkdir(parents=True, exist_ok=True)
    ledger_dir = analysis_root / "outputs" / "hardware_analysis"
    ledger_path = ledger_dir / LEDGER_FILENAME

    ledger = LedgerWriter(ledger_path)
    audit_errors = []
    try:
        ledger_dir.mkdir(parents=True, exist_ok=True)
        (ledger_dir / ".ingest_complete").unlink(missing_ok=True)
        ledger.start()
    except OSError as exc:
        audit_errors.append(f"Could not start conversion ledger at {ledger_path}: {exc}")
        logger.warning("%s", audit_errors[-1])

    all_crop_data: List[dict] = []
    per_cam_files: Dict[str, int] = {}

    future_to_label: dict = {}
    trial_futures = []
    scan_errors = []
    completed = 0
    failed    = 0
    wall_t0   = time.perf_counter()

    discover_sig = inspect.signature(discover_trial_tasks)
    accepts_extended = (
        "video_extensions" in discover_sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in discover_sig.parameters.values())
    )
    has_nondefault_discover = (
        resolved_exts != (".avi",)
        or resolved_sync_spec is not None
        or resolved_cameras is not None
    )

    def _invoke_discover(t_dir: Path, t_conv: Path) -> list[dict]:
        if accepts_extended and has_nondefault_discover:
            return discover_trial_tasks(
                t_dir,
                t_conv,
                smart_sync=smart_sync,
                ref_cam=ref_cam,
                video_extensions=resolved_exts,
                sync_spec=resolved_sync_spec,
                camera_names=resolved_cameras,
            )
        return discover_trial_tasks(
            t_dir,
            t_conv,
            smart_sync=smart_sync,
            ref_cam=ref_cam,
        )

    with locked_path(analysis_root / ".ingest"), ThreadPoolExecutor(max_workers=max_workers) as pool:
        trial_pairs: List[tuple[Path, Path]] = []
        if use_flexible:
            req_date = (
                bool(require_date_hierarchy)
                if require_date_hierarchy is not None
                else bool(conv_cfg.get("require_date_hierarchy", False))
            )
            discovered = discover_flexible_trials(
                source_roots=source_roots,
                video_extensions=resolved_exts,
                require_date_hierarchy=req_date,
                camera_names=resolved_cameras,
            )
            for item in discovered:
                trial_pairs.append(
                    (item["trial_dir"], analysis_root / item["target_rel_path"])
                )
        else:
            used_names: Dict[str, int] = {}
            for root in source_roots:
                namespace = _source_namespace(root, used_names)
                trial_dirs = set()
                for avi_file in root.rglob("*.avi"):
                    parts = avi_file.relative_to(root).parts
                    if len(parts) >= 4 and not _DATE_DIR_RE.match(parts[0]):
                        logger.warning(
                            "[INGEST] Skipping %s -- top-level folder '%s' does not match "
                            "the required YYYY-MM-DD convention.",
                            avi_file, parts[0],
                        )
                        continue
                    trial_dirs.add(avi_file.parent)

                for trial_dir in sorted(trial_dirs):
                    rel_path = trial_dir.relative_to(root)
                    trial_converted = (
                        analysis_root / namespace / rel_path
                        if multi_source
                        else analysis_root / rel_path
                    )
                    trial_pairs.append((trial_dir, trial_converted))

        if restrict_trials:
            from behavior_pipeline.utils.path_utils import get_configured_trial_dirs

            eligible = set(get_configured_trial_dirs(
                analysis_root, cfg, include_failed=force,
                candidates=[destination for _, destination in trial_pairs],
            ))
            trial_pairs = [(source, destination) for source, destination in trial_pairs if destination in eligible]

        for trial_dir, trial_converted in trial_pairs:
            try:
                tasks = _invoke_discover(trial_dir, trial_converted)
            except Exception as exc:
                scan_errors.append(f"{trial_dir}: {exc}")
                logger.error("Failed to scan trial %s: %s", trial_dir, exc)
                continue

            for task in tasks:
                if task.get("lost_frames", 0) > 0:
                    all_crop_data.append({
                        "trial_name":  task["trial_name"],
                        "camera_name": task["camera_name"],
                        "lost_frames": task["lost_frames"],
                    })

            futures = []
            for task in tasks:
                cam = task.get("camera_name", "unknown")
                per_cam_files[cam] = per_cam_files.get(cam, 0) + 1
                future = pool.submit(
                    process_one_avi,
                    task["src_avi"],
                    task["dst_mp4"],
                    task["baseline_frames"],
                    ledger,
                    crf=crf,
                    gop=gop,
                    preset=preset,
                    end_frame=task.get("end_frame"),
                    force=force,
                    frame_mapping=task.get("frame_mapping"),
                    target_fps=task.get("target_fps"),
                    avi_frame_count=task.get("avi_frames", -1),
                )
                future_to_label[future] = task["src_avi"].name
                futures.append(future)
            if any(task.get("frame_mapping") is not None for task in tasks):
                trial_futures.append((tasks, futures))

        total = len(future_to_label)
        logger.info("All trials scanned. Total conversion tasks: %d", total)

        if total == 0:
            logger.info("Nothing to do. Exiting.")
            ledger.stop()
            return [], {"total": 0, "failed": len(scan_errors), "scan_errors": scan_errors,
                        "audit_errors": audit_errors}

        # ── Phase 2: Collect results ──────────────────────────────────────────
        succeeded = set()
        for future in as_completed(future_to_label):
            label = future_to_label[future]
            try:
                result_str = future.result()
                logger.info(
                    "FINISHED [%d/%d]: %s",
                    completed + failed + 1, total, result_str,
                )
                if "[FAILED]" in result_str:
                    failed += 1
                else:
                    completed += 1
                    if result_str.startswith("[OK]"):
                        succeeded.add(future)
            except Exception as exc:
                logger.error("Unhandled exception for %s: %s", label, exc)
                failed += 1
                ledger.submit({
                    "Source_AVI":                 label,
                    "Converted_MP4":              "UNKNOWN",
                    "Camera_Name":                "UNKNOWN",
                    "AVI_Frames":                 "ERROR",
                    "MP4_Frames":                 "ERROR",
                    "Frame_Mismatch":             "ERROR",
                    "Trial_Cam_Mismatch":         "ERROR",
                    "AVI_Size_MB":                "ERROR",
                    "MP4_Size_MB":                "ERROR",
                    "Total_Process_Time_Seconds": "ERROR",
                    "CRF":                        crf,
                })

        for tasks, futures in trial_futures:
            if all(future in succeeded for future, task in zip(futures, tasks) if task.get("frame_mapping") is not None):
                try:
                    _record_smart_sync(tasks, resolved_sync_spec or SyncSpec())
                except (OSError, ValueError) as exc:
                    audit_errors.append(f"Could not record smart-sync evidence: {exc}")
                    logger.warning("%s", audit_errors[-1])

    ledger.stop()
    if getattr(ledger, "_dropped", 0):
        audit_errors.append(f"Conversion ledger missed {ledger._dropped} row(s) at {ledger_path}.")

    wall_elapsed = time.perf_counter() - wall_t0
    hours, rem    = divmod(int(wall_elapsed), 3600)
    minutes, secs = divmod(rem, 60)

    n_cropped = len(all_crop_data)
    logger.info("=" * 72)
    logger.info("  BATCH COMPLETE")
    logger.info("  Total files processed : %d", total)
    logger.info("  Successful            : %d", completed)
    logger.info("  Failed / Skipped      : %d", failed)
    logger.info("  Auto-cropped cameras  : %d  (frame-count sync)", n_cropped)
    logger.info("  Wall-clock time       : %02dh %02dm %02ds", hours, minutes, secs)
    logger.info("  Ledger                : %s", ledger_path)
    logger.info("=" * 72)

    # Write a sentinel so the pipeline state check has a reliable, atomic signal
    # that ingest fully completed (ledger CSV alone is ambiguous — it exists even
    # on a partial run that was interrupted mid-conversion).
    if not (failed or scan_errors or audit_errors):
        sentinel = ledger_dir / ".ingest_complete"
        try:
            with atomic_destination(sentinel) as staged:
                staged.write_text(f"completed={completed} total={total} wall={wall_elapsed:.1f}s\n")
            logger.info("Ingest sentinel written: %s", sentinel)
        except OSError as exc:
            audit_errors.append(f"Could not write ingest completion record: {exc}")
            logger.warning("%s", audit_errors[-1])

    return all_crop_data, {
        "total":         total,
        "completed":     completed,
        "failed":        failed + len(scan_errors),
        "scan_errors":   scan_errors,
        "audit_errors":  audit_errors,
        "wall_elapsed":  wall_elapsed,
        "per_cam_files": per_cam_files,
        "trial_paths": [destination.relative_to(analysis_root).as_posix() for _, destination in trial_pairs],
    }
