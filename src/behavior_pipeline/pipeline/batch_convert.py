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
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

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
    "SSIM",                        # structural similarity vs source AVI (0–1); ≥ 0.98 = excellent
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
    Locate *name* (``"ffmpeg"`` or ``"ffprobe"``) using a two-step search:

    1. System PATH  – works on any OS when FFmpeg is globally installed or the
       conda environment has been activated.
    2. imageio-ffmpeg bundle  – many DLC / Anipose conda environments ship a
       self-contained FFmpeg binary via ``pip install imageio-ffmpeg``.

    Returns the resolved executable path, or *name* as a last-resort fallback
    (subprocess will raise FileNotFoundError if the tool is genuinely absent).
    """
    # Step 1 – check PATH
    if shutil.which(name):
        return name

    # Step 2 – imageio-ffmpeg bundle
    try:
        import imageio_ffmpeg  # type: ignore
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        if name == "ffprobe":
            suffix = ".exe" if sys.platform == "win32" else ""
            probe = Path(ffmpeg_path).with_name(f"ffprobe{suffix}")
            if probe.exists():
                return str(probe)
        else:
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
        check=True,
        **_POPEN_FLAGS,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  FFPROBE  – FRAME COUNTING
# ══════════════════════════════════════════════════════════════════════════════

def count_frames(video_path: Path) -> int:
    """
    Return the exact frame count of *video_path* using ffprobe packet counting.

    This method reads the container index without decoding every frame,
    making it fast and accurate for MJPEG AVI and H.264 MP4 containers.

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

    Notes
    -----
    A high-quality H.264 encode (CRF 15 / preset slow, all-keyframe ``-g 1``)
    is visually indistinguishable from the MJPEG source, produces files
    significantly smaller than the original AVI, and is decodable by any tool
    that supports H.264.
    """
    cmd = [
        FFMPEG,
        "-y",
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




def calculate_ssim(avi_path: Path, mp4_path: Path) -> float:
    """
    Compute SSIM between *avi_path* (source) and *mp4_path* (converted) using
    FFmpeg's built-in ``ssim`` lavfi filter.

    Both streams are explicitly converted to ``gray`` before comparison so that
    a colour source (e.g. ``yuvj420p``) and a grayscale output can be evaluated
    on equal footing.

    Returns
    -------
    float
        The ``All:`` SSIM value reported by FFmpeg (range 0–1), or ``-1.0``
        if the computation fails for any reason.
    """
    cmd = [
        FFMPEG,
        "-y",
        "-i", str(avi_path),
        "-i", str(mp4_path),
        "-lavfi", "[0:v]format=gray[ref];[1:v]format=gray[dist];[ref][dist]ssim",
        "-f", "null",
        "-",
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=7200,
            **_POPEN_FLAGS,
        )
        match = re.search(r"All:([0-9.]+)", result.stderr)
        if match:
            return float(match.group(1))
        logger.warning("SSIM: no 'All:' value found in FFmpeg output for %s", avi_path.name)
        return -1.0
    except Exception as exc:
        logger.warning("SSIM computation failed for %s: %s", avi_path.name, exc)
        return -1.0


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def size_mb(path: Path) -> float:
    """Return file size in megabytes, or -1.0 if the file does not exist."""
    try:
        return path.stat().st_size / (1024 ** 2)
    except OSError:
        return -1.0


def mirror_aux_files(trial_src: Path, trial_dst: Path) -> None:
    """
    Copy all .txt and .mat files from *trial_src* into *trial_dst* using
    shutil.copy2 so that original access / modification timestamps are preserved.
    Files that already exist in the destination are silently skipped.
    """
    for pattern in ("*.txt", "*.mat"):
        for aux_file in trial_src.glob(pattern):
            dst_path = trial_dst / aux_file.name
            if not dst_path.exists():
                shutil.copy2(aux_file, dst_path)
                logger.info("    [AUX]  Copied %s → %s", aux_file.name, trial_dst)


def derive_camera_name(stem: str) -> str:
    """
    Extract a normalised camera identifier from a filename stem.

    Examples::
        "cam-0_2024-01-15"   → "cam-0"
        "camview_1"          → "camview_1"
        "camera2_trial3"     → "camera2"
        "session_20240115"   → "session_20240115"  (no cam token → whole stem)
    """
    match = re.search(r"(cam[-_]?\d+)", stem, re.IGNORECASE)
    return match.group(1).lower() if match else stem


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

    def start(self) -> None:
        """Initialise the ledger file and launch the writer thread."""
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
        self._queue.put(row)

    def stop(self) -> None:
        """Drain the queue and shut down the writer thread gracefully."""
        self._queue.put(_LEDGER_POISON)
        if self._thread is not None:
            self._thread.join()

    def _writer_loop(self) -> None:
        """Consume rows from the queue and append them to the CSV file."""
        with self._path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
            while True:
                item = self._queue.get()
                if item is _LEDGER_POISON:
                    break
                writer.writerow(item)
                fh.flush()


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
) -> str:
    """
    Convert one source .avi to H.264 MP4.

    Parameters
    ----------
    src_avi         : absolute path to the source MJPEG .avi
    dst_mp4         : absolute path for the H.264 .mp4 output
    baseline_frames : frame count of the reference camera in this trial
    ledger          : shared LedgerWriter instance (thread-safe)
    crf             : H.264 CRF; 15 = high quality, noticeably smaller than MJPEG
    gop             : H.264 GOP; 1 = all-keyframe (no B-frame temporal smearing)
    preset          : H.264 preset; "slow" = better compression at cost of CPU time
    end_frame       : if set, encode only this many frames (auto-crop for sync)

    Returns
    -------
    A human-readable status string logged by the main thread.
    """
    cam_name = derive_camera_name(src_avi.stem)
    label    = f"{src_avi.parent.name}/{src_avi.name}"

    # ── Resume / skip check ───────────────────────────────────────────────────
    mp4_done = dst_mp4.exists() and dst_mp4.stat().st_size > 0
    if mp4_done:
        return f"[SKIP] {label}  →  already complete"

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
    try:
        convert_avi_to_mp4(src_avi, dst_mp4, crf, gop, "yuv420p", preset, end_frame)
        mp4_ok = True
        logger.info("  [CV✓]  %s  done", dst_mp4.name)
    except subprocess.CalledProcessError as exc:
        error_msg = f"FFmpeg error:\n{exc.stderr[-2000:]}"
        logger.error("  [CV✗]  %s: %s", label, error_msg)
    except subprocess.TimeoutExpired:
        error_msg = "FFmpeg timed out"
        logger.error("  [CV✗]  %s: %s", label, error_msg)
    except Exception as exc:
        error_msg = f"Unexpected error: {exc}"
        logger.error("  [CV✗]  %s: %s", label, error_msg)

    elapsed = time.perf_counter() - t_start

    # ── Post-conversion auditing ──────────────────────────────────────────────
    mp4_frames     = count_frames(dst_mp4) if mp4_ok else -1
    frame_mismatch = (avi_frames - mp4_frames) if (mp4_ok and avi_frames >= 0 and mp4_frames >= 0) else -1
    mp4_size       = size_mb(dst_mp4) if mp4_ok else -1.0

    # ── SSIM: structural similarity vs source ────────────────────────────────
    if mp4_ok:
        logger.info("  [SSIM] Computing structural similarity for %s …", dst_mp4.name)
    ssim_val = calculate_ssim(src_avi, dst_mp4) if mp4_ok else -1.0
    if mp4_ok:
        logger.info("  [SSIM] %s  All=%.6f", dst_mp4.name, ssim_val if ssim_val >= 0 else float("nan"))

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
        "SSIM":                       f"{ssim_val:.6f}" if ssim_val >= 0 else "ERROR",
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
#  TRIAL-LEVEL ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def discover_trial_tasks(
    trial_src: Path,
    trial_converted: Path,
) -> list[dict]:
    """
    Inspect one Trial folder and return a list of conversion task descriptors.

    Each descriptor contains all parameters needed by ``process_one_avi()``.
    The inter-camera baseline frame count is computed by probing all source
    .avi files sequentially before any parallel tasks are submitted.

    Where cameras have unequal frame counts the MINIMUM frame count across all
    cameras is calculated and passed as ``end_frame`` so every H.264 output is
    trimmed to the same length (time-synchronised).  The source AVIs are never
    modified; only the output MP4s are cropped.

    Outputs go to ``trial_converted`` along with copies of auxiliary
    ``.txt`` / ``.mat`` files.

    Returns an empty list if no .avi files are found in *trial_src*.
    """
    avi_files = sorted(trial_src.glob("*.avi"))
    if not avi_files:
        return []

    logger.info("\n[TRIAL] %s  (%d .avi file(s))", trial_src, len(avi_files))

    # Identify the baseline (first cam, or cam-0 if present)
    baseline_file: Path = next(
        (f for f in avi_files if re.search(r"cam[-_]?0", f.stem, re.IGNORECASE)),
        avi_files[0],
    )
    logger.info("  Baseline camera: %s", baseline_file.name)

    # Sequential pre-flight probe for inter-camera mismatch detection
    cam_frame_counts: dict[Path, int] = {}
    for avi in avi_files:
        n = count_frames(avi)
        cam_frame_counts[avi] = n
        logger.info("  Pre-flight frames: %s → %d", avi.name, n)

    baseline_frames = cam_frame_counts[baseline_file]

    # ── Compute minimum valid frame count (auto-sync crop target) ─────────────
    valid_counts = [n for n in cam_frame_counts.values() if n >= 0]
    min_frames   = min(valid_counts) if valid_counts else -1

    # Log a detailed mismatch summary if any camera differs
    has_mismatch = any(n != min_frames for n in cam_frame_counts.values() if n >= 0)
    if has_mismatch:
        logger.warning(
            "\n  ╔══ FRAME MISMATCH IN TRIAL: %s ══╗",
            trial_src.name,
        )
        for avi, n_frames in cam_frame_counts.items():
            cam = derive_camera_name(avi.stem)
            if n_frames < 0:
                logger.warning("  ║  %-18s  ffprobe failed — skipping crop", cam)
            elif n_frames == min_frames:
                logger.warning("  ║  %-18s  %6d frames  [SHORTEST — reference]", cam, n_frames)
            else:
                lost = n_frames - min_frames
                logger.warning(
                    "  ║  %-18s  %6d frames  → will CROP %d tail frames to sync",
                    cam, n_frames, lost,
                )
        logger.warning("  ╚══ Sync target: %d frames ════════════════════════╝", min_frames)
    else:
        for avi, n_frames in cam_frame_counts.items():
            if avi == baseline_file:
                logger.info("    %s: %d frames  [BASELINE]", avi.name, n_frames)
            else:
                logger.info("    %s: %d frames  (Δ%+d)", avi.name, n_frames, n_frames - baseline_frames)

    # Mirror auxiliary files into the converted destination
    trial_converted.mkdir(parents=True, exist_ok=True)
    mirror_aux_files(trial_src, trial_converted)

    # Build task list — each .avi gets a dedicated MP4, with end_frame when needed
    tasks: list[dict] = []
    for avi in avi_files:
        dst_mp4    = trial_converted / (avi.stem + ".mp4")
        n_frames   = cam_frame_counts[avi]
        needs_crop = (n_frames >= 0 and min_frames >= 0 and n_frames > min_frames)
        lost_frames = (n_frames - min_frames) if needs_crop else 0
        tasks.append({
            "src_avi":         avi,
            "dst_mp4":         dst_mp4,
            "baseline_frames": baseline_frames,
            "end_frame":       min_frames if needs_crop else None,
            # Crop-tracking fields returned to the caller for the diagnostic plot
            "trial_name":      trial_src.name,
            "camera_name":     derive_camera_name(avi.stem),
            "lost_frames":     lost_frames,
        })

    return tasks


# ══════════════════════════════════════════════════════════════════════════════
#  SANITY CHECKS
# ══════════════════════════════════════════════════════════════════════════════

def _check_fftools() -> None:
    """Verify that ffmpeg and ffprobe are accessible; exit immediately if not."""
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
                "  Resolution options:\n"
                "    conda install -c conda-forge ffmpeg\n"
                "    pip install imageio-ffmpeg",
                tool_name,
            )
            sys.exit(1)
    logger.info("ffmpeg  → %s", FFMPEG)
    logger.info("ffprobe → %s", FFPROBE)


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API  –  callable by run_pipeline.py
# ══════════════════════════════════════════════════════════════════════════════

def run_batch_ingestion(
    source_root: Path,
    analysis_root: Path,
    max_workers: int,
    crf: int = 15,
    gop: int = 1,
    preset: str = "slow",
) -> List[dict]:
    """
    Walk *source_root* and convert every .avi found under the expected
    ``YYYY-MM-DD / Experiment_Name / Trial_Name`` hierarchy to H.264 MP4.

    Parameters
    ----------
    source_root:
        Root directory containing the raw .avi recordings.
        Must follow: ``source_root / YYYY-MM-DD / Experiment_Name / Trial_Name / *.avi``
    analysis_root:
        Root directory for converted H.264 MP4 files.
        The source hierarchy is mirrored exactly under this root.
        A crash-safe CSV ledger is written here as ``conversion_ledger.csv``.
    max_workers:
        Maximum number of .avi files to convert concurrently.
    crf:
        H.264 CRF.  15 = high quality, significantly smaller than MJPEG AVI.
        Range: 0 (lossless) – 51 (worst quality).  Default: 15.
    preset:
        H.264 encoder preset controlling speed vs compression trade-off.
        "slow" gives better file-size reduction than "medium" at the cost of
        longer encode time.  Default: "slow".
    gop:
        H.264 GOP.  1 = all-keyframe (every frame independently seekable).  Default: 1.

    Returns
    -------
    list[dict]
        One record per camera-trial where frames were auto-cropped for
        synchronisation.  Each record contains:
        ``{trial_name, camera_name, lost_frames}``.
        An empty list is returned when all cameras in all trials had matching
        frame counts (no cropping needed).  The caller (orchestrator) uses this
        list to generate the frame-loss diagnostic scatter plot.

    Raises
    ------
    SystemExit
        If ``source_root`` does not exist, or if ffmpeg / ffprobe are missing.

    Notes
    -----
    **Naming convention enforcement**: date-level directory names that do not
    match ``^\\d{4}-\\d{2}-\\d{2}$`` produce a ``WARNING`` log entry and are
    skipped entirely.  This prevents silent processing of misorganised data.
    """
    source_root   = Path(source_root).resolve()
    analysis_root = Path(analysis_root).resolve()

    logger.info("=" * 72)
    logger.info("  Parallel Video Conversion Pipeline")
    logger.info("  AVI (MJPEG)  ->  MP4 (H.264 CRF %d / preset %s)", crf, preset)
    logger.info("=" * 72)
    logger.info("  source_root   : %s", source_root)
    logger.info("  analysis_root : %s", analysis_root)
    logger.info("  max_workers   : %d", max_workers)
    logger.info("  crf           : %d", crf)
    logger.info("  gop           : %d  (all-keyframe)", gop)
    logger.info("  preset        : %s", preset)
    logger.info("  pix_fmt       : yuv420p (fixed)")
    logger.info("=" * 72)

    if not source_root.exists():
        logger.critical("source_root does not exist: %s", source_root)
        sys.exit(1)

    _check_fftools()

    analysis_root.mkdir(parents=True, exist_ok=True)
    ledger_path = analysis_root / LEDGER_FILENAME

    ledger = LedgerWriter(ledger_path)
    ledger.start()

    # Accumulates crop records across all trials for the diagnostic plot
    all_crop_data: List[dict] = []

    # ─────────────────────────────────────────────────────────────────────────
    # Streaming design: the ThreadPoolExecutor is opened BEFORE the directory
    # walk so that conversion workers start as soon as the first trial is
    # discovered.  The main thread submits tasks and scans concurrently;
    # results are collected after the walk is complete.
    # This is critical for large datasets (hundreds of trials) where a
    # "scan-all-first" approach would delay the first conversion by minutes.
    # ─────────────────────────────────────────────────────────────────────────
    future_to_label: dict = {}
    completed = 0
    failed    = 0
    wall_t0   = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:

        # ── Phase 1: Walk + submit ────────────────────────────────────────────
        for date_dir in sorted(source_root.iterdir()):
            if not date_dir.is_dir():
                continue

            # ── Naming convention: date folder must be YYYY-MM-DD ─────────────
            if not _DATE_DIR_RE.match(date_dir.name):
                logger.warning(
                    "Skipping '%s': directory name does not match the required "
                    "date format YYYY-MM-DD (e.g. 2024-01-15).  "
                    "Rename the folder to proceed.",
                    date_dir,
                )
                continue

            for exp_dir in sorted(date_dir.iterdir()):
                if not exp_dir.is_dir():
                    continue
                for trial_dir in sorted(exp_dir.iterdir()):
                    if not trial_dir.is_dir():
                        continue
                    rel_path        = trial_dir.relative_to(source_root)
                    trial_converted = analysis_root / rel_path
                    try:
                        tasks = discover_trial_tasks(
                            trial_dir, trial_converted
                        )
                    except Exception as exc:
                        logger.error(
                            "Failed to scan trial %s: %s", trial_dir, exc
                        )
                        continue

                    # Collect crop records for the diagnostic plot
                    for task in tasks:
                        if task.get("lost_frames", 0) > 0:
                            all_crop_data.append({
                                "trial_name":  task["trial_name"],
                                "camera_name": task["camera_name"],
                                "lost_frames": task["lost_frames"],
                            })

                    # Submit immediately — workers start while scan continues
                    for task in tasks:
                        future = pool.submit(
                            process_one_avi,
                            task["src_avi"],
                            task["dst_mp4"],
                            task["baseline_frames"],
                            ledger,
                            crf,
                            gop,
                            preset,
                            task.get("end_frame"),
                        )
                        future_to_label[future] = task["src_avi"].name

        total = len(future_to_label)
        logger.info("All trials scanned. Total conversion tasks: %d", total)

        if total == 0:
            logger.info("Nothing to do. Exiting.")
            ledger.stop()
            return

        # ── Phase 2: Collect results ──────────────────────────────────────────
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
            except Exception as exc:
                logger.error("Unhandled exception for %s: %s", label, exc)
                failed += 1

    ledger.stop()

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

    return all_crop_data
