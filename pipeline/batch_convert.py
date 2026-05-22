#!/usr/bin/env python3
"""
batch_convert.py  –  Two-Stage Parallel Video Conversion Pipeline
=================================================================

PURPOSE
-------
Batch-convert 3-camera 8-bit grayscale MJPEG .avi recordings through a
two-stage pipeline optimised for long-term archiving and behavioural
pose-estimation workflows (DeepLabCut, Lightning Pose, Anipose):

  Stage 1 │ AVI (MJPEG)  →  MKV (FFV1 lossless)   ← archival master
  Stage 2 │ MKV (FFV1)   →  MP4 (H.264 CRF 15)    ← working derivative

DIRECTORY LAYOUT REQUIRED
--------------------------
  source_root / YYYY-MM-DD / Experiment_Name / Trial_Name / *.avi

  The date folder MUST match the regex ``^\\d{4}-\\d{2}-\\d{2}$``.
  Folders that violate this convention are logged and skipped.

OUTPUTS
-------
  archive_root / YYYY-MM-DD / Experiment / Trial /
      <stem>.mkv          – lossless FFV1 archive
      *.txt / *.mat       – copied verbatim

  analysis_root / YYYY-MM-DD / Experiment / Trial /
      <stem>.mp4          – H.264 working copy (CRF N, yuv420p, GOP N)
      *.txt / *.mat       – copied verbatim

CSV LEDGER
----------
  archive_root/conversion_ledger.csv  – one row per .avi, written immediately
  after each file finishes (crash-safe).

PUBLIC API
----------
  run_batch_ingestion(source_root, archive_root, analysis_root,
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
from typing import Optional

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
    "Archive_MKV",
    "Analysis_MP4",
    "Camera_Name",
    "AVI_Frames",
    "MKV_Frames",
    "MP4_Frames",
    "Post_Conversion_Mismatch",    # AVI_Frames − MP4_Frames  (0 = perfect)
    "Trial_Cam_Mismatch",           # this cam's frames − cam-0 baseline frames
    "SSIM_Score_AVI_vs_MP4",
    "AVI_Size_MB",
    "MKV_Size_MB",
    "MP4_Size_MB",
    "Total_Process_Time_Seconds",
    "CRF_Used",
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
    making it fast and accurate for both MJPEG AVI and FFV1 MKV containers.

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
#  FFMPEG  – STAGE 1: AVI → FFV1 MKV (lossless archive)
# ══════════════════════════════════════════════════════════════════════════════

def convert_avi_to_ffv1(src_avi: Path, dst_mkv: Path) -> None:
    """Stage 1: Convert MJPEG .avi to lossless FFV1 .mkv."""
    cmd = [
        FFMPEG,
        "-y",
        "-i", str(src_avi),
        "-c:v", "ffv1",
        "-level", "3",
        "-g", "1",
        "-pix_fmt", "gray",
        "-fps_mode", "passthrough",
        "-an",
        str(dst_mkv),
    ]
    _run(cmd)


# ══════════════════════════════════════════════════════════════════════════════
#  FFMPEG  – STAGE 2: FFV1 MKV → H.264 MP4 (working derivative)
# ══════════════════════════════════════════════════════════════════════════════

def convert_ffv1_to_h264(src_mkv: Path, dst_mp4: Path, crf: int, gop: int) -> None:
    """Stage 2: Convert FFV1 .mkv to H.264 .mp4."""
    cmd = [
        FFMPEG,
        "-y",
        "-i", str(src_mkv),
        "-c:v", "libx264",
        "-crf", str(crf),
        "-g", str(gop),
        "-pix_fmt", "yuv420p",
        "-fps_mode", "passthrough",
        "-an",
        "-movflags", "+faststart",
        str(dst_mp4),
    ]
    _run(cmd)


# ══════════════════════════════════════════════════════════════════════════════
#  FFMPEG  – SSIM QUALITY AUDIT
# ══════════════════════════════════════════════════════════════════════════════

def compute_ssim(reference: Path, distorted: Path) -> float:
    """
    Compute SSIM between *reference* and *distorted* using FFmpeg's ssim filter.
    Returns the SSIM value in [0, 1], or -1.0 on any failure.
    """
    cmd = [
        FFMPEG,
        "-i", str(reference),
        "-i", str(distorted),
        "-lavfi", "ssim",
        "-f", "null",
        os.devnull,
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,
            **_POPEN_FLAGS,
        )
        match = re.search(r"All:([\d.]+)", result.stderr)
        if match:
            return float(match.group(1))
        logger.warning("Could not parse SSIM from FFmpeg output for %s", distorted.name)
        return -1.0
    except subprocess.TimeoutExpired:
        logger.warning("SSIM computation timed out for %s", distorted.name)
        return -1.0
    except Exception as exc:
        logger.warning("SSIM computation failed for %s: %s", distorted.name, exc)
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
    dst_mkv: Path,
    dst_mp4: Path,
    baseline_frames: int,
    ledger: LedgerWriter,
    crf: int,
    gop: int,
) -> str:
    """
    Convert one source .avi through the full two-stage pipeline.

    Outputs are routed to two separate destination trees:
      - Stage 1 (FFV1 MKV) → ``dst_mkv``  (inside archive_root)
      - Stage 2 (H.264 MP4) → ``dst_mp4``  (inside analysis_root)

    Parameters
    ----------
    src_avi         : absolute path to the source MJPEG .avi
    dst_mkv         : absolute path for the Stage-1 FFV1 .mkv output (archive)
    dst_mp4         : absolute path for the Stage-2 H.264 .mp4 output (analysis)
    baseline_frames : frame count of the reference camera in this trial
    ledger          : shared LedgerWriter instance (thread-safe)
    crf             : H.264 CRF value to use in Stage 2
    gop             : H.264 keyframe interval (GOP size) for Stage 2

    Returns
    -------
    A human-readable status string logged by the main thread.
    """
    cam_name = derive_camera_name(src_avi.stem)
    label    = f"{src_avi.parent.name}/{src_avi.name}"

    # ── Resume / skip check ───────────────────────────────────────────────────
    mkv_done = dst_mkv.exists() and dst_mkv.stat().st_size > 0
    mp4_done = dst_mp4.exists() and dst_mp4.stat().st_size > 0
    if mkv_done and mp4_done:
        return f"[SKIP] {label}  →  already complete"

    # ── Pre-conversion: count source frames and measure file size ─────────────
    logger.info("  [PROBE] Counting frames: %s …", src_avi.name)
    avi_frames = count_frames(src_avi)
    avi_size   = size_mb(src_avi)
    trial_cam_mismatch = (avi_frames - baseline_frames) if baseline_frames >= 0 else -1

    t_start = time.perf_counter()
    mkv_ok  = False
    mp4_ok  = False
    error_msg: str = ""

    # ═════════════════════════════════════════════════════════════════════════
    #  STAGE 1: MJPEG AVI  →  FFV1 MKV  (archive_root)
    # ═════════════════════════════════════════════════════════════════════════
    if not mkv_done:
        dst_mkv.parent.mkdir(parents=True, exist_ok=True)
        logger.info("  [S1]   %s  →  %s  (FFV1 lossless) …", src_avi.name, dst_mkv.name)
        try:
            convert_avi_to_ffv1(src_avi, dst_mkv)
            mkv_ok = True
            logger.info("  [S1✓]  %s  done", dst_mkv.name)
        except subprocess.CalledProcessError as exc:
            error_msg = f"Stage-1 FFmpeg error:\n{exc.stderr[-2000:]}"
            logger.error("  [S1✗]  %s: %s", label, error_msg)
        except subprocess.TimeoutExpired:
            error_msg = "Stage-1 FFmpeg timed out"
            logger.error("  [S1✗]  %s: %s", label, error_msg)
        except Exception as exc:
            error_msg = f"Stage-1 unexpected error: {exc}"
            logger.error("  [S1✗]  %s: %s", label, error_msg)
    else:
        mkv_ok = True
        logger.info("  [S1-]  %s  already exists, skipping Stage 1", dst_mkv.name)

    # ═════════════════════════════════════════════════════════════════════════
    #  STAGE 2: FFV1 MKV  →  H.264 MP4  (analysis_root)
    # ═════════════════════════════════════════════════════════════════════════
    if mkv_ok and not mp4_done:
        dst_mp4.parent.mkdir(parents=True, exist_ok=True)
        logger.info("  [S2]   %s  →  %s  (H.264 CRF %d) …", dst_mkv.name, dst_mp4.name, crf)
        try:
            convert_ffv1_to_h264(dst_mkv, dst_mp4, crf, gop)
            mp4_ok = True
            logger.info("  [S2✓]  %s  done", dst_mp4.name)
        except subprocess.CalledProcessError as exc:
            error_msg = f"Stage-2 FFmpeg error:\n{exc.stderr[-2000:]}"
            logger.error("  [S2✗]  %s: %s", label, error_msg)
        except subprocess.TimeoutExpired:
            error_msg = "Stage-2 FFmpeg timed out"
            logger.error("  [S2✗]  %s: %s", label, error_msg)
        except Exception as exc:
            error_msg = f"Stage-2 unexpected error: {exc}"
            logger.error("  [S2✗]  %s: %s", label, error_msg)
    elif mkv_ok and mp4_done:
        mp4_ok = True
        logger.info("  [S2-]  %s  already exists, skipping Stage 2", dst_mp4.name)

    elapsed = time.perf_counter() - t_start

    # ── Post-conversion auditing ──────────────────────────────────────────────
    mkv_frames    = count_frames(dst_mkv) if mkv_ok else -1
    mp4_frames    = count_frames(dst_mp4) if mp4_ok else -1
    post_mismatch = (avi_frames - mp4_frames) if (mp4_ok and avi_frames >= 0 and mp4_frames >= 0) else -1
    mkv_size      = size_mb(dst_mkv) if mkv_ok else -1.0
    mp4_size      = size_mb(dst_mp4) if mp4_ok else -1.0

    if mp4_ok:
        logger.info("  [SSIM] Computing AVI vs MP4 structural similarity …")
    ssim_score = compute_ssim(src_avi, dst_mp4) if mp4_ok else -1.0

    # ── Build and submit the ledger row ───────────────────────────────────────
    def _fmt_float(v: float) -> str:
        return f"{v:.6f}" if v >= 0 else "ERROR"

    def _fmt_size(v: float) -> str:
        return f"{v:.3f}" if v >= 0 else "ERROR"

    row: dict = {
        "Source_AVI":                 str(src_avi),
        "Archive_MKV":                str(dst_mkv),
        "Analysis_MP4":               str(dst_mp4),
        "Camera_Name":                cam_name,
        "AVI_Frames":                 avi_frames if avi_frames >= 0 else "ERROR",
        "MKV_Frames":                 mkv_frames if mkv_frames >= 0 else "ERROR",
        "MP4_Frames":                 mp4_frames if mp4_frames >= 0 else "ERROR",
        "Post_Conversion_Mismatch":   post_mismatch if post_mismatch >= 0 else "ERROR",
        "Trial_Cam_Mismatch":         trial_cam_mismatch if trial_cam_mismatch >= 0 else "ERROR",
        "SSIM_Score_AVI_vs_MP4":      _fmt_float(ssim_score),
        "AVI_Size_MB":                _fmt_size(avi_size),
        "MKV_Size_MB":                _fmt_size(mkv_size),
        "MP4_Size_MB":                _fmt_size(mp4_size),
        "Total_Process_Time_Seconds": f"{elapsed:.2f}",
        "CRF_Used":                   crf,
    }
    ledger.submit(row)

    status = "OK" if (mkv_ok and mp4_ok) else "FAILED"
    return (
        f"[{status}] {label}  |  "
        f"frames AVI={avi_frames} MKV={mkv_frames} MP4={mp4_frames}  |  "
        f"mismatch={post_mismatch}  |  SSIM={ssim_score:.6f}  |  "
        f"time={elapsed:.1f}s"
    )


# ══════════════════════════════════════════════════════════════════════════════
#  TRIAL-LEVEL ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def discover_trial_tasks(
    trial_src: Path,
    trial_archive: Path,
    trial_analysis: Path,
) -> list[dict]:
    """
    Inspect one Trial folder and return a list of conversion task descriptors.

    Each descriptor contains all parameters needed by ``process_one_avi()``.
    The inter-camera baseline frame count is computed by probing all source
    .avi files sequentially before any parallel tasks are submitted.

    Outputs are routed to two separate destination trees:
      - ``trial_archive``  → FFV1 MKV (archival master)
      - ``trial_analysis`` → H.264 MP4 (working derivative)

    Both trees also receive copies of auxiliary ``.txt`` / ``.mat`` files.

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

    for avi, n_frames in cam_frame_counts.items():
        if avi == baseline_file:
            logger.info("    %s: %d frames  [BASELINE]", avi.name, n_frames)
        else:
            mismatch = n_frames - baseline_frames
            flag = "  ← MISMATCH" if mismatch != 0 else ""
            logger.info("    %s: %d frames  (Δ%+d)%s", avi.name, n_frames, mismatch, flag)

    # Mirror auxiliary files into both destination trees
    trial_archive.mkdir(parents=True, exist_ok=True)
    trial_analysis.mkdir(parents=True, exist_ok=True)
    mirror_aux_files(trial_src, trial_archive)
    mirror_aux_files(trial_src, trial_analysis)

    # Build task list — each .avi gets a dedicated MKV (archive) and MP4 (analysis)
    tasks: list[dict] = []
    for avi in avi_files:
        dst_mkv = trial_archive / (avi.stem + ".mkv")
        dst_mp4 = trial_analysis / (avi.stem + ".mp4")
        tasks.append({
            "src_avi":         avi,
            "dst_mkv":         dst_mkv,
            "dst_mp4":         dst_mp4,
            "baseline_frames": baseline_frames,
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
    archive_root: Path,
    analysis_root: Path,
    max_workers: int,
    crf: int,
    gop: int,
) -> None:
    """
    Walk *source_root* and convert every .avi found under the expected
    ``YYYY-MM-DD / Experiment_Name / Trial_Name`` hierarchy.

    Outputs are split into two separate destination trees:

    - **archive_root** receives lossless FFV1 ``.mkv`` files and copies of
      all ``.txt`` / ``.mat`` auxiliary files.  A crash-safe CSV ledger is
      written here as ``conversion_ledger.csv``.
    - **analysis_root** receives H.264 ``.mp4`` files and copies of all
      ``.txt`` / ``.mat`` auxiliary files.

    Parameters
    ----------
    source_root:
        Root directory containing the raw .avi recordings.
        Must follow: ``source_root / YYYY-MM-DD / Experiment_Name / Trial_Name / *.avi``
    archive_root:
        Root directory for lossless FFV1 MKV archival masters.
        The source hierarchy is mirrored exactly under this root.
    analysis_root:
        Root directory for H.264 MP4 working derivatives.
        The source hierarchy is mirrored exactly under this root.
    max_workers:
        Maximum number of .avi files to convert concurrently.
        Each worker slot runs two sequential FFmpeg processes (Stage 1 → 2).
    crf:
        H.264 Constant Rate Factor for Stage 2.  15 = visually lossless for
        8-bit grayscale.  Range: 0 (lossless) – 51 (worst quality).
    gop:
        H.264 keyframe interval (frames) for Stage 2.  30 enables exact
        frame-seeking in DeepLabCut and similar tools.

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
    archive_root  = Path(archive_root).resolve()
    analysis_root = Path(analysis_root).resolve()

    logger.info("=" * 72)
    logger.info("  Two-Stage Parallel Video Conversion Pipeline")
    logger.info("  AVI (MJPEG)  →  MKV (FFV1 lossless)  →  MP4 (H.264)")
    logger.info("=" * 72)
    logger.info("  source_root   : %s", source_root)
    logger.info("  archive_root  : %s", archive_root)
    logger.info("  analysis_root : %s", analysis_root)
    logger.info("  max_workers   : %d", max_workers)
    logger.info("  H264 CRF      : %d", crf)
    logger.info("  H264 GOP      : %d", gop)
    logger.info("=" * 72)

    if not source_root.exists():
        logger.critical("source_root does not exist: %s", source_root)
        sys.exit(1)

    _check_fftools()

    archive_root.mkdir(parents=True, exist_ok=True)
    analysis_root.mkdir(parents=True, exist_ok=True)
    ledger_path = archive_root / LEDGER_FILENAME

    ledger = LedgerWriter(ledger_path)
    ledger.start()

    # ─────────────────────────────────────────────────────────────────────────
    # Walk source_root / YYYY-MM-DD / Experiment_Name / Trial_Name
    # with date-folder naming-convention enforcement.
    # ─────────────────────────────────────────────────────────────────────────
    all_tasks: list[dict] = []

    for date_dir in sorted(source_root.iterdir()):
        if not date_dir.is_dir():
            continue

        # ── Naming convention: date folder must be YYYY-MM-DD ─────────────────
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
                # Mirror directory structure in both destination trees
                rel_path      = trial_dir.relative_to(source_root)
                trial_archive = archive_root  / rel_path
                trial_analysis = analysis_root / rel_path
                try:
                    tasks = discover_trial_tasks(trial_dir, trial_archive, trial_analysis)
                    all_tasks.extend(tasks)
                except Exception as exc:
                    logger.error("Failed to scan trial %s: %s", trial_dir, exc)

    total = len(all_tasks)
    logger.info("Total conversion tasks queued: %d", total)
    if total == 0:
        logger.info("Nothing to do. Exiting.")
        ledger.stop()
        return

    # ─────────────────────────────────────────────────────────────────────────
    # Parallel execution via ThreadPoolExecutor
    # ─────────────────────────────────────────────────────────────────────────
    completed = 0
    failed    = 0
    wall_t0   = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_label = {
            pool.submit(
                process_one_avi,
                task["src_avi"],
                task["dst_mkv"],
                task["dst_mp4"],
                task["baseline_frames"],
                ledger,
                crf,
                gop,
            ): task["src_avi"].name
            for task in all_tasks
        }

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

    logger.info("=" * 72)
    logger.info("  BATCH COMPLETE")
    logger.info("  Total files processed : %d", total)
    logger.info("  Successful            : %d", completed)
    logger.info("  Failed / Skipped      : %d", failed)
    logger.info("  Wall-clock time       : %02dh %02dm %02ds", hours, minutes, secs)
    logger.info("  Archive ledger        : %s", ledger_path)
    logger.info("=" * 72)
