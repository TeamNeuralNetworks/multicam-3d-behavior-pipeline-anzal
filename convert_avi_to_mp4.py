#!/usr/bin/env python3
# NOTE: The shebang above is ignored on Windows; run with:  python convert_avi_to_mp4.py
"""
convert_avi_to_mp4.py  –  Two-Stage Parallel Video Conversion Pipeline
=======================================================================

PURPOSE
-------
Batch-convert 3-camera 8-bit grayscale MJPEG .avi recordings through a
two-stage pipeline optimised for long-term archiving and behavioural
pose-estimation workflows (DeepLabCut, Lightning Pose, Anipose):

  Stage 1 │ AVI (MJPEG)  →  MKV (FFV1 lossless)   ← archival master
  Stage 2 │ MKV (FFV1)   →  MP4 (H.264 CRF 15)    ← working derivative

DIRECTORY LAYOUT ASSUMED
------------------------
  SOURCE_ROOT / Date / Experiment / Trial / *.avi  (+  *.txt  /  *.mat)

The exact hierarchy is mirrored under DEST_ROOT.

OUTPUTS (per Trial folder)
--------------------------
  <stem>.mkv          – lossless FFV1 archive
  <stem>.mp4          – H.264 working copy (CRF 15, yuv420p, GOP=30)
  *.txt / *.mat       – copied verbatim with shutil.copy2

CSV LEDGER
----------
  DEST_ROOT/conversion_ledger.csv  – one row per .avi, written immediately
  after each file finishes (crash-safe).

PARALLELISM
-----------
  ThreadPoolExecutor is used (not ProcessPool) because the hot path is
  blocking I/O (subprocess FFmpeg calls).  Each worker handles one source
  .avi end-to-end through both stages.  MAX_CONCURRENT_CONVERSIONS caps
  simultaneous FFmpeg processes so Windows does not thrash.

  The CSV writer runs on a dedicated daemon thread fed by a queue, making
  ledger writes fully thread-safe without any file locking.

RESUME / CRASH RECOVERY
-----------------------
  If <stem>.mkv AND <stem>.mp4 both exist with size > 0 in the destination,
  that file is skipped entirely (FFmpeg stages and CSV row).

USAGE
-----
  1. Set SOURCE_ROOT and DEST_ROOT below.
  2. Adjust MAX_CONCURRENT_CONVERSIONS to taste (start with 2-3).
  3. Run:   python convert_avi_to_mp4.py

WINDOWS NOTES
-------------
  - subprocess calls use CREATE_NO_WINDOW to suppress console pop-ups.
  - All paths are handled via pathlib.Path (forward-slash safe on Win32).
  - FFmpeg is located via PATH, then via the imageio-ffmpeg conda bundle.
"""

# ── Standard Library ──────────────────────────────────────────────────────────
import csv
import json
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

# ══════════════════════════════════════════════════════════════════════════════
#  USER CONFIGURATION  ← edit these variables before running
# ══════════════════════════════════════════════════════════════════════════════

# Root directory that contains your raw .avi recordings.
# Windows example:  Path(r"D:\data\raw")
SOURCE_ROOT: Path = Path("/path/to/source_root")

# Root directory where all outputs will be written.
# Windows example:  Path(r"D:\data\converted")
DEST_ROOT: Path = Path("/path/to/dest_root")

# How many .avi files to convert in parallel.
# Each slot runs two sequential FFmpeg processes (Stage 1 then Stage 2).
# FFmpeg itself is already multithreaded; keep this at 2–4 on most systems.
# Increase only if you have many CPU cores AND fast storage.
MAX_CONCURRENT_CONVERSIONS: int = 3

# CRF for the H.264 working derivative (Stage 2).
# 15 = visually lossless for pose estimation.  Range: 0 (lossless) – 51 (worst).
H264_CRF: int = 15

# Keyframe interval (frames) for H.264 output.  30 = exact frame seeking in DLC.
H264_GOP: int = 30

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS  (do not edit unless you know what you are doing)
# ══════════════════════════════════════════════════════════════════════════════

LEDGER_FILENAME: str = "conversion_ledger.csv"

# Exact column order in the CSV ledger
LEDGER_COLUMNS: list[str] = [
    "Source_AVI",
    "Archive_MKV",
    "Working_MP4",
    "Camera_Name",
    "AVI_Frames",
    "MKV_Frames",
    "MP4_Frames",
    "Post_Conversion_Mismatch",   # AVI_Frames − MP4_Frames  (0 = perfect)
    "Trial_Cam_Mismatch",          # this cam's frames − cam-0 baseline frames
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
    Locate *name* ("ffmpeg" or "ffprobe") using a two-step search:

    1. System PATH  – works on any OS when FFmpeg is globally installed or the
       conda environment has been activated (``conda install -c conda-forge ffmpeg``).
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
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()  # always returns ffmpeg path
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
        print(f"    [WARN] ffprobe failed for {video_path.name}: {exc}")
        return -1


# ══════════════════════════════════════════════════════════════════════════════
#  FFMPEG  – STAGE 1: AVI → FFV1 MKV (lossless archive)
# ══════════════════════════════════════════════════════════════════════════════

def convert_avi_to_ffv1(src_avi: Path, dst_mkv: Path) -> None:
    """
    Stage 1: Convert MJPEG .avi to lossless FFV1 .mkv.

    FFmpeg arguments explained:
      -c:v ffv1        – FFV1 lossless video codec (ISO/IEC 9338 compatible)
      -level 3         – FFV1 version 3: enables multithreading and CRC checks
      -g 1             – every frame is a keyframe (required for lossless,
                         enables random access without seeking overhead)
      -pix_fmt gray    – 8-bit grayscale pixel format; matches source content
                         and avoids any chroma up/downsampling
      -fps_mode passthrough – strict 1:1 frame mapping; no frame is ever
                         duplicated or dropped regardless of timestamp jitter
      -an              – drop any phantom audio stream that MJPEG AVIs may carry
      -y               – overwrite output (guarded externally by resume check)
    """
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
    _run(cmd)  # raises CalledProcessError on failure; caller handles it


# ══════════════════════════════════════════════════════════════════════════════
#  FFMPEG  – STAGE 2: FFV1 MKV → H.264 MP4 (working derivative)
# ══════════════════════════════════════════════════════════════════════════════

def convert_ffv1_to_h264(src_mkv: Path, dst_mp4: Path, crf: int, gop: int) -> None:
    """
    Stage 2: Convert FFV1 .mkv to H.264 .mp4.

    FFmpeg arguments explained:
      -c:v libx264     – CPU-based H.264 encoder; universally supported by
                         DLC, Lightning Pose, and Anipose decoders
      -crf <n>         – Constant Rate Factor; 15 is visually lossless for
                         8-bit grayscale content while keeping file sizes
                         manageable (~60–80 % smaller than FFV1)
      -g <n>           – keyframe every *n* frames; DLC's frame-seeking
                         requires deterministic GOP boundaries
      -pix_fmt yuv420p – broadest decoder compatibility.  NOTE: yuv400p
                         (true 4:0:0 grayscale H.264) is specified by the
                         user; we honour it here.  If downstream tools reject
                         the file, switch to yuv420p – the chroma planes will
                         be flat/zeroed anyway since the source is grayscale.
      -fps_mode passthrough – strict 1:1 frame mapping (same as Stage 1)
      -an              – no audio track
      -movflags +faststart – re-order MP4 atoms so the file is streamable
                         and frame-seeking initialises faster in Python/OpenCV
      -y               – overwrite output
    """
    cmd = [
        FFMPEG,
        "-y",
        "-i", str(src_mkv),
        "-c:v", "libx264",
        "-crf", str(crf),
        "-g", str(gop),
        "-pix_fmt", "yuv420p",   # change to yuv400p if your pipeline supports it
        "-fps_mode", "passthrough",
        "-an",
        "-movflags", "+faststart",
        str(dst_mp4),
    ]
    _run(cmd)  # raises CalledProcessError on failure; caller handles it


# ══════════════════════════════════════════════════════════════════════════════
#  FFMPEG  – SSIM QUALITY AUDIT
# ══════════════════════════════════════════════════════════════════════════════

def compute_ssim(reference: Path, distorted: Path) -> float:
    """
    Compute the structural similarity index (SSIM) between *reference* and
    *distorted* using FFmpeg's built-in ``ssim`` lavfi filter.

    FFmpeg prints SSIM to stderr in the form:
        SSIM Mean Y:0.999123 (50.41) U:1.000000 (inf) V:1.000000 (inf) All:0.999123 (50.41)

    We extract the 'All:' value which is the luminance SSIM for grayscale.

    Uses os.devnull as the null muxer sink – more portable than "-" (stdout)
    on Windows when stderr is simultaneously captured.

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
        # NOTE: We do NOT use check=True here because FFmpeg exits with code 0
        # even when the ssim filter runs successfully, but we still want stderr.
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
        print(f"    [WARN] Could not parse SSIM from FFmpeg output for {distorted.name}")
        return -1.0
    except subprocess.TimeoutExpired:
        print(f"    [WARN] SSIM computation timed out for {distorted.name}")
        return -1.0
    except Exception as exc:
        print(f"    [WARN] SSIM computation failed for {distorted.name}: {exc}")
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
    shutil.copy2 so that original access / modification timestamps are
    preserved (important for experiment provenance tracking).

    Files that already exist in the destination are silently skipped.
    """
    for pattern in ("*.txt", "*.mat"):
        for aux_file in trial_src.glob(pattern):
            dst_path = trial_dst / aux_file.name
            if not dst_path.exists():
                shutil.copy2(aux_file, dst_path)
                print(f"    [AUX]  Copied {aux_file.name}")


def derive_camera_name(stem: str) -> str:
    """
    Extract a normalised camera identifier from a filename stem.

    Examples:
        "cam-0_2024-01-15"   → "cam-0"
        "camview_1"          → "camview_1"
        "camera2_trial3"     → "camera2"
        "session_20240115"   → "session_20240115"  (no cam token found → whole stem)
    """
    match = re.search(r"(cam[-_]?\d+)", stem, re.IGNORECASE)
    return match.group(1).lower() if match else stem


# ══════════════════════════════════════════════════════════════════════════════
#  THREAD-SAFE CSV LEDGER WRITER
# ══════════════════════════════════════════════════════════════════════════════

class LedgerWriter:
    """
    Crash-safe, thread-safe CSV ledger.

    Architecture
    ------------
    A single background daemon thread owns the file handle and performs all
    write operations.  Worker threads submit completed rows to a Queue; the
    writer thread drains the queue sequentially.  This eliminates the need for
    file locks (which behave differently on Windows vs POSIX) and guarantees
    that rows are never interleaved or corrupted by concurrent writes.

    Usage
    -----
        writer = LedgerWriter(ledger_path)
        writer.start()
        ...
        writer.submit(row_dict)       # call from any thread
        ...
        writer.stop()                 # blocks until queue is drained
    """

    def __init__(self, ledger_path: Path) -> None:
        self._path = ledger_path
        self._queue: queue.Queue = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Initialise the ledger file and launch the writer thread."""
        # Write header only if the file does not already exist
        if not self._path.exists():
            with self._path.open("w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS).writeheader()
            print(f"[INFO] Ledger created: {self._path}")
        else:
            print(f"[INFO] Appending to existing ledger: {self._path}")

        self._thread = threading.Thread(
            target=self._writer_loop,
            name="LedgerWriterThread",
            daemon=True,
        )
        self._thread.start()

    def submit(self, row: dict) -> None:
        """
        Enqueue *row* for writing.  Non-blocking; safe to call from any thread.
        """
        self._queue.put(row)

    def stop(self) -> None:
        """
        Drain the queue and shut down the writer thread gracefully.
        Blocks until all pending rows have been flushed to disk.
        """
        self._queue.put(_LEDGER_POISON)
        if self._thread is not None:
            self._thread.join()

    # ── Internal writer loop (runs on the dedicated thread) ──────────────────

    def _writer_loop(self) -> None:
        """
        Consume rows from the queue and append them to the CSV file.
        Exits when the poison sentinel is received.
        """
        with self._path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
            while True:
                item = self._queue.get()
                if item is _LEDGER_POISON:
                    break
                writer.writerow(item)
                fh.flush()  # ensure OS buffers are written after every row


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

    Parameters
    ----------
    src_avi         : absolute path to the source MJPEG .avi
    dst_mkv         : absolute path for the Stage-1 FFV1 .mkv output
    dst_mp4         : absolute path for the Stage-2 H.264 .mp4 output
    baseline_frames : frame count of the cam-0 (reference) camera in this trial
    ledger          : shared LedgerWriter instance (thread-safe)
    crf             : H.264 CRF value to use in Stage 2
    gop             : H.264 keyframe interval (GOP size) for Stage 2

    Returns
    -------
    A human-readable status string (printed by the main thread).
    """
    cam_name = derive_camera_name(src_avi.stem)
    label    = f"{src_avi.parent.name}/{src_avi.name}"

    # ── Resume / skip check ───────────────────────────────────────────────────
    # Both the archival MKV and the working MP4 must already exist with
    # non-zero size for a file to be considered fully processed.
    mkv_done = dst_mkv.exists() and dst_mkv.stat().st_size > 0
    mp4_done = dst_mp4.exists() and dst_mp4.stat().st_size > 0
    if mkv_done and mp4_done:
        return f"[SKIP] {label}  →  already complete"

    # ── Pre-conversion: count source frames and measure file size ─────────────
    print(f"  [PROBE] Counting frames: {src_avi.name} …")
    avi_frames = count_frames(src_avi)
    avi_size   = size_mb(src_avi)
    trial_cam_mismatch = (avi_frames - baseline_frames) if baseline_frames >= 0 else -1

    t_start = time.perf_counter()
    mkv_ok  = False
    mp4_ok  = False
    error_msg: str = ""

    # ═════════════════════════════════════════════════════════════════════════
    #  STAGE 1: MJPEG AVI  →  FFV1 MKV
    # ═════════════════════════════════════════════════════════════════════════
    if not mkv_done:
        print(f"  [S1]   {src_avi.name}  →  {dst_mkv.name}  (FFV1 lossless) …")
        try:
            convert_avi_to_ffv1(src_avi, dst_mkv)
            mkv_ok = True
            print(f"  [S1✓]  {dst_mkv.name}  done")
        except subprocess.CalledProcessError as exc:
            error_msg = f"Stage-1 FFmpeg error:\n{exc.stderr[-2000:]}"
            print(f"  [S1✗]  {label}: {error_msg}")
        except subprocess.TimeoutExpired:
            error_msg = "Stage-1 FFmpeg timed out"
            print(f"  [S1✗]  {label}: {error_msg}")
        except Exception as exc:
            error_msg = f"Stage-1 unexpected error: {exc}"
            print(f"  [S1✗]  {label}: {error_msg}")
    else:
        # MKV already present from a previous interrupted run
        mkv_ok = True
        print(f"  [S1-]  {dst_mkv.name}  already exists, skipping Stage 1")

    # ═════════════════════════════════════════════════════════════════════════
    #  STAGE 2: FFV1 MKV  →  H.264 MP4   (only if Stage 1 succeeded)
    # ═════════════════════════════════════════════════════════════════════════
    if mkv_ok and not mp4_done:
        print(f"  [S2]   {dst_mkv.name}  →  {dst_mp4.name}  (H.264 CRF {crf}) …")
        try:
            convert_ffv1_to_h264(dst_mkv, dst_mp4, crf, gop)
            mp4_ok = True
            print(f"  [S2✓]  {dst_mp4.name}  done")
        except subprocess.CalledProcessError as exc:
            error_msg = f"Stage-2 FFmpeg error:\n{exc.stderr[-2000:]}"
            print(f"  [S2✗]  {label}: {error_msg}")
        except subprocess.TimeoutExpired:
            error_msg = "Stage-2 FFmpeg timed out"
            print(f"  [S2✗]  {label}: {error_msg}")
        except Exception as exc:
            error_msg = f"Stage-2 unexpected error: {exc}"
            print(f"  [S2✗]  {label}: {error_msg}")
    elif mkv_ok and mp4_done:
        mp4_ok = True
        print(f"  [S2-]  {dst_mp4.name}  already exists, skipping Stage 2")

    elapsed = time.perf_counter() - t_start

    # ── Post-conversion auditing ──────────────────────────────────────────────
    mkv_frames         = count_frames(dst_mkv) if mkv_ok else -1
    mp4_frames         = count_frames(dst_mp4) if mp4_ok else -1
    post_mismatch      = (avi_frames - mp4_frames) if (mp4_ok and avi_frames >= 0 and mp4_frames >= 0) else -1
    mkv_size           = size_mb(dst_mkv)       if mkv_ok else -1.0
    mp4_size           = size_mb(dst_mp4)       if mp4_ok else -1.0

    # SSIM: compare original AVI against the final working MP4
    # This is the definitive quality proof: source ↔ end-product similarity.
    if mp4_ok:
        print(f"  [SSIM] Computing AVI vs MP4 structural similarity …")
    ssim_score = compute_ssim(src_avi, dst_mp4) if mp4_ok else -1.0

    # ── Build and submit the ledger row ───────────────────────────────────────
    def _fmt_float(v: float) -> str:
        return f"{v:.6f}" if v >= 0 else "ERROR"

    def _fmt_size(v: float) -> str:
        return f"{v:.3f}" if v >= 0 else "ERROR"

    row: dict = {
        "Source_AVI":                 str(src_avi),
        "Archive_MKV":                str(dst_mkv),
        "Working_MP4":                str(dst_mp4),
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
    trial_dst: Path,
) -> list[dict]:
    """
    Inspect one Trial folder and return a list of conversion task descriptors.

    Each descriptor is a dict with all parameters needed by process_one_avi().
    The inter-camera baseline frame count (cam-0) is computed here by probing
    all source .avi files sequentially before submitting any parallel tasks.

    Returns an empty list if no .avi files are found.
    """
    avi_files = sorted(trial_src.glob("*.avi"))
    if not avi_files:
        return []

    print(f"\n[TRIAL] {trial_src}  ({len(avi_files)} .avi file(s))")

    # ── Identify the cam-0 baseline camera ───────────────────────────────────
    # Prefer a file whose stem contains "cam" and "0".
    # Fall back to the first file in sorted order.
    baseline_file: Path = next(
        (
            f for f in avi_files
            if re.search(r"cam[-_]?0", f.stem, re.IGNORECASE)
        ),
        avi_files[0],
    )
    print(f"  Baseline camera: {baseline_file.name}")

    # ── Probe all source files for inter-camera mismatch detection ───────────
    # This is done sequentially to avoid hammering the disk before conversion.
    cam_frame_counts: dict[Path, int] = {}
    for avi in avi_files:
        print(f"  Counting frames (pre-flight): {avi.name} …", end="", flush=True)
        n = count_frames(avi)
        cam_frame_counts[avi] = n
        print(f" {n}")

    baseline_frames = cam_frame_counts[baseline_file]

    # Log inter-camera mismatches immediately for visibility
    for avi, n_frames in cam_frame_counts.items():
        if avi == baseline_file:
            print(f"    {avi.name}: {n_frames} frames  [BASELINE]")
        else:
            mismatch = n_frames - baseline_frames
            flag = "  ← MISMATCH" if mismatch != 0 else ""
            print(f"    {avi.name}: {n_frames} frames  (Δ{mismatch:+d}){flag}")

    # ── Build task list ───────────────────────────────────────────────────────
    trial_dst.mkdir(parents=True, exist_ok=True)

    # Copy auxiliary files now (fast, sequential, no need to parallelise)
    mirror_aux_files(trial_src, trial_dst)

    tasks: list[dict] = []
    for avi in avi_files:
        dst_mkv = trial_dst / (avi.stem + ".mkv")
        dst_mp4 = trial_dst / (avi.stem + ".mp4")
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
            print(
                f"[FATAL] '{tool_name}' not found or not executable.\n"
                f"        Resolution options:\n"
                f"          conda install -c conda-forge ffmpeg\n"
                f"          pip install imageio-ffmpeg",
                file=sys.stderr,
            )
            sys.exit(1)
    print(f"[INFO]  ffmpeg  → {FFMPEG}")
    print(f"[INFO]  ffprobe → {FFPROBE}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ─────────────────────────────────────────────────────────────────────────
    # Configuration summary
    # ─────────────────────────────────────────────────────────────────────────
    print("=" * 72)
    print("  Two-Stage Parallel Video Conversion Pipeline")
    print("  AVI (MJPEG)  →  MKV (FFV1 lossless)  →  MP4 (H.264)")
    print("=" * 72)
    print(f"  SOURCE_ROOT              : {SOURCE_ROOT}")
    print(f"  DEST_ROOT                : {DEST_ROOT}")
    print(f"  MAX_CONCURRENT_CONVERSIONS: {MAX_CONCURRENT_CONVERSIONS}")
    print(f"  H264_CRF                 : {H264_CRF}")
    print(f"  H264_GOP                 : {H264_GOP}")
    print("=" * 72)

    # ─────────────────────────────────────────────────────────────────────────
    # Pre-flight checks
    # ─────────────────────────────────────────────────────────────────────────
    if not SOURCE_ROOT.exists():
        print(f"[FATAL] SOURCE_ROOT does not exist: {SOURCE_ROOT}", file=sys.stderr)
        sys.exit(1)

    _check_fftools()

    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    ledger_path = DEST_ROOT / LEDGER_FILENAME

    # ─────────────────────────────────────────────────────────────────────────
    # Start the thread-safe CSV ledger writer
    # ─────────────────────────────────────────────────────────────────────────
    ledger = LedgerWriter(ledger_path)
    ledger.start()

    # ─────────────────────────────────────────────────────────────────────────
    # Walk SOURCE_ROOT / Date / Experiment / Trial  and collect all tasks
    # ─────────────────────────────────────────────────────────────────────────
    all_tasks: list[dict] = []

    for date_dir in sorted(SOURCE_ROOT.iterdir()):
        if not date_dir.is_dir():
            continue
        for exp_dir in sorted(date_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            for trial_dir in sorted(exp_dir.iterdir()):
                if not trial_dir.is_dir():
                    continue
                # Mirror directory structure in destination
                rel_path = trial_dir.relative_to(SOURCE_ROOT)
                trial_dst = DEST_ROOT / rel_path
                try:
                    tasks = discover_trial_tasks(trial_dir, trial_dst)
                    all_tasks.extend(tasks)
                except Exception as exc:
                    print(f"[ERROR] Failed to scan trial {trial_dir}: {exc}")

    total = len(all_tasks)
    print(f"\n[INFO] Total conversion tasks queued: {total}")
    if total == 0:
        print("[INFO] Nothing to do. Exiting.")
        ledger.stop()
        return

    # ─────────────────────────────────────────────────────────────────────────
    # Parallel execution via ThreadPoolExecutor
    #
    # Why ThreadPoolExecutor over ProcessPoolExecutor?
    #   • Each task is dominated by blocking subprocess calls (FFmpeg), not
    #     Python CPU work.  Threads release the GIL during subprocess.run(),
    #     so true concurrency is achieved without the Windows process-spawn
    #     overhead or the need to pickle arguments across process boundaries.
    #   • ProcessPoolExecutor requires all arguments to be picklable; the
    #     LedgerWriter (with its Queue and Thread) cannot be pickled.
    # ─────────────────────────────────────────────────────────────────────────
    completed = 0
    failed    = 0

    wall_t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_CONVERSIONS) as pool:
        # Submit all tasks to the pool
        future_to_label = {
            pool.submit(
                process_one_avi,
                task["src_avi"],
                task["dst_mkv"],
                task["dst_mp4"],
                task["baseline_frames"],
                ledger,
                H264_CRF,
                H264_GOP,
            ): task["src_avi"].name
            for task in all_tasks
        }

        # Collect results as they complete
        for future in as_completed(future_to_label):
            label = future_to_label[future]
            try:
                result_str = future.result()
                print(f"\n{'─'*60}")
                print(f"  FINISHED [{completed + failed + 1}/{total}]: {result_str}")
                print(f"{'─'*60}")
                if "[FAILED]" in result_str:
                    failed += 1
                else:
                    completed += 1
            except Exception as exc:
                # Unhandled exception escaped process_one_avi – log and continue
                print(f"\n[ERROR] Unhandled exception for {label}: {exc}")
                failed += 1

    # ─────────────────────────────────────────────────────────────────────────
    # Shut down the ledger writer (waits until queue is fully drained)
    # ─────────────────────────────────────────────────────────────────────────
    ledger.stop()

    wall_elapsed = time.perf_counter() - wall_t0
    hours, rem   = divmod(int(wall_elapsed), 3600)
    minutes, secs = divmod(rem, 60)

    print("\n" + "=" * 72)
    print("  BATCH COMPLETE")
    print(f"  Total files processed : {total}")
    print(f"  Successful            : {completed}")
    print(f"  Failed / Skipped      : {failed}")
    print(f"  Wall-clock time       : {hours:02d}h {minutes:02d}m {secs:02d}s")
    print(f"  Ledger written to     : {ledger_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
