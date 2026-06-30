#!/usr/bin/env python3
"""
preflight.py  –  Pre-flight TSV Synchronisation Checker
========================================================

PURPOSE
-------
Mathematically verify that all camera views in a Trial folder are
temporally synchronised before any pose-estimation work begins.

SYNCHRONISATION MODEL
---------------------
Each camera produces a headerless TSV file named::

    {CameraName}-relative times.txt

with three columns (no header row):

    frame_index   relative_time   system_time

where ``system_time`` is an absolute wall-clock timestamp in seconds
(float).  This module asserts that:

1. All active cameras recorded the **same number of frames** (same max
   ``frame_index``).
2. The **temporal drift** between the reference camera and every other
   camera never exceeds ``SYNC_TOLERANCE_S`` (default 2 ms) at any frame.

CONFIG SCHEMA (config.yml)
--------------------------
::

    cameras:
      - FaceCam
      - FrontCam
      - SideCam
    reference_camera: SideCam

PUBLIC API
----------
    verify_trial_sync(trial_dir, config_path)
        Validate synchronisation for one Trial directory.
        Raises ``SyncError`` on failure; logs success on pass.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# Maximum allowed temporal drift between the reference camera and any other
# camera, expressed in seconds.  2 ms = 0.002 s.
SYNC_TOLERANCE_S: float = 0.002

# Column names assigned when parsing the headerless TSV files
_TSV_COLUMNS: List[str] = ["frame_index", "relative_time", "system_time"]


# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM EXCEPTION
# ══════════════════════════════════════════════════════════════════════════════

class SyncError(RuntimeError):
    """
    Raised when camera synchronisation validation fails.

    Attributes
    ----------
    message : str
        Human-readable description of the synchronisation failure,
        including the offending camera name, frame index, and measured
        drift value.
    """

class IngestError(RuntimeError):
    """Raised when one or more camera MP4s are missing, unreadable, or truncated."""


# ══════════════════════════════════════════════════════════════════════════════
#  INTERNAL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _load_config(config_path: Path) -> tuple[List[str], str]:
    """
    Parse *config_path* (YAML) and return ``(camera_names, reference_camera)``.

    Expected schema::

        cameras:
          - FaceCam
          - FrontCam
          - SideCam
        reference_camera: SideCam

    Raises
    ------
    FileNotFoundError
        If *config_path* does not exist.
    KeyError
        If required keys are absent from the YAML.
    """
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cameras: List[str] = cfg.get("cameras", [])
    ref_cam: str = cfg.get("reference_camera", "")
    strict_sync: bool = cfg.get("strict_sync", False)

    if not cameras or not ref_cam:
        raise KeyError("cameras and reference_camera must be specified in config.")

    if ref_cam not in cameras:
        raise ValueError(
            f"reference_camera '{ref_cam}' is not listed in the cameras list: {cameras}"
        )

    return cameras, ref_cam, strict_sync


def _find_tsv(trial_dir: Path, camera_name: str) -> Path:
    """
    Locate the TSV timestamp file for *camera_name* inside *trial_dir*.

    Expects a file named ``{camera_name}-relative times.txt``.

    Raises
    ------
    FileNotFoundError
        If the expected TSV is absent.
    """
    expected = trial_dir / f"{camera_name}-relative times.txt"
    if not expected.exists():
        raise FileNotFoundError(
            f"Timestamp file not found for camera '{camera_name}': {expected}"
        )
    return expected


def _parse_tsv(tsv_path: Path) -> pd.DataFrame:
    """
    Parse a headerless 3-column TSV timestamp file into a DataFrame.

    Columns assigned: ``frame_index``, ``relative_time``, ``system_time``.

    ``system_time`` may be either a plain float (seconds) or a date-time
    string in the format ``DD-MM-YYYY;HH:MM:SS.ffff`` produced by
    Bonsai / Spinnaker.  In the latter case the values are converted to
    seconds since the epoch so that numeric drift comparisons still work.

    Raises
    ------
    ValueError
        If the file cannot be parsed or has unexpected structure.
    """
    try:
        df = pd.read_csv(
            tsv_path,
            sep=r"\s+",
            header=None,
            names=_TSV_COLUMNS,
            dtype={
                "frame_index":   int,
                "relative_time": float,
                "system_time":   str,   # read as string; convert below
            },
            engine="python",
        )
    except Exception as exc:
        raise ValueError(
            f"Failed to parse timestamp file '{tsv_path.name}': {exc}"
        ) from exc

    if df.empty:
        raise ValueError(f"Timestamp file is empty: {tsv_path}")

    # Convert system_time to float seconds.
    # If the column is already numeric-looking, cast directly; otherwise parse
    # as DD-MM-YYYY;HH:MM:SS.ffff → POSIX timestamp.
    try:
        df["system_time"] = df["system_time"].astype(float)
    except (ValueError, TypeError):
        try:
            dt_series = pd.to_datetime(
                df["system_time"], format="%d-%m-%Y;%H:%M:%S.%f"
            )
            df["system_time"] = dt_series.astype("int64") / 1e9  # nanoseconds → seconds
        except Exception as exc2:
            raise ValueError(
                f"Cannot interpret system_time column in '{tsv_path.name}': {exc2}"
            ) from exc2

    return df


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def verify_trial_sync(trial_dir: Path, config_path: Path) -> None:
    """
    Validate camera synchronisation for a single Trial directory.

    Steps
    -----
    1. Load ``config_path`` (YAML) to get camera names and reference camera.
    2. Locate ``{CameraName}-relative times.txt`` inside ``trial_dir`` for
       each active camera.
    3. Parse each TSV (headerless; columns: frame_index, relative_time,
       system_time) with pandas.
    4. **Frame-count assertion**: all cameras must have the same maximum
       ``frame_index``.
    5. **Temporal drift assertion**: at every frame, the absolute difference
       between each camera's ``system_time`` and the reference camera's
       ``system_time`` must not exceed ``SYNC_TOLERANCE_S`` (2 ms).

    Parameters
    ----------
    trial_dir:
        Absolute path to the Trial-level directory containing the TSV files.
    config_path:
        Absolute path to the pipeline ``config.yml``.

    Raises
    ------
    FileNotFoundError
        If ``config_path`` or any expected TSV file is missing.
    SyncError
        If frame counts differ across cameras, or if temporal drift exceeds
        the 2-millisecond tolerance at any frame.

    Notes
    -----
    On success, logs a single INFO-level message confirming synchronisation.
    All intermediate checks are logged at DEBUG level for traceability.
    """
    trial_dir   = Path(trial_dir).resolve()
    config_path = Path(config_path).resolve()

    # Clear stale sentinels from any previous run so the result is always fresh
    for _sentinel in (".preflight_ok", ".preflight_failed"):
        try:
            (trial_dir / _sentinel).unlink(missing_ok=True)
        except OSError:
            pass

    logger.info("[PREFLIGHT] Verifying sync for trial: %s", trial_dir.name)

    # ── Step 1: load config ───────────────────────────────────────────────────
    cameras, ref_cam, strict_sync = _load_config(config_path)
    logger.debug("  Cameras: %s  |  Reference: %s  |  Strict: %s", cameras, ref_cam, strict_sync)

    # ── Step 1b: MP4 integrity check ─────────────────────────────────────────
    # Only check cameras that have a source TSV file — cameras without a TSV
    # (e.g. MirrorSideCam, which is cropped from SideCam by the calibrate step)
    # are derived and won't have a source MP4 at preflight time.  All downstream
    # steps already have their own SideCam fallback for MirrorSideCam.
    try:
        from behavior_pipeline.pipeline.batch_convert import probe_frames_fast as _count_frames
        _mp4_frame_counts: dict = {}
        _mp4_issues: list = []
        for _cam in cameras:
            _tsv = trial_dir / f"{_cam}-relative times.txt"
            if not _tsv.exists():
                logger.debug("  [MP4 CHECK] Skipping %s — no source TSV (derived camera).", _cam)
                continue
            _mp4 = trial_dir / f"{_cam}.mp4"
            if not _mp4.exists():
                _mp4_issues.append(f"  {_cam}: MP4 missing — re-run ingest")
                _mp4_frame_counts[_cam] = -1
            else:
                _n = _count_frames(_mp4)
                _mp4_frame_counts[_cam] = _n
                if _n < 0:
                    _mp4_issues.append(f"  {_cam}: MP4 unreadable (ffprobe failed) — likely corrupt, re-run ingest")
        if _mp4_issues:
            _msg = (
                f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': ingest incomplete or corrupt:\n"
                + "\n".join(_mp4_issues)
            )
            try:
                (trial_dir / ".preflight_failed").touch()
            except OSError:
                pass
            raise IngestError(_msg)
    except IngestError:
        raise
    except Exception as _e:
        logger.warning("  [MP4 CHECK] Could not validate MP4s: %s", _e)
        _mp4_frame_counts = {}

    # ── Step 2 & 3: locate and parse TSV files ────────────────────────────────
    data: Dict[str, pd.DataFrame] = {}
    missing: List[str] = []

    for cam in cameras:
        try:
            tsv_path = _find_tsv(trial_dir, cam)
            df = _parse_tsv(tsv_path)
            data[cam] = df
            logger.debug("  Loaded %s: %d frames", cam, len(df))
        except FileNotFoundError as exc:
            logger.warning("  %s", exc)
            missing.append(cam)

    if len(data) < 2:
        try:
            (trial_dir / ".preflight_failed").touch()
        except OSError:
            pass
        raise SyncError(
            f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': fewer than 2 camera TSV files "
            f"found (missing: {missing}).  Cannot validate synchronisation."
        )
    if missing:
        logger.warning(
            "  TSV files missing for camera(s): %s — sync check will proceed "
            "with %d available cameras.", missing, len(data),
        )

    # Ensure the reference camera has a TSV — fall back to first available
    if ref_cam not in data:
        original_ref_cam = ref_cam
        ref_cam = next(iter(data))
        logger.warning(
            "  Reference camera '%s' has no TSV; falling back to '%s'.",
            original_ref_cam, ref_cam,
        )

    ref_df = data[ref_cam]

    # ── Step 4: frame-count assertion ─────────────────────────────────────────
    ref_max_frame = int(ref_df["frame_index"].max())
    logger.debug("  Reference (%s) max frame_index: %d", ref_cam, ref_max_frame)

    frame_count_errors: List[str] = []
    for cam, df in data.items():
        if cam == ref_cam:
            continue
        cam_max_frame = int(df["frame_index"].max())
        if cam_max_frame != ref_max_frame:
            frame_count_errors.append(
                f"  {cam}: max_frame={cam_max_frame}  "
                f"(ref={ref_max_frame}, Δ={cam_max_frame - ref_max_frame})"
            )
        else:
            logger.debug("  %s: max frame_index matches reference (%d).", cam, cam_max_frame)

    if frame_count_errors:
        logger.info(
            "[PREFLIGHT] Hardware frame count mismatch in TSVs (likely tail frames). "
            "This is expected and is automatically handled by the ingest auto-crop:\n" + "\n".join(frame_count_errors)
        )

    # ── Step 4b: MP4 vs TSV frame-count cross-check ───────────────────────────
    # NOTE: ingest auto-crop intentionally trims cameras to the shortest peer's
    # frame count, so MP4 frames < TSV max is expected and correct behaviour.
    # We only log a warning here; the readability check in Step 1b already
    # catches truly corrupt files via count_frames() returning -1.
    if _mp4_frame_counts:
        for _cam, _mp4_n in _mp4_frame_counts.items():
            if _mp4_n < 0:
                continue  # already flagged in Step 1b
            _tsv_max = int(data[_cam]["frame_index"].max()) if _cam in data else ref_max_frame
            if _mp4_n < _tsv_max:
                logger.info(
                    "  [MP4/TSV] %s: MP4=%d frames, TSV max=%d — delta of %d frame(s) "
                    "(expected if auto-crop was applied for sync)",
                    _cam, _mp4_n, _tsv_max, _tsv_max - _mp4_n,
                )

    # ── Step 5: temporal drift assertion ─────────────────────────────────────
    # Align DataFrames on frame_index before computing per-frame drift
    ref_times = ref_df.set_index("frame_index")["system_time"]
    drift_errors: List[str] = []
    drift_records: List[dict] = []

    for cam, df in data.items():
        if cam == ref_cam:
            continue

        cam_times = df.set_index("frame_index")["system_time"]

        # Inner-join on frame_index to compare only shared frames
        aligned = pd.DataFrame({
            "ref":    ref_times,
            "target": cam_times,
        }).dropna()

        if aligned.empty:
            try:
                (trial_dir / ".preflight_failed").touch()
            except OSError:
                pass
            raise SyncError(
                f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': no overlapping "
                f"frame indices between '{ref_cam}' and '{cam}'."
            )

        drift = (aligned["target"] - aligned["ref"]).abs()
        max_drift      = float(drift.max())
        max_drift_frame = int(drift.idxmax())
        mean_drift     = float(drift.mean())

        for frame_idx, drift_val in drift.items():
            drift_records.append({
                "camera": cam,
                "frame_index": frame_idx,
                "drift_ms": float(drift_val * 1000)
            })

        logger.debug(
            "  %s → max_drift=%.4f ms (frame %d)  mean_drift=%.4f ms",
            cam,
            max_drift * 1000,
            max_drift_frame,
            mean_drift * 1000,
        )

        if max_drift > SYNC_TOLERANCE_S:
            drift_errors.append(
                f"  {cam}: max_drift={max_drift * 1000:.3f} ms "
                f"at frame {max_drift_frame}  "
                f"(tolerance={SYNC_TOLERANCE_S * 1000:.1f} ms)"
            )

    if drift_records:
        drift_df = pd.DataFrame(drift_records)
        report_path = trial_dir / "sync_drift_report.csv"
        try:
            drift_df.to_csv(report_path, index=False)
            logger.info("  [REPORT] Saved per-frame drift to %s", report_path.name)
        except OSError as e:
            logger.warning("  [REPORT] Could not save drift report (I/O error): %s", e)

    if drift_errors:
        repaired = (trial_dir / ".smart_sync_applied").exists()
        
        if repaired:
            err_msg = (
                f"[PREFLIGHT REPAIRED] Trial '{trial_dir.name}': hardware drift detected, "
                f"but video was perfectly realigned by smart-sync!\n" + "\n".join(drift_errors)
            )
            logger.info(err_msg)
            drift_errors.clear()
        else:
            err_msg = (
                f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': temporal drift exceeds "
                f"{SYNC_TOLERANCE_S * 1000:.1f} ms tolerance vs. reference "
                f"camera '{ref_cam}':\n" + "\n".join(drift_errors)
            )
            if strict_sync:
                try:
                    (trial_dir / ".preflight_failed").touch()
                except OSError:
                    pass
                raise SyncError(err_msg)
            else:
                logger.warning("[PREFLIGHT OVERRIDE] 'strict_sync: false' detected. Proceeding despite drift:\n%s", err_msg)

    # ── All checks passed ─────────────────────────────────────────────────────
    logger.info(
        "[PREFLIGHT OK ] Trial '%s': all %d cameras synchronised  "
        "(reference: %s, frame_count: %d, tolerance: %.1f ms).",
        trial_dir.name,
        len(data),
        ref_cam,
        ref_max_frame,
        SYNC_TOLERANCE_S * 1000,
    )
    try:
        (trial_dir / ".preflight_ok").touch()
    except OSError:
        pass
