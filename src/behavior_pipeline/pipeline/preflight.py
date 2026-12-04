#!/usr/bin/env python3
"""
preflight.py  --  Pre-flight Multi-Camera Synchronisation Checker
=================================================================

PURPOSE
-------
Mathematically verify that all active physical camera views in a Trial folder
are temporally synchronised before downstream pose estimation begins.

SYNCHRONISATION MODES
---------------------
Configured via ``SyncSpec.from_cfg(cfg)`` (``sync`` section of ``config.yml``):
  - ``bonsai_tsv``    : Headerless 3-column ``{CameraName}-relative times.txt``.
  - ``generic_table`` : Headered or headerless CSV/TSV sidecar tables converted
                        to seconds from ``s``, ``ms``, ``us``, or ``ns``.
  - ``video_only``    : Frame-count equivalence across physical camera MP4s
                        when external hardware timestamp sidecars are absent.

Derived virtual views (``is_derived_virtual_camera(cam, cfg) == True``) are
automatically excluded from physical file checks because their pixels derive
from an already-validated physical source camera stream.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Union

import pandas as pd
import yaml

from behavior_pipeline.core.virtual_cameras import is_derived_virtual_camera, resolve_physical_camera_mp4
from behavior_pipeline.pipeline.ingest_adapters import (
    SyncSpec,
    find_sync_sidecar,
    load_camera_sync_table,
    parse_sync_table,
)
from behavior_pipeline.utils.path_utils import robust_resolve

logger = logging.getLogger(__name__)

# Default maximum allowed temporal drift between the reference camera and any
# other camera, expressed in seconds (2 ms = 0.002 s).
SYNC_TOLERANCE_S: float = 0.002

_TSV_COLUMNS: List[str] = ["frame_index", "relative_time", "system_time"]


class SyncError(RuntimeError):
    """Raised when camera synchronisation validation fails."""


class IngestError(RuntimeError):
    """Raised when one or more camera MP4s are missing, unreadable, or truncated."""


def _load_config_dict(config_path: Union[Path, str, dict]) -> dict:
    if isinstance(config_path, dict):
        return config_path
    p = Path(config_path)
    resolved = p.resolve() if p.exists() else robust_resolve(str(config_path))
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _validate_camera_cfg(cfg: dict) -> tuple[List[str], str, bool]:
    cameras: List[str] = cfg.get("cameras", [])
    ref_cam: str = cfg.get("reference_camera", "")
    strict_sync: bool = bool(cfg.get("strict_sync", False))

    if not cameras or not ref_cam:
        raise KeyError("cameras and reference_camera must be specified in config.")

    if ref_cam not in cameras:
        raise ValueError(
            f"reference_camera '{ref_cam}' is not listed in the cameras list: {cameras}"
        )

    return cameras, ref_cam, strict_sync


def _load_config(config_path: Path) -> tuple[List[str], str, bool]:
    """Parse *config_path* (YAML) and return ``(camera_names, reference_camera, strict_sync)``."""
    cfg = _load_config_dict(config_path)
    return _validate_camera_cfg(cfg)


def _find_tsv(trial_dir: Path, camera_name: str) -> Path:
    """Locate the default Bonsai TSV timestamp file for *camera_name* inside *trial_dir*."""
    expected = trial_dir / f"{camera_name}-relative times.txt"
    if not expected.exists():
        raise FileNotFoundError(
            f"Timestamp file not found for camera '{camera_name}': {expected}"
        )
    return expected


def _parse_tsv(tsv_path: Path) -> pd.DataFrame:
    """Parse a headerless 3-column Bonsai TSV timestamp file into a DataFrame."""
    return parse_sync_table(tsv_path, SyncSpec(mode="bonsai_tsv"))


def _record_result(trial_dir: Path, passed: bool, result: dict | None = None) -> None:
    marker = trial_dir / (".preflight_ok" if passed else ".preflight_failed")
    opposite = trial_dir / (".preflight_failed" if passed else ".preflight_ok")
    try:
        from behavior_pipeline.utils.file_io import atomic_destination, locked_path

        with locked_path(trial_dir / ".preflight"):
            with atomic_destination(marker) as staged:
                staged.write_text(json.dumps(result or {}), encoding="utf-8")
            opposite.unlink(missing_ok=True)
    except OSError as exc:
        raise OSError(f"Could not record preflight result at {marker}: {exc}") from exc


def _mark_failed(trial_dir: Path) -> None:
    _record_result(trial_dir, False)


def _mark_ok(trial_dir: Path, **result) -> None:
    _record_result(trial_dir, True, result)


def verify_trial_sync(trial_dir: Path, config_path: Union[Path, str, dict]) -> None:
    """Validate camera synchronisation and MP4 integrity for a single Trial directory."""
    trial_dir = Path(trial_dir).resolve()

    logger.info("[PREFLIGHT] Verifying sync for trial: %s", trial_dir.name)

    cfg = _load_config_dict(config_path)
    cameras, ref_cam, strict_sync = _validate_camera_cfg(cfg)
    sync_spec = SyncSpec.from_cfg(cfg)

    has_explicit_sync = "sync" in cfg or (
        isinstance(cfg.get("conversion"), dict) and "sync" in cfg["conversion"]
    )
    tolerance_s = sync_spec.tolerance_s if has_explicit_sync else SYNC_TOLERANCE_S

    active_cameras = [
        cam for cam in cameras if not is_derived_virtual_camera(cam, cfg)
    ]
    skipped_derived = [cam for cam in cameras if cam not in active_cameras]
    if skipped_derived:
        logger.debug(
            "  Skipping derived virtual camera(s) during physical sync check: %s",
            skipped_derived,
        )

    logger.debug(
        "  Active cameras: %s  |  Reference: %s  |  Mode: %s  |  Strict: %s",
        active_cameras,
        ref_cam,
        sync_spec.mode,
        strict_sync,
    )

    if not active_cameras:
        _mark_failed(trial_dir)
        raise SyncError(
            f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': no physical source cameras "
            f"remain after filtering derived virtual views from {cameras}."
        )

    try:
        camera_mp4s = {camera: resolve_physical_camera_mp4(trial_dir, camera, cameras)
                       for camera in active_cameras}
    except ValueError as exc:
        _mark_failed(trial_dir)
        raise IngestError(str(exc)) from exc

    # -- Mode: video_only (frame-count verification without sidecars) ----------
    if sync_spec.mode == "video_only":
        from behavior_pipeline.pipeline.batch_convert import probe_frames_fast as _count_frames

        mp4_counts: Dict[str, int] = {}
        mp4_issues: List[str] = []
        for cam in active_cameras:
            mp4 = camera_mp4s[cam]
            if mp4 is None:
                mp4_issues.append(f"  {cam}: MP4 missing -- re-run ingest")
                mp4_counts[cam] = -1
            else:
                n_frames = _count_frames(mp4)
                mp4_counts[cam] = n_frames
                if n_frames <= 0:
                    mp4_issues.append(
                        f"  {cam}: MP4 unreadable (ffprobe returned {n_frames}) -- likely corrupt, re-run ingest"
                    )

        if mp4_issues:
            _mark_failed(trial_dir)
            raise IngestError(
                f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': ingest incomplete or corrupt:\n"
                + "\n".join(mp4_issues)
            )

        effective_ref = ref_cam if ref_cam in mp4_counts else active_cameras[0]
        ref_frames = mp4_counts[effective_ref]
        mismatch_lines = [
            f"  {cam}: frames={cnt} (ref {effective_ref}={ref_frames}, delta={cnt - ref_frames})"
            for cam, cnt in mp4_counts.items()
            if cam != effective_ref and cnt != ref_frames
        ]
        if mismatch_lines:
            err_msg = (
                f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': video_only frame count mismatch "
                f"across physical cameras:\n" + "\n".join(mismatch_lines)
            )
            _mark_failed(trial_dir)
            raise SyncError(err_msg)

        logger.info(
            "[PREFLIGHT OK ] Trial '%s': all %d physical camera MP4(s) verified in video_only mode "
            "(reference: %s, frame_count: %d).",
            trial_dir.name,
            len(mp4_counts),
            effective_ref,
            ref_frames,
        )
        _mark_ok(trial_dir, status="frame_counts_verified", cameras=active_cameras)
        return

    # -- Modes: bonsai_tsv & generic_table -------------------------------------
    try:
        from behavior_pipeline.pipeline.batch_convert import probe_frames_fast as _count_frames

        _mp4_frame_counts: dict = {}
        _mp4_issues: list = []
        for _cam in active_cameras:
            _sidecar = find_sync_sidecar(trial_dir, _cam, sync_spec)
            if _sidecar is None:
                logger.debug(
                    "  [MP4 CHECK] Skipping %s -- no sync sidecar found.", _cam
                )
                continue
            _mp4 = camera_mp4s[_cam]
            if _mp4 is None:
                _mp4_issues.append(f"  {_cam}: MP4 missing -- re-run ingest")
                _mp4_frame_counts[_cam] = -1
            else:
                _n = _count_frames(_mp4)
                _mp4_frame_counts[_cam] = _n
                if _n < 0:
                    _mp4_issues.append(
                        f"  {_cam}: MP4 unreadable (ffprobe failed) -- likely corrupt, re-run ingest"
                    )
        if _mp4_issues:
            _msg = (
                f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': ingest incomplete or corrupt:\n"
                + "\n".join(_mp4_issues)
            )
            _mark_failed(trial_dir)
            raise IngestError(_msg)
    except IngestError:
        raise
    except Exception as _e:
        logger.warning("  [MP4 CHECK] Could not validate MP4s: %s", _e)
        _mp4_frame_counts = {}

    data: Dict[str, pd.DataFrame] = {}
    missing: List[str] = []

    for cam in active_cameras:
        try:
            df = load_camera_sync_table(trial_dir, cam, sync_spec)
            data[cam] = df
            logger.debug("  Loaded %s: %d frames", cam, len(df))
        except FileNotFoundError as exc:
            logger.warning("  %s", exc)
            missing.append(cam)
        except ValueError:
            _mark_failed(trial_dir)
            raise

    min_required = 1 if len(active_cameras) == 1 else 2
    if len(data) < min_required:
        _mark_failed(trial_dir)
        raise SyncError(
            f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': fewer than {min_required} camera "
            f"timestamp sidecar files found (missing: {missing}). Cannot validate synchronisation."
        )
    if missing:
        logger.warning(
            "  Timestamp files missing for camera(s): %s -- sync check will proceed "
            "with %d available camera(s).",
            missing,
            len(data),
        )

    if ref_cam not in data:
        original_ref_cam = ref_cam
        ref_cam = next(iter(data))
        logger.warning(
            "  Reference camera '%s' has no timestamp sidecar; falling back to '%s'.",
            original_ref_cam,
            ref_cam,
        )

    ref_df = data[ref_cam]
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
                f"(ref={ref_max_frame}, delta={cam_max_frame - ref_max_frame})"
            )
        else:
            logger.debug("  %s: max frame_index matches reference (%d).", cam, cam_max_frame)

    if frame_count_errors:
        logger.info(
            "[PREFLIGHT] Hardware frame count mismatch in timestamp tables (likely tail frames). "
            "This is handled by ingest auto-crop:\n" + "\n".join(frame_count_errors)
        )

    if _mp4_frame_counts:
        for _cam, _mp4_n in _mp4_frame_counts.items():
            if _mp4_n < 0:
                continue
            _tsv_max = int(data[_cam]["frame_index"].max()) if _cam in data else ref_max_frame
            if _mp4_n < _tsv_max:
                logger.info(
                    "  [MP4/SYNC] %s: MP4=%d frames, sidecar max=%d -- delta of %d frame(s) "
                    "(expected if auto-crop was applied for sync)",
                    _cam,
                    _mp4_n,
                    _tsv_max,
                    _tsv_max - _mp4_n,
                )

    ref_times = ref_df.set_index("frame_index")["system_time"]
    drift_errors: List[str] = []
    drift_records: List[dict] = []

    for cam, df in data.items():
        if cam == ref_cam:
            continue

        cam_times = df.set_index("frame_index")["system_time"]

        aligned = pd.DataFrame({
            "ref": ref_times,
            "target": cam_times,
        }).dropna()

        if aligned.empty:
            _mark_failed(trial_dir)
            raise SyncError(
                f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': no overlapping "
                f"frame indices between '{ref_cam}' and '{cam}'."
            )

        drift = (aligned["target"] - aligned["ref"]).abs()
        max_drift = float(drift.max())
        max_drift_frame = int(drift.idxmax())
        mean_drift = float(drift.mean())

        for frame_idx, drift_val in drift.items():
            drift_records.append({
                "camera": cam,
                "frame_index": frame_idx,
                "drift_ms": float(drift_val * 1000),
            })

        logger.debug(
            "  %s -> max_drift=%.4f ms (frame %d)  mean_drift=%.4f ms",
            cam,
            max_drift * 1000,
            max_drift_frame,
            mean_drift * 1000,
        )

        if max_drift > tolerance_s:
            drift_errors.append(
                f"  {cam}: max_drift={max_drift * 1000:.3f} ms "
                f"at frame {max_drift_frame}  "
                f"(tolerance={tolerance_s * 1000:.1f} ms)"
            )

    if drift_records:
        drift_df = pd.DataFrame(drift_records)
        report_path = trial_dir / "sync_drift_report.csv"
        try:
            drift_df.to_csv(report_path, index=False)
            logger.info("  [REPORT] Saved per-frame drift to %s", report_path.name)
        except OSError as e:
            logger.warning("  [REPORT] Could not save drift report (I/O error): %s", e)

    status = "timestamps_partial" if missing else "timestamps_verified"
    if drift_errors:
        from behavior_pipeline.pipeline.batch_convert import verified_smart_sync

        repaired = verified_smart_sync(trial_dir, list(data), sync_spec, ref_cam)

        if repaired:
            err_msg = (
                f"[PREFLIGHT REPAIRED] Trial '{trial_dir.name}': hardware drift detected, "
                "but video was realigned by smart-sync:\n" + "\n".join(drift_errors)
            )
            logger.info(err_msg)
            status = "repair_verified"
        else:
            err_msg = (
                f"[PREFLIGHT FAIL] Trial '{trial_dir.name}': temporal drift exceeds "
                f"{tolerance_s * 1000:.1f} ms tolerance vs. reference "
                f"camera '{ref_cam}':\n" + "\n".join(drift_errors)
            )
            if strict_sync:
                _mark_failed(trial_dir)
                raise SyncError(err_msg)
            status = "drift_override"
            logger.warning(
                "[PREFLIGHT OVERRIDE] 'strict_sync: false' detected. Proceeding despite drift:\n%s",
                err_msg,
            )

    logger.info("[PREFLIGHT] Trial '%s': %s (%d cameras, reference %s, tolerance %.1f ms).",
                trial_dir.name, status, len(data), ref_cam, tolerance_s * 1000)
    _mark_ok(trial_dir, status=status, cameras=list(data), missing_timestamp_cameras=missing)
