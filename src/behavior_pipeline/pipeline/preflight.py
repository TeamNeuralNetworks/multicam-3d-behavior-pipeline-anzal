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

import numpy as np
import pandas as pd
import yaml

from behavior_pipeline.core.virtual_cameras import get_virtual_cameras, resolve_physical_camera_mp4
from behavior_pipeline.pipeline.ingest_adapters import (
    SyncSpec,
    find_sync_sidecar,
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
    strict_sync: bool = bool(cfg.get("strict_sync", True))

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


def _sync_configuration(cfg: dict) -> dict:
    return {key: cfg.get(key) for key in ("cameras", "reference_camera", "strict_sync", "sync",
                                         "virtual_cameras", "preprocess")} | {
        "conversion_sync": (cfg.get("conversion") or {}).get("sync")}


def _timing_files(trial_dir: Path, cfg: dict) -> tuple[dict, str, dict]:
    cameras, ref_cam, _ = _validate_camera_cfg(cfg)
    spec = SyncSpec.from_cfg(cfg)
    virtual = get_virtual_cameras(cfg)
    physical = {
        camera: (virtual[camera].source_camera
                 if camera in virtual and resolve_physical_camera_mp4(trial_dir, camera, cameras) is None
                 else camera)
        for camera in cameras
    }
    active = list(dict.fromkeys(physical.values()))
    names = list(dict.fromkeys([*cameras, *active]))
    videos = {camera: resolve_physical_camera_mp4(trial_dir, camera, names) for camera in active}
    missing = [camera for camera, video in videos.items() if video is None]
    if missing:
        raise IngestError(f"MP4 missing for {missing}; re-run ingest.")
    tables = {}
    if spec.mode != "video_only":
        for camera in active:
            table = find_sync_sidecar(trial_dir, camera, spec, names)
            if table is None:
                raise SyncError(f"Missing timestamp sidecar for {camera}. Use video_only for externally synchronized MP4s.")
            if table.resolve() in {path.resolve() for path in tables.values()}:
                raise SyncError(f"Physical cameras share timestamp sidecar {table.name}. Assign one sidecar per camera.")
            tables[camera] = table
    return videos, physical[ref_cam], tables


def externally_synchronized(cfg: dict) -> bool:
    sync = cfg.get("sync")
    if sync is None:
        sync = (cfg.get("conversion") or {}).get("sync")
    return isinstance(sync, dict) and sync.get("externally_synchronized") is True


def _timing_inputs(trial_dir: Path, videos: dict, tables: dict) -> list:
    marker = trial_dir / ".smart_sync_applied"
    files = [*videos.values(), *tables.values()]
    if tables and marker.is_file():
        files.append(marker)
    return files


def _same_timing_inputs(saved: list, current: list) -> bool:
    if not isinstance(saved, list) or len(saved) != len(current):
        return False
    for old_item, new_item in zip(saved, current):
        if not isinstance(old_item, dict) or not isinstance(new_item, dict):
            return False
        if old_item.get("size") != new_item.get("size"):
            return False
        if "sha256" in old_item and "sha256" in new_item:
            if old_item["sha256"] != new_item["sha256"]:
                return False
        elif old_item.get("mtime_ns") != new_item.get("mtime_ns"):
            return False
    return True


def current_preflight(trial_dir: Path, cfg: dict) -> dict:
    """Return saved verification only while its timing evidence and settings match."""
    from behavior_pipeline.core.provenance import input_identity

    try:
        trial_dir = trial_dir.resolve()
        record = json.loads((trial_dir / ".preflight_ok").read_text(encoding="utf-8"))
        if record.get("sync_configuration") != _sync_configuration(cfg):
            return {}
        videos, _, tables = _timing_files(trial_dir, cfg)
        if _same_timing_inputs(record.get("timing_inputs", []), [input_identity(path) for path in _timing_inputs(trial_dir, videos, tables)]):
            return record
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyncError, IngestError):
        pass
    return {}


def verify_trial_sync(trial_dir: Path, config_path: Union[Path, str, dict]) -> tuple[dict, np.ndarray]:
    """Check all physical views and return the reference frame timeline in seconds."""
    import subprocess
    from behavior_pipeline.pipeline.batch_convert import (
        count_frames,
        ordered_timestamp_values,
        probe_frames_fast,
        probe_video_timeline,
        verified_smart_sync,
    )

    trial_dir = Path(trial_dir).resolve()
    cfg = _load_config_dict(config_path)
    from behavior_pipeline.core.provenance import input_identity

    try:
        _, _, strict_sync = _validate_camera_cfg(cfg)
        spec = SyncSpec.from_cfg(cfg)
        videos, ref_cam, tables = _timing_files(trial_dir, cfg)
        active = list(videos)
        timing_inputs = [input_identity(path) for path in _timing_inputs(trial_dir, videos, tables)]
        count = probe_frames_fast if spec.mode == "video_only" else count_frames
        counts = {camera: count(video) for camera, video in videos.items()}
        if any(frames <= 0 for frames in counts.values()):
            raise IngestError(f"MP4 unreadable or empty; re-run ingest. Frame counts: {counts}")
        if len(set(counts.values())) != 1:
            raise SyncError(f"{spec.mode} frame count mismatch across cameras: {counts}")
        frame_count = counts[ref_cam]
        if spec.mode == "video_only":
            timelines = {camera: probe_video_timeline(video) for camera, video in videos.items()}
            ref_times, ref_fps = timelines[ref_cam]
            for camera, (times, fps) in timelines.items():
                if (len(times) != frame_count or len(ref_times) != frame_count
                        or not np.isclose(fps, ref_fps, rtol=0.001)
                        or np.any(np.abs(times - ref_times) > spec.tolerance_s)):
                    raise SyncError(f"{camera} has a different presentation timeline or frame rate from {ref_cam}.")
            result = {"status": "presentation_timing_verified", "cameras": active,
                      "frames": frame_count, "fps": ref_fps,
                      "acquisition_sync": "externally_confirmed" if externally_synchronized(cfg) else "unverified"}
        else:
            raw_tables = {camera: parse_sync_table(sidecar, spec) for camera, sidecar in tables.items()}
            marker = trial_dir / ".smart_sync_applied"
            if marker.is_file():
                if not verified_smart_sync(trial_dir, active, spec, ref_cam):
                    raise SyncError("Smart-sync evidence does not match the current timestamps and MP4s. Re-run ingest.")
                record = json.loads(marker.read_text(encoding="utf-8"))
                data = {}
                for camera in active:
                    indices = np.asarray(record["cameras"][camera]["frame_mapping"])
                    raw_df = raw_tables[camera]
                    if (indices.dtype.kind not in "iu" or indices.shape != (frame_count,)
                            or np.any(indices < 0) or np.any(indices >= len(raw_df))
                            or np.any(np.diff(indices) < 0)):
                        raise SyncError(f"Invalid smart-sync frame mapping for {camera}.")
                    # Clamp any trailing stop-flush rows beyond max(indices) + 1 within stop-flush allowance
                    needed_rows = int(indices[-1]) + 1
                    max_stop_flush = max(5, int(round(0.01 * max(frame_count, needed_rows))))
                    if len(raw_df) > needed_rows and (len(raw_df) - needed_rows) <= max_stop_flush:
                        raw_df = raw_df.iloc[:needed_rows]
                    times = ordered_timestamp_values(raw_df, tables[camera])
                    data[camera] = times[indices]
            else:
                data = {camera: ordered_timestamp_values(raw_df, tables[camera])
                        for camera, raw_df in raw_tables.items()}
                sizes = {camera: len(times) for camera, times in data.items()}
                max_stop_flush = min(5, frame_count // 100)
                for camera, n_rows in sizes.items():
                    if n_rows < frame_count or (n_rows - frame_count) > max_stop_flush:
                        raise SyncError(f"Video has {frame_count} frames but timestamp sidecars have {sizes}.")
                data = {camera: times[:frame_count] for camera, times in data.items()}

            residuals = {camera: np.abs(times - data[ref_cam]) * 1000
                         for camera, times in data.items() if camera != ref_cam}
            drift_records = [
                {"camera": camera, "frame_index": frame, "drift_ms": drift}
                for camera, residual in residuals.items() for frame, drift in enumerate(residual)
            ]
            if drift_records:
                try:
                    pd.DataFrame(drift_records).to_csv(trial_dir / "sync_drift_report.csv", index=False)
                except OSError as exc:
                    logger.warning("Could not save drift report: %s", exc)
            max_drift = max((float(residual.max()) for residual in residuals.values()), default=0.0)
            if max_drift > spec.tolerance_ms + 1e-9:
                message = f"Timestamp residual {max_drift:.3f} ms exceeds {spec.tolerance_ms:g} ms in {trial_dir.name}."
                if strict_sync or marker.is_file():
                    raise SyncError(message)
                logger.warning("%s Recording an explicit drift override.", message)
                status = "drift_override"
            else:
                status = "repair_verified" if marker.is_file() else "timestamps_verified"
            ref_times = data[ref_cam]
            periods = np.diff(ref_times)
            fps = float(1 / np.median(periods)) if len(periods) else None
            result = {"status": status, "cameras": active, "frames": frame_count,
                      "max_drift_ms": max_drift, "fps": fps}
        if timing_inputs != [input_identity(path) for path in _timing_inputs(trial_dir, videos, tables)]:
            raise SyncError("Timing inputs changed during preflight. Re-run verification.")
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, SyncError, IngestError, subprocess.SubprocessError) as exc:
        _record_result(trial_dir, False, {"status": "failed", "error": str(exc)})
        raise
    result["timing_inputs"] = timing_inputs
    result["sync_configuration"] = _sync_configuration(cfg)
    _mark_ok(trial_dir, **result)
    return result, ref_times - ref_times[0]
