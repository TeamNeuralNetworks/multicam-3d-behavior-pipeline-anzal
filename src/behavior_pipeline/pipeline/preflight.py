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
    cameras, ref_cam, strict_sync = _validate_camera_cfg(cfg)
    spec = SyncSpec.from_cfg(cfg)
    from behavior_pipeline.core.provenance import input_identity

    specs = get_virtual_cameras(cfg)
    timing_sources = []
    try:
        # A standalone view carries its own timing. Only views resolved through a
        # shared physical video may inherit the source camera's timing evidence.
        physical = {}
        for camera in cameras:
            video = resolve_physical_camera_mp4(trial_dir, camera, cameras)
            physical[camera] = specs[camera].source_camera if video is None and camera in specs else camera
        active = list(dict.fromkeys(physical.values()))
        ref_cam = physical[ref_cam]
        videos = {camera: resolve_physical_camera_mp4(trial_dir, camera, active) for camera in active}
        missing = [camera for camera, video in videos.items() if video is None]
        if missing:
            raise IngestError(f"MP4 missing for {missing}; re-run ingest.")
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
                        or np.any(np.abs((times - times[0]) - (ref_times - ref_times[0])) > spec.tolerance_s)):
                    raise SyncError(f"{camera} has a different presentation timeline or frame rate from {ref_cam}.")
            result = {"status": "presentation_timing_verified", "cameras": active,
                      "frames": frame_count, "fps": ref_fps}
        else:
            data = {}
            for camera in active:
                sidecar = find_sync_sidecar(trial_dir, camera, spec)
                if sidecar is None:
                    raise SyncError(f"Missing timestamp sidecar for {camera}. Use video_only for externally synchronized MP4s.")
                timing_sources.append(sidecar)
                data[camera] = ordered_timestamp_values(parse_sync_table(sidecar, spec), sidecar)

            marker = trial_dir / ".smart_sync_applied"
            if marker.is_file():
                timing_sources.append(marker)
                if not verified_smart_sync(trial_dir, active, spec, ref_cam):
                    raise SyncError("Smart-sync evidence does not match the current timestamps and MP4s. Re-run ingest.")
                record = json.loads(marker.read_text(encoding="utf-8"))
                for camera in active:
                    indices = np.asarray(record["cameras"][camera]["frame_mapping"])
                    if (indices.dtype.kind not in "iu" or indices.shape != (frame_count,)
                            or np.any(indices < 0) or np.any(indices >= len(data[camera]))
                            or np.any(np.diff(indices) < 0)):
                        raise SyncError(f"Invalid smart-sync frame mapping for {camera}.")
                    data[camera] = data[camera][indices]
            else:
                sizes = {camera: len(times) for camera, times in data.items()}
                if min(sizes.values()) != frame_count:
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
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, SyncError, IngestError, subprocess.SubprocessError) as exc:
        _record_result(trial_dir, False, {"status": "failed", "error": str(exc)})
        raise
    result["timing_inputs"] = [input_identity(path) for path in [*videos.values(), *timing_sources]]
    _mark_ok(trial_dir, **result)
    return result, ref_times - ref_times[0]
