"""Structural quality checks for exported 3D trajectories."""

import csv
import json
import math
from pathlib import Path

from behavior_pipeline.utils.file_io import file_digest

DEFAULT_MAX_REPROJECTION_ERROR_PX = 5.0


def supported_observation(error: float, cameras: float, score: float, maximum_error: float) -> bool:
    return (0 <= error <= maximum_error and math.isfinite(cameras)
            and cameras >= 2 and cameras.is_integer() and 0 <= score <= 1)


def pose3d_quality(
    path: Path, *, expected_frames: int | None = None, bodyparts=(), minimum_coverage: float = 0.5,
    maximum_error: float | None = None,
) -> tuple[int, str]:
    """Require a dense frame timeline and sufficient finite observations for each bodypart."""
    if not 0 < minimum_coverage <= 1:
        raise ValueError("min_pose3d_coverage must be in (0, 1].")
    if maximum_error is not None and (not math.isfinite(maximum_error) or maximum_error <= 0):
        raise ValueError("max_pose3d_reprojection_error_px must be finite and positive.")
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            if len(fields) != len(reader.fieldnames or []):
                return 0, "duplicate CSV columns"
            names = list(bodyparts) or sorted(field[:-2] for field in fields if field.endswith("_x"))
            triples = {name: tuple(f"{name}_{axis}" for axis in "xyz") for name in names}
            if not triples and {"x", "y", "z"} <= fields:
                triples["point"] = ("x", "y", "z")
            if not triples or any(not set(columns) <= fields for columns in triples.values()):
                return 0, "missing expected XYZ columns"
            diagnostics = {name: tuple(f"{name}_{field}" for field in ("error", "ncams", "score"))
                           for name in triples}
            if maximum_error is not None and (not {"fnum", "frame_time_s"} <= fields
                                              or any(not set(cols) <= fields for cols in diagnostics.values())):
                return 0, "missing frame timing or reconstruction diagnostics"
            counts = dict.fromkeys(triples, 0)
            rows = 0
            previous_time = -math.inf
            for index, row in enumerate(reader):
                if "fnum" in fields and float(row["fnum"]) != index:
                    return 0, "fnum is not consecutive from frame 0"
                if maximum_error is not None:
                    time = float(row["frame_time_s"])
                    if not math.isfinite(time) or time <= previous_time or (index == 0 and time != 0):
                        return 0, "frame_time_s must increase from zero"
                    previous_time = time
                for name, columns in triples.items():
                    try:
                        vals = [
                            math.nan if (raw := row[column]) is None or str(raw).strip() == "" else float(str(raw).strip())
                            for column in columns
                        ]
                    except (TypeError, ValueError):
                        return 0, f"non-numeric 3D coordinate for {name} at frame {index}"
                    if any(math.isinf(v) for v in vals):
                        return 0, f"infinite 3D coordinate for {name} at frame {index}"
                    nan_count = sum(math.isnan(v) for v in vals)
                    if 0 < nan_count < len(vals):
                        return 0, f"partial NaN 3D coordinate for {name} at frame {index}"
                    finite = nan_count == 0
                    if finite and maximum_error is not None:
                        diagnostic = [float(row[column]) for column in diagnostics[name]]
                        if not supported_observation(*diagnostic, maximum_error):
                            return 0, f"invalid reconstruction diagnostics for {name} at frame {index}"
                    counts[name] += finite
                rows += 1
    except (OSError, UnicodeError, csv.Error, TypeError, ValueError) as exc:
        return 0, str(exc)
    if expected_frames is not None and rows != expected_frames:
        return 0, f"{rows} rows, expected {expected_frames} frames"
    required = max(2, math.ceil(rows * minimum_coverage))
    if any(count < required for count in counts.values()):
        return 0, f"Insufficient finite XYZ coverage across {rows} rows: {counts}; need {required} each"
    return sum(counts.values()), f"Finite XYZ rows: {counts} of {rows}"


def verified_pose3d_record(path: Path, tag: str, *, quality: dict | None = None) -> dict:
    """Validate a trajectory and its recorded reconstruction and timing evidence."""
    sidecar = path.with_suffix(".metadata.json")
    if path.is_symlink() or sidecar.is_symlink():
        raise ValueError(f"{path.name} or its provenance is a symlink")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if (not isinstance(metadata, dict) or metadata.get("pipeline_step") != "triangulate"
            or metadata.get("model_tag") != tag or not metadata.get("inputs")
            or not isinstance(metadata.get("frames"), int) or not metadata.get("bodyparts")
            or metadata.get("acquisition_sync") not in {"timestamps_verified", "repair_verified", "externally_confirmed"}
            or not isinstance(metadata.get("fps"), (int, float))
            or not math.isfinite(metadata["fps"]) or metadata["fps"] <= 0):
        raise ValueError(f"{path.name} has incomplete triangulation or timing provenance")
    if metadata.get("output_sha256") != file_digest(path):
        raise ValueError(f"{path.name} differs from its recorded checksum")
    settings = metadata if quality is None else {**metadata, **quality}
    valid, reason = pose3d_quality(
        path, expected_frames=metadata["frames"], bodyparts=metadata["bodyparts"],
        minimum_coverage=float(settings.get("min_pose3d_coverage", 0.5)),
        maximum_error=float(settings.get("max_pose3d_reprojection_error_px", DEFAULT_MAX_REPROJECTION_ERROR_PX)),
    )
    if not valid:
        raise ValueError(f"{path.name}: {reason}")
    return metadata
