"""Structural quality checks for exported 3D trajectories."""

import csv
import math
from pathlib import Path


def pose3d_quality(
    path: Path, *, expected_frames: int | None = None, bodyparts=(), minimum_coverage: float = 0.5,
) -> tuple[int, str]:
    """Require a dense frame timeline and sufficient finite observations for each bodypart."""
    if not 0 < minimum_coverage <= 1:
        raise ValueError("min_pose3d_coverage must be in (0, 1].")
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            names = list(bodyparts) or sorted(field[:-2] for field in fields if field.endswith("_x"))
            triples = {name: tuple(f"{name}_{axis}" for axis in "xyz") for name in names}
            if not triples and {"x", "y", "z"} <= fields:
                triples["point"] = ("x", "y", "z")
            if not triples or any(not set(columns) <= fields for columns in triples.values()):
                return 0, "missing expected XYZ columns"
            counts = dict.fromkeys(triples, 0)
            rows = 0
            for index, row in enumerate(reader):
                if "fnum" in fields and float(row["fnum"]) != index:
                    return 0, "fnum is not consecutive from frame 0"
                for name, columns in triples.items():
                    try:
                        counts[name] += all(math.isfinite(float(row[column])) for column in columns)
                    except (TypeError, ValueError):
                        pass
                rows += 1
    except (OSError, UnicodeError, csv.Error, TypeError, ValueError) as exc:
        return 0, str(exc)
    if expected_frames is not None and rows != expected_frames:
        return 0, f"{rows} rows, expected {expected_frames} frames"
    required = max(2, math.ceil(rows * minimum_coverage))
    if any(count < required for count in counts.values()):
        return 0, f"Insufficient finite XYZ coverage across {rows} rows: {counts}; need {required} each"
    return sum(counts.values()), f"Finite XYZ rows: {counts} of {rows}"
