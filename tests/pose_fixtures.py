"""Small deterministic pose fixtures for workflow tests."""

import json

import pandas as pd

from behavior_pipeline.core.provenance import input_identity
from behavior_pipeline.utils.file_io import file_digest


def write_prediction(path, *, bodypart="nose", frames=(0, 1), values=None):
    columns = pd.MultiIndex.from_product(
        [["model"], [bodypart], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    if values is None:
        values = [[float(frame), float(frame), 0.99] for frame in frames]
    pd.DataFrame(values, index=list(frames), columns=columns).to_csv(path)
    return path


def record_pose3d(
    path,
    source,
    tag=None,
    *,
    fps=30.0,
    acquisition_sync="timestamps_verified",
    error=0.5,
    ncams=2,
    score=0.95,
):
    frame = pd.read_csv(path)
    changed = False
    bodyparts = sorted(col[:-2] for col in frame.columns if col.endswith("_x"))
    if not bodyparts and {"x", "y", "z"} <= set(frame.columns):
        frame = frame.rename(columns={"x": "point_x", "y": "point_y", "z": "point_z"})
        bodyparts = ["point"]
        changed = True
    if "fnum" not in frame.columns:
        frame["fnum"] = list(range(len(frame)))
        changed = True
    if "frame_time_s" not in frame.columns:
        frame["frame_time_s"] = [idx / float(fps) for idx in range(len(frame))]
        changed = True
    for part in bodyparts:
        for suffix, default_val in (("error", float(error)), ("ncams", int(ncams)), ("score", float(score))):
            col = f"{part}_{suffix}"
            if col not in frame.columns:
                frame[col] = default_val
                changed = True
    if changed:
        frame.to_csv(path, index=False)
    path.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "pipeline_step": "triangulate",
                "model_tag": tag or path.parent.name,
                "inputs": [input_identity(source)],
                "output_sha256": file_digest(path),
                "frames": len(frame),
                "bodyparts": bodyparts,
                "fps": float(fps),
                "acquisition_sync": acquisition_sync,
            }
        ),
        encoding="utf-8",
    )
    return path
