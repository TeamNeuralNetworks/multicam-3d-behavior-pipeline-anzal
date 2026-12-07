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


def record_pose3d(path, source, tag=None):
    path.with_suffix(".metadata.json").write_text(json.dumps({
        "pipeline_step": "triangulate", "model_tag": tag or path.parent.name,
        "inputs": [input_identity(source)], "output_sha256": file_digest(path), "frames": 2,
    }), encoding="utf-8")
    return path
