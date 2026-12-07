"""Regression tests for incorrect frame, camera and trajectory attribution."""

from pathlib import Path
from types import SimpleNamespace
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from behavior_pipeline.analytics.metrics import CompressionEvaluator, _collect_errors
from behavior_pipeline.compute.ssh_sync import has_valid_pose3d_csv
from behavior_pipeline.core.config import resolve_paths
from behavior_pipeline.core.provenance import freshness, input_identity
from behavior_pipeline.pipeline import active_learning, batch_convert, preflight
from behavior_pipeline.pipeline.format_utils import DataIntegrityError, process_trial_eks2anipose
from behavior_pipeline.pipeline.ingest_adapters import SyncSpec
from behavior_pipeline.pipeline.lp_train_skip_eval import _prepare_holdout
from behavior_pipeline.pipeline.steps.anipose import _validate_pose2d_group
from behavior_pipeline.utils.file_io import file_digest

from tests.pose_fixtures import record_pose3d, write_prediction


def _video(path, *, fps=30, color=0, frames=3):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 32))
    assert writer.isOpened()
    try:
        for index in range(frames):
            writer.write(np.full((32, 32, 3), color + index, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_equal_frame_counts_do_not_hide_different_video_timebases(tmp_path):
    _video(tmp_path / "A.mp4", fps=30)
    _video(tmp_path / "B.mp4", fps=60)
    cfg = {"cameras": ["A", "B"], "reference_camera": "A", "sync": "video_only"}
    with pytest.raises(preflight.SyncError, match="timeline or frame rate"):
        preflight.verify_trial_sync(tmp_path, cfg)
    assert (tmp_path / ".preflight_failed").exists()


def test_smart_sync_recomputes_residual_even_with_matching_hashes(tmp_path):
    cfg = {"cameras": ["A", "B"], "reference_camera": "A", "strict_sync": True}
    spec = SyncSpec.from_cfg(cfg)
    tasks = []
    for camera, offset, mapping in [("A", 0, [0, 1, 2]), ("B", 0.02, [0, 0, 0])]:
        path = _video(tmp_path / f"{camera}.mp4", fps=100)
        table = tmp_path / f"{camera}-relative times.txt"
        table.write_text("\n".join(f"{frame} {frame/100} {frame/100 + offset}" for frame in range(3)))
        tasks.append({"dst_mp4": path, "src_avi": path, "camera_name": camera,
                      "reference_camera": "A", "frame_mapping": mapping})
    batch_convert._record_smart_sync(tasks, spec)
    assert batch_convert.verified_smart_sync(tmp_path, ["A", "B"], spec, "A")
    with pytest.raises(preflight.SyncError, match="20.000 ms exceeds 2 ms"):
        preflight.verify_trial_sync(tmp_path, cfg)
    assert not (tmp_path / ".preflight_ok").exists()


def test_complete_camera_conversion_keeps_provenance_and_rejects_mismatched_frames(tmp_path):
    cfg = {"paths": {"model_tag": "study"}, "cameras": ["A", "B"]}
    pred_dir = tmp_path / "predictions" / "study"
    pred_dir.mkdir(parents=True)
    for camera in cfg["cameras"]:
        video = _video(tmp_path / f"{camera}.mp4")
        source = write_prediction(pred_dir / f"{camera}_eks.csv", frames=(0, 1, 2))
        source.with_suffix(".metadata.json").write_text(json.dumps({
            "pipeline_step": "eks", "output_sha256": file_digest(source), "inputs": [input_identity(video)],
        }))
    outputs = process_trial_eks2anipose(tmp_path, cfg=cfg)
    assert len(outputs) == 2
    previous = {path: path.read_bytes() for path in outputs}
    assert all(freshness(path, cfg) == "current" for path in outputs)
    broken = pred_dir / "B_eks.csv"
    write_prediction(broken, frames=(0, 2, 3))
    with pytest.raises(DataIntegrityError, match="Stale prediction"):
        process_trial_eks2anipose(tmp_path, cfg=cfg)

    metadata_path = broken.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    metadata["output_sha256"] = file_digest(broken)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(DataIntegrityError, match="consecutive frame IDs"):
        process_trial_eks2anipose(tmp_path, cfg=cfg)
    assert {path: path.read_bytes() for path in outputs} == previous
    assert all(freshness(path, cfg) == "stale" for path in outputs)

    broken.unlink()
    write_prediction(pred_dir / "B.csv", frames=(0, 1, 2))
    with pytest.raises(DataIntegrityError, match="Missing smoothed predictions"):
        process_trial_eks2anipose(tmp_path, cfg=cfg)



def test_new_hdf5_cannot_certify_predictions_without_provenance(tmp_path):
    cfg = {"paths": {"model_tag": "study"}, "cameras": ["A"]}
    _video(tmp_path / "A.mp4")
    predictions = tmp_path / "predictions" / "study"
    predictions.mkdir(parents=True)
    write_prediction(predictions / "A.csv", frames=(0, 1, 2))
    [converted] = process_trial_eks2anipose(tmp_path, cfg=cfg)
    assert freshness(converted, cfg) == "unknown"


def test_direct_hdf5_input_with_equal_lengths_and_different_frames_is_rejected(tmp_path):
    for camera, frames in [("A", (0, 1, 2)), ("B", (0, 2, 3))]:
        csv = write_prediction(tmp_path / f"{camera}_eks.csv", frames=frames)
        pd.read_csv(csv, header=[0, 1, 2], index_col=0).to_hdf(csv.with_suffix(".h5"), key="poses")
    with pytest.raises(DataIntegrityError, match="consecutive frame IDs"):
        _validate_pose2d_group(list(tmp_path.glob("*.h5")), r"^(A|B)", ["A", "B"], {}, {})


def test_hpc_requires_full_current_results_for_each_file(tmp_path):
    video = _video(tmp_path / "A.mp4")
    directory = tmp_path / "pose-3d" / "study"
    directory.mkdir(parents=True)
    csv = directory / "trial.csv"
    csv.write_text("nose_x,nose_y,nose_z\n1,2,3\n,,\n")
    record_pose3d(csv, video)
    assert not has_valid_pose3d_csv(tmp_path, "study")
    csv.write_text("nose_x,nose_y,nose_z\n1,2,3\n2,3,4\n")
    record_pose3d(csv, video)
    assert has_valid_pose3d_csv(tmp_path, "study")
    csv.write_text("nose_x,nose_y,nose_z\n1,2,3\n3,4,5\n")
    assert not has_valid_pose3d_csv(tmp_path, "study")


def test_outlier_sessions_preserve_trial_identity_at_same_timestamp(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    project = projects / "A_DLC-lab"
    project.mkdir(parents=True)
    (project / "config.yaml").write_text("Task: A_DLC\n")
    for session, value in [("first", 10), ("second", 210)]:
        trial = tmp_path / session
        predictions = trial / "predictions" / "study"
        predictions.mkdir(parents=True)
        _video(trial / "A.mp4", color=value)
        write_prediction(predictions / "A.csv", frames=(0,), values=[[1, 1, 0.1]])

    clock = SimpleNamespace(now=lambda: SimpleNamespace(strftime=lambda _: "20260101_000000_000000"))
    monkeypatch.setattr(active_learning, "datetime", clock)
    cfg = {"paths": {"model_tag": "study"}, "cameras": ["A"]}
    assert active_learning.extract_diverse_outliers(tmp_path, ["A"], {"projects_root": projects}, cfg)
    images = list((project / "labeled-data").glob("*/img00000.png"))
    means = {json.loads((image.parent / "trial.json").read_text())["trial"]: cv2.imread(str(image)).mean()
             for image in images}
    assert means["first"] < 20
    assert means["second"] > 200


def test_evaluate_joins_frame_ids_and_anchors_a_single_root(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    cwd = tmp_path / "other"
    (cwd / "runs").mkdir(parents=True)
    trial = workspace / "runs" / "trial"
    for label in ["baseline", "compressed"]:
        (trial / "predictions" / label).mkdir(parents=True)
    (trial / "A.mp4").touch()
    write_prediction(trial / "predictions" / "baseline" / "A.csv", frames=(0, 1, 2))
    write_prediction(trial / "predictions" / "compressed" / "A.csv", frames=(2, 1))
    config = workspace / "config.yml"
    config.write_text("paths:\n  analysis_root: runs\n")
    monkeypatch.chdir(cwd)
    evaluator = CompressionEvaluator(config, baseline="baseline", outdir=tmp_path / "reports")
    assert evaluator.analysis_root == workspace / "runs"
    assert resolve_paths({"paths": {"analysis_root": "runs", "config_path": str(config)}})["analysis_root"] == evaluator.analysis_root
    errors = _collect_errors("A", ["compressed"], "baseline", ["nose"], "", "singleview", [trial])
    compressed = errors.loc[errors["Quality"] == "compressed"].sort_values("Frame")
    assert compressed["Frame"].tolist() == [0, 1, 2]
    assert compressed["Paired"].tolist() == [False, True, True]
    assert compressed["Error"].dropna().tolist() == [0.0, 0.0]


def test_holdout_partitions_entire_sessions_before_training(tmp_path):
    csv = write_prediction(tmp_path / "labels.csv")
    frame = pd.read_csv(csv, header=[0, 1, 2], index_col=0)
    frame.index = ["labeled-data/train/img00000.png", "labeled-data/heldout/img00000.png"]
    frame.to_csv(csv)
    cfg = SimpleNamespace(data=SimpleNamespace(data_dir=str(tmp_path), csv_file=csv.name))
    [held_out] = _prepare_holdout(cfg, tmp_path / "output", {"heldout"})
    assert pd.read_csv(cfg.data.csv_file, header=[0, 1, 2], index_col=0).index.tolist() == [frame.index[0]]
    assert pd.read_csv(held_out, header=[0, 1, 2], index_col=0).index.tolist() == [frame.index[1]]
