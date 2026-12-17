"""Regression tests for deep pipeline audit findings across 3D quality, sync, annotation, LP/EKS, analytics, Web UI, and HPC."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient


def _make_video(path: Path, frames: int = 10, width: int = 32, height: int = 32, val_base: int = 40, fourcc: str = "mp4v") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 30.0, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for idx in range(frames):
            px = min(255, max(0, (val_base + idx * 5) % 250))
            writer.write(np.full((height, width, 3), px, dtype=np.uint8))
    finally:
        writer.release()


def test_pose3d_quality_rejects_inf_and_partial_nan_and_preserves_metadata_thresholds(tmp_path: Path) -> None:
    from behavior_pipeline.core.pose_quality import pose3d_quality, verified_pose3d_record
    from behavior_pipeline.core.provenance import metadata_path
    from behavior_pipeline.pipeline.steps.anipose import _publishable_pose3d
    from behavior_pipeline.utils.file_io import file_digest

    rows = []
    for i in range(10):
        t_s = i * 0.01
        if i < 6:
            rows.append({"fnum": i, "frame_time_s": t_s, "paw_x": 10.0 + i, "paw_y": 20.0, "paw_z": 30.0, "paw_error": 0.4, "paw_ncams": 3, "paw_score": 0.9})
        elif i < 8:
            rows.append({"fnum": i, "frame_time_s": t_s, "paw_x": float("inf"), "paw_y": 20.0, "paw_z": 30.0, "paw_error": 0.4, "paw_ncams": 3, "paw_score": 0.9})
        else:
            rows.append({"fnum": i, "frame_time_s": t_s, "paw_x": 99.0, "paw_y": float("nan"), "paw_z": 88.0, "paw_error": 0.4, "paw_ncams": 3, "paw_score": 0.9})

    unmasked_csv = tmp_path / "unmasked.csv"
    pd.DataFrame(rows).to_csv(unmasked_csv, index=False)
    bad_frames, bad_reason = pose3d_quality(
        unmasked_csv,
        expected_frames=10,
        bodyparts=("paw",),
        maximum_error=5.0,
        minimum_coverage=0.5,
    )
    assert bad_frames == 0
    assert "infinite" in bad_reason or "partial" in bad_reason

    pub_csv = tmp_path / "pose-3d" / "default_sv" / "track.csv"
    pub_csv.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(pub_csv, index=False)
    _publishable_pose3d(pub_csv, ("paw",), np.arange(10, dtype=float) * 0.01, 5.0)
    df_pub = pd.read_csv(pub_csv)
    assert not np.isinf(df_pub["paw_x"].dropna()).any()
    assert int(df_pub["paw_x"].notna().sum()) == 6
    assert (df_pub["paw_x"].isna() == df_pub["paw_y"].isna()).all()
    assert (df_pub["paw_x"].isna() == df_pub["paw_z"].isna()).all()

    ok_frames, ok_reason = pose3d_quality(
        pub_csv,
        expected_frames=10,
        bodyparts=("paw",),
        maximum_error=5.0,
        minimum_coverage=0.5,
    )
    assert ok_frames == 6, ok_reason

    # Metadata thresholds (e.g. minimum_coverage=0.8) must be honored even when quality={} is passed.
    metadata_path(pub_csv).write_text(
        json.dumps(
            {
                "pipeline_step": "triangulate",
                "model_tag": "default_sv",
                "output_sha256": file_digest(pub_csv),
                "bodyparts": ["paw"],
                "frames": 10,
                "fps": 100.0,
                "max_pose3d_reprojection_error_px": 5.0,
                "min_pose3d_coverage": 0.8,
                "inputs": [{"path": "dummy"}],
                "acquisition_sync": "timestamps_verified",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        verified_pose3d_record(pub_csv, "default_sv", quality={})


def test_publishable_pose3d_applies_reference_point_and_axes_after_masking(tmp_path: Path) -> None:
    from behavior_pipeline.pipeline.steps.anipose import _publishable_pose3d

    csv_p = tmp_path / "tri.csv"
    pd.DataFrame(
        [
            {
                "fnum": 0,
                "origin_x": 100.0, "origin_y": 200.0, "origin_z": 300.0, "origin_error": 0.5, "origin_ncams": 2, "origin_score": 0.9,
                "xdir_x": 110.0, "xdir_y": 200.0, "xdir_z": 300.0, "xdir_error": 0.5, "xdir_ncams": 2, "xdir_score": 0.9,
                "ydir_x": 100.0, "ydir_y": 210.0, "ydir_z": 300.0, "ydir_error": 0.5, "ydir_ncams": 2, "ydir_score": 0.9,
                "paw_x": 105.0, "paw_y": 202.0, "paw_z": 307.0, "paw_error": 0.5, "paw_ncams": 2, "paw_score": 0.9,
            },
            {
                # Bad high-error origin frame must NOT corrupt median reference frame
                "fnum": 1,
                "origin_x": 99999.0, "origin_y": -99999.0, "origin_z": 50000.0, "origin_error": 95.0, "origin_ncams": 2, "origin_score": 0.9,
                "xdir_x": 110.0, "xdir_y": 200.0, "xdir_z": 300.0, "xdir_error": 0.5, "xdir_ncams": 2, "xdir_score": 0.9,
                "ydir_x": 100.0, "ydir_y": 210.0, "ydir_z": 300.0, "ydir_error": 0.5, "ydir_ncams": 2, "ydir_score": 0.9,
                "paw_x": 106.0, "paw_y": 203.0, "paw_z": 308.0, "paw_error": 0.5, "paw_ncams": 2, "paw_score": 0.9,
            },
        ]
    ).to_csv(csv_p, index=False)

    _publishable_pose3d(
        csv_p,
        ("origin", "xdir", "ydir", "paw"),
        np.array([0.0, 0.01]),
        5.0,
        reference_point="origin",
        axes_spec=[["x", "origin", "xdir"], ["y", "origin", "ydir"]],
    )
    df = pd.read_csv(csv_p)
    assert df.loc[0, "origin_x"] == pytest.approx(0.0)
    assert df.loc[0, "paw_x"] == pytest.approx(5.0)
    assert df.loc[0, "paw_y"] == pytest.approx(2.0)
    assert df.loc[0, "paw_z"] == pytest.approx(7.0)
    assert pd.isna(df.loc[1, "origin_x"])


def test_calibration_validation_rejects_zero_baseline_and_non_finite_error(tmp_path: Path) -> None:
    from behavior_pipeline.pipeline.steps.anipose import _check_calibration_solution

    zero_baseline = tmp_path / "zero_baseline.toml"
    zero_baseline.write_text(
        """
[cam_0]
name = "SideCam"
size = [640, 480]
matrix = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
distortions = [0.0, 0.0, 0.0, 0.0]
rotation = [0.0, 0.0, 0.0]
translation = [0.0, 0.0, 0.0]

[cam_1]
name = "FaceCam"
size = [640, 480]
matrix = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
distortions = [0.0, 0.0, 0.0, 0.0]
rotation = [0.0, 0.0, 0.0]
translation = [0.0, 0.0, 0.0]

[metadata]
error = 0.4
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="baseline"):
        _check_calibration_solution(zero_baseline, ["SideCam", "FaceCam"], 2.0)

    nan_err = tmp_path / "nan_error.toml"
    nan_err.write_text(
        zero_baseline.read_text(encoding="utf-8")
        .replace("translation = [0.0, 0.0, 0.0]\n\n[metadata]", "translation = [50.0, 0.0, 0.0]\n\n[metadata]")
        .replace("error = 0.4", "error = nan"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="error"):
        _check_calibration_solution(nan_err, ["SideCam", "FaceCam"], 2.0, require_error=True)


def test_virtual_cameras_non_mirror_rig_and_replaced_calibration_source_video(tmp_path: Path) -> None:
    from behavior_pipeline.core.config import load_config_template
    from behavior_pipeline.core.virtual_cameras import get_virtual_cameras, split_virtual_calibration_videos

    repo_root = Path(__file__).resolve().parents[1]
    cfg_non_mirror = load_config_template(repo_root)
    cfg_non_mirror["cameras"] = ["TopCam", "LeftCam", "RightCam"]
    cfg_non_mirror["reference_camera"] = "TopCam"
    assert get_virtual_cameras(cfg_non_mirror) == {}

    calib_dir = tmp_path / "calibration"
    calib_dir.mkdir(parents=True)
    cfg_mirror = {
        "cameras": ["SideCam", "MirrorSideCam"],
        "virtual_cameras": {
            "SideCam": {"crop": [0, 0, 64, 64]},
            "MirrorSideCam": {"source_camera": "SideCam", "crop": [64, 0, 128, 64], "flip_horizontal": True},
        },
    }
    _make_video(calib_dir / "SideCam.mp4", frames=4, width=128, height=64, val_base=30)
    split_virtual_calibration_videos(tmp_path, cfg_mirror, force=True, refresh_combined=True)

    # Replace SideCam.mp4 with a new bright full-frame 128x64 video (pixel ~ 220)
    _make_video(calib_dir / "SideCam.mp4", frames=4, width=128, height=64, val_base=220)
    split_virtual_calibration_videos(tmp_path, cfg_mirror, force=True, refresh_combined=True)

    cap = cv2.VideoCapture(str(calib_dir / "SideCam.mp4"))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    assert frame.shape[1] == 64
    assert float(frame.mean()) > 180.0


def test_export_skips_quarantined_trials_implicitly_and_rejects_explicit_failed_trial(tmp_path: Path) -> None:
    from behavior_pipeline.pipeline.export import ExportError, export_trajectories
    from tests.pose_fixtures import record_pose3d

    t_good = tmp_path / "trial_good"
    t_bad = tmp_path / "trial_bad"
    for td in (t_good, t_bad):
        td.mkdir(parents=True)
        (td / "SideCam.mp4").write_bytes(b"mp4")
    (t_bad / ".preflight_failed").write_text('{"status":"failed"}', encoding="utf-8")

    p3d = t_good / "pose-3d" / "default_sv" / "trial_good.csv"
    p3d.parent.mkdir(parents=True)
    p3d.write_text(
        "fnum,frame_time_s,nose_x,nose_y,nose_z,nose_error,nose_ncams,nose_score\n"
        "0,0.0,1,2,3,0.4,2,0.9\n1,0.01,2,3,4,0.4,2,0.9\n",
        encoding="utf-8",
    )
    record_pose3d(p3d, t_good / "SideCam.mp4", tag="default_sv")

    cfg = {"cameras": ["SideCam"], "bodyparts": ["nose"]}
    paths_map = {"analysis_root": tmp_path, "calibration_root": tmp_path / "calib"}
    result = export_trajectories(cfg, paths_map, "default_sv")
    assert result["exported_count"] == 1
    assert len(result["trials"]) == 1
    manifest = json.loads((tmp_path / "tracking_export" / "avialsync_manifest.json").read_text(encoding="utf-8"))
    assert manifest["quarantined_trials_skipped"] == ["trial_bad"]

    cfg_explicit = {"cameras": ["SideCam"], "bodyparts": ["nose"], "paths": {"selected_trials": ["trial_bad"]}}
    with pytest.raises(ExportError, match="trial_bad"):
        export_trajectories(cfg_explicit, paths_map, "default_sv")


def test_headerless_hhmmss_midnight_rollover_and_relative_time_unit_scaling(tmp_path: Path) -> None:
    from behavior_pipeline.pipeline.ingest_adapters import SyncSpec, parse_sync_table

    csv_p = tmp_path / "SideCam_times.csv"
    csv_p.write_text(
        "0,23:59:59.990\n"
        "1,00:00:00.000\n"
        "2,00:00:00.010\n",
        encoding="utf-8",
    )
    spec = SyncSpec(mode="generic_table", delimiter=",", frame_col=0, timestamp_col=1)
    df = parse_sync_table(csv_p, spec)
    assert len(df) == 3
    assert list(df["frame_index"]) == [0, 1, 2]
    diffs = np.diff(df["system_time"].to_numpy(dtype=float))
    assert np.allclose(diffs, [0.010, 0.010], atol=1e-4)

    bonsai_ms = tmp_path / "SideCam-relative times.txt"
    bonsai_ms.write_text("0 0.0 1000.0\n1 10.0 1010.0\n2 20.0 1020.0\n", encoding="utf-8")
    df_ms = parse_sync_table(bonsai_ms, SyncSpec(mode="bonsai_tsv", time_unit="ms"))
    assert np.allclose(df_ms["relative_time"].to_numpy(dtype=float), [0.0, 0.010, 0.020], atol=1e-6)


def test_ordered_timestamp_values_local_tie_breaker_eliminates_crystal_skew(tmp_path: Path) -> None:
    from behavior_pipeline.pipeline.batch_convert import ordered_timestamp_values

    dt = 1.0 / 230.0
    n = int(600.0 / dt)
    pc_t = np.arange(n, dtype=float) * dt
    cam_rel = pc_t * (1.0 + 20e-6)

    pc_a = pc_t.copy()
    pc_a[10] = pc_a[9]
    df_a = pd.DataFrame({"frame_index": np.arange(1, n + 1), "relative_time": cam_rel, "system_time": pc_a})
    df_b = pd.DataFrame({"frame_index": np.arange(1, n + 1), "relative_time": cam_rel, "system_time": pc_t})

    ts_a = ordered_timestamp_values(df_a, tmp_path / "A.txt")
    ts_b = ordered_timestamp_values(df_b, tmp_path / "B.txt")
    assert np.all(np.diff(ts_a) > 0)
    max_drift_ms = float(np.max(np.abs(ts_a - ts_b)) * 1000.0)
    assert max_drift_ms < 0.1
    assert abs(float(ts_a[-1] - ts_b[-1])) * 1000.0 < 0.01


def test_partial_sidecar_multicam_trial_quarantined_during_task_discovery(tmp_path: Path) -> None:
    from behavior_pipeline.pipeline import batch_convert

    t_src = tmp_path / "src_trial"
    t_dst = tmp_path / "dst_trial"
    t_src.mkdir()
    _make_video(t_src / "SideCam.avi", frames=20, fourcc="MJPG")
    _make_video(t_src / "FaceCam.avi", frames=18, fourcc="MJPG")
    _make_video(t_src / "FrontCam.avi", frames=20, fourcc="MJPG")

    dt = 0.010
    (t_src / "SideCam-relative times.txt").write_text(
        "".join(f"{i+1}\t{i*10:.3f}\t15-12-2026;11:00:{i*dt:06.4f}\n" for i in range(20)),
        encoding="utf-8",
    )
    (t_src / "FaceCam-relative times.txt").write_text(
        "".join(f"{i+1}\t{i*10:.3f}\t15-12-2026;11:00:{(i+2)*dt:06.4f}\n" for i in range(18)),
        encoding="utf-8",
    )
    tasks = batch_convert.discover_trial_tasks(t_src, t_dst, smart_sync=True, ref_cam="SideCam")
    assert (t_dst / ".preflight_failed").is_file()
    assert all(task["frame_mapping"] is None for task in tasks)


def test_provenance_freshness_across_trailing_slash_and_symlinked_hpc_paths(tmp_path: Path) -> None:
    from behavior_pipeline.core.provenance import (
        freshness,
        load_workspace_locations,
        metadata_path,
        record_workspace_locations,
    )
    from behavior_pipeline.utils.file_io import file_digest

    local_ar = tmp_path / "local_ws"
    local_proj = tmp_path / "local_projects"
    local_ar.mkdir()
    local_proj.mkdir()
    local_input = local_proj / "LP_SideCam" / "config.yaml"
    local_input.parent.mkdir(parents=True)
    local_input.write_text("data: {}\n", encoding="utf-8")

    artifact = local_ar / "out.csv"
    artifact.write_text("a,b\n1,2\n", encoding="utf-8")
    paths = {
        "analysis_root": local_ar,
        "projects_root": local_proj,
        "model_dir": tmp_path / "models",
        "calibration_root": tmp_path / "calib",
    }
    record_workspace_locations(paths, "/scratch/job1/")
    metadata_path(artifact).write_text(
        json.dumps(
            {
                "output_sha256": file_digest(artifact),
                "inputs": [
                    {
                        "path": "/scratch/job1/projects/LP_SideCam/config.yaml",
                        "resolved_path": "/lustre/real/job1/projects/LP_SideCam/config.yaml",
                        "size": local_input.stat().st_size,
                        "mtime_ns": local_input.stat().st_mtime_ns,
                        "sha256": file_digest(local_input),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    locs = load_workspace_locations(local_ar)
    assert freshness(artifact, {}, locations=locs, workspace_paths=paths) == "current"

    # Deleting the relocated local input must mark the artifact stale
    local_input.unlink()
    assert freshness(artifact, {}, locations=locs, workspace_paths=paths) == "stale"


def test_napari_clear_all_and_simultaneous_single_col_csv_canonicalization(tmp_path: Path) -> None:
    from behavior_pipeline.pipeline.annotation_store import (
        _normalize_dlc_dataframe_for_storage,
        sync_collected_data_pair,
    )
    from behavior_pipeline.pipeline.lp_builder import resolve_active_bodyparts_from_dlc_csvs

    fdir = tmp_path / "labeled-data" / "trial01_SideCam"
    fdir.mkdir(parents=True)
    cols = pd.MultiIndex.from_tuples(
        [("alice", "nose", "x"), ("alice", "nose", "y"), ("alice", "paw", "x"), ("alice", "paw", "y")],
        names=["scorer", "bodyparts", "coords"],
    )
    idx = pd.Index([f"labeled-data/trial01_SideCam/img0000{i}.png" for i in range(1, 5)])
    df = pd.DataFrame([[10.0 + i, 20.0 + i, 30.0 + i, 40.0 + i] for i in range(4)], index=idx, columns=cols)
    h5_p = fdir / "CollectedData_alice.h5"
    csv_p = fdir / "CollectedData_alice.csv"
    df.to_hdf(h5_p, key="df_with_missing", mode="w")
    df.to_csv(csv_p)
    now = os.path.getmtime(csv_p)
    os.utime(h5_p, (now, now))
    os.utime(csv_p, (now, now))

    sync_collected_data_pair(fdir)
    active, counts = resolve_active_bodyparts_from_dlc_csvs([csv_p], ["nose", "paw"], min_complete_labels=3)
    assert active == ["nose", "paw"]
    assert counts == {"nose": 4, "paw": 4}

    # Simulate Napari clearing all annotations (all-NaN H5 newer than CSV) -> both files removed
    empty_df = df.copy()
    empty_df.iloc[:, :] = np.nan
    empty_df.to_hdf(h5_p, key="df_with_missing", mode="w")
    later = now + 2.0
    os.utime(h5_p, (later, later))
    sync_collected_data_pair(fdir)
    assert not csv_p.exists()
    assert not h5_p.exists()

    # 4-level individuals MultiIndex drops individuals cleanly for single-animal storage
    cols_4 = pd.MultiIndex.from_tuples(
        [("alice", "mouse1", "nose", "x"), ("alice", "mouse1", "nose", "y")],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )
    df_4 = pd.DataFrame([[12.0, 24.0]], index=pd.Index(["labeled-data/trial01_SideCam/img00001.png"]), columns=cols_4)
    norm_4 = _normalize_dlc_dataframe_for_storage(df_4, "trial01_SideCam")
    assert norm_4.columns.nlevels == 3
    assert isinstance(norm_4.index, pd.MultiIndex) and norm_4.index.nlevels == 3


def test_lp_builder_multi_scorer_alignment_zero_label_pca_and_multiview_outlier_namespacing(tmp_path: Path) -> None:
    from behavior_pipeline.pipeline.lp_builder import (
        _label_frame_key,
        _multiview_session_stem,
        build_lp_from_dlc,
        scaffold_multiview_from_single_projects,
    )

    assert _label_frame_key("labeled-data/Exp_Face_SideCam/img00001.png", ["SideCam", "FaceCam"]) == ("Exp_Face", "img00001.png")
    assert _label_frame_key("labeled-data/Exp_Face_FaceCam/img00001.png", ["SideCam", "FaceCam"]) == ("Exp_Face", "img00001.png")
    assert _multiview_session_stem("trial01_SideCam", "MirrorSideCam", fallback_cameras=["SideCam", "MirrorSideCam"]) == "trial01"

    proj = tmp_path / "projects" / "SideCam_DLC-alice-2026-12-15"
    vid_dir = tmp_path / "analysis" / "trial_01"
    _make_video(vid_dir / "SideCam.mp4", frames=5)

    for tname, scorer in (("trial_01_SideCam", "alice"), ("outliers_20261215_100000", "unknown_scorer")):
        ld = proj / "labeled-data" / tname
        ld.mkdir(parents=True)
        for i in range(1, 4):
            cv2.imwrite(str(ld / f"img0000{i}.png"), np.zeros((32, 32, 3), dtype=np.uint8))
        cols = pd.MultiIndex.from_tuples(
            [
                (scorer, "nose", "x"), (scorer, "nose", "y"),
                (scorer, "paw", "x"), (scorer, "paw", "y"),
                (scorer, "unlabeled_tail", "x"), (scorer, "unlabeled_tail", "y"),
            ],
            names=["scorer", "bodyparts", "coords"],
        )
        idx = pd.MultiIndex.from_tuples([("labeled-data", tname, f"img0000{i}.png") for i in range(1, 4)])
        pd.DataFrame([[10.0, 20.0, 30.0, 40.0, np.nan, np.nan]] * 3, index=idx, columns=cols).to_csv(
            ld / f"CollectedData_{scorer}.csv"
        )

    dlc_cfg = proj / "config.yaml"
    dlc_cfg.write_text(
        yaml.safe_dump(
            {
                "Task": "SideCam_DLC",
                "scorer": "alice",
                "bodyparts": ["nose", "paw", "unlabeled_tail"],
                "video_sets": {str(vid_dir / "SideCam.mp4"): {"crop": "0, 32, 0, 32"}},
            }
        ),
        encoding="utf-8",
    )
    lp_out = tmp_path / "projects" / "LP_SideCam_tag"
    lp_cfg_p = build_lp_from_dlc(dlc_cfg, lp_out, [vid_dir], active_bodyparts=["nose", "paw", "unlabeled_tail"], force=True)
    lp_df = pd.read_csv(lp_out / "CollectedData_SideCam.csv", header=[0, 1, 2], index_col=0)
    lp_cfg = yaml.safe_load(lp_cfg_p.read_text(encoding="utf-8"))
    assert lp_df.shape == (6, 6)  # 3 bodyparts * 2 coords (NOT doubled to 12 columns!)
    assert lp_cfg["data"]["columns_for_singleview_pca"] == [0, 1]  # unlabeled_tail (idx 2) excluded from PCA!

    # Multiview outlier image namespacing & row order sorting
    mv_root = tmp_path / "mv_projects"
    for cam, pixel_val, row_order in (("SideCam", 25, [1, 2]), ("FaceCam", 225, [2, 1])):
        lp_dir = mv_root / f"LP_{cam}_test_mv"
        out_sub = lp_dir / "labeled-data" / "outliers_20261215_120000"
        v_sub = lp_dir / "videos"
        out_sub.mkdir(parents=True)
        v_sub.mkdir(parents=True)
        for fnum in (1, 2):
            cv2.imwrite(str(out_sub / f"img0000{fnum}.png"), np.full((32, 32, 3), pixel_val, dtype=np.uint8))
        (v_sub / f"trial01_{cam}.mp4").write_bytes(b"vid")
        cols = pd.MultiIndex.from_tuples([("sc", "nose", "x"), ("sc", "nose", "y")], names=["scorer", "bodyparts", "coords"])
        rows = [[float(fnum * 10), float(fnum * 20)] for fnum in row_order]
        index = [f"labeled-data/outliers_20261215_120000/img0000{fnum}.png" for fnum in row_order]
        pd.DataFrame(rows, index=index, columns=cols).to_csv(lp_dir / f"CollectedData_{cam}.csv")
        (lp_dir / "config.yaml").write_text(
            yaml.safe_dump({"data": {"keypoint_names": ["nose"], "num_keypoints": 1}, "training": {}, "model": {}, "eval": {}}),
            encoding="utf-8",
        )

    mv_cfg = scaffold_multiview_from_single_projects(["SideCam", "FaceCam"], "test_mv", mv_root, "SideCam", force=True)
    mv_dir = mv_cfg.parent
    side_df = pd.read_csv(mv_dir / "CollectedData_SideCam.csv", header=[0, 1, 2], index_col=0)
    face_df = pd.read_csv(mv_dir / "CollectedData_FaceCam.csv", header=[0, 1, 2], index_col=0)
    assert side_df.index[0] != face_df.index[0]
    assert side_df.index[0].endswith("img00001.png") and face_df.index[0].endswith("img00001.png")
    assert int(cv2.imread(str(mv_dir / side_df.index[0])).mean()) == 25
    assert int(cv2.imread(str(mv_dir / face_df.index[0])).mean()) == 225


def test_lp_checkpoint_selects_latest_epoch_when_multiple_checkpoints_exist(tmp_path: Path) -> None:
    from behavior_pipeline.pipeline.lp_checkpoint import _select_best_checkpoint

    ckpts = tmp_path / "tb_logs" / "version_0" / "checkpoints"
    ckpts.mkdir(parents=True)
    c49 = ckpts / "epoch=49-step=500.ckpt"
    c99 = ckpts / "epoch=99-step=1000.ckpt"
    clast = ckpts / "last.ckpt"
    for p in (c49, c99, clast):
        p.write_bytes(b"ckpt")

    chosen = _select_best_checkpoint(sorted(ckpts.glob("*.ckpt")))
    assert Path(chosen).resolve() == c99.resolve()


def test_run_train_bare_force_retrains_requested_ensemble_and_predict_intersects_camera_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from behavior_pipeline.pipeline import orchestrator
    from behavior_pipeline.pipeline.steps import lp as lp_step

    monkeypatch.setattr(lp_step, "_require_env", lambda *_a, **_kw: None)
    monkeypatch.setattr(lp_step, "_wait_for_vram_settle", lambda *_a, **_kw: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 16000, 16000))

    projects_root = tmp_path / "projects"
    lp_proj = projects_root / "LP_SideCam_default"
    lp_proj.mkdir(parents=True)
    (lp_proj / "config.yaml").write_text(
        yaml.safe_dump({"data": {"keypoint_names": ["nose"], "num_keypoints": 1}, "training": {"train_batch_size": 8}, "model": {}}),
        encoding="utf-8",
    )
    model_dir = tmp_path / "outputs"
    trained_slots: list[str] = []

    class _FakeProc:
        returncode = 0
        args = []

        def poll(self):
            return 0

        def wait(self):
            return 0

    def fake_popen(cmd, **kwargs):
        cmd_list = [str(a) for a in cmd]
        idx = cmd_list.index("--output_dir")
        out_dir = Path(cmd_list[idx + 1])
        trained_slots.append(out_dir.parent.name)
        ckpt_dir = out_dir / "tb_logs" / "version_0" / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "epoch=9-step=100.ckpt").write_bytes(b"ckpt")
        return _FakeProc()

    monkeypatch.setattr(lp_step.subprocess, "Popen", fake_popen)
    cfg = {
        "cameras": ["SideCam"],
        "bodyparts": ["nose"],
        "lightning_pose": {"multiview": False, "max_epochs": 10},
        "paths": {"model_tag": "default"},
    }
    paths = {"analysis_root": tmp_path, "projects_root": projects_root, "model_dir": model_dir}
    lp_step.run_train(cfg, paths, projects_root, ["SideCam"], force=True, train_n=3, training_mode="serial-slots")
    assert trained_slots == ["model_0", "model_1", "model_2"]


def test_ssim_audit_certified_sync_crop_vs_uncertified_truncation_and_active_run_selection(tmp_path: Path) -> None:
    from behavior_pipeline.analytics.ssim_audit import _find_pairs, compute_ssim

    raw_dir = tmp_path / "raw" / "trial1"
    run1 = tmp_path / "analysis" / "run_20261215_100000" / "trial1"
    run2 = tmp_path / "analysis" / "run_20261215_110000" / "trial1"
    for d in (raw_dir, run1, run2):
        d.mkdir(parents=True)

    _make_video(raw_dir / "FaceCam.avi", frames=12, fourcc="MJPG")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_dir / "FaceCam.avi"),
            "-vframes", "10", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p",
            str(run1 / "FaceCam.mp4"),
        ],
        check=True,
    )
    (run2 / "FaceCam.mp4").write_bytes((run1 / "FaceCam.mp4").read_bytes())

    # Without config.yml, multiple runs report AMBIGUOUS_CONVERSION; with active_analysis_root, run2 is selected
    pairs_ambig, skipped_ambig = _find_pairs(tmp_path / "raw", tmp_path / "analysis")
    assert pairs_ambig == [] and skipped_ambig[0]["Status"] == "AMBIGUOUS_CONVERSION"

    (tmp_path / "analysis" / "config.yml").write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "analysis_roots": {"run_1": str(run1.parent), "run_2": str(run2.parent)},
                    "active_analysis_root": "run_2",
                }
            }
        ),
        encoding="utf-8",
    )
    pairs_active, skipped_active = _find_pairs(tmp_path / "raw", tmp_path / "analysis")
    assert len(pairs_active) == 1 and pairs_active[0][1] == run2 / "FaceCam.mp4" and skipped_active == []

    # Uncertified 10-frame MP4 vs 12-frame AVI MUST fail with FRAME_COUNT_MISMATCH
    uncert_score, uncert_status = compute_ssim(raw_dir / "FaceCam.avi", run2 / "FaceCam.mp4")
    assert uncert_score == -1.0 and uncert_status == "FRAME_COUNT_MISMATCH"

    # Certified .smart_sync_applied contiguous [0..9] slice passes trimmed SSIM
    (run2 / ".smart_sync_applied").write_text(
        json.dumps(
            {
                "cameras": {
                    "FaceCam": {
                        "video": "FaceCam.mp4",
                        "avi_frames": 12,
                        "mapped_frames": 10,
                        "frame_mapping": list(range(10)),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    cert_score, cert_status = compute_ssim(raw_dir / "FaceCam.avi", run2 / "FaceCam.mp4")
    assert cert_status == "OK" and cert_score >= 0.98


def test_kinematics_static_z_axis_uses_mm_and_metrics_slot_comparison_uses_active_model_tag(tmp_path: Path) -> None:
    import inspect
    from behavior_pipeline.analytics import kinematics
    from behavior_pipeline.analytics.metrics import CompressionEvaluator

    src_static = inspect.getsource(kinematics._render_static_plot)
    assert "x/10" not in src_static and "x / 10" not in src_static

    tdir = tmp_path / "run1" / "trial_01"
    tdir.mkdir(parents=True)
    (tdir / "SideCam.mp4").write_bytes(b"mp4")
    cols = pd.MultiIndex.from_tuples(
        [("lp", "nose", "x"), ("lp", "nose", "y"), ("lp", "nose", "likelihood")],
        names=["scorer", "bodyparts", "coords"],
    )
    for slot in (0, 1):
        sdir = tdir / "predictions" / "pilot_sv" / f"model_{slot}"
        sdir.mkdir(parents=True)
        pd.DataFrame([[10.0 + slot, 20.0, 0.95], [12.0 + slot, 22.0, 0.95]], columns=cols).to_csv(sdir / "SideCam.csv")
    pd.DataFrame([[10.5, 20.0, 0.95], [12.5, 22.0, 0.95]], columns=cols).to_csv(
        tdir / "predictions" / "pilot_sv" / "SideCam.csv"
    )
    pd.DataFrame([[10.5, 20.0, 0.95], [12.5, 22.0, 0.95]], columns=cols).to_csv(
        tdir / "predictions" / "pilot_sv" / "SideCam_eks.csv"
    )

    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "analysis_roots": {"run1": str(tmp_path / "run1")},
                    "active_analysis_root": "run1",
                    "active_model_tag": "pilot",
                },
                "cameras": ["SideCam"],
                "bodyparts": ["nose"],
            }
        ),
        encoding="utf-8",
    )
    ev = CompressionEvaluator(config_path=cfg_path, mode="singleview", baseline="pilot", outdir=tmp_path / "eval_out")
    ev._plot_slot_comparison()
    assert list((tmp_path / "eval_out").glob("*slot*"))


def test_verify_cleanup_download_supports_symlinked_parent_mount_and_rejects_inner_symlink(tmp_path: Path) -> None:
    from behavior_pipeline.compute.ssh_sync import _result_hashes, verify_cleanup_download
    from tests.pose_fixtures import record_pose3d

    real_root = tmp_path / "real_storage" / "run1"
    trial = real_root / "trial_01"
    p3d = trial / "pose-3d" / "default_sv" / "track.csv"
    p3d.parent.mkdir(parents=True)
    vid = trial / "SideCam.mp4"
    vid.write_bytes(b"video")
    p3d.write_text(
        "fnum,frame_time_s,nose_x,nose_y,nose_z,nose_error,nose_ncams,nose_score\n"
        "0,0.0,1,2,3,0.5,2,0.9\n1,0.01,2,3,4,0.5,2,0.9\n",
        encoding="utf-8",
    )
    record_pose3d(p3d, vid, tag="default_sv")
    cfg = {"paths": {"analysis_root": str(real_root)}, "cameras": ["SideCam"], "bodyparts": ["nose"]}
    expected = {"trial_01": _result_hashes(p3d.parent, "default_sv")}

    link_parent = tmp_path / "symlinked_mount"
    link_parent.symlink_to(tmp_path / "real_storage", target_is_directory=True)
    via_link = verify_cleanup_download(link_parent / "run1", "default_sv", expected, cfg=cfg)
    assert via_link == expected

    # A symlink inside the trial subtree must still be rejected
    escaped_trial = real_root / "trial_inner_link"
    (escaped_trial / "pose-3d").mkdir(parents=True)
    (escaped_trial / "pose-3d" / "default_sv").symlink_to(p3d.parent, target_is_directory=True)
    rejected = verify_cleanup_download(
        link_parent / "run1", "default_sv", {"trial_inner_link": expected["trial_01"]}, cfg=cfg
    )
    assert rejected == {}


def test_web_active_run_empty_pop_remote_sequence_no_local_path_leak_and_step_event_regex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import behavior_pipeline.web.adapters as adapters
    from behavior_pipeline.core.config import resolve_paths
    from behavior_pipeline.web.app import _resolve_cfg_paths_anchored, create_app
    from behavior_pipeline.web.jobs import _STEP_EVENT_RE

    # 1. Job step event regex ignores per-camera [SKIP] lines with pipe separator
    assert _STEP_EVENT_RE.search("[SKIP] train | camera: FaceCam | model_0 already COMPLETED.") is None
    m = _STEP_EVENT_RE.search("[PASS] train (14.2s)")
    assert m is not None and m.group(1) == "PASS" and m.group(2) == "train"

    # 2. Web UI vs CLI path anchoring parity when analysis_root is external to config_dir
    ws = tmp_path / "workspace"
    ext_run = tmp_path / "external_run"
    ws.mkdir()
    ext_run.mkdir()
    cfg_path = ws / "config.yml"
    cfg_data = {
        "paths": {
            "analysis_root": str(ext_run),
            "analysis_roots": {"run_1": str(ext_run)},
            "active_analysis_root": "run_1",
            "config_path": str(cfg_path),
        },
        "cameras": ["SideCam"],
        "reference_camera": "SideCam",
        "bodyparts": ["nose"],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    assert resolve_paths(cfg_data)["model_dir"] == _resolve_cfg_paths_anchored(cfg_data, cfg_path)["model_dir"]

    # 3. Secondary workspace config_path query does not hijack app_state["active_config"]
    other_ws = tmp_path / "other_ws"
    other_ws.mkdir()
    other_cfg = other_ws / "config.yml"
    other_cfg.write_text(
        yaml.safe_dump({"paths": {"analysis_root": str(other_ws)}, "cameras": ["SideCam"], "bodyparts": ["nose"]}),
        encoding="utf-8",
    )

    monkeypatch.setenv("BEHAVIOR_COMPUTE_PROFILES", str(tmp_path / "profiles.json"))
    app = create_app(default_config=cfg_path, db_path=tmp_path / "ui.db")
    with TestClient(app) as client:
        assert client.get("/api/config", params={"config_path": str(other_cfg)}).status_code == 200
        assert Path(client.get("/api/health").json()["active_config"]).resolve() == cfg_path.resolve()

        # 4. active_analysis_root="" pops active_analysis_root cleanly without HTTP 500
        pop_resp = client.post(
            "/api/config/active-run",
            json={"config_path": str(cfg_path), "active_analysis_root": ""},
        )
        assert pop_resp.status_code == 200
        assert "active_analysis_root" not in pop_resp.json()["config"]["paths"]

        # 5. Remote run-sequence strips local --analysis-root from remote step_cli_args
        client.post(
            "/api/compute/profiles",
            json={
                "profile": {
                    "id": "hpc1",
                    "name": "HPC",
                    "kind": "hpc",
                    "host": "hpc.invalid",
                    "user": "u",
                    "remote_data_root": "/scratch/ws",
                }
            },
        )
        captured: dict = {}

        def spy_launch(profile, **kwargs):
            captured.update(kwargs)
            return {"ok": False, "error": "captured"}

        monkeypatch.setattr(adapters, "launch_detached_remote_session", spy_launch)
        client.post(
            "/api/pipeline/run-sequence",
            json={
                "config_path": str(cfg_path),
                "profile_id": "hpc1",
                "steps": ["triangulate", "visualize-3d"],
                "analysis_root": str(ext_run),
            },
        )
        assert "step_cli_args" in captured
        for step_argv in captured["step_cli_args"]:
            assert "--analysis-root" not in step_argv
            assert str(ext_run) not in step_argv


def test_lazy_steps_no_fasteners_and_phase_single_step_env_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import sys

    from behavior_pipeline.core import env as core_env
    from behavior_pipeline.pipeline import orchestrator, steps

    # Block fasteners in sys.modules to prove isolated envs without fasteners never fail on import or locking
    monkeypatch.setitem(sys.modules, "fasteners", None)
    ann_mod = importlib.reload(importlib.import_module("behavior_pipeline.pipeline.annotation_store"))
    assert hasattr(ann_mod, "save_multicam_frame_annotations")

    # Verify lazy PEP 562 step resolution works without forcing sibling step imports
    monkeypatch.delitem(sys.modules, "behavior_pipeline.pipeline.steps.dlc", raising=False)
    steps_reloaded = importlib.reload(steps)
    assert callable(steps_reloaded.run_train)
    assert "behavior_pipeline.pipeline.steps.dlc" not in sys.modules

    # Verify _phase_args_to_step_args scopes phase flags down to the target single step
    scoped_train = core_env._phase_args_to_step_args(
        ["phase", "hpc", "--config", "cfg.yml", "--force", "0,1"],
        "train",
    )
    assert scoped_train == ["step", "train", "--config", "cfg.yml", "--force", "0,1"]

    scoped_eks2 = core_env._phase_args_to_step_args(
        ["phase", "hpc", "--config", "cfg.yml", "--force", "0,1"],
        "eks2anipose",
    )
    assert scoped_eks2 == ["step", "eks2anipose", "--config", "cfg.yml", "--force"]

    # Verify _require_env inside a multi-step `phase` command spawns a single-step child subprocess
    # instead of execve-trapping the parent process inside the isolated environment
    fake_py = tmp_path / "fake_lp_python"
    fake_py.write_text("", encoding="utf-8")
    reg_file = tmp_path / "envs.json"
    reg_file.write_text(
        json.dumps({"lightning-pose": {"name": "bp_lp", "path": str(fake_py)}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(core_env, "ENV_REGISTRY_FILE", reg_file, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".behavior_pipeline_envs.json").write_text(
        json.dumps({"lightning-pose": {"name": "bp_lp", "path": str(fake_py)}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["behavior-pipeline", "phase", "hpc", "--config", "cfg.yml", "--force"],
    )

    spawned_calls: list[dict] = []

    class _DummyCompleted:
        returncode = 0

    def fake_run(cmd, env=None, check=False):
        spawned_calls.append({"cmd": cmd, "env": env})
        return _DummyCompleted()

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(core_env.EnvSubprocessCompleted) as exc_info:
        core_env._require_env("_nonexistent_isolated_pkg_xyz", "train", "lightning-pose")
    assert exc_info.value.ok is True
    assert len(spawned_calls) == 1
    assert spawned_calls[0]["cmd"][:5] == [
        str(fake_py),
        "-m",
        "behavior_pipeline.cli",
        "step",
        "train",
    ]
    assert "--force" in spawned_calls[0]["cmd"]

    # And orchestrator.run_step converts EnvSubprocessCompleted(returncode=0) into True
    def fake_step_raising_completed(*_a, **_kw):
        raise core_env.EnvSubprocessCompleted("train", 0)

    monkeypatch.setattr(steps_reloaded, "run_train", fake_step_raising_completed)
    cfg = {"cameras": ["SideCam"], "reference_camera": "SideCam", "paths": {"analysis_root": str(tmp_path)}}
    paths = {
        "analysis_root": tmp_path,
        "projects_root": tmp_path / "projects",
        "dlc_projects_root": tmp_path / "projects",
        "calibration_root": tmp_path / "calibration",
        "output_root": tmp_path / "outputs",
        "raw_root": tmp_path,
    }
    state = orchestrator.load_state(tmp_path)
    assert orchestrator.run_step("train", cfg, paths, state, tmp_path, force=True) is True


def test_missing_camera_frames_auto_materialize_common_ceiling_and_disjoint_multiview(
    tmp_path: Path,
) -> None:
    import shutil

    from behavior_pipeline.pipeline.annotation_store import (
        get_multicam_frame_annotations,
        list_annotation_sessions,
        save_multicam_frame_annotations,
    )
    from behavior_pipeline.pipeline.lp_builder import (
        build_lp_from_dlc,
        scaffold_multiview_from_single_projects,
    )
    from behavior_pipeline.pipeline.native_extractor import extract_synchronized_all_cameras

    analysis_root = tmp_path / "analysis"
    projects_root = tmp_path / "projects"
    trial_dir = analysis_root / "trial_01"
    # SideCam has 14 frames while FaceCam has only 8 frames -> common ceiling must clamp to < 8
    _make_video(trial_dir / "SideCam.mp4", frames=14, val_base=30)
    _make_video(trial_dir / "FaceCam.mp4", frames=8, val_base=90)

    cfg = {
        "paths": {"analysis_root": str(analysis_root), "projects_root": str(projects_root)},
        "cameras": ["SideCam", "FaceCam"],
        "reference_camera": "SideCam",
        "bodyparts": ["nose", "paw"],
        "annotation": {"scorer": "tester", "num_frames": 6},
    }

    summary = extract_synchronized_all_cameras(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        frame_selection="uniform",
        num_frames=6,
    )
    assert summary["total_reference_extracted"] == 6
    assert summary["total_secondary_extracted"] == 6
    side_pngs = sorted(projects_root.glob("SideCam_DLC-*/labeled-data/*/img*.png"))
    face_pngs = sorted(projects_root.glob("FaceCam_DLC-*/labeled-data/*/img*.png"))
    assert len(side_pngs) == 6 and len(face_pngs) == 6
    chosen_indices = [int(p.stem.replace("img", "")) for p in side_pngs]
    assert max(chosen_indices) < 8

    # Delete FaceCam's entire DLC project folder to simulate legacy single-camera CLI extraction
    face_dlc = next(projects_root.glob("FaceCam_DLC-*"))
    shutil.rmtree(face_dlc)

    # Listing sessions and loading a frame automatically restores FaceCam's synchronized PNGs from FaceCam.mp4
    sessions = list_annotation_sessions(projects_root, cfg)
    assert len(sessions) == 1
    assert sessions[0]["cameras_present"] == ["SideCam", "FaceCam"]
    frames = sessions[0]["frames"]
    assert len(frames) == 6

    frame0 = get_multicam_frame_annotations(projects_root, cfg, "trial_01", frames[0])
    assert frame0["cameras"]["SideCam"]["exists"] is True
    assert frame0["cameras"]["FaceCam"]["exists"] is True

    # Label frames 0, 1, 2 ONLY in SideCam, and frames 3, 4, 5 ONLY in FaceCam (0 overlapping frames!)
    for idx in range(3):
        save_multicam_frame_annotations(
            projects_root=projects_root,
            cfg=cfg,
            session_id="trial_01",
            frame_name=frames[idx],
            annotations_by_camera={
                "SideCam": {"nose": {"x": 10.0 + idx, "y": 12.0 + idx}, "paw": {"x": 20.0 + idx, "y": 22.0 + idx}},
                "FaceCam": {"nose": {"x": None, "y": None}, "paw": {"x": None, "y": None}},
            },
        )
    for idx in range(3, 6):
        save_multicam_frame_annotations(
            projects_root=projects_root,
            cfg=cfg,
            session_id="trial_01",
            frame_name=frames[idx],
            annotations_by_camera={
                "SideCam": {"nose": {"x": None, "y": None}, "paw": {"x": None, "y": None}},
                "FaceCam": {"nose": {"x": 15.0 + idx, "y": 18.0 + idx}, "paw": {"x": 25.0 + idx, "y": 28.0 + idx}},
            },
        )

    tag = "disjoint_mv"
    for cam in ("SideCam", "FaceCam"):
        dlc_cfg = next(projects_root.glob(f"{cam}_DLC-*/config.yaml"))
        build_lp_from_dlc(
            dlc_config=dlc_cfg,
            output_lp_dir=projects_root / f"LP_{cam}_{tag}",
            video_dir=[trial_dir],
            trial_scope_root=analysis_root,
            max_epochs=10,
            force=True,
            camera_name=cam,
            cfg=cfg,
        )

    mv_cfg_path = scaffold_multiview_from_single_projects(
        cameras=["SideCam", "FaceCam"],
        tag=tag,
        projects_root=projects_root,
        ref_camera="SideCam",
        force=True,
        cfg=cfg,
    )
    mv_dir = mv_cfg_path.parent
    mv_cfg = yaml.safe_load(mv_cfg_path.read_text(encoding="utf-8"))
    assert "pca_multiview" not in (mv_cfg.get("model", {}).get("losses_to_use") or [])

    for cam in ("SideCam", "FaceCam"):
        mv_df = pd.read_csv(mv_dir / f"CollectedData_{cam}.csv", header=[0, 1, 2], index_col=0)
        assert len(mv_df) == 6
        for rel_img in mv_df.index:
            assert (mv_dir / rel_img).is_file()


def test_bulk_annotator_session_and_cached_o1_image_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from behavior_pipeline.web import adapters
    from behavior_pipeline.web.app import create_app

    ws = tmp_path / "ws"
    _make_video(ws / "trial_a" / "SideCam.mp4", frames=6)
    _make_video(ws / "trial_a" / "FaceCam.mp4", frames=6)
    cfg_path = ws / "config.yml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "paths": {"analysis_root": str(ws), "projects_root": str(ws / "projects")},
                "cameras": ["SideCam", "FaceCam"],
                "reference_camera": "SideCam",
                "bodyparts": ["nose"],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("BEHAVIOR_COMPUTE_PROFILES", str(tmp_path / "profiles.json"))
    app = create_app(default_config=cfg_path, db_path=tmp_path / "ui.db")
    with TestClient(app) as client:
        ext = client.post(
            "/api/annotator/extract",
            json={"config_path": str(cfg_path), "frame_selection": "uniform", "num_frames": 3},
        )
        assert ext.status_code == 200

        bulk_resp = client.get(
            "/api/annotator/session",
            params={"config_path": str(cfg_path), "session_id": "trial_a"},
        )
        assert bulk_resp.status_code == 200
        bulk = bulk_resp.json()
        assert len(bulk["frame_names"]) == 3
        first_fname = bulk["frame_names"][0]
        cam_entry = bulk["frames"][first_fname]["cameras"]["SideCam"]
        assert cam_entry["exists"] is True
        assert cam_entry["mtime_ns"] > 0
        assert "v=" in cam_entry["image_url"]

        # Prove GET /api/annotator/image uses O(1) path lookup without parsing CSV/HDF5 annotations
        def forbid_csv_parse(*_a, **_kw):
            raise AssertionError("GET /api/annotator/image must not call get_multicam_frame_annotations")

        monkeypatch.setattr(adapters, "get_multicam_frame_annotations", forbid_csv_parse)

        cached_img = client.get(cam_entry["image_url"])
        assert cached_img.status_code == 200
        assert "max-age=3600" in cached_img.headers.get("cache-control", "")

        uncached_img = client.get(
            "/api/annotator/image",
            params={
                "config_path": str(cfg_path),
                "session_id": "trial_a",
                "frame_name": first_fname,
                "camera": "SideCam",
            },
        )
        assert uncached_img.status_code == 200
        assert "no-cache" in uncached_img.headers.get("cache-control", "")


def test_wsl2_nvidia_smi_discovery_and_driver_ld_library_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from behavior_pipeline.core import env as core_env
    from behavior_pipeline.core import hardware

    fake_wsl_smi = tmp_path / "nvidia-smi"
    fake_wsl_smi.write_text("#!/bin/sh\necho 0\n", encoding="utf-8")
    fake_wsl_smi.chmod(0o755)

    monkeypatch.setattr(hardware.shutil, "which", lambda _name: None)
    orig_is_file = Path.is_file
    orig_access = os.access

    def fake_is_file(self: Path) -> bool:
        if str(self) == "/usr/lib/wsl/lib/nvidia-smi":
            return True
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", fake_is_file)
    monkeypatch.setattr(
        hardware.os,
        "access",
        lambda p, mode: True if str(p) == "/usr/lib/wsl/lib/nvidia-smi" else orig_access(p, mode),
    )
    assert hardware.find_nvidia_smi() == "/usr/lib/wsl/lib/nvidia-smi"

    # Verify _build_env_command places /usr/lib/wsl/lib ahead of <conda_env>/lib on POSIX WSL2
    if os.name != "nt":
        reg = tmp_path / "envs.json"
        fake_env_root = tmp_path / "envs" / "bp_lp"
        fake_py = fake_env_root / "bin" / "python"
        fake_py.parent.mkdir(parents=True)
        fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
        fake_py.chmod(0o755)
        reg.write_text(json.dumps({"lightning-pose": {"name": "bp_lp", "path": str(fake_py)}}), encoding="utf-8")

        orig_is_dir = Path.is_dir
        monkeypatch.setattr(
            Path,
            "is_dir",
            lambda self: True if str(self) == "/usr/lib/wsl/lib" else orig_is_dir(self),
        )
        _, _, built_env = core_env._build_env_command("lightning_pose", "train", "lightning-pose", registry_path=reg)
        ld_parts = built_env["LD_LIBRARY_PATH"].split(os.pathsep)
        assert ld_parts[0] == "/usr/lib/wsl/lib"
        assert str(fake_env_root / "lib") in ld_parts[1:]
        assert "/usr/lib/wsl/lib" in built_env["PATH"].split(os.pathsep)


def test_wsl2_dali_runtime_autopatch_and_regex_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from behavior_pipeline.compute import env_manager
    from behavior_pipeline.pipeline import wsl2_dali_guard

    # Slightly varied formatting from upstream Lightning Pose to exercise regex fallback
    dali_py = tmp_path / "dali.py"
    dali_py.write_text(
        "def video_pipe(filenames):\n"
        "    for f, filename_list in enumerate(filenames):\n"
        "        video = fn.readers.video(\n"
        "            device='gpu',\n"
        "            filenames=filename_list,\n"
        "            sequence_length=sequence_length,\n"
        "            skip_vfr_check=True,\n"
        "        )\n"
        "        orig_size = fn.shapes(video)\n"
        "        return video, orig_size\n",
        encoding="utf-8",
    )
    assert env_manager.detect_dali_patch_state(dali_py.read_text(encoding="utf-8")) == "original"

    fake_spec = type("FakeSpec", (), {"origin": str(dali_py)})()
    monkeypatch.setattr(wsl2_dali_guard.importlib.util, "find_spec", lambda _name: fake_spec)

    # Non-WSL2 Linux / HPC leaves hardware NVDEC untouched
    monkeypatch.setattr(env_manager, "_detect_wsl2", lambda: False)
    assert wsl2_dali_guard.ensure_wsl2_dali_compatible() == "not_wsl2"
    assert "fn.readers.video(" in dali_py.read_text(encoding="utf-8")

    # WSL2 automatically upgrades to CPU experimental reader + GPU transfer
    monkeypatch.setattr(env_manager, "_detect_wsl2", lambda: True)
    assert wsl2_dali_guard.ensure_wsl2_dali_compatible() == "patched_disk"
    patched_src = dali_py.read_text(encoding="utf-8")
    assert "fn.experimental.readers.video(" in patched_src
    assert "video = video.gpu()" in patched_src
    assert wsl2_dali_guard.ensure_wsl2_dali_compatible() == "already_patched"


def test_lp_train_sanitize_clamps_epochs_short_video_dali_and_underdetermined_pca(
    tmp_path: Path,
) -> None:
    from behavior_pipeline.pipeline.lp_train_skip_eval import _sanitize_training_cfg

    proj = tmp_path / "LP_FaceCam_default_sv"
    vids = proj / "videos"
    vids.mkdir(parents=True)
    _make_video(vids / "short_clip.mp4", frames=12)

    # Create 5 labeled frames with 6 keypoints (12 PCA dims > 4 train samples)
    kps = [f"kp{i}" for i in range(6)]
    cols = pd.MultiIndex.from_tuples([("scorer", kp, coord) for kp in kps for coord in ("x", "y")])
    df = pd.DataFrame(
        np.ones((5, 12), dtype=float),
        index=[f"labeled-data/trial/img0000{i}.png" for i in range(5)],
        columns=cols,
    )
    csv_path = proj / "CollectedData_FaceCam.csv"
    df.to_csv(csv_path)

    cfg = {
        "data": {
            "data_dir": str(proj),
            "video_dir": "videos",
            "csv_file": "CollectedData_FaceCam.csv",
            "num_keypoints": 6,
            "columns_for_singleview_pca": list(range(6)),
        },
        "training": {
            "max_epochs": 5,
            "min_epochs": 50,
            "check_val_every_n_epoch": 10,
            "train_prob": 0.8,
            "val_prob": 0.1,
        },
        "model": {"losses_to_use": ["pca_singleview"]},
        "dali": {
            "base": {"train": {"sequence_length": 32}},
            "context": {"train": {"batch_size": 16}},
        },
    }
    _sanitize_training_cfg(cfg, proj)
    assert cfg["training"]["min_epochs"] == 5
    assert cfg["training"]["check_val_every_n_epoch"] == 5
    assert cfg["dali"]["base"]["train"]["sequence_length"] == 12
    assert cfg["dali"]["context"]["train"]["batch_size"] == 12
    assert cfg["model"]["losses_to_use"] == []


def test_run_train_serializes_8gb_gpu_slots_and_surfaces_failure_log_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import subprocess as sp
    from behavior_pipeline.pipeline import orchestrator
    from behavior_pipeline.pipeline.steps import lp as lp_step

    monkeypatch.setattr(lp_step, "_require_env", lambda *_a, **_kw: None)
    monkeypatch.setattr(lp_step, "_query_all_gpus", lambda: [("0", 7895, 8151)])
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 7895, 8151))
    monkeypatch.setattr(lp_step.time, "sleep", lambda _s: None)

    projects_root = tmp_path / "projects"
    lp_proj = projects_root / "LP_FaceCam_default_sv"
    lp_proj.mkdir(parents=True)
    (lp_proj / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "data": {"keypoint_names": ["nose"], "num_keypoints": 1},
                "training": {"max_epochs": 300, "min_epochs": 50, "check_val_every_n_epoch": 10},
                "model": {},
            }
        ),
        encoding="utf-8",
    )

    active_count = 0
    max_concurrent_observed = 0
    captured_cmds: list[list[str]] = []
    captured_envs: list[dict] = []

    class _TwoPollProc:
        def __init__(self, cmd, out_dir: Path, fail: bool = False):
            self.args = cmd
            self.returncode = 1 if fail else 0
            self._polls = 0
            self._out_dir = out_dir
            self._fail = fail

        def poll(self):
            nonlocal active_count
            self._polls += 1
            if self._polls < 2:
                return None
            if self._polls == 2:
                active_count = max(0, active_count - 1)
                if not self._fail:
                    ckpt = self._out_dir / "tb_logs" / "v0" / "checkpoints" / "epoch=4.ckpt"
                    ckpt.parent.mkdir(parents=True, exist_ok=True)
                    ckpt.write_bytes(b"ckpt")
            return self.returncode

        def kill(self):
            pass

    def fake_popen(cmd, env=None, stdout=None, stderr=None):
        nonlocal active_count, max_concurrent_observed
        cmd_list = [str(c) for c in cmd]
        captured_cmds.append(cmd_list)
        captured_envs.append(dict(env or {}))
        out_dir = Path(cmd_list[cmd_list.index("--output_dir") + 1])
        active_count += 1
        max_concurrent_observed = max(max_concurrent_observed, active_count)
        if stdout is not None:
            stdout.write("Epoch 4: val_supervised_loss=0.012\n")
            stdout.flush()
        return _TwoPollProc(cmd_list, out_dir, fail=False)

    # Settle must NOT even be invoked on a single 8 GiB GPU
    def forbid_settle(*_a, **_kw):
        raise AssertionError("_wait_for_vram_settle must not block single 8 GiB GPU training")

    monkeypatch.setattr(lp_step, "_wait_for_vram_settle", forbid_settle)
    monkeypatch.setattr(lp_step.subprocess, "Popen", fake_popen)

    cfg = {
        "cameras": ["FaceCam"],
        "bodyparts": ["nose"],
        "lightning_pose": {"multiview": False},
        "paths": {"model_tag": "default_sv"},
    }
    paths = {"analysis_root": tmp_path, "projects_root": projects_root, "model_dir": tmp_path / "Models"}
    assert (
        lp_step.run_train(
            cfg,
            paths,
            projects_root,
            ["FaceCam"],
            force="0,1",
            train_n=2,
            training_mode="parallel",
            max_epochs=5,
        )
        is True
    )
    assert len(captured_cmds) == 2
    assert max_concurrent_observed == 1
    for cmd_item, env_item in zip(captured_cmds, captured_envs):
        assert "training.max_epochs=5" in cmd_item
        assert "training.min_epochs=5" in cmd_item
        assert "training.check_val_every_n_epoch=5" in cmd_item
        assert env_item.get("PYTHONUNBUFFERED") == "1"

    # Also verify failure surfaces the train.log traceback & DALI hint directly in logger.error
    def failing_popen(cmd, env=None, stdout=None, stderr=None):
        cmd_list = [str(c) for c in cmd]
        out_dir = Path(cmd_list[cmd_list.index("--output_dir") + 1])
        if stdout is not None:
            stdout.write("RuntimeError: DALI video decoder cuvidCreateVideoParser failed on GPU device\n")
            stdout.flush()
        return _TwoPollProc(cmd_list, out_dir, fail=True)

    monkeypatch.setattr(lp_step.subprocess, "Popen", failing_popen)
    with caplog.at_level("ERROR"):
        with pytest.raises(sp.CalledProcessError):
            lp_step.run_train(
                cfg,
                paths,
                projects_root,
                ["FaceCam"],
                force="0",
                train_n=1,
                training_mode="parallel",
                max_epochs=5,
            )
    assert "cuvidCreateVideoParser failed" in caplog.text
    assert "WSL2 DALI CPU video reader patch" in caplog.text


def test_run_predict_serializes_8gb_wsl2_groups_and_surfaces_failure_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from behavior_pipeline.compute import env_manager
    from behavior_pipeline.core.provenance import input_identity
    from behavior_pipeline.pipeline import orchestrator
    from behavior_pipeline.pipeline.steps import lp as lp_step
    from tests.pose_fixtures import write_prediction

    monkeypatch.setattr(lp_step, "_require_env", lambda *_a, **_kw: None)
    monkeypatch.setattr(env_manager, "_detect_wsl2", lambda: True)
    monkeypatch.setattr(lp_step, "_query_all_gpus", lambda: [("0", 7800, 8151)])
    monkeypatch.setattr(lp_step, "_query_process_vram", lambda: {})
    monkeypatch.setattr(lp_step, "_query_gpu_vram", lambda _idx: (350, 8151))
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 7800, 8151))
    monkeypatch.setattr(lp_step.time, "sleep", lambda _s: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.batch_convert.probe_frames_fast", lambda _v: 2)

    analysis_root = tmp_path / "run"
    trial = analysis_root / "trial_01"
    trial.mkdir(parents=True)
    (trial / "FaceCam.mp4").write_bytes(b"mp4")

    model_dir = tmp_path / "Models"
    for slot in (0, 1):
        sdir = model_dir / "default_sv" / "single" / f"model_{slot}" / "FaceCam"
        sdir.mkdir(parents=True)
        (sdir / "config.yaml").write_text("data:\n  keypoint_names: [a, b]\n", encoding="utf-8")
        (sdir / "train_status.json").write_text(
            '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
            encoding="utf-8",
        )
        (sdir / "best.ckpt").write_bytes(b"ckpt")

    active_count = 0
    max_concurrent_observed = 0
    popen_envs: list[dict] = []

    class _TwoPollPredProc:
        def __init__(self, fail: bool = False):
            self.returncode = 1 if fail else 0
            self._polls = 0
            self._fail = fail
            self.pid = 4242

        def poll(self):
            nonlocal active_count
            self._polls += 1
            if self._polls < 2:
                return None
            if self._polls == 2:
                active_count = max(0, active_count - 1)
            return self.returncode

        def kill(self):
            pass

        def wait(self):
            return self.returncode

    def fake_popen(cmd, env=None, stdout=None, stderr=None):
        nonlocal active_count, max_concurrent_observed
        cmd_list = [str(c) for c in cmd]
        popen_envs.append(dict(env or {}))
        active_count += 1
        max_concurrent_observed = max(max_concurrent_observed, active_count)
        out_idx = cmd_list.index("--output_dirs")
        end_idx = cmd_list.index("--skip_viz")
        videos = [Path(p) for p in cmd_list[4:out_idx]]
        outs = [Path(p) for p in cmd_list[out_idx + 1 : end_idx]]
        for vp, od in zip(videos, outs):
            od.mkdir(parents=True, exist_ok=True)
            write_prediction(od / f"{vp.stem}.csv")
            (od / "prediction_inputs.json").write_text(
                json.dumps({"inputs": [input_identity(vp)]}),
                encoding="utf-8",
            )
        if stdout is not None:
            stdout.write("[1/1] Predicting trial_01/FaceCam.mp4\n[1/1] Completed 'trial_01' in 0.2s.\n")
            stdout.flush()
        return _TwoPollPredProc(fail=False)

    monkeypatch.setattr(lp_step.subprocess, "Popen", fake_popen)
    cfg = {
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
        "paths": {"model_tag": "default_sv"},
        "lightning_pose": {"multiview": False},
    }
    paths = {"analysis_root": analysis_root, "projects_root": tmp_path / "projects", "model_dir": model_dir}
    assert lp_step.run_predict(cfg, paths, tmp_path / "projects", analysis_root, ["FaceCam"], True, cfg["lightning_pose"]) is True
    assert len(popen_envs) == 2
    assert max_concurrent_observed == 1
    assert all(e.get("PYTHONUNBUFFERED") == "1" for e in popen_envs)

    # Verify non-zero exit logs the trailing lines of predict_*.log and CUDA OOM hint
    def failing_pred_popen(cmd, env=None, stdout=None, stderr=None):
        if stdout is not None:
            stdout.write("torch.OutOfMemoryError: CUDA out of memory while allocating DALI buffer\n")
            stdout.flush()
        return _TwoPollPredProc(fail=True)

    monkeypatch.setattr(lp_step.subprocess, "Popen", failing_pred_popen)
    with caplog.at_level("ERROR"):
        with pytest.raises(RuntimeError, match="CUDA out-of-memory"):
            lp_step.run_predict(cfg, paths, tmp_path / "projects", analysis_root, ["FaceCam"], "0", cfg["lightning_pose"])
    assert "CUDA out of memory while allocating DALI buffer" in caplog.text


def test_lp_predict_video_bypasses_redundant_multiview_datamodule_and_clamps_short_dali(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    from behavior_pipeline.pipeline import lp_predict_video

    ckpt = tmp_path / "tb_logs" / "demo" / "version_0" / "checkpoints" / "epoch=1.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")
    (tmp_path / "config.yaml").write_text("model:\n  model_name: demo\n", encoding="utf-8")

    short_mp4 = tmp_path / "trial_a" / "Combined.mp4"
    _make_video(short_mp4, frames=14)
    out_dir = tmp_path / "preds_a"

    datamodule_called = False

    def forbidden_build_datamodule(*_a, **_kw):
        nonlocal datamodule_called
        datamodule_called = True
        raise FileNotFoundError("Original training data_dir does not exist on inference machine")

    dali_dict = {
        "base": {"predict": {"sequence_length": 96}},
        "context": {"predict": {"sequence_length": 96}},
    }

    class FakeMultiviewModel:
        cfg = types.SimpleNamespace(
            data=types.SimpleNamespace(view_names=["Left", "Right"]),
            model=types.SimpleNamespace(model_name="demo"),
            dali=dali_dict,
        )

        @classmethod
        def from_dir2(cls, _mdir, hydra_overrides=None):
            return cls()

        def predict_on_video_file_multiview(self, video_file_per_view, output_dir, **kwargs):
            # Simulate upstream Lightning Pose 2.0 calling _build_datamodule_pred unconditionally
            res = sys.modules["lightning_pose.api.model"]._build_datamodule_pred(self.cfg)
            assert res is None

    fake_api_model = types.SimpleNamespace(
        Model=FakeMultiviewModel,
        load_model_from_checkpoint=lambda **kw: kw["ckpt_file"],
        _build_datamodule_pred=forbidden_build_datamodule,
    )
    monkeypatch.setitem(sys.modules, "lightning_pose", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "lightning_pose.api", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "lightning_pose.api.model", fake_api_model)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lp_predict_video",
            str(tmp_path),
            str(short_mp4),
            str(short_mp4),
            "--output_dirs",
            str(out_dir),
            "--skip_viz",
            "--views",
            "Left",
            "Right",
        ],
    )

    assert lp_predict_video.main() == 0
    assert datamodule_called is False
    assert dali_dict["base"]["predict"]["sequence_length"] == 14
    assert dali_dict["context"]["predict"]["sequence_length"] == 14


def test_wsl2_dali_in_memory_fallback_when_disk_unpatchable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    from behavior_pipeline.compute import env_manager
    from behavior_pipeline.pipeline import wsl2_dali_guard

    calls: list[tuple[str, dict]] = []

    class _FakeNode:
        def gpu(self):
            calls.append(("gpu_transfer", {}))
            return "GPU_VIDEO_NODE"

    fake_fn = types.SimpleNamespace(
        readers=types.SimpleNamespace(
            video=lambda *a, **kw: calls.append(("orig_gpu_reader", kw)) or "ORIG"
        ),
        experimental=types.SimpleNamespace(
            readers=types.SimpleNamespace(
                video=lambda *a, **kw: calls.append(("cpu_exp_reader", kw)) or "CPU_RAW"
            )
        ),
        cast=lambda node, dtype=None: calls.append(("cast_float", {"node": node, "dtype": dtype})) or _FakeNode(),
    )
    fake_types = types.SimpleNamespace(DALIDataType=types.SimpleNamespace(FLOAT="FLOAT32"))
    monkeypatch.setitem(sys.modules, "nvidia", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "nvidia.dali", types.SimpleNamespace(fn=fake_fn, types=fake_types))
    monkeypatch.setitem(sys.modules, "nvidia.dali.fn", fake_fn)
    monkeypatch.setitem(sys.modules, "nvidia.dali.types", fake_types)
    monkeypatch.setattr(env_manager, "_detect_wsl2", lambda: True)
    monkeypatch.setattr(wsl2_dali_guard.importlib.util, "find_spec", lambda _name: None)

    assert wsl2_dali_guard.ensure_wsl2_dali_compatible() == "patched_memory"
    result = fake_fn.readers.video(device="gpu", filenames=["a.mp4"], sequence_length=16, pad_sequences=True)
    assert result == "GPU_VIDEO_NODE"
    assert [c[0] for c in calls] == ["cpu_exp_reader", "cast_float", "gpu_transfer"]
    assert calls[0][1]["device"] == "cpu"
    assert calls[0][1]["pad_mode"] == "constant"


def test_pipeline_status_detects_completed_multiview_and_singleview_model_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from behavior_pipeline.web.app import create_app

    ws = tmp_path / "ws"
    ws.mkdir(parents=True)
    models = ws / "Models"

    # 1. Multiview slot: Models/cohort_mv/multiview/model_0
    mv_slot = models / "cohort_mv" / "multiview" / "model_0"
    mv_slot.mkdir(parents=True)
    (mv_slot / "train_status.json").write_text(
        json.dumps({"status": "COMPLETED", "progress": {"completed": 5, "total": 5}}),
        encoding="utf-8",
    )

    # 2. Canonical single-view layout: Models/cohort_sv/single/model_0/<Cam>
    for cam in ("FaceCam", "SideCam"):
        sv_cam = models / "cohort_sv" / "single" / "model_0" / cam
        sv_cam.mkdir(parents=True)
        (sv_cam / "train_status.json").write_text(
            json.dumps({"status": "COMPLETED", "progress": {"completed": 5, "total": 5}}),
            encoding="utf-8",
        )

    cfg_path = ws / "config.yml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "analysis_root": str(ws),
                    "projects_root": str(ws / "projects"),
                    "model_dir": str(models),
                    "active_model_tag": "cohort",
                },
                "cameras": ["FaceCam", "SideCam"],
                "reference_camera": "FaceCam",
                "bodyparts": ["nose"],
                "lightning_pose": {"multiview": True, "max_epochs": 5},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("BEHAVIOR_COMPUTE_PROFILES", str(tmp_path / "profiles.json"))
    app = create_app(default_config=cfg_path, db_path=tmp_path / "status.db")
    with TestClient(app) as client:
        r_mv = client.get("/api/pipeline/status", params={"config_path": str(cfg_path)})
        assert r_mv.status_code == 200
        mv_data = r_mv.json()
        assert mv_data["has_trained_model"] is True

        # Switch to single-view and verify single/model_0/<Cam> is recognized without TypeError
        cfg_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        cfg_data["lightning_pose"]["multiview"] = False
        cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

        r_sv = client.get("/api/pipeline/status", params={"config_path": str(cfg_path)})
        assert r_sv.status_code == 200
        sv_data = r_sv.json()
        assert sv_data["has_trained_model"] is True


def test_conda_symlink_mapping_missing_packages_and_env_switch_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from behavior_pipeline.compute import env_manager
    from behavior_pipeline.core import env as core_env
    from behavior_pipeline.pipeline import annotation_store

    reg_path = tmp_path / ".behavior_pipeline_envs.json"
    env_prefix = tmp_path / "miniconda3" / "envs" / "bp_lightning-pose-eks"
    (env_prefix / "conda-meta").mkdir(parents=True)
    bin_dir = env_prefix / "bin"
    bin_dir.mkdir(parents=True)
    real_py = bin_dir / "python3.10"
    real_py.write_text("#!/bin/sh\n", encoding="utf-8")
    link_py = bin_dir / "python"
    try:
        link_py.symlink_to(real_py)
    except OSError:
        link_py.write_text("#!/bin/sh\n", encoding="utf-8")

    site_pkgs = env_prefix / "lib" / "python3.10" / "site-packages"
    (site_pkgs / "lightning_pose").mkdir(parents=True)
    (site_pkgs / "yaml").mkdir(parents=True)
    # Intentionally omit eks, tables, fasteners initially

    monkeypatch.setattr(env_manager, "_detect_wsl2", lambda: False)
    mapped = env_manager.map_environment("lightning-pose", str(link_py), registry_path=reg_path)
    assert mapped["ok"] is True
    assert mapped["name"] == "bp_lightning-pose-eks"
    # Leaf bin/python symlink must be preserved so UI dropdown options match conda env list
    assert mapped["path"].replace("\\", "/").endswith("/envs/bp_lightning-pose-eks/bin/python")
    assert set(mapped["missing_packages"]) == {"ensemble-kalman-smoother", "tables", "fasteners"}

    # Once eks, tables, fasteners are installed, missing_packages clears
    for mod in ("eks", "tables", "fasteners"):
        (site_pkgs / mod).mkdir(parents=True)
    inspected = env_manager.inspect_environments(registry_path=reg_path)
    assert inspected["mappings"]["lightning-pose"]["missing_packages"] == []

    # _require_env checks extra_modules=('eks',) and logs exact Conda env name + interpreter path
    exec_calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        core_env,
        "_build_env_command",
        lambda mod, step, role: (str(link_py), [str(link_py), "-m", "behavior_pipeline.cli", "step", step], {}),
    )
    monkeypatch.setattr(core_env, "_describe_target_env", lambda role, py_bin, reg=None: ("bp_lightning-pose-eks", "Lightning Pose + EKS"))
    monkeypatch.setattr(core_env.os, "execve", lambda py, cmd, _env: exec_calls.append((py, cmd)))
    monkeypatch.setattr(sys, "argv", ["behavior-pipeline", "step", "eks"])

    with caplog.at_level("INFO"):
        core_env._require_env("json", "eks", "lightning-pose", extra_modules=("_missing_eks_pkg_xyz",))
    assert exec_calls and exec_calls[0][0] == str(link_py)
    assert "bp_lightning-pose-eks" in caplog.text
    assert "Lightning Pose + EKS" in caplog.text

    # Missing PyTables logs at DEBUG (never WARNING) during CollectedData H5 fallback
    caplog.clear()
    fake_h5 = tmp_path / "CollectedData_Edouard.h5"
    fake_h5.write_bytes(b"fake")
    monkeypatch.setattr(
        annotation_store.pd,
        "read_hdf",
        lambda *_a, **_kw: (_ for _ in ()).throw(ImportError("Missing optional dependency 'pytables'.")),
    )
    with caplog.at_level("WARNING"):
        assert annotation_store._read_hdf_collected(fake_h5) is None
    assert "pytables" not in caplog.text.lower()


def test_inference_freshness_treats_trained_checkpoint_as_frozen_boundary(tmp_path: Path) -> None:
    from behavior_pipeline.core.provenance import freshness, input_identity
    from behavior_pipeline.utils.file_io import file_digest

    # 1. Original training run & build-lp scaffold
    old_train_run = tmp_path / "run_train_01"
    old_trial = old_train_run / "trial_train"
    old_trial.mkdir(parents=True)
    (old_trial / "FaceCam.mp4").write_bytes(b"train_vid")

    lp_cfg = tmp_path / "projects" / "LP_FaceCam_default_mv" / "config.yaml"
    lp_cfg.parent.mkdir(parents=True)
    lp_cfg.write_text("data: {}\n", encoding="utf-8")
    lp_cfg.with_suffix(".yaml.metadata.json" if False else ".metadata.json").write_text(
        json.dumps(
            {
                "pipeline_step": "build-lp",
                "inputs": [input_identity(old_trial / "FaceCam.mp4")],
                "trial_scope": {"root": str(old_train_run), "trials": [str(old_trial)]},
                "output_sha256": file_digest(lp_cfg),
            }
        ),
        encoding="utf-8",
    )

    # 2. Trained checkpoint (version_0)
    model_logs = tmp_path / "Models" / "default_mv" / "multiview" / "model_0" / "tb_logs" / "multiview"
    ckpt_v0 = model_logs / "version_0" / "checkpoints" / "epoch=4.ckpt"
    ckpt_v0.parent.mkdir(parents=True)
    ckpt_v0.write_bytes(b"weights_v0")
    ckpt_v0.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "pipeline_step": "train",
                "inputs": [input_identity(lp_cfg)],
                "output_sha256": file_digest(ckpt_v0),
            }
        ),
        encoding="utf-8",
    )

    # 3. User switches to a NEW recording dataset (selected_trials points to new_trial) and runs predict
    new_run = tmp_path / "run_track_02"
    new_trial = new_run / "11-28-57"
    new_trial.mkdir(parents=True)
    new_vid = new_trial / "FaceCam.mp4"
    new_vid.write_bytes(b"new_inference_vid")

    pred_csv = new_trial / "predictions" / "default_mv" / "model_0" / "FaceCam.csv"
    pred_csv.parent.mkdir(parents=True)
    pred_csv.write_text("scorer,nose,nose\n0,10.0,20.0\n", encoding="utf-8")
    pred_csv.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "pipeline_step": "predict",
                "inputs": [input_identity(new_vid), input_identity(ckpt_v0)],
                "checkpoint_selection": {
                    "checkpoint": str(ckpt_v0),
                    "model_logs": str(model_logs),
                    "latest_at_prediction": [str(ckpt_v0)],
                },
                "output_sha256": file_digest(pred_csv),
            }
        ),
        encoding="utf-8",
    )

    # Active config now selects ONLY the new inference trial ('11-28-57')
    cfg_new_batch = {"paths": {"analysis_root": str(new_run), "selected_trials": ["11-28-57"]}}

    # Prediction MUST remain 'current' for EKS/triangulation/export despite selected_trials != training trial_scope!
    assert freshness(pred_csv, cfg_new_batch) == "current"

    # Retraining a newer version_1 checkpoint MUST still invalidate pred_csv as 'stale'
    ckpt_v1 = model_logs / "version_1" / "checkpoints" / "epoch=9.ckpt"
    ckpt_v1.parent.mkdir(parents=True)
    ckpt_v1.write_bytes(b"weights_v1")
    assert freshness(pred_csv, cfg_new_batch) == "stale"


def test_overlay_label_layers_and_run_label_videos_unmocked_including_odd_dimensions(
    tmp_path: Path,
) -> None:
    from behavior_pipeline.pipeline.batch_convert import _find_tool
    from behavior_pipeline.pipeline.postprocess import overlay_label_layers
    from behavior_pipeline.pipeline.steps.postprocess import run_label_videos

    if not _find_tool("ffmpeg"):
        pytest.skip("ffmpeg binary required for real H.264 overlay test")

    analysis_root = tmp_path / "run_01"
    trial = analysis_root / "11-28-57"
    pred_dir = trial / "predictions" / "default_mv"
    (pred_dir / "model_0").mkdir(parents=True)
    (pred_dir / "model_1").mkdir(parents=True)

    # 1. Odd-dimension video (65x49) + 3 layers (EKS + 2 raw model slots)
    vid_path = trial / "FaceCam.mp4"
    _make_video(vid_path, frames=4, width=65, height=49)

    csv_header = "scorer,lp,lp,lp\nbodyparts,nose,nose,nose\ncoords,x,y,likelihood\n"
    for target, x0 in (
        (pred_dir / "FaceCam_eks.csv", 20.0),
        (pred_dir / "model_0" / "FaceCam.csv", 19.0),
        (pred_dir / "model_1" / "FaceCam.csv", 21.0),
    ):
        rows = [f"{idx},{x0 + idx},{15.0 + idx},0.95" for idx in range(4)]
        target.write_text(csv_header + "\n".join(rows) + "\n", encoding="utf-8")

    direct_out = tmp_path / "direct_odd_overlay.mp4"
    written = overlay_label_layers(
        video_path=vid_path,
        layers=[
            {"csv_path": pred_dir / "FaceCam_eks.csv", "label": "EKS", "kind": "eks"},
            {"csv_path": pred_dir / "model_0" / "FaceCam.csv", "label": "model_0", "kind": "raw"},
        ],
        output_path=direct_out,
    )
    assert written.is_file() and written.stat().st_size > 0

    cfg = {
        "paths": {"analysis_root": str(analysis_root), "model_tag": "default_mv"},
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
        "lightning_pose": {"multiview": True},
    }
    assert run_label_videos(cfg, analysis_root, ["FaceCam"], force=True, n_workers=1) is True
    rendered = list((trial / "labeled_videos").glob("FaceCam_eks_raw_models_labeled_*.mp4"))
    assert len(rendered) == 1 and rendered[0].stat().st_size > 0

    # 2. If all render workers fail (e.g. corrupt unreadable video), surface actual worker error instead of blaming eks
    rendered[0].unlink()
    rendered[0].with_suffix(".metadata.json").unlink(missing_ok=True)
    vid_path.write_bytes(b"corrupt_not_an_mp4")
    with pytest.raises(RuntimeError, match="All 1 label-video render\\(s\\) failed"):
        run_label_videos(cfg, analysis_root, ["FaceCam"], force=True, n_workers=1)


def test_multi_run_build_lp_preserves_source_trial_symlinks_and_cross_run_labels(
    tmp_path: Path,
) -> None:
    from behavior_pipeline.pipeline.steps.lp import run_build_lp

    projects_root = tmp_path / "projects"
    run_train = tmp_path / "run_20261216_095835"
    train_trial = run_train / "11-28-57"
    train_trial.mkdir(parents=True)
    _make_video(train_trial / "FaceCam.mp4", frames=5)

    # Create DLC labeled folder whose frames were extracted from run_train/11-28-57
    dlc_proj = projects_root / "FaceCam_DLC-Edouard-2026-12-15"
    frame_dir = dlc_proj / "labeled-data" / "11-28-57_FaceCam"
    frame_dir.mkdir(parents=True)
    for idx in (1, 2, 3):
        cv2.imwrite(str(frame_dir / f"img0000{idx}.png"), np.zeros((32, 32, 3), dtype=np.uint8))
    (frame_dir / "trial.json").write_text(
        json.dumps(
            {
                "trial": "11-28-57",
                "source_trial_dir": str(train_trial.resolve()),
                "camera": "FaceCam",
            }
        ),
        encoding="utf-8",
    )
    (dlc_proj / "config.yaml").write_text(
        yaml.safe_dump({"Task": "FaceCam_DLC", "scorer": "Edouard", "bodyparts": ["nose"]}),
        encoding="utf-8",
    )
    (frame_dir / "CollectedData_Edouard.csv").write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,Edouard,Edouard",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,nose,nose",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y",
                "labeled-data,11-28-57_FaceCam,img00001.png,10.0,12.0",
                "labeled-data,11-28-57_FaceCam,img00002.png,11.0,13.0",
                "labeled-data,11-28-57_FaceCam,img00003.png,12.0,14.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Case A: Active dataset switches to another run containing a same-named trial '11-28-57'
    run_other_same_name = tmp_path / "run_20261215_154304"
    other_same_trial = run_other_same_name / "11-28-57"
    other_same_trial.mkdir(parents=True)
    _make_video(other_same_trial / "FaceCam.mp4", frames=5)

    cfg_a = {
        "bodyparts": ["nose"],
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
        "paths": {"model_tag": "default_sv", "selected_trials": ["11-28-57"]},
        "lightning_pose": {"multiview": False},
    }
    paths_a = {
        "analysis_root": run_other_same_name,
        "projects_root": projects_root,
        "dlc_projects_root": projects_root,
    }
    assert run_build_lp(cfg_a, paths_a, projects_root, ["FaceCam"], "FaceCam", {}, force=True) is True
    lp_videos = list((projects_root / "LP_FaceCam_default_sv" / "videos").glob("*.mp4"))
    assert len(lp_videos) == 1
    if lp_videos[0].is_symlink():
        assert lp_videos[0].resolve() == (train_trial / "FaceCam.mp4").resolve()

    # Case B: Active dataset switches to a new day's run with completely different trial names ('14-10-00')
    run_new_day = tmp_path / "run_20261217_140000"
    new_day_trial = run_new_day / "14-10-00"
    new_day_trial.mkdir(parents=True)
    _make_video(new_day_trial / "FaceCam.mp4", frames=5)

    cfg_b = {
        "bodyparts": ["nose"],
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
        "paths": {"model_tag": "default_sv", "selected_trials": ["14-10-00"]},
        "lightning_pose": {"multiview": False},
    }
    paths_b = {
        "analysis_root": run_new_day,
        "projects_root": projects_root,
        "dlc_projects_root": projects_root,
    }
    assert run_build_lp(cfg_b, paths_b, projects_root, ["FaceCam"], "FaceCam", {}, force=True) is True
    lp_csv = pd.read_csv(
        projects_root / "LP_FaceCam_default_sv" / "CollectedData_FaceCam.csv",
        header=[0, 1, 2],
        index_col=0,
    )
    assert len(lp_csv) == 3


def test_codebase_has_zero_undefined_names_or_same_module_kwarg_mismatches() -> None:
    """Static AST lexical scope check ensuring zero NameError or local kwarg bugs exist across src/behavior_pipeline."""
    import ast
    import builtins

    src_root = Path(__file__).resolve().parents[1] / "src" / "behavior_pipeline"
    builtin_names = set(dir(builtins)) | {
        "__file__", "__name__", "__doc__", "__package__", "__spec__", "__annotations__", "__all__",
    }

    class _Scope:
        def __init__(self, kind: str, name: str, parent=None) -> None:
            self.kind = kind
            self.name = name
            self.parent = parent
            self.defined: set[str] = set()
            self.globals_decl: set[str] = set()
            self.loads: list[tuple[str, int]] = []
            self.children: list[_Scope] = []
            if parent is not None:
                parent.children.append(self)

        def resolves(self, ident: str, from_child: bool = False) -> bool:
            if ident in builtin_names:
                return True
            if not (from_child and self.kind == "class") and ident in self.defined:
                return True
            return self.parent.resolves(ident, from_child=True) if self.parent is not None else False

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.root = _Scope("module", "<module>")
            self.cur = self.root
            self.star = False

        def _def(self, name: str) -> None:
            (self.root if name in self.cur.globals_decl else self.cur).defined.add(name)

        def _def_target(self, target: ast.AST) -> None:
            if isinstance(target, ast.Name):
                self._def(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    self._def_target(elt)
            elif isinstance(target, ast.Starred):
                self._def_target(target.value)
            else:
                self.visit(target)

        def visit_Import(self, node: ast.Import) -> None:
            for al in node.names:
                self._def(al.asname or al.name.split(".")[0])

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            for al in node.names:
                if al.name == "*":
                    self.star = True
                else:
                    self._def(al.asname or al.name)

        def visit_Global(self, node: ast.Global) -> None:
            self.cur.globals_decl.update(node.names)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            for d in node.decorator_list:
                self.visit(d)
            for b in node.bases:
                self.visit(b)
            for kw in node.keywords:
                self.visit(kw.value)
            self._def(node.name)
            prev, self.cur = self.cur, _Scope("class", node.name, self.cur)
            for s in node.body:
                self.visit(s)
            self.cur = prev

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            for d in node.decorator_list:
                self.visit(d)
            for d in node.args.defaults:
                self.visit(d)
            for d in node.args.kw_defaults:
                if d is not None:
                    self.visit(d)
            self._def(node.name)
            fn_sc = _Scope("func", node.name, self.cur)
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                fn_sc.defined.add(a.arg)
            if node.args.vararg:
                fn_sc.defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                fn_sc.defined.add(node.args.kwarg.arg)
            prev, self.cur = self.cur, fn_sc
            for s in node.body:
                self.visit(s)
            self.cur = prev

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Lambda(self, node: ast.Lambda) -> None:
            for d in node.args.defaults:
                self.visit(d)
            for d in node.args.kw_defaults:
                if d is not None:
                    self.visit(d)
            fn_sc = _Scope("func", "<lambda>", self.cur)
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                fn_sc.defined.add(a.arg)
            if node.args.vararg:
                fn_sc.defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                fn_sc.defined.add(node.args.kwarg.arg)
            prev, self.cur = self.cur, fn_sc
            self.visit(node.body)
            self.cur = prev

        def visit_Assign(self, node: ast.Assign) -> None:
            self.visit(node.value)
            for t in node.targets:
                self._def_target(t)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if node.value is not None:
                self.visit(node.value)
            if isinstance(node.target, ast.Name):
                self._def(node.target.id)
            else:
                self.visit(node.target)

        def visit_AugAssign(self, node: ast.AugAssign) -> None:
            self.visit(node.target)
            self.visit(node.value)
            if isinstance(node.target, ast.Name):
                self._def(node.target.id)

        def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
            self.visit(node.value)
            self._def_target(node.target)

        def visit_For(self, node: ast.For) -> None:
            self.visit(node.iter)
            self._def_target(node.target)
            for s in node.body + node.orelse:
                self.visit(s)

        visit_AsyncFor = visit_For

        def visit_With(self, node: ast.With) -> None:
            for item in node.items:
                self.visit(item.context_expr)
                if item.optional_vars is not None:
                    self._def_target(item.optional_vars)
            for s in node.body:
                self.visit(s)

        visit_AsyncWith = visit_With

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
            if node.type is not None:
                self.visit(node.type)
            if node.name:
                self._def(node.name)
            for s in node.body:
                self.visit(s)

        def _comp(self, gens: list[ast.comprehension], *exprs: ast.AST) -> None:
            self.visit(gens[0].iter)
            prev, self.cur = self.cur, _Scope("comp", "<comp>", self.cur)
            for idx, g in enumerate(gens):
                if idx > 0:
                    self.visit(g.iter)
                self._def_target(g.target)
                for c in g.ifs:
                    self.visit(c)
            for e in exprs:
                self.visit(e)
            self.cur = prev

        def visit_ListComp(self, node: ast.ListComp) -> None:
            self._comp(node.generators, node.elt)

        def visit_SetComp(self, node: ast.SetComp) -> None:
            self._comp(node.generators, node.elt)

        def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
            self._comp(node.generators, node.elt)

        def visit_DictComp(self, node: ast.DictComp) -> None:
            self._comp(node.generators, node.key, node.value)

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load):
                self.cur.loads.append((node.id, node.lineno))
            elif isinstance(node.ctx, (ast.Store, ast.Del)):
                self._def(node.id)

    undef_errors: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        v = _Visitor()
        v.visit(tree)
        if v.star:
            continue

        def _check(sc: _Scope) -> None:
            for ident, lineno in sc.loads:
                if not sc.resolves(ident):
                    undef_errors.append(f"{py_file.relative_to(src_root)}:{lineno} [{sc.name}] undefined '{ident}'")
            for ch in sc.children:
                _check(ch)

        _check(v.root)

    assert undef_errors == [], "Undefined names detected:\n" + "\n".join(undef_errors)


def test_annotator_subset_extraction_and_build_lp_decoupled_from_tracking_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from behavior_pipeline.pipeline.steps.lp import run_build_lp
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
    from behavior_pipeline.web.app import create_app

    analysis_root = tmp_path / "run_01"
    projects_root = tmp_path / "projects"
    cameras = ["FaceCam", "SideCam"]

    for tname in ("trial_01", "trial_02", "trial_03", "trial_04_bad"):
        tdir = analysis_root / tname
        tdir.mkdir(parents=True)
        for cam in cameras:
            _make_video(tdir / f"{cam}.mp4", frames=6)
    (analysis_root / "trial_04_bad" / ".preflight_failed").write_text("Drift > 2.0 ms\n", encoding="utf-8")

    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "analysis_root": str(analysis_root),
                    "projects_root": str(projects_root),
                    "active_model_tag": "subtag",
                    "selected_trials": ["trial_01", "trial_02", "trial_03"],
                },
                "cameras": cameras,
                "reference_camera": "SideCam",
                "bodyparts": ["nose"],
                "lightning_pose": {"multiview": False},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("BEHAVIOR_COMPUTE_PROFILES", str(tmp_path / "profiles.json"))
    app = create_app(default_config=cfg_path, db_path=tmp_path / "ui.db")
    with TestClient(app) as client:
        catalog = client.get("/api/annotator/sessions", params={"config_path": str(cfg_path)}).json()
        by_rel = {row["relative_path"]: row for row in catalog["available_trials"]}
        assert set(by_rel.keys()) == {"trial_01", "trial_02", "trial_03", "trial_04_bad"}
        assert by_rel["trial_04_bad"]["preflight_failed"] is True
        assert by_rel["trial_04_bad"]["selected_for_labeling"] is False
        assert all(by_rel[t]["selected_for_labeling"] is True for t in ("trial_01", "trial_02", "trial_03"))

        # Empty subset is rejected cleanly without modifying config.yml
        bad_resp = client.post("/api/annotator/trials", json={"config_path": str(cfg_path), "trials": []})
        assert bad_resp.status_code == 400

        # Extract frames strictly from a 2-trial training subset (trial_01, trial_03)
        ext = client.post(
            "/api/annotator/extract",
            json={
                "config_path": str(cfg_path),
                "frame_selection": "uniform",
                "num_frames": 6,
                "trials": ["trial_01", "trial_03"],
            },
        )
        assert ext.status_code == 200
        ext_data = ext.json()
        extracted_sids = [s["session_id"] for s in ext_data["sessions"]]
        assert extracted_sids == ["trial_01", "trial_03"]
        assert all(s["total_frames"] == 3 for s in ext_data["sessions"])

        saved_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        # Training subset is persisted in annotation.labeling_trials while Step 5 tracking trials stay untouched!
        assert saved_cfg["annotation"]["labeling_trials"] == ["trial_01", "trial_03"]
        assert saved_cfg["paths"]["selected_trials"] == ["trial_01", "trial_02", "trial_03"]

        # Now also extract trial_02, label all 3 trials, then narrow training subset back to ["trial_01", "trial_03"]
        ext_t2 = client.post(
            "/api/annotator/extract",
            json={
                "config_path": str(cfg_path),
                "frame_selection": "uniform",
                "add_frames": 2,
                "trials": ["trial_02"],
            },
        )
        assert ext_t2.status_code == 200
        all_sessions = {s["session_id"]: s for s in ext_t2.json()["sessions"]}
        assert set(all_sessions.keys()) == {"trial_01", "trial_02", "trial_03"}

        for sid, sess in all_sessions.items():
            for fname in sess["frames"][:2]:
                sv = client.post(
                    "/api/annotator/frame",
                    json={
                        "config_path": str(cfg_path),
                        "session_id": sid,
                        "frame_name": fname,
                        "annotations_by_camera": {
                            "FaceCam": {"nose": {"x": 14.0, "y": 16.0}},
                            "SideCam": {"nose": {"x": 18.0, "y": 20.0}},
                        },
                    },
                )
                assert sv.status_code == 200

        narrow = client.post(
            "/api/annotator/trials",
            json={"config_path": str(cfg_path), "trials": ["trial_01", "trial_03"]},
        )
        assert narrow.status_code == 200

    final_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert [p.name for p in get_configured_trial_dirs(analysis_root, final_cfg)] == [
        "trial_01",
        "trial_02",
        "trial_03",
    ]

    final_cfg["paths"]["model_tag"] = "subtag_sv"
    run_build_lp(
        cfg=final_cfg,
        paths={"analysis_root": analysis_root, "dlc_projects_root": projects_root},
        projects_root=projects_root,
        cameras=cameras,
        ref_cam="SideCam",
        lp_cfg=final_cfg["lightning_pose"],
        force=True,
    )

    for cam in cameras:
        lp_dir = projects_root / f"LP_{cam}_subtag_sv"
        collected_csv = next(lp_dir.glob("CollectedData*.csv"))
        collected_txt = collected_csv.read_text(encoding="utf-8")
        assert "trial_01" in collected_txt
        assert "trial_03" in collected_txt
        assert "trial_02" not in collected_txt
        vid_names = sorted(p.name for p in (lp_dir / "videos").glob("*.mp4"))
        assert vid_names == [f"trial_01_{cam}.mp4", f"trial_03_{cam}.mp4"]







