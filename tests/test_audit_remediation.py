"""End-to-end regression tests covering all 10 scientific integrity audit findings."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from behavior_pipeline.analytics.metrics import (
    CompressionEvaluator,
    _collect_errors,
    _trial_means,
)
from behavior_pipeline.analytics.ssim_audit import (
    _find_pairs,
    compute_ssim,
    run_ssim_audit,
)
from behavior_pipeline.compute.ssh_sync import (
    _cleanup_audit,
    _result_hashes,
    has_valid_pose3d_csv,
    scan_tracked_trial_videos,
    select_untracked_trials,
    verify_cleanup_download,
)
from behavior_pipeline.core.pose_quality import (
    pose3d_quality,
    verified_pose3d_record,
)
from behavior_pipeline.core.provenance import freshness, input_identity
from behavior_pipeline.core.virtual_cameras import split_virtual_calibration_videos
from behavior_pipeline.pipeline import batch_convert, orchestrator, preflight
from behavior_pipeline.pipeline.export import ExportError, export_trajectories
from behavior_pipeline.pipeline.ingest_adapters import SyncSpec, find_sync_sidecar
from behavior_pipeline.pipeline.steps import anipose as anipose_steps
from behavior_pipeline.utils.file_io import file_digest

from tests.pose_fixtures import record_pose3d, write_prediction


def _patch_anipose_only(monkeypatch: pytest.MonkeyPatch, handler=None) -> None:
    real_which = shutil.which
    real_run = subprocess.run

    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: f"/fake/{name}" if "anipose" in str(name).lower() else real_which(name),
    )
    if handler is not None:
        monkeypatch.setattr(
            anipose_steps.subprocess,
            "run",
            lambda cmd, *a, **kw: (
                handler(cmd, kw.get("cwd"), kw.get("check"))
                if cmd and "anipose" in Path(str(cmd[0])).name.lower()
                else real_run(cmd, *a, **kw)
            ),
        )


def _write_video(
    path: Path,
    *,
    fps: float = 30.0,
    size: tuple[int, int] = (64, 64),
    frames: int = 4,
    horizontal_gradient: bool = False,
) -> Path:
    width, height = size
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if path.suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for idx in range(frames):
            if horizontal_gradient:
                col_vals = np.linspace(10, 240, width, dtype=np.uint8)
                channel = np.tile(col_vals, (height, 1))
                img = np.stack([channel, channel, channel], axis=-1)
            else:
                img = np.full((height, width, 3), (idx * 25) % 250, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()
    return path


def _write_calibration_project(
    root: Path,
    cameras: list[str],
    size: tuple[int, int] = (64, 64),
) -> Path:
    calib_root = root / "calibration_project"
    calib_sub = calib_root / "calibration"
    calib_sub.mkdir(parents=True, exist_ok=True)
    names_toml = ", ".join(json.dumps(c) for c in cameras)
    (calib_root / "config.toml").write_text(
        "nesting = 0\n\n"
        "[calibration]\n"
        'board_type = "checkerboard"\n'
        "board_size = [4, 5]\n"
        "board_square_side_length = 10.0\n\n"
        f"[cameras]\nnames = [{names_toml}]\n",
        encoding="utf-8",
    )
    (calib_root / "calibration.toml").write_text(
        "".join(
            f"[cam_{idx}]\n"
            f'name = "{cam}"\n'
            f"size = [{size[0]}, {size[1]}]\n"
            f"matrix = [[500.0, 0.0, {size[0] / 2.0}], [0.0, 500.0, {size[1] / 2.0}], [0.0, 0.0, 1.0]]\n"
            "distortions = [0.0, 0.0, 0.0, 0.0, 0.0]\n"
            "rotation = [0.0, 0.0, 0.0]\n"
            f"translation = [{-50.0 * idx}, 0.0, 0.0]\n\n"
            for idx, cam in enumerate(cameras)
        )
        + "[metadata]\nerror = 0.4\n",
        encoding="utf-8",
    )
    return calib_root


# ---------------------------------------------------------------------------
# Finding 1: Bad 3D coordinates and NaN 2D confidence rejected
# ---------------------------------------------------------------------------


def test_finding1_mask_pose2d_zeros_nan_confidence_and_invalid_coordinates(tmp_path: Path):
    columns = pd.MultiIndex.from_product(
        [["scorer"], ["paw"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    raw = pd.DataFrame(
        [
            [10, 20, np.nan],   # NaN confidence must be masked
            [10, 20, 0.40],     # below threshold 0.6
            [64, 20, 0.95],     # out-of-bounds x == width
            [12, 18, 0.95],     # valid observation
        ],
        index=[0, 1, 2, 3],
        columns=columns,
    )
    src_h5 = tmp_path / "raw.h5"
    raw.to_hdf(src_h5, key="df_with_missing", mode="w")

    masked_h5 = tmp_path / "masked.h5"
    anipose_steps._mask_pose2d(src_h5, masked_h5, (64, 64), threshold=0.6)
    masked = pd.read_hdf(masked_h5)

    for bad_row in (0, 1, 2):
        assert np.isnan(masked.loc[bad_row, ("scorer", "paw", "x")])
        assert np.isnan(masked.loc[bad_row, ("scorer", "paw", "y")])
        assert masked.loc[bad_row, ("scorer", "paw", "likelihood")] == 0.0
    assert masked.loc[3, ("scorer", "paw", "x")] == pytest.approx(12.0)
    assert masked.loc[3, ("scorer", "paw", "likelihood")] == pytest.approx(0.95)

    # Simulated Anipose filter output interpolating over originally NaN-confidence row 0
    filtered = pd.DataFrame(
        [
            [11.0, 19.0, 0.90],
            [11.0, 19.0, 0.90],
            [11.0, 19.0, 0.90],
            [12.0, 18.0, 0.95],
        ],
        index=[0, 1, 2, 3],
        columns=columns,
    )
    filt_h5 = tmp_path / "filtered.h5"
    filtered.to_hdf(filt_h5, key="df_with_missing", mode="w")
    anipose_steps._mask_pose2d(filt_h5, filt_h5, (64, 64), threshold=0.6, original=src_h5)
    remasked = pd.read_hdf(filt_h5)
    assert remasked[("scorer", "paw", "x")].isna().tolist() == [True, True, True, False]


def test_finding1_high_reprojection_error_22_4_px_fails_triangulation_and_export(tmp_path: Path):
    analysis_root = tmp_path / "analysis"
    trial = analysis_root / "trial_01"
    pose3d_dir = trial / "pose-3d" / "study_sv"
    pose3d_dir.mkdir(parents=True)
    video = _write_video(trial / "SideCam.mp4", frames=3)

    csv_path = pose3d_dir / "trajectory.csv"
    csv_path.write_text(
        "fnum,paw_x,paw_y,paw_z,paw_error,paw_ncams,paw_score\n"
        "0,1.0,2.0,3.0,22.4,2,0.95\n"
        "1,1.5,2.5,3.5,22.4,2,0.95\n"
        "2,2.0,3.0,4.0,0.8,2,0.95\n",
        encoding="utf-8",
    )
    timeline = np.arange(3, dtype=float) / 30.0
    anipose_steps._publishable_pose3d(csv_path, ("paw",), timeline, maximum_error=5.0)

    published_df = pd.read_csv(csv_path)
    assert published_df["paw_x"].isna().tolist() == [True, True, False]
    count, reason = pose3d_quality(
        csv_path,
        expected_frames=3,
        bodyparts=("paw",),
        minimum_coverage=0.5,
        maximum_error=5.0,
    )
    assert count == 0
    assert "Insufficient finite XYZ coverage" in reason

    # Even if an external file left finite XYZ with 22.4 px error, verification and export reject it
    tampered = pose3d_dir / "tampered.csv"
    tampered.write_text(
        "fnum,frame_time_s,paw_x,paw_y,paw_z,paw_error,paw_ncams,paw_score\n"
        "0,0.0,1.0,2.0,3.0,22.4,2,0.95\n"
        "1,0.033333,1.5,2.5,3.5,22.4,2,0.95\n"
        "2,0.066667,2.0,3.0,4.0,22.4,2,0.95\n",
        encoding="utf-8",
    )
    tampered.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "pipeline_step": "triangulate",
                "model_tag": "study_sv",
                "inputs": [input_identity(video)],
                "output_sha256": file_digest(tampered),
                "frames": 3,
                "bodyparts": ["paw"],
                "fps": 30.0,
                "acquisition_sync": "timestamps_verified",
            }
        ),
        encoding="utf-8",
    )
    csv_path.unlink()
    with pytest.raises(ValueError, match="invalid reconstruction diagnostics"):
        verified_pose3d_record(tampered, "study_sv")
    assert not has_valid_pose3d_csv(trial, "study_sv")

    cfg = {"paths": {"analysis_root": str(analysis_root), "model_tag": "study_sv"}}
    with pytest.raises(ExportError, match="invalid reconstruction diagnostics"):
        export_trajectories(
            cfg,
            {"analysis_root": analysis_root, "calibration_root": tmp_path},
            "study_sv",
        )


# ---------------------------------------------------------------------------
# Finding 2: Synchronization sidecar collision, reference_camera, video_only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sync_cfg", "filename"),
    [
        ({"mode": "bonsai_tsv"}, "Cam_B-relative times.txt"),
        ({"mode": "generic_table"}, "Cam_B_timestamps.csv"),
        ({"mode": "generic_table", "pattern": "*_timestamps.csv"}, "Cam_B_timestamps.csv"),
        ({"mode": "generic_table", "pattern": "{camera}*.csv"}, "Cam_B_timestamps.csv"),
    ],
)
def test_finding2_cam_and_cam_b_do_not_share_cam_b_timestamp_file(
    tmp_path: Path, sync_cfg: dict, filename: str
):
    trial = tmp_path / "trial"
    trial.mkdir()
    _write_video(trial / "Cam.mp4", frames=3)
    _write_video(trial / "Cam_B.mp4", frames=3)
    sep = "," if filename.endswith(".csv") else " "
    (trial / filename).write_text(
        "\n".join(f"{idx}{sep}{idx / 30.0:.6f}{sep}{100.0 + idx / 30.0:.6f}" for idx in range(3)) + "\n",
        encoding="utf-8",
    )

    cameras = ["Cam", "Cam_B"]
    spec = SyncSpec.from_cfg({"sync": sync_cfg})
    assert find_sync_sidecar(trial, "Cam", spec, cameras=cameras) is None
    assert find_sync_sidecar(trial, "Cam_B", spec, cameras=cameras) == trial / filename

    cfg = {"cameras": cameras, "reference_camera": "Cam_B", "sync": sync_cfg}
    with pytest.raises(preflight.SyncError):
        preflight.verify_trial_sync(trial, cfg)
    assert (trial / ".preflight_failed").is_file()
    assert not (trial / ".preflight_ok").exists()

    # Symlinked sidecars across two non-reference cameras must also be rejected in smart-sync mapping
    (trial / f"Cam{filename[len('Cam_B'):]}").write_text(
        "\n".join(f"{idx}{sep}{idx / 30.0:.6f}{sep}{100.0 + idx / 30.0:.6f}" for idx in range(3)) + "\n",
        encoding="utf-8",
    )
    _write_video(trial / "Cam_C.mp4", frames=3)
    cam_c_sidecar = trial / f"Cam_C{filename[len('Cam_B'):]}"
    try:
        cam_c_sidecar.symlink_to(trial / filename)
    except OSError:
        pytest.skip("Filesystem does not permit symlinks")
    with pytest.raises(ValueError, match="same timestamp sidecar"):
        batch_convert.calculate_frame_mapping(
            trial,
            trial / "Cam.mp4",
            sync_spec=spec,
            video_extensions=(".mp4",),
            camera_names=["Cam", "Cam_B", "Cam_C"],
        )


def test_finding2_triangulate_rejects_missing_reference_camera_and_unconfirmed_video_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    cameras = ["FaceCam", "SideCam"]
    calib_root = _write_calibration_project(tmp_path, cameras, size=(64, 64))
    analysis_root = tmp_path / "analysis"
    trial = analysis_root / "trial_01"
    pose2d = trial / "pose-2d" / "study"
    pose2d.mkdir(parents=True)

    # 20 fps vs 30 fps recordings with reference_camera omitted
    _write_video(trial / "FaceCam.mp4", fps=20.0, size=(64, 64), frames=4)
    _write_video(trial / "SideCam.mp4", fps=30.0, size=(64, 64), frames=4)

    cols = pd.MultiIndex.from_product(
        [["scorer"], ["nose"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    for cam in cameras:
        pd.DataFrame([[20.0, 20.0, 0.95]] * 4, index=range(4), columns=cols).to_hdf(
            pose2d / f"{cam}_eks.h5", key="df_with_missing", mode="w"
        )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *a, **k: None)
    _patch_anipose_only(monkeypatch)

    cfg_no_ref = {
        "paths": {"model_tag": "study"},
        "cameras": cameras,
        "sync": {"mode": "video_only", "externally_synchronized": True},
    }
    with pytest.raises(KeyError, match="reference_camera"):
        anipose_steps.run_triangulate(cfg_no_ref, analysis_root, calib_root, force=True)

    # With reference_camera set, mixed 20 fps and 30 fps views fail preflight SyncError
    (trial / ".preflight_failed").unlink(missing_ok=True)
    cfg_mixed_fps = {
        "paths": {"model_tag": "study"},
        "cameras": cameras,
        "reference_camera": "SideCam",
        "sync": {"mode": "video_only", "externally_synchronized": True},
    }
    with pytest.raises(preflight.SyncError, match="timeline or frame rate"):
        anipose_steps.run_triangulate(cfg_mixed_fps, analysis_root, calib_root, force=True)

    # Equal 30 fps timelines in video_only mode still block triangulation until externally_synchronized: true
    (trial / ".preflight_failed").unlink(missing_ok=True)
    _write_video(trial / "FaceCam.mp4", fps=30.0, size=(64, 64), frames=4)
    cfg_unconfirmed = {
        "paths": {"model_tag": "study"},
        "cameras": cameras,
        "reference_camera": "SideCam",
        "sync": "video_only",
    }
    with pytest.raises(ValueError, match="sync.externally_synchronized: true"):
        anipose_steps.run_triangulate(cfg_unconfirmed, analysis_root, calib_root, force=True)


# ---------------------------------------------------------------------------
# Finding 3: Recalibration re-splits fixed-dimension crop shift & restores combined
# ---------------------------------------------------------------------------


def test_finding3_recalibration_resplits_16px_crop_shift_and_restores_removed_direct_crop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    cameras = ["FaceCam", "SideCam", "MirrorSideCam"]
    calib_root = _write_calibration_project(tmp_path, cameras, size=(64, 64))
    (calib_root / "calibration.toml").unlink()
    calib_videos = calib_root / "calibration"
    _write_video(calib_videos / "FaceCam.mp4", size=(64, 64), frames=3)
    _write_video(
        calib_videos / "SideCam.mp4",
        size=(160, 64),
        frames=3,
        horizontal_gradient=True,
    )

    observed_mirror_means: list[float] = []

    def fake_anipose_calibrate(cmd, cwd, check):
        assert cmd[-1] == "calibrate"
        ws = Path(cwd)
        cap = cv2.VideoCapture(str(ws / "calibration" / "MirrorSideCam.mp4"))
        ok, frame = cap.read()
        cap.release()
        assert ok and frame is not None
        observed_mirror_means.append(float(frame.mean()))

        solved = ws / "calibration.toml"
        solved.write_text(
            "".join(
                f"[cam_{idx}]\n"
                f'name = "{cam}"\n'
                "size = [64, 64]\n"
                "matrix = [[500.0, 0.0, 32.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]]\n"
                "distortions = [0.0, 0.0, 0.0, 0.0, 0.0]\n"
                "rotation = [0.0, 0.0, 0.0]\n"
                f"translation = [{-40.0 * idx}, 0.0, 0.0]\n\n"
                for idx, cam in enumerate(cameras)
            )
            + "[metadata]\nerror = 0.35\n",
            encoding="utf-8",
        )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *a, **k: None)
    _patch_anipose_only(monkeypatch, fake_anipose_calibrate)

    cfg_first = {
        "cameras": cameras,
        "virtual_cameras": {
            "SideCam": {"source_camera": "SideCam", "crop": [0, 0, 64, 64]},
            "MirrorSideCam": {"source_camera": "SideCam", "crop": [64, 0, 128, 64]},
        },
    }
    assert anipose_steps.run_calibrate(cfg_first, calib_root, analysis_root=tmp_path, force=False) is True
    assert freshness(calib_root / "calibration.toml", cfg_first) == "current"

    # Shift MirrorSideCam crop 16 px right while keeping identical 64x64 dimensions
    cfg_shifted = {
        "cameras": cameras,
        "virtual_cameras": {
            "SideCam": {"source_camera": "SideCam", "crop": [0, 0, 64, 64]},
            "MirrorSideCam": {"source_camera": "SideCam", "crop": [80, 0, 144, 64]},
        },
    }
    assert freshness(calib_root / "calibration.toml", cfg_shifted) == "stale"
    assert anipose_steps.run_calibrate(cfg_shifted, calib_root, analysis_root=tmp_path, force=False) is True
    assert len(observed_mirror_means) == 2
    assert observed_mirror_means[1] > observed_mirror_means[0] + 15.0
    assert freshness(calib_root / "calibration.toml", cfg_shifted) == "current"

    # Removing the direct crop on SideCam restores full 160x64 width from SideCam_combined.mp4
    cfg_uncropped_side = {
        "cameras": cameras,
        "virtual_cameras": {
            "MirrorSideCam": {"source_camera": "SideCam", "crop": [80, 0, 144, 64]},
        },
    }
    split_virtual_calibration_videos(calib_root, cfg_uncropped_side, refresh_combined=True)
    cap_side = cv2.VideoCapture(str(calib_videos / "SideCam.mp4"))
    restored_w = int(cap_side.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap_side.release()
    assert restored_w == 160


# ---------------------------------------------------------------------------
# Finding 4: HPC cleanup and backlog selection enforce verified 3D provenance
# ---------------------------------------------------------------------------


def test_finding4_hpc_cleanup_and_backlog_reject_unverified_pose3d_and_check_config(tmp_path: Path):
    data_root = tmp_path / "data"
    calib_root = tmp_path / "calib"
    calib_root.mkdir(parents=True)

    unverified = data_root / "run_01" / "trial_unverified"
    (unverified / "pose-3d" / "study_sv").mkdir(parents=True)
    _write_video(unverified / "SideCam.mp4", frames=2)
    (unverified / "pose-3d" / "study_sv" / "trajectory.csv").write_text(
        "fnum,frame_time_s,nose_x,nose_y,nose_z,nose_error,nose_ncams,nose_score\n"
        "0,0.0,1.0,2.0,3.0,0.4,2,0.95\n"
        "1,0.033333,1.5,2.5,3.5,0.4,2,0.95\n",
        encoding="utf-8",
    )

    verified = data_root / "run_01" / "trial_verified"
    (verified / "pose-3d" / "study_sv").mkdir(parents=True)
    vid_ok = _write_video(verified / "SideCam.mp4", frames=2)
    csv_ok = verified / "pose-3d" / "study_sv" / "trajectory.csv"
    csv_ok.write_text("nose_x,nose_y,nose_z\n1.0,2.0,3.0\n1.5,2.5,3.5\n", encoding="utf-8")
    record_pose3d(csv_ok, vid_ok, tag="study_sv")
    meta = json.loads(csv_ok.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    meta["config_inputs"] = {"reference_camera": "SideCam"}
    meta["workspace_inputs"] = {"calibration_root": str(calib_root.resolve())}
    csv_ok.with_suffix(".metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    cfg = {"reference_camera": "SideCam", "paths": {"calibration_root": str(calib_root)}}
    ws_paths = {"calibration_root": calib_root}

    # Unverified CSV without provenance is rejected by cleanup preview, scan, and download check
    preview = _cleanup_audit(data_root, "study_sv", None, None, {}, False)
    assert list(preview["outputs"]) == ["run_01/trial_verified"]
    scan = scan_tracked_trial_videos(data_root, "study_sv", confirm_delete=False)
    assert scan["trials_matched"] == 1
    assert scan["files"] == [str(vid_ok.resolve())]

    # Backlog selection still selects trial_unverified for tracking while skipping trial_verified
    backlog = select_untracked_trials(data_root, "study_sv", cfg=cfg)
    assert [p.name for p in backlog["selected"]] == ["trial_unverified"]

    # verify_cleanup_download passes when cfg and workspace_paths match, and rejects when stale
    matched = verify_cleanup_download(
        data_root,
        "study_sv",
        preview["outputs"],
        cfg=cfg,
        workspace_paths=ws_paths,
    )
    assert matched == preview["outputs"]

    stale_cfg = {"reference_camera": "FaceCam", "paths": {"calibration_root": str(calib_root)}}
    mismatched = verify_cleanup_download(
        data_root,
        "study_sv",
        preview["outputs"],
        cfg=stale_cfg,
        workspace_paths=ws_paths,
    )
    assert mismatched == {}


# ---------------------------------------------------------------------------
# Findings 5 & 9: Compression plots, trial-equal summary, multiview filenames
# ---------------------------------------------------------------------------


def test_finding5_and_9_compression_metrics_retain_low_confidence_miss_and_support_multiview(
    tmp_path: Path,
):
    analysis_root = tmp_path / "runs"
    t_short = analysis_root / "trial_short"
    t_long = analysis_root / "trial_long"
    for tdir in (t_short, t_long):
        for cond in ("baseline", "compressed"):
            (tdir / "predictions" / cond / "model_0").mkdir(parents=True)
        _write_video(tdir / "SideCam.mp4", frames=4)

    # Trial short (2 frames): frame 0 agrees (0 px), frame 1 has 100 px miss at 0.15 confidence
    write_prediction(
        t_short / "predictions" / "baseline" / "SideCam.csv",
        bodypart="nose",
        frames=(0, 1),
        values=[[10.0, 10.0, 0.99], [10.0, 10.0, 0.99]],
    )
    write_prediction(
        t_short / "predictions" / "compressed" / "SideCam.csv",
        bodypart="nose",
        frames=(0, 1),
        values=[[10.0, 10.0, 0.99], [110.0, 10.0, 0.15]],
    )
    write_prediction(
        t_short / "predictions" / "compressed" / "SideCam_eks.csv",
        bodypart="nose",
        frames=(0, 1),
        values=[[10.0, 10.0, 0.99], [110.0, 10.0, 0.15]],
    )
    write_prediction(
        t_short / "predictions" / "baseline" / "SideCam_eks.csv",
        bodypart="nose",
        frames=(0, 1),
        values=[[10.0, 10.0, 0.99], [10.0, 10.0, 0.99]],
    )
    # Populate model_0 subdirectory to ensure CompressionEvaluator ignores slot directories
    write_prediction(
        t_short / "predictions" / "baseline" / "model_0" / "SideCam.csv",
        bodypart="nose",
        frames=(0, 1),
    )
    write_prediction(
        t_short / "predictions" / "compressed" / "model_0" / "SideCam.csv",
        bodypart="nose",
        frames=(0, 1),
    )

    # Trial long (20 frames): 0 px difference on every frame
    frames_long = tuple(range(20))
    vals_long = [[10.0, 10.0, 0.99] for _ in frames_long]
    for cond in ("baseline", "compressed"):
        for suffix in ("", "_eks"):
            write_prediction(
                t_long / "predictions" / cond / f"SideCam{suffix}.csv",
                bodypart="nose",
                frames=frames_long,
                values=vals_long,
            )

    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "paths": {"analysis_root": str(analysis_root)},
                "cameras": ["SideCam"],
                "bodyparts": ["nose"],
                "lightning_pose": {"multiview": True},
            }
        ),
        encoding="utf-8",
    )

    evaluator = CompressionEvaluator(
        cfg_path,
        baseline="baseline",
        mode="multiview",
        outdir=tmp_path / "eval_out",
    )
    assert evaluator.qualities == ["compressed"]
    assert "model_0" not in evaluator.qualities

    short_errors = _collect_errors(
        "SideCam",
        ["compressed"],
        "baseline",
        ["nose"],
        "",
        "multiview",
        [t_short],
    )
    assert short_errors is not None
    comp_short = short_errors[short_errors["Quality"] == "compressed"]
    assert comp_short["Error"].tolist() == pytest.approx([0.0, 100.0])
    assert comp_short["Error"].mean() == pytest.approx(50.0)
    assert comp_short["Paired"].tolist() == [True, True]
    assert comp_short["HighConfidence"].tolist() == [True, False]

    pooled_errors = _collect_errors(
        "SideCam",
        ["compressed"],
        "baseline",
        ["nose"],
        "",
        "multiview",
        [t_short, t_long],
    )
    assert pooled_errors is not None
    trial_means = _trial_means(pooled_errors[pooled_errors["Quality"] == "compressed"])
    assert sorted(trial_means.tolist()) == pytest.approx([0.0, 50.0])
    assert float(trial_means.mean()) == pytest.approx(25.0)

    evaluator.run()
    evaluator.run(camera_comparison=True)
    assert (tmp_path / "eval_out" / "SideCam_multiview_error_plot.png").is_file()
    assert (tmp_path / "eval_out" / "summary_multiview_error_plot.png").is_file()


# ---------------------------------------------------------------------------
# Finding 6: SSIM detects truncated conversion and overwrites stale reports
# ---------------------------------------------------------------------------


def test_finding6_ssim_rejects_truncated_conversion_and_overwrites_stale_report(tmp_path: Path):
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    raw_trial = raw_root / "exp" / "trial_01"
    conv_trial = conv_root / "run_20260701_120000" / "exp" / "trial_01"
    raw_trial.mkdir(parents=True)
    conv_trial.mkdir(parents=True)

    avi_10 = _write_video(raw_trial / "SideCam.avi", fps=30.0, size=(64, 64), frames=10)
    mp4_5 = _write_video(conv_trial / "SideCam.mp4", fps=30.0, size=(64, 64), frames=5)

    score, status = compute_ssim(avi_10, mp4_5)
    assert score == -1.0
    assert status == "FRAME_COUNT_MISMATCH"

    pairs, missing = _find_pairs(raw_root, conv_root)
    assert pairs == [(avi_10, mp4_5)]
    assert missing == []

    report_csv = tmp_path / "ssim_report.csv"
    run_ssim_audit(raw_root, conv_root, report_csv, max_workers=1)
    df_mismatch = pd.read_csv(report_csv)
    assert df_mismatch["Status"].tolist() == ["FRAME_COUNT_MISMATCH"]

    # Running again against an empty raw folder overwrites the previous report instead of leaving stale rows
    empty_raw = tmp_path / "empty_raw"
    empty_raw.mkdir()
    report_csv.write_text(
        "Source_AVI,Converted_MP4,Trial,Camera,SSIM,Status\nold.avi,old.mp4,t,SideCam,1.0,OK\n",
        encoding="utf-8",
    )
    empty_out = run_ssim_audit(empty_raw, conv_root, report_csv, max_workers=1)
    assert empty_out == report_csv
    reloaded = pd.read_csv(report_csv)
    assert reloaded.empty


# ---------------------------------------------------------------------------
# Finding 7: Web status invalidates stale sync/malformed TOML; overlay re-renders
# ---------------------------------------------------------------------------


def test_finding7_web_status_detects_tampered_timestamps_and_malformed_calibration_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from behavior_pipeline.web.app import create_app

    monkeypatch.setenv("BEHAVIOR_COMPUTE_PROFILES", str(tmp_path / "profiles.json"))
    workspace = tmp_path / "ws"
    calib_dir = workspace / "calibration"
    trial = workspace / "trial_01"
    calib_dir.mkdir(parents=True)
    trial.mkdir(parents=True)

    for cam in ("SideCam", "FaceCam"):
        _write_video(trial / f"{cam}.mp4", fps=30.0, size=(64, 64), frames=4)
        (trial / f"{cam}-relative times.txt").write_text(
            "\n".join(f"{i} {i / 30.0:.6f} {10.0 + i / 30.0:.6f}" for i in range(4)) + "\n",
            encoding="utf-8",
        )

    cfg = {
        "paths": {
            "analysis_root": str(workspace),
            "calibration_root": str(calib_dir),
            "model_tag": "study_sv",
        },
        "cameras": ["SideCam", "FaceCam"],
        "reference_camera": "SideCam",
        "bodyparts": ["nose"],
    }
    cfg_path = workspace / "config.yml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    preflight.verify_trial_sync(trial, cfg)
    client = TestClient(create_app(default_config=cfg_path, db_path=tmp_path / "web.db"))

    st_ok = client.get("/api/pipeline/status").json()
    row_ok = next(t for t in st_ok["trials"] if t["name"] == "trial_01")
    assert row_ok["matrix"]["preflight"] == "ready"

    # Replace verified timestamp file with corrupted content while .preflight_ok remains on disk
    (trial / "FaceCam-relative times.txt").write_text("corrupted timestamp data\n", encoding="utf-8")
    assert (trial / ".preflight_ok").is_file()
    st_tampered = client.get("/api/pipeline/status").json()
    row_tampered = next(t for t in st_tampered["trials"] if t["name"] == "trial_01")
    assert row_tampered["matrix"]["preflight"] == "unverified"

    # Malformed calibration.toml must never report calibrated: True
    (calib_dir / "calibration.toml").write_text("broken_toml = [\n", encoding="utf-8")
    assert client.get("/api/pipeline/status").json()["calibrated"] is False
    assert client.get("/api/calibration/config").json()["calibrated"] is False


def test_finding7_label_videos_rerenders_when_predictions_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from behavior_pipeline.pipeline import postprocess

    analysis_root = tmp_path / "analysis"
    trial = analysis_root / "trial_01"
    pred_dir = trial / "predictions" / "study"
    pred_dir.mkdir(parents=True)
    _write_video(trial / "FaceCam.mp4", frames=2)
    write_prediction(pred_dir / "FaceCam.csv", frames=(0, 1), values=[[5.0, 5.0, 0.9], [6.0, 6.0, 0.9]])
    write_prediction(pred_dir / "FaceCam_eks.csv", frames=(0, 1), values=[[5.0, 5.0, 0.9], [6.0, 6.0, 0.9]])

    renders: list[bytes] = []

    def fake_overlay(**kwargs):
        payload = f"render-{len(renders) + 1}".encode("utf-8")
        Path(kwargs["output_path"]).write_bytes(payload)
        renders.append(payload)

    monkeypatch.setattr(postprocess, "overlay_label_layers", fake_overlay)
    cfg = {"paths": {"model_tag": "study"}, "cameras": ["FaceCam"], "reference_camera": "FaceCam"}
    paths = {
        "analysis_root": analysis_root,
        "projects_root": tmp_path / "projects",
        "model_dir": tmp_path / "models",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }
    paths["projects_root"].mkdir()

    assert orchestrator._dispatch("label-videos", cfg, paths, tmp_path, force=False) is True
    assert len(renders) == 1
    # Unchanged inputs reuse the verified overlay
    assert orchestrator._dispatch("label-videos", cfg, paths, tmp_path, force=False) is True
    assert len(renders) == 1

    # Updated prediction CSV invalidates the existing overlay receipt and triggers re-render
    write_prediction(pred_dir / "FaceCam_eks.csv", frames=(0, 1), values=[[25.0, 25.0, 0.95], [26.0, 26.0, 0.95]])
    assert orchestrator._dispatch("label-videos", cfg, paths, tmp_path, force=False) is True
    assert len(renders) == 2


# ---------------------------------------------------------------------------
# Finding 8: Standard camera-named pose-2d HDF5 (.csv Anipose output)
# ---------------------------------------------------------------------------


def test_finding8_raw_camera_named_pose2d_triangulation_publishes_trajectory_csv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    cameras = ["FaceCam", "SideCam"]
    calib_root = _write_calibration_project(tmp_path, cameras, size=(64, 64))
    analysis_root = tmp_path / "analysis"
    trial = analysis_root / "trial_01"
    pose2d = trial / "pose-2d" / "study"
    pose2d.mkdir(parents=True)

    for cam in cameras:
        _write_video(trial / f"{cam}.mp4", fps=30.0, size=(64, 64), frames=3)
    cols = pd.MultiIndex.from_product(
        [["scorer"], ["nose"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    for cam in cameras:
        h5_path = pose2d / f"{cam}.h5"
        pd.DataFrame([[16.0, 24.0, 0.95]] * 3, index=range(3), columns=cols).to_hdf(
            h5_path, key="df_with_missing", mode="w"
        )
        h5_path.with_suffix(".metadata.json").write_text(
            json.dumps(
                {
                    "pipeline_step": "eks2anipose",
                    "inputs": [input_identity(trial / f"{cam}.mp4")],
                    "output_sha256": file_digest(h5_path),
                }
            ),
            encoding="utf-8",
        )

    def fake_anipose_triangulate(cmd, cwd, check):
        assert cmd[-1] == "triangulate"
        out_dir = Path(cwd) / "trial_01" / "pose-3d" / "study"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Installed Anipose writes literal ".csv" when cam_regex consumes the entire stem
        (out_dir / ".csv").write_text(
            "fnum,nose_x,nose_y,nose_z,nose_error,nose_ncams,nose_score\n"
            "0,1.0,2.0,3.0,0.6,2,0.95\n"
            "1,1.1,2.1,3.1,0.5,2,0.96\n"
            "2,1.2,2.2,3.2,0.4,2,0.97\n",
            encoding="utf-8",
        )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *a, **k: None)
    _patch_anipose_only(monkeypatch, fake_anipose_triangulate)

    cfg = {
        "paths": {"model_tag": "study"},
        "cameras": cameras,
        "reference_camera": "SideCam",
        "sync": {"mode": "video_only", "externally_synchronized": True},
    }
    assert anipose_steps.run_triangulate(cfg, analysis_root, calib_root, force=True) is True
    published = trial / "pose-3d" / "study" / "trajectory.csv"
    assert published.is_file()
    assert not (trial / "pose-3d" / "study" / ".csv").exists()
    assert verified_pose3d_record(published, "study")["frames"] == 3
    assert has_valid_pose3d_csv(trial, "study", cfg=cfg, workspace_paths={"calibration_root": calib_root})
