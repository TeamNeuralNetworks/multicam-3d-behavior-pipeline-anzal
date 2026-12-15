from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from behavior_pipeline.pipeline.annotation_store import (
    get_multicam_frame_annotations,
    list_annotation_sessions,
    save_multicam_frame_annotations,
)
from behavior_pipeline.pipeline.format_utils import _read_dlc_csv
from behavior_pipeline.pipeline.lp_builder import (
    build_lp_from_dlc,
    scaffold_multiview_from_single_projects,
)
from behavior_pipeline.pipeline.native_extractor import extract_synchronized_all_cameras


def _create_test_video(
    video_path: Path,
    num_frames: int = 24,
    width: int = 160,
    height: int = 120,
) -> Path:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter failed to open {video_path}")
    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), (idx * 7) % 200, dtype=np.uint8)
            cv2.circle(frame, (20 + idx * 4, 30 + idx * 2), 10, (255, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()
    return video_path


def test_list_and_get_multicam_sessions_with_outliers(tmp_path: Path):
    analysis_root = tmp_path / "analysis"
    projects_root = tmp_path / "projects"

    _create_test_video(analysis_root / "trial_01" / "SideCam.mp4", num_frames=20, width=160, height=120)
    _create_test_video(analysis_root / "trial_01" / "FaceCam.mp4", num_frames=20, width=140, height=100)

    cfg = {
        "bodyparts": ["nose", "left_paw", "right_paw"],
        "skeleton": [["nose", "left_paw"], ["nose", "right_paw"]],
        "cameras": ["SideCam", "FaceCam", "MirrorSideCam"],
        "reference_camera": "SideCam",
        "annotation": {
            "scorer": "web_annotator",
            "num_frames": 4,
            "backend": "native",
        },
    }

    extract_synchronized_all_cameras(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        frame_selection="uniform",
        num_frames=4,
    )

    # Deposit an outlier session across SideCam and FaceCam.
    for cam, dims in (("SideCam", (120, 160, 3)), ("FaceCam", (100, 140, 3))):
        proj_dir = next(projects_root.glob(f"{cam}_DLC-*"))
        out_dir = proj_dir / "labeled-data" / "outliers_20260612_150000"
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "img00015.png"), np.zeros(dims, dtype=np.uint8))

    sessions = list_annotation_sessions(projects_root, cfg)
    assert len(sessions) == 2

    trial_session = sessions[0]
    outlier_session = sessions[1]

    assert trial_session["session_id"] == "trial_01"
    assert trial_session["trial_name"] == "trial_01"
    assert trial_session["is_outlier"] is False
    assert trial_session["cameras_present"] == ["SideCam", "FaceCam", "MirrorSideCam"]
    assert trial_session["total_frames"] == 4
    assert trial_session["labeled_frames_by_camera"] == {
        "SideCam": 0,
        "FaceCam": 0,
        "MirrorSideCam": 0,
    }

    assert outlier_session["session_id"] == "outliers_20260612_150000"
    assert outlier_session["is_outlier"] is True
    assert outlier_session["cameras_present"] == ["SideCam", "FaceCam"]
    assert outlier_session["frames"] == ["img00015.png"]

    first_frame = trial_session["frames"][0]
    frame_info = get_multicam_frame_annotations(
        projects_root=projects_root,
        cfg=cfg,
        session_id="trial_01",
        frame_name=first_frame,
    )
    assert frame_info["session_id"] == "trial_01"
    assert frame_info["frame_name"] == first_frame
    assert frame_info["bodyparts"] == ["nose", "left_paw", "right_paw"]
    assert frame_info["skeleton"] == [["nose", "left_paw"], ["nose", "right_paw"]]
    assert frame_info["scorer"] == "web_annotator"
    assert frame_info["cameras"]["SideCam"]["width"] == 160
    assert frame_info["cameras"]["SideCam"]["height"] == 120
    assert frame_info["cameras"]["FaceCam"]["width"] == 140
    assert frame_info["cameras"]["FaceCam"]["height"] == 100
    assert frame_info["cameras"]["SideCam"]["keypoints"] == {
        "nose": {"x": None, "y": None},
        "left_paw": {"x": None, "y": None},
        "right_paw": {"x": None, "y": None},
    }


def test_save_annotations_atomic_concurrent_and_occlusion_handling(tmp_path: Path):
    analysis_root = tmp_path / "analysis"
    projects_root = tmp_path / "projects"

    _create_test_video(analysis_root / "trial_a" / "SideCam.mp4", num_frames=30)
    _create_test_video(analysis_root / "trial_a" / "FaceCam.mp4", num_frames=30)

    cfg = {
        "bodyparts": ["nose", "paw"],
        "cameras": ["SideCam", "FaceCam"],
        "reference_camera": "SideCam",
        "annotation": {
            "scorer": "alice",
            "num_frames": 8,
            "backend": "native",
        },
    }

    extract_synchronized_all_cameras(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        frame_selection="uniform",
        num_frames=8,
    )
    sessions = list_annotation_sessions(projects_root, cfg)
    frames = sessions[0]["frames"]
    assert len(frames) == 8

    # Save 8 frames concurrently across threads in scrambled order, with occluded points on odd frames.
    def _save_one(idx_and_fname: tuple[int, str]) -> dict:
        idx, fname = idx_and_fname
        occluded_paw = {"x": None, "y": None} if idx % 2 == 1 else {"x": 50.0 + idx, "y": 60.0 + idx}
        return save_multicam_frame_annotations(
            projects_root=projects_root,
            cfg=cfg,
            session_id="trial_a",
            frame_name=fname,
            annotations_by_camera={
                "SideCam": {
                    "nose": {"x": 10.5 + idx, "y": 20.5 + idx},
                    "paw": occluded_paw,
                },
                "FaceCam": {
                    "nose": {"x": 30.0 + idx, "y": 40.0 + idx},
                    "paw": {"x": 70.0 + idx, "y": 80.0 + idx},
                },
            },
        )

    scrambled = list(reversed(list(enumerate(frames))))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_save_one, scrambled))
    assert len(results) == 8

    # Verify CollectedData_alice.csv structure, sorting, and NaN occlusion values.
    side_proj = next(projects_root.glob("SideCam_DLC-*"))
    side_csv = side_proj / "labeled-data" / "trial_a_SideCam" / "CollectedData_alice.csv"
    df_side = _read_dlc_csv(side_csv)
    assert df_side.columns.nlevels == 3
    assert list(df_side.columns) == [
        ("alice", "nose", "x"),
        ("alice", "nose", "y"),
        ("alice", "paw", "x"),
        ("alice", "paw", "y"),
    ]
    assert list(df_side.index) == [
        ("labeled-data", "trial_a_SideCam", fn) for fn in frames
    ]
    # Odd index 1 has occluded paw -> NaN in CSV and None in API response.
    odd_row = df_side.loc[("labeled-data", "trial_a_SideCam", frames[1])]
    assert math.isnan(float(odd_row[("alice", "paw", "x")]))
    assert math.isnan(float(odd_row[("alice", "paw", "y")]))

    reloaded_odd = get_multicam_frame_annotations(
        projects_root=projects_root,
        cfg=cfg,
        session_id="trial_a",
        frame_name=frames[1],
    )
    assert reloaded_odd["cameras"]["SideCam"]["keypoints"]["nose"] == {"x": 11.5, "y": 21.5}
    assert reloaded_odd["cameras"]["SideCam"]["keypoints"]["paw"] == {"x": None, "y": None}

    # Clearing all keypoints on frames[0] for SideCam removes that unlabeled row cleanly.
    save_multicam_frame_annotations(
        projects_root=projects_root,
        cfg=cfg,
        session_id="trial_a",
        frame_name=frames[0],
        annotations_by_camera={
            "SideCam": {
                "nose": {"x": None, "y": None},
                "paw": {"x": None, "y": None},
            }
        },
    )
    updated_sessions = list_annotation_sessions(projects_root, cfg)
    assert updated_sessions[0]["labeled_frames_by_camera"] == {
        "SideCam": 7,
        "FaceCam": 8,
    }


def test_end_to_end_compatibility_with_lp_builder_single_and_multiview(tmp_path: Path):
    analysis_root = tmp_path / "analysis"
    projects_root = tmp_path / "projects"

    for tname in ("trial_01", "trial_02"):
        _create_test_video(analysis_root / tname / "SideCam.mp4", num_frames=24)
        _create_test_video(analysis_root / tname / "FaceCam.mp4", num_frames=24)
        # MirrorSideCam intentionally relies on virtual fallback to SideCam.mp4.

    cameras = ["SideCam", "FaceCam", "MirrorSideCam"]
    bodyparts = ["nose", "left_paw", "right_paw"]
    cfg = {
        "bodyparts": bodyparts,
        "cameras": cameras,
        "reference_camera": "SideCam",
        "annotation": {
            "scorer": "researcher",
            "num_frames": 8,
            "backend": "native",
        },
    }

    extract_synchronized_all_cameras(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        frame_selection="mixed",
        num_frames=8,
    )

    sessions = list_annotation_sessions(projects_root, cfg)
    assert [s["session_id"] for s in sessions] == ["trial_01", "trial_02"]

    # Label 2 complete frames in trial_01 + 2 frames in trial_02 (one of which has an occluded point in FaceCam).
    # Across both trials: 3 frames have all keypoints across all cameras, and 1 frame has an occluded point in FaceCam.
    t1_frames = sessions[0]["frames"][:2]
    t2_frames = sessions[1]["frames"][:2]

    for f_idx, fname in enumerate(t1_frames):
        save_multicam_frame_annotations(
            projects_root=projects_root,
            cfg=cfg,
            session_id="trial_01",
            frame_name=fname,
            annotations_by_camera={
                cam: {
                    "nose": {"x": 20.0 + f_idx, "y": 30.0 + f_idx},
                    "left_paw": {"x": 40.0 + f_idx, "y": 50.0 + f_idx},
                    "right_paw": {"x": 60.0 + f_idx, "y": 70.0 + f_idx},
                }
                for cam in cameras
            },
        )

    # First frame in trial_02: complete across all cameras (gives 3 complete frames globally).
    save_multicam_frame_annotations(
        projects_root=projects_root,
        cfg=cfg,
        session_id="trial_02",
        frame_name=t2_frames[0],
        annotations_by_camera={
            cam: {
                "nose": {"x": 25.0, "y": 35.0},
                "left_paw": {"x": 45.0, "y": 55.0},
                "right_paw": {"x": 65.0, "y": 75.0},
            }
            for cam in cameras
        },
    )

    # Second frame in trial_02: right_paw is occluded (None -> NaN) in FaceCam, complete in SideCam/MirrorSideCam.
    save_multicam_frame_annotations(
        projects_root=projects_root,
        cfg=cfg,
        session_id="trial_02",
        frame_name=t2_frames[1],
        annotations_by_camera={
            "SideCam": {
                "nose": {"x": 28.0, "y": 38.0},
                "left_paw": {"x": 48.0, "y": 58.0},
                "right_paw": {"x": 68.0, "y": 78.0},
            },
            "FaceCam": {
                "nose": {"x": 28.0, "y": 38.0},
                "left_paw": {"x": 48.0, "y": 58.0},
                "right_paw": {"x": None, "y": None},
            },
            "MirrorSideCam": {
                "nose": {"x": 28.0, "y": 38.0},
                "left_paw": {"x": 48.0, "y": 58.0},
                "right_paw": {"x": 68.0, "y": 78.0},
            },
        },
    )

    tag = "native_e2e"
    trial_dirs = [analysis_root / "trial_01", analysis_root / "trial_02"]

    for cam in cameras:
        dlc_cfg_path = next(projects_root.glob(f"{cam}_DLC-*/config.yaml"))
        lp_out = projects_root / f"LP_{cam}_{tag}"
        written_lp_cfg = build_lp_from_dlc(
            dlc_config=dlc_cfg_path,
            output_lp_dir=lp_out,
            video_dir=trial_dirs,
            max_epochs=10,
            backbone="resnet50",
            image_resize=(256, 256),
            train_prob=0.8,
            multiview_training=False,
            force=True,
        )
        assert written_lp_cfg.is_file()
        lp_df = pd.read_csv(lp_out / f"CollectedData_{cam}.csv", header=[0, 1, 2], index_col=0)
        # All 4 labeled frames (including partially occluded FaceCam row) are preserved for singleview NaNPCA.
        assert len(lp_df) == 4
        lp_cfg_loaded = yaml.safe_load(written_lp_cfg.read_text(encoding="utf-8"))
        assert lp_cfg_loaded["data"]["keypoint_names"] == bodyparts
        assert lp_cfg_loaded["data"]["num_keypoints"] == 3
        for rel_img in lp_df.index:
            assert (lp_out / rel_img).is_file()

    mv_cfg_path = scaffold_multiview_from_single_projects(
        cameras=cameras,
        tag=tag,
        projects_root=projects_root,
        ref_camera="SideCam",
        force=True,
    )
    assert mv_cfg_path.is_file()
    mv_dir = mv_cfg_path.parent
    mv_cfg = yaml.safe_load(mv_cfg_path.read_text(encoding="utf-8"))
    assert mv_cfg["data"]["keypoint_names"] == bodyparts
    assert set(mv_cfg["cameras"].keys()) == set(cameras)

    # Multiview intersects fully-labeled frames across all cameras -> 3 common complete frames.
    for cam in cameras:
        mv_cam_df = pd.read_csv(mv_dir / f"CollectedData_{cam}.csv", header=[0, 1, 2], index_col=0)
        assert len(mv_cam_df) == 3


def test_canonical_dlc_config_and_bidirectional_csv_h5_sync(tmp_path: Path):
    import os
    import time

    analysis_root = tmp_path / "analysis"
    projects_root = tmp_path / "projects"

    _create_test_video(analysis_root / "trial_sync" / "SideCam.mp4", num_frames=20)
    _create_test_video(analysis_root / "trial_sync" / "FaceCam.mp4", num_frames=20)

    cfg = {
        "bodyparts": ["nose", "left_paw", "right_paw"],
        "skeleton": [["nose", "left_paw"], ["nose", "right_paw"]],
        "cameras": ["SideCam", "FaceCam"],
        "reference_camera": "SideCam",
        "annotation": {
            "scorer": "napari_user",
            "num_frames": 4,
            "backend": "native",
        },
    }

    extract_synchronized_all_cameras(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        frame_selection="uniform",
        num_frames=4,
    )

    side_proj = next(projects_root.glob("SideCam_DLC-*"))
    cfg_path = side_proj / "config.yaml"
    raw_cfg_text = cfg_path.read_text(encoding="utf-8")
    assert "!!python/tuple" not in raw_cfg_text

    dlc_cfg = yaml.safe_load(raw_cfg_text)
    for required_key in (
        "pcutoff",
        "colormap",
        "alphavalue",
        "dotsize",
        "skeleton_color",
        "multianimalproject",
        "TrainingFraction",
        "default_net_type",
        "corner2move2",
    ):
        assert required_key in dlc_cfg
    assert dlc_cfg["pcutoff"] == 0.6
    assert dlc_cfg["colormap"] == "rainbow"
    assert dlc_cfg["multianimalproject"] is False

    sessions = list_annotation_sessions(projects_root, cfg)
    frames = sessions[0]["frames"]
    folder = side_proj / "labeled-data" / "trial_sync_SideCam"

    # Web UI save writes both CollectedData_<scorer>.csv and CollectedData_<scorer>.h5.
    save_multicam_frame_annotations(
        projects_root=projects_root,
        cfg=cfg,
        session_id="trial_sync",
        frame_name=frames[0],
        annotations_by_camera={
            "SideCam": {
                "nose": {"x": 12.0, "y": 24.0},
                "left_paw": {"x": 36.0, "y": 48.0},
                "right_paw": {"x": None, "y": None},
            }
        },
    )

    csv_path = folder / "CollectedData_napari_user.csv"
    h5_path = folder / "CollectedData_napari_user.h5"
    assert csv_path.is_file()
    assert h5_path.is_file()

    h5_df = pd.read_hdf(h5_path, key="df_with_missing")
    assert list(h5_df.index) == [("labeled-data", "trial_sync_SideCam", frames[0])]
    assert float(h5_df.loc[("labeled-data", "trial_sync_SideCam", frames[0]), ("napari_user", "nose", "x")]) == 12.0

    # Simulate an external Napari save updating .h5 directly with newer mtime and adding frames[1].
    updated_h5 = h5_df.copy()
    updated_h5.loc[("labeled-data", "trial_sync_SideCam", frames[0]), ("napari_user", "nose", "x")] = 99.5
    updated_h5.loc[("labeled-data", "trial_sync_SideCam", frames[1]), :] = [15.0, 25.0, 35.0, 45.0, 55.0, 65.0]
    updated_h5.to_hdf(h5_path, key="df_with_missing", mode="w")
    future_mtime = time.time() + 10.0
    os.utime(h5_path, (future_mtime, future_mtime))

    # Web UI reader detects newer .h5, syncs .csv forward, and surfaces Napari's edits.
    reloaded = get_multicam_frame_annotations(
        projects_root=projects_root,
        cfg=cfg,
        session_id="trial_sync",
        frame_name=frames[0],
    )
    assert reloaded["cameras"]["SideCam"]["keypoints"]["nose"]["x"] == 99.5
    refreshed_sessions = list_annotation_sessions(projects_root, cfg)
    assert refreshed_sessions[0]["labeled_frames_by_camera"]["SideCam"] == 2
    synced_csv_df = _read_dlc_csv(csv_path)
    assert len(synced_csv_df) == 2
    assert float(synced_csv_df.loc[("labeled-data", "trial_sync_SideCam", frames[0]), ("napari_user", "nose", "x")]) == 99.5

    # Clearing all keypoints removes both .csv and .h5 so deleted annotations never resurrect from .h5.
    for fn in (frames[0], frames[1]):
        save_multicam_frame_annotations(
            projects_root=projects_root,
            cfg=cfg,
            session_id="trial_sync",
            frame_name=fn,
            annotations_by_camera={
                "SideCam": {
                    "nose": {"x": None, "y": None},
                    "left_paw": {"x": None, "y": None},
                    "right_paw": {"x": None, "y": None},
                }
            },
        )
    assert not csv_path.exists()
    assert not h5_path.exists()

