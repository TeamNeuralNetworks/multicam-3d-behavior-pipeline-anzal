from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from behavior_pipeline.pipeline import orchestrator
from behavior_pipeline.pipeline.native_extractor import (
    extract_synchronized_all_cameras,
    scaffold_and_extract_reference,
    scaffold_and_extract_secondary,
    select_frame_indices,
)


def _write_synthetic_mp4(
    video_path: Path,
    num_frames: int = 30,
    width: int = 128,
    height: int = 96,
    phase_offset: int = 0,
) -> Path:
    """Create a deterministic synthetic MP4 with three distinct visual regimes."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open OpenCV VideoWriter for {video_path}")

    third = max(1, num_frames // 3)
    try:
        for idx in range(num_frames):
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            if idx < third:
                # Regime A: bright block in top-left quadrant.
                x0 = 4 + ((idx + phase_offset) % 10)
                canvas[6:38, x0 : x0 + 32] = 240
            elif idx < 2 * third:
                # Regime B: bright circle near center.
                cx = width // 2 + ((idx + phase_offset) % 7) - 3
                cy = height // 2
                cv2.circle(canvas, (cx, cy), 18, (220, 220, 220), -1)
            else:
                # Regime C: horizontal bright band across bottom third.
                y0 = height - 28 + ((idx + phase_offset) % 5)
                canvas[y0 : y0 + 18, 12 : width - 12] = 250
            writer.write(canvas)
    finally:
        writer.release()

    return video_path


def test_select_frame_indices_uniform_and_exclude(tmp_path: Path):
    video = _write_synthetic_mp4(tmp_path / "SideCam.mp4", num_frames=30)

    initial = select_frame_indices(video, count=6, mode="uniform")
    assert len(initial) == 6
    assert initial == sorted(set(initial))
    assert initial[0] == 0
    assert initial[-1] == 29

    appended = select_frame_indices(
        video,
        count=4,
        mode="uniform",
        exclude_indices=set(initial),
    )
    assert len(appended) == 4
    assert appended == sorted(set(appended))
    assert set(appended).isdisjoint(set(initial))


def test_select_frame_indices_kmeans_diversity_and_validation(tmp_path: Path):
    video = _write_synthetic_mp4(tmp_path / "SideCam.mp4", num_frames=30)

    selected = select_frame_indices(video, count=3, mode="kmean")
    assert len(selected) == 3
    assert selected == sorted(set(selected))
    # Each visual regime (0..9, 10..19, 20..29) should contribute one representative frame.
    assert any(0 <= idx < 10 for idx in selected)
    assert any(10 <= idx < 20 for idx in selected)
    assert any(20 <= idx < 30 for idx in selected)

    with pytest.raises(ValueError, match="at least 2 frames"):
        select_frame_indices(video, count=1, mode="kmean")

    with pytest.raises(ValueError, match="at least 2 frames"):
        select_frame_indices(video, count=1, mode="kmeans")

    with pytest.raises(ValueError, match="Invalid frame selection mode"):
        select_frame_indices(video, count=3, mode="invalid_mode")


def test_select_frame_indices_mixed_non_overlapping(tmp_path: Path):
    video = _write_synthetic_mp4(tmp_path / "SideCam.mp4", num_frames=40)

    mixed_odd = select_frame_indices(video, count=7, mode="mixed")
    assert len(mixed_odd) == 7
    assert mixed_odd == sorted(set(mixed_odd))
    assert all(0 <= idx < 40 for idx in mixed_odd)

    mixed_two = select_frame_indices(video, count=2, mode="mixed")
    assert len(mixed_two) == 2
    assert len(set(mixed_two)) == 2


def test_scaffold_and_extract_reference_and_add_frames(tmp_path: Path):
    analysis_root = tmp_path / "analysis"
    projects_root = tmp_path / "projects"

    for idx, tname in enumerate(("trial_01", "trial_02")):
        _write_synthetic_mp4(
            analysis_root / tname / "SideCam.mp4",
            num_frames=30,
            phase_offset=idx * 3,
        )

    # Also add a preflight-failed trial to confirm configured trial filtering excludes it.
    failed_trial = analysis_root / "trial_bad"
    _write_synthetic_mp4(failed_trial / "SideCam.mp4", num_frames=30)
    (failed_trial / ".preflight_failed").write_text("drift exceeded tolerance", encoding="utf-8")

    cfg = {
        "bodyparts": ["nose", "left_paw", "right_paw"],
        "cameras": ["SideCam", "FaceCam"],
        "reference_camera": "SideCam",
        "annotation": {
            "scorer": "lab_scorer",
            "num_frames": 8,
            "backend": "native",
        },
    }

    summary = scaffold_and_extract_reference(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        frame_selection="mixed",
    )

    assert summary["trials_processed"] == 2
    assert summary["frames_per_video"] == 4
    assert summary["total_extracted"] == 8

    dlc_cfg_path = Path(summary["config_path"])
    assert dlc_cfg_path.is_file()
    dlc_cfg = yaml.safe_load(dlc_cfg_path.read_text(encoding="utf-8"))
    assert dlc_cfg["Task"] == "SideCam_DLC"
    assert dlc_cfg["scorer"] == "lab_scorer"
    assert dlc_cfg["multianimalproject"] is False
    assert dlc_cfg["bodyparts"] == ["nose", "left_paw", "right_paw"]
    assert dlc_cfg["skeleton"] == [["nose", "left_paw"], ["left_paw", "right_paw"]]
    assert dlc_cfg["numframes2pick"] == 4
    assert dlc_cfg["dotsize"] == 8

    t1_dir = dlc_cfg_path.parent / "labeled-data" / "trial_01_SideCam"
    t2_dir = dlc_cfg_path.parent / "labeled-data" / "trial_02_SideCam"
    initial_t1 = sorted(p.name for p in t1_dir.glob("img*.png"))
    initial_t2 = sorted(p.name for p in t2_dir.glob("img*.png"))
    assert len(initial_t1) == 4
    assert len(initial_t2) == 4
    assert not (dlc_cfg_path.parent / "labeled-data" / "trial_bad_SideCam").exists()

    # Append 3 new non-overlapping k-means frames per trial via add_frames.
    append_summary = scaffold_and_extract_reference(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        frame_selection="kmean",
        add_frames=3,
    )
    assert append_summary["total_extracted"] == 6

    after_t1 = sorted(p.name for p in t1_dir.glob("img*.png"))
    after_t2 = sorted(p.name for p in t2_dir.glob("img*.png"))
    assert len(after_t1) == 7
    assert len(after_t2) == 7
    assert set(initial_t1).issubset(set(after_t1))
    assert set(initial_t2).issubset(set(after_t2))


def test_scaffold_and_extract_secondary_syncs_outliers_csv_and_virtual_cameras(tmp_path: Path):
    analysis_root = tmp_path / "analysis"
    projects_root = tmp_path / "projects"

    trial_dir = analysis_root / "session_a"
    _write_synthetic_mp4(trial_dir / "SideCam.mp4", num_frames=30, phase_offset=0)
    _write_synthetic_mp4(trial_dir / "FaceCam.mp4", num_frames=30, phase_offset=5)
    # Note: MirrorSideCam falls back to SideCam.mp4 (legacy), and TopVirtualCam falls back to FaceCam.mp4.

    cfg = {
        "bodyparts": ["nose", "paw"],
        "cameras": ["SideCam", "FaceCam", "MirrorSideCam", "TopVirtualCam"],
        "reference_camera": "SideCam",
        "virtual_cameras": {
            "TopVirtualCam": {
                "source_camera": "FaceCam",
                "crop": [0, 0, 64, 96],
                "flip_horizontal": True,
            }
        },
        "annotation": {
            "scorer": "annotator_a",
            "num_frames": 4,
            "backend": "native",
        },
    }

    ref_res = scaffold_and_extract_reference(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        frame_selection="uniform",
    )
    ref_proj = Path(ref_res["project_dir"])
    ref_trial_frames = sorted(
        p.name for p in (ref_proj / "labeled-data" / "session_a_SideCam").glob("img*.png")
    )
    assert len(ref_trial_frames) == 4

    # Deposit an outlier folder containing both a PNG and a CSV-referenced frame index.
    outlier_dir = ref_proj / "labeled-data" / "outliers_20260612_120000"
    outlier_dir.mkdir(parents=True, exist_ok=True)
    dummy_img = np.zeros((96, 128, 3), dtype=np.uint8)
    cv2.imwrite(str(outlier_dir / "img00011.png"), dummy_img)

    columns = pd.MultiIndex.from_tuples(
        [("annotator_a", "nose", "x"), ("annotator_a", "nose", "y")],
        names=["scorer", "bodyparts", "coords"],
    )
    index = pd.MultiIndex.from_tuples(
        [("labeled-data", "outliers_20260612_120000", "img00023.png")]
    )
    pd.DataFrame([[25.0, 35.0]], index=index, columns=columns).to_csv(
        outlier_dir / "CollectedData_annotator_a.csv"
    )

    sec_res = scaffold_and_extract_secondary(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
    )
    assert set(sec_res["secondary_cameras"]) == {"FaceCam", "MirrorSideCam", "TopVirtualCam"}

    for sec_cam in ("FaceCam", "MirrorSideCam", "TopVirtualCam"):
        sec_proj = Path(sec_res["projects"][sec_cam]["project_dir"])
        sec_trial_dir = sec_proj / "labeled-data" / f"session_a_{sec_cam}"
        assert sorted(p.name for p in sec_trial_dir.glob("img*.png")) == ref_trial_frames

        sec_outlier_dir = sec_proj / "labeled-data" / "outliers_20260612_120000"
        assert sorted(p.name for p in sec_outlier_dir.glob("img*.png")) == [
            "img00011.png",
            "img00023.png",
        ]


def test_extract_synchronized_all_cameras_and_dlc_step_fallback(
    monkeypatch,
    tmp_path: Path,
):
    analysis_root = tmp_path / "analysis"
    projects_root = tmp_path / "projects"

    for tname in ("trial_x", "trial_y"):
        _write_synthetic_mp4(analysis_root / tname / "SideCam.mp4", num_frames=24)
        _write_synthetic_mp4(analysis_root / tname / "FaceCam.mp4", num_frames=24, phase_offset=4)

    # Simulate an external lab machine with NO deeplabcut module and NO ~/.behavior_pipeline_envs.json.
    monkeypatch.setitem(sys.modules, "deeplabcut", None)
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "empty_home"))

    cfg = {
        "bodyparts": ["snout", "digit_1"],
        "cameras": ["SideCam", "FaceCam"],
        "reference_camera": "SideCam",
        "annotation": {
            "scorer": "external_lab",
            "num_frames": 6,
        },
    }
    paths = {
        "analysis_root": analysis_root,
        "projects_root": projects_root,
        "dlc_projects_root": projects_root,
        "raw_root": tmp_path / "raw",
        "calibration_root": tmp_path / "calibration",
    }

    assert orchestrator._dispatch("dlc-setup", cfg, paths, tmp_path, frame_selection="kmean") is True
    assert orchestrator._dispatch("build-secondary", cfg, paths, tmp_path) is True

    side_cfg = next(projects_root.glob("SideCam_DLC-*/config.yaml"))
    face_cfg = next(projects_root.glob("FaceCam_DLC-*/config.yaml"))
    for tname in ("trial_x", "trial_y"):
        side_frames = sorted(
            p.name for p in (side_cfg.parent / "labeled-data" / f"{tname}_SideCam").glob("img*.png")
        )
        face_frames = sorted(
            p.name for p in (face_cfg.parent / "labeled-data" / f"{tname}_FaceCam").glob("img*.png")
        )
        assert len(side_frames) == 3
        assert side_frames == face_frames

    # Verify one-call extract_synchronized_all_cameras with force=True.
    projects_root_all = tmp_path / "projects_onecall"
    combined = extract_synchronized_all_cameras(
        analysis_root=analysis_root,
        projects_root=projects_root_all,
        cfg=cfg,
        frame_selection="mixed",
        num_frames=8,
    )
    assert combined["reference_camera"] == "SideCam"
    assert combined["secondary_cameras"] == ["FaceCam"]
    assert combined["total_reference_extracted"] == 8
    assert combined["total_secondary_extracted"] == 8
