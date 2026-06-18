import sys
import types
from pathlib import Path

import pytest
import yaml

from behavior_pipeline.pipeline.dlc_builder import (
    _complete_labeled_frame_names_from_dir,
    _labeled_frame_names_from_dir,
    _prune_unlabeled_frames,
    _read_dlc_csv,
    _resolve_ref_frame_trial,
    _resolve_secondary_video,
    auto_build_dlc,
)


def test_resolve_secondary_video_uses_mirror_video_when_present(tmp_path: Path):
    (tmp_path / "SideCam.mp4").touch()
    mirror_video = tmp_path / "MirrorSideCam.mp4"
    mirror_video.touch()

    resolved, used_fallback = _resolve_secondary_video(tmp_path, "MirrorSideCam")

    assert resolved == mirror_video
    assert used_fallback is False


def test_resolve_secondary_video_falls_back_to_sidecam_for_mirror(tmp_path: Path):
    side_video = tmp_path / "SideCam.mp4"
    side_video.touch()

    resolved, used_fallback = _resolve_secondary_video(tmp_path, "MirrorSideCam")

    assert resolved == side_video
    assert used_fallback is True


def test_resolve_secondary_video_missing_non_mirror_returns_none(tmp_path: Path):
    (tmp_path / "SideCam.mp4").touch()

    resolved, used_fallback = _resolve_secondary_video(tmp_path, "FaceCam")

    assert resolved is None
    assert used_fallback is False


def test_prune_unlabeled_frames_handles_multiindex_hdf(tmp_path: Path, caplog):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("tables")

    frame_dir = tmp_path / "labeled-data" / "SideCam"
    frame_dir.mkdir(parents=True)
    labeled_image = frame_dir / "img00001.png"
    unlabeled_image = frame_dir / "img00002.png"
    labeled_image.touch()
    unlabeled_image.touch()

    columns = pd.MultiIndex.from_tuples(
        [
            ("scorer", "nose", "x"),
            ("scorer", "nose", "y"),
        ]
    )
    df = pd.DataFrame(
        [[12.0, 34.0], [float("nan"), float("nan")]],
        index=[
            "labeled-data/SideCam/img00001.png",
            "labeled-data/SideCam/img00002.png",
        ],
        columns=columns,
    )
    h5_path = frame_dir / "CollectedData_scorer.h5"
    df.to_hdf(h5_path, key="df_with_missing", format="fixed", mode="w")

    _prune_unlabeled_frames(frame_dir)

    cleaned = pd.read_hdf(h5_path)
    assert list(cleaned.index) == ["labeled-data/SideCam/img00001.png"]
    assert labeled_image.exists()
    assert not unlabeled_image.exists()
    assert "Failed to prune unlabeled frames" not in caplog.text


def test_prune_unlabeled_frames_recovers_corrupt_hdf_from_csv(tmp_path: Path, caplog):
    pd = pytest.importorskip("pandas")
    tables = pytest.importorskip("tables")

    frame_dir = tmp_path / "labeled-data" / "SideCam"
    frame_dir.mkdir(parents=True)
    labeled_image = frame_dir / "img00001.png"
    unlabeled_image = frame_dir / "img00002.png"
    labeled_image.touch()
    unlabeled_image.touch()

    columns = pd.MultiIndex.from_tuples(
        [
            ("scorer", "nose", "x"),
            ("scorer", "nose", "y"),
        ]
    )
    df = pd.DataFrame(
        [[12.0, 34.0], [float("nan"), float("nan")]],
        index=[
            "labeled-data/SideCam/img00001.png",
            "labeled-data/SideCam/img00002.png",
        ],
        columns=columns,
    )
    csv_path = frame_dir / "CollectedData_scorer.csv"
    h5_path = frame_dir / "CollectedData_scorer.h5"
    df.to_csv(csv_path)

    with tables.open_file(h5_path, mode="w") as h5_file:
        h5_file.create_group("/", "df_with_missing")

    _prune_unlabeled_frames(frame_dir)

    cleaned = pd.read_hdf(h5_path)
    assert list(cleaned.index) == ["labeled-data/SideCam/img00001.png"]
    assert labeled_image.exists()
    assert not unlabeled_image.exists()
    assert "recovering from CSV" in caplog.text
    assert "Failed to prune unlabeled frames" not in caplog.text


def test_read_dlc_csv_handles_split_labeled_data_index(tmp_path: Path):
    csv_path = tmp_path / "CollectedData_scorer.csv"
    csv_path.write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,scorer,scorer",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,nose,nose",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y",
                "labeled-data,SideCam,img00014.png,1.0,2.0",
                "labeled-data,SideCam,img00020.png,3.0,4.0",
            ]
        ),
        encoding="utf-8",
    )

    df = _read_dlc_csv(csv_path)

    assert [idx[-1] for idx in df.index] == ["img00014.png", "img00020.png"]
    assert _labeled_frame_names_from_dir(tmp_path) == ["img00014.png", "img00020.png"]


def test_labeled_frame_names_fall_back_from_malformed_hdf_to_csv(tmp_path: Path, caplog):
    pd = pytest.importorskip("pandas")

    csv_path = tmp_path / "CollectedData_scorer.csv"
    h5_path = tmp_path / "CollectedData_scorer.h5"
    csv_path.write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,scorer,scorer",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,nose,nose",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y",
                "labeled-data,SideCam,img00014.png,1.0,2.0",
                "labeled-data,SideCam,img00020.png,3.0,4.0",
            ]
        ),
        encoding="utf-8",
    )
    malformed = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    malformed.to_hdf(h5_path, key="df_with_missing", format="fixed", mode="w")

    assert _labeled_frame_names_from_dir(tmp_path) == ["img00014.png", "img00020.png"]

    _prune_unlabeled_frames(tmp_path)

    repaired = pd.read_hdf(h5_path)
    assert [idx[-1] for idx in repaired.index] == ["img00014.png", "img00020.png"]
    assert "HDF5 label index" in caplog.text


def test_complete_labeled_frame_names_drop_globally_unlabeled_bodyparts(tmp_path: Path):
    csv_path = tmp_path / "CollectedData_scorer.csv"
    csv_path.write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,scorer,scorer,scorer,scorer",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,nose,nose,tail,tail",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y,x,y",
                "labeled-data,SideCam,img00001.png,1.0,2.0,,",
                "labeled-data,SideCam,img00002.png,3.0,4.0,,",
                "labeled-data,SideCam,img00003.png,5.0,6.0,,",
            ]
        ),
        encoding="utf-8",
    )

    assert _complete_labeled_frame_names_from_dir(tmp_path) == [
        "img00001.png",
        "img00002.png",
        "img00003.png",
    ]


def test_complete_labeled_frame_names_intersect_active_bodyparts(tmp_path: Path):
    csv_path = tmp_path / "CollectedData_scorer.csv"
    csv_path.write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,scorer,scorer,scorer,scorer",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,nose,nose,paw,paw",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y,x,y",
                "labeled-data,SideCam,img00001.png,1.0,2.0,7.0,8.0",
                "labeled-data,SideCam,img00002.png,3.0,4.0,9.0,10.0",
                "labeled-data,SideCam,img00003.png,5.0,6.0,,",
            ]
        ),
        encoding="utf-8",
    )

    assert _complete_labeled_frame_names_from_dir(tmp_path) == [
        "img00001.png",
        "img00002.png",
    ]


def test_prune_unlabeled_frames_skips_when_no_labeled_rows(tmp_path: Path, caplog):
    frame_dir = tmp_path / "labeled-data" / "SideCam"
    frame_dir.mkdir(parents=True)
    image_path = frame_dir / "img00001.png"
    image_path.touch()

    (frame_dir / "CollectedData_scorer.csv").write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,scorer,scorer",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,nose,nose",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y",
                "labeled-data,SideCam,img00001.png,,",
                "labeled-data,SideCam,img00002.png,,",
            ]
        ),
        encoding="utf-8",
    )

    _prune_unlabeled_frames(frame_dir)

    assert image_path.exists()
    assert "contains no labeled frame rows" in caplog.text


def test_resolve_ref_frame_trial_uses_single_trial_for_generic_folder(tmp_path: Path):
    trial_dir = tmp_path / "run_20260612_112621" / "11-14-48"
    frame_dir = tmp_path / "projects" / "SideCam_DLC" / "labeled-data" / "SideCam"
    frame_dir.mkdir(parents=True)

    resolved = _resolve_ref_frame_trial(
        ref_frame_dir=frame_dir,
        all_trial_dirs=[trial_dir],
        fallback_trial_dir=trial_dir,
    )

    assert resolved == trial_dir


def test_resolve_ref_frame_trial_uses_config_video_trial_for_generic_folder(tmp_path: Path):
    trial_a = tmp_path / "run" / "11-14-48"
    trial_b = tmp_path / "run" / "11-15-00"
    frame_dir = tmp_path / "projects" / "SideCam_DLC" / "labeled-data" / "SideCam"
    frame_dir.mkdir(parents=True)

    resolved = _resolve_ref_frame_trial(
        ref_frame_dir=frame_dir,
        all_trial_dirs=[trial_a, trial_b],
        fallback_trial_dir=trial_a,
    )

    assert resolved == trial_a


def test_resolve_ref_frame_trial_rejects_unknown_generic_folder(tmp_path: Path):
    trial_a = tmp_path / "run" / "11-14-48"
    trial_b = tmp_path / "run" / "11-15-00"
    stale_trial = tmp_path / "projects" / "SideCam_DLC" / "videos"
    frame_dir = tmp_path / "projects" / "SideCam_DLC" / "labeled-data" / "SideCam"
    frame_dir.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="Could not map"):
        _resolve_ref_frame_trial(
            ref_frame_dir=frame_dir,
            all_trial_dirs=[trial_a, trial_b],
            fallback_trial_dir=stale_trial,
        )


def test_auto_build_dlc_raises_when_no_secondary_projects_built(monkeypatch, tmp_path: Path):
    trial_dir = tmp_path / "run_20260612_112621" / "11-14-48"
    trial_dir.mkdir(parents=True)
    side_video = trial_dir / "SideCam.mp4"
    side_video.touch()

    projects_root = tmp_path / "projects"
    ref_project = projects_root / "SideCam_DLC-scorer-2026-06-12"
    frame_dir = ref_project / "labeled-data" / "SideCam"
    frame_dir.mkdir(parents=True)
    (frame_dir / "img00001.png").touch()

    ref_config = ref_project / "config.yaml"
    ref_config.write_text(
        yaml.safe_dump(
            {
                "bodyparts": ["nose"],
                "skeleton": [],
                "video_sets": {str(side_video): {"crop": "0, 1, 0, 1"}},
            }
        ),
        encoding="utf-8",
    )

    pipeline_config = tmp_path / "config.yml"
    pipeline_config.write_text(
        yaml.safe_dump(
            {
                "cameras": ["SideCam", "FaceCam"],
                "reference_camera": "SideCam",
                "paths": {},
                "annotation": {},
            }
        ),
        encoding="utf-8",
    )

    fake_dlc = types.SimpleNamespace(create_new_project=lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "deeplabcut", fake_dlc)

    with pytest.raises(RuntimeError, match="did not create or update any secondary"):
        auto_build_dlc(
            analysis_root=tmp_path / "run_20260612_112621",
            projects_root=projects_root,
            config_path=pipeline_config,
            ref_camera="SideCam",
        )
