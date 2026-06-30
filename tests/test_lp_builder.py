from pathlib import Path

import pandas as pd
import pytest
import yaml

from behavior_pipeline.pipeline.steps.lp import run_build_lp
from behavior_pipeline.pipeline.lp_builder import (
    build_lp_from_dlc,
    scaffold_multiview_from_single_projects,
)


def test_build_lp_preserves_dlc_frame_folder_paths(tmp_path: Path):
    dlc_project = tmp_path / "FaceCam_dlc-auto_builder-2026-06-12"
    frame_dir = dlc_project / "labeled-data" / "11-14-48_FaceCam"
    frame_dir.mkdir(parents=True)
    for frame_name in ("img00014.png", "img00631.png", "img00900.png"):
        (frame_dir / frame_name).touch()

    dlc_config = dlc_project / "config.yaml"
    dlc_config.write_text(
        yaml.safe_dump(
            {
                "Task": "FaceCam_dlc",
                "scorer": "auto_builder",
                "bodyparts": ["head_bar"],
                "skeleton": [],
            }
        ),
        encoding="utf-8",
    )

    dlc_csv = frame_dir / "CollectedData_auto_builder.csv"
    dlc_csv.write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,auto_builder,auto_builder",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,head_bar,head_bar",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y",
                "labeled-data,11-14-48_FaceCam,img00014.png,1.0,2.0",
                "labeled-data,11-14-48_FaceCam,img00631.png,3.0,4.0",
                "labeled-data,11-14-48_FaceCam,img00900.png,5.0,6.0",
            ]
        ),
        encoding="utf-8",
    )

    lp_dir = tmp_path / "LP_FaceCam_default"

    build_lp_from_dlc(
        dlc_config=dlc_config,
        output_lp_dir=lp_dir,
        video_dir=None,
        max_epochs=1,
        backbone="resnet50",
        image_resize=(256, 256),
        train_prob=0.8,
        multiview_training=True,
    )

    lp_csv = lp_dir / "CollectedData_FaceCam.csv"
    df = pd.read_csv(lp_csv, header=[0, 1, 2], index_col=0)

    for rel_path in df.index:
        assert (lp_dir / rel_path).exists()

    assert (lp_dir / "labeled-data" / "11-14-48_FaceCam" / "img00631.png").exists()

    lp_config = yaml.safe_load((lp_dir / "config.yaml").read_text(encoding="utf-8"))
    assert lp_config["eval"]["predict_vids_after_training"] is False


def test_build_lp_aggregates_multiple_dlc_trial_folders(tmp_path: Path):
    dlc_project = tmp_path / "FaceCam_dlc-auto_builder-2026-06-12"
    dlc_config = dlc_project / "config.yaml"
    dlc_config.parent.mkdir(parents=True)
    dlc_config.write_text(
        yaml.safe_dump(
            {
                "Task": "FaceCam_dlc",
                "scorer": "auto_builder",
                "bodyparts": ["head_bar"],
                "skeleton": [],
            }
        ),
        encoding="utf-8",
    )

    for trial_name, frame_names in {
        "11-14-48_FaceCam": ("img00014.png", "img00631.png"),
        "11-23-05_FaceCam": ("img00020.png", "img00740.png"),
    }.items():
        frame_dir = dlc_project / "labeled-data" / trial_name
        frame_dir.mkdir(parents=True)
        for frame_name in frame_names:
            (frame_dir / frame_name).touch()
        rows = [
            "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,auto_builder,auto_builder",
            "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,head_bar,head_bar",
            "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y",
        ]
        rows.extend(
            f"labeled-data,{trial_name},{frame_name},1.0,2.0"
            for frame_name in frame_names
        )
        (frame_dir / "CollectedData_auto_builder.csv").write_text(
            "\n".join(rows),
            encoding="utf-8",
        )

    lp_dir = tmp_path / "LP_FaceCam_default"

    build_lp_from_dlc(
        dlc_config=dlc_config,
        output_lp_dir=lp_dir,
        video_dir=None,
        max_epochs=1,
        backbone="resnet50",
        image_resize=(256, 256),
        train_prob=0.8,
        multiview_training=True,
    )

    df = pd.read_csv(lp_dir / "CollectedData_FaceCam.csv", header=[0, 1, 2], index_col=0)

    assert len(df) == 4
    assert (lp_dir / "labeled-data" / "11-14-48_FaceCam" / "img00631.png").exists()
    assert (lp_dir / "labeled-data" / "11-23-05_FaceCam" / "img00740.png").exists()
    assert set(Path(idx).parts[1] for idx in df.index) == {
        "11-14-48_FaceCam",
        "11-23-05_FaceCam",
    }


def test_build_lp_keeps_same_camera_video_from_every_trial(tmp_path: Path):
    dlc_project = tmp_path / "FaceCam_dlc-auto_builder-2026-06-12"
    frame_dir = dlc_project / "labeled-data" / "trial_01_FaceCam"
    frame_dir.mkdir(parents=True)
    (frame_dir / "img00001.png").touch()
    (frame_dir / "img00002.png").touch()
    (frame_dir / "img00003.png").touch()
    (dlc_project / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "Task": "FaceCam_dlc",
                "scorer": "auto_builder",
                "bodyparts": ["head_bar"],
                "skeleton": [],
            }
        ),
        encoding="utf-8",
    )
    (frame_dir / "CollectedData_auto_builder.csv").write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,auto_builder,auto_builder",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,head_bar,head_bar",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y",
                "labeled-data,trial_01_FaceCam,img00001.png,1.0,2.0",
                "labeled-data,trial_01_FaceCam,img00002.png,3.0,4.0",
                "labeled-data,trial_01_FaceCam,img00003.png,5.0,6.0",
            ]
        ),
        encoding="utf-8",
    )

    trial_01 = tmp_path / "analysis" / "trial_01"
    trial_02 = tmp_path / "analysis" / "trial_02"
    trial_01.mkdir(parents=True)
    trial_02.mkdir(parents=True)
    (trial_01 / "FaceCam.mp4").write_bytes(b"trial one")
    (trial_02 / "FaceCam.mp4").write_bytes(b"trial two")

    lp_dir = tmp_path / "LP_FaceCam_default"
    videos_dir = lp_dir / "videos"
    videos_dir.mkdir(parents=True)
    (videos_dir / "FaceCam.mp4").write_bytes(b"stale basename-only video")

    build_lp_from_dlc(
        dlc_config=dlc_project / "config.yaml",
        output_lp_dir=lp_dir,
        video_dir=[trial_01, trial_02],
        max_epochs=1,
        backbone="resnet50",
        image_resize=(256, 256),
        train_prob=0.8,
        multiview_training=False,
        force=True,
    )

    assert sorted(path.name for path in videos_dir.glob("*.mp4")) == [
        "trial_01_FaceCam.mp4",
        "trial_02_FaceCam.mp4",
    ]
    assert (videos_dir / "trial_01_FaceCam.mp4").read_bytes() == b"trial one"
    assert (videos_dir / "trial_02_FaceCam.mp4").read_bytes() == b"trial two"
    assert not (videos_dir / "FaceCam.mp4").exists()


def test_build_lp_includes_partially_labeled_frames(tmp_path: Path):
    dlc_project = tmp_path / "FaceCam_dlc-auto_builder-2026-06-12"
    frame_dir = dlc_project / "labeled-data" / "11-14-48_FaceCam"
    frame_dir.mkdir(parents=True)
    for frame_name in ("img00001.png", "img00002.png", "img00003.png"):
        (frame_dir / frame_name).touch()

    dlc_config = dlc_project / "config.yaml"
    dlc_config.write_text(
        yaml.safe_dump(
            {
                "Task": "FaceCam_dlc",
                "scorer": "auto_builder",
                "bodyparts": ["head_bar", "left_paw"],
                "skeleton": [],
            }
        ),
        encoding="utf-8",
    )

    (frame_dir / "CollectedData_auto_builder.csv").write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,auto_builder,auto_builder,auto_builder,auto_builder",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,head_bar,head_bar,left_paw,left_paw",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y,x,y",
                "labeled-data,11-14-48_FaceCam,img00001.png,1.0,2.0,3.0,4.0",
                "labeled-data,11-14-48_FaceCam,img00002.png,5.0,6.0,7.0,8.0",
                "labeled-data,11-14-48_FaceCam,img00003.png,9.0,10.0,,",
            ]
        ),
        encoding="utf-8",
    )

    lp_dir = tmp_path / "LP_FaceCam_default"

    build_lp_from_dlc(
        dlc_config=dlc_config,
        output_lp_dir=lp_dir,
        video_dir=None,
        max_epochs=1,
        backbone="resnet50",
        image_resize=(256, 256),
        train_prob=0.8,
        multiview_training=True,
    )

    df = pd.read_csv(lp_dir / "CollectedData_FaceCam.csv", header=[0, 1, 2], index_col=0)

    # All three frames included — LP's NaNPCA handles partial labels natively
    assert list(df.index) == [
        "labeled-data/11-14-48_FaceCam/img00001.png",
        "labeled-data/11-14-48_FaceCam/img00002.png",
        "labeled-data/11-14-48_FaceCam/img00003.png",
    ]
    assert (lp_dir / "labeled-data" / "11-14-48_FaceCam" / "img00001.png").exists()
    assert (lp_dir / "labeled-data" / "11-14-48_FaceCam" / "img00002.png").exists()
    assert (lp_dir / "labeled-data" / "11-14-48_FaceCam" / "img00003.png").exists()


def test_build_lp_drops_never_labeled_bodyparts_from_single_view_config(tmp_path: Path):
    dlc_project = tmp_path / "FaceCam_dlc-auto_builder-2026-06-12"
    frame_dir = dlc_project / "labeled-data" / "11-14-48_FaceCam"
    frame_dir.mkdir(parents=True)
    for frame_name in ("img00001.png", "img00002.png", "img00003.png"):
        (frame_dir / frame_name).touch()

    dlc_config = dlc_project / "config.yaml"
    dlc_config.write_text(
        yaml.safe_dump(
            {
                "Task": "FaceCam_dlc",
                "scorer": "auto_builder",
                "bodyparts": ["head_bar", "left_paw"],
                "skeleton": [],
            }
        ),
        encoding="utf-8",
    )

    (frame_dir / "CollectedData_auto_builder.csv").write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,auto_builder,auto_builder,auto_builder,auto_builder",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,head_bar,head_bar,left_paw,left_paw",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y,x,y",
                "labeled-data,11-14-48_FaceCam,img00001.png,1.0,2.0,,",
                "labeled-data,11-14-48_FaceCam,img00002.png,3.0,4.0,,",
                "labeled-data,11-14-48_FaceCam,img00003.png,5.0,6.0,,",
            ]
        ),
        encoding="utf-8",
    )

    lp_dir = tmp_path / "LP_FaceCam_default"

    build_lp_from_dlc(
        dlc_config=dlc_config,
        output_lp_dir=lp_dir,
        video_dir=None,
        max_epochs=1,
        backbone="resnet50",
        image_resize=(256, 256),
        train_prob=0.8,
        multiview_training=True,
    )

    lp_config = yaml.safe_load((lp_dir / "config.yaml").read_text(encoding="utf-8"))
    assert lp_config["data"]["keypoint_names"] == ["head_bar"]
    assert lp_config["data"]["num_keypoints"] == 1


def test_run_build_lp_drops_annotation_bodyparts_without_complete_labels(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    analysis_root = tmp_path / "analysis"
    trial_dir = analysis_root / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()

    dlc_project = projects_root / "FaceCam_dlc-auto_builder-2026-06-12"
    frame_dir = dlc_project / "labeled-data" / "trial_01_FaceCam"
    frame_dir.mkdir(parents=True)
    (frame_dir / "img00001.png").touch()
    (frame_dir / "img00002.png").touch()
    (frame_dir / "img00003.png").touch()
    (dlc_project / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "Task": "FaceCam_dlc",
                "scorer": "auto_builder",
                "bodyparts": ["head_bar", "left_paw"],
            }
        ),
        encoding="utf-8",
    )
    (frame_dir / "CollectedData_auto_builder.csv").write_text(
        "\n".join(
            [
                "scorer,Unnamed: 1_level_0,Unnamed: 2_level_0,auto_builder,auto_builder,auto_builder,auto_builder",
                "bodyparts,Unnamed: 1_level_1,Unnamed: 2_level_1,head_bar,head_bar,left_paw,left_paw",
                "coords,Unnamed: 1_level_2,Unnamed: 2_level_2,x,y,x,y",
                "labeled-data,trial_01_FaceCam,img00001.png,1.0,2.0,,",
                "labeled-data,trial_01_FaceCam,img00002.png,3.0,4.0,,",
                "labeled-data,trial_01_FaceCam,img00003.png,5.0,6.0,,",
            ]
        ),
        encoding="utf-8",
    )

    seen = {}

    def fake_build_lp_from_dlc(**kwargs):
        seen["active_bodyparts"] = kwargs["active_bodyparts"]
        return kwargs["output_lp_dir"] / "config.yaml"

    monkeypatch.setattr(
        "behavior_pipeline.pipeline.lp_builder.build_lp_from_dlc",
        fake_build_lp_from_dlc,
    )

    cfg = {
        "annotation": {"bodyparts": ["head_bar", "left_paw"]},
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
        "paths": {"active_analysis_root": "default"},
        "lightning_pose": {"multiview": False},
    }
    paths = {
        "analysis_root": analysis_root,
        "projects_root": projects_root,
        "dlc_projects_root": projects_root,
    }

    assert run_build_lp(cfg, paths, projects_root, ["FaceCam"], "FaceCam", {}, force=False) is True
    assert seen["active_bodyparts"] == ["head_bar"]


def test_scaffold_multiview_combines_single_view_projects(tmp_path: Path):
    projects_root = tmp_path / "projects"
    mv_videos = projects_root / "multiview" / "LP_Multiview_test1_mv" / "videos"
    mv_videos.mkdir(parents=True)
    (mv_videos / "FaceCam.mp4").touch()

    for cam in ("FaceCam", "MirrorSideCam", "SideCam"):
        lp_dir = projects_root / f"LP_{cam}_test1_mv"
        (lp_dir / "labeled-data" / f"trial_01_{cam}").mkdir(parents=True)
        (lp_dir / "labeled-data" / f"trial_01_{cam}" / "img00001.png").touch()
        (lp_dir / "videos").mkdir()
        if cam != "MirrorSideCam":
            (lp_dir / "videos" / f"{cam}.mp4").touch()
        (lp_dir / f"CollectedData_{cam}.csv").write_text(
            "scorer,scorer,scorer\nbodyparts,paw,paw\ncoords,x,y\nlabeled-data/trial_01/img00001.png,1,2\n",
            encoding="utf-8",
        )
        (lp_dir / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "data": {"data_dir": str(lp_dir), "csv_file": f"CollectedData_{cam}.csv"},
                    "model": {"losses_to_use": ["pca_singleview"]},
                    "losses": {"pca_singleview": {"log_weight": 5.0}},
                    "eval": {},
                }
            ),
            encoding="utf-8",
        )

    config_path = scaffold_multiview_from_single_projects(
        cameras=["FaceCam", "MirrorSideCam", "SideCam"],
        tag="test1_mv",
        projects_root=projects_root,
        ref_camera="SideCam",
    )

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mv_dir = projects_root / "multiview" / "LP_Multiview_test1_mv"
    assert config_path == mv_dir / "config.yaml"
    assert cfg["data"]["data_dir"] == str(mv_dir)
    assert cfg["data"]["csv_file"] == [
        "CollectedData_FaceCam.csv",
        "CollectedData_MirrorSideCam.csv",
        "CollectedData_SideCam.csv",
    ]
    assert cfg["data"]["view_names"] == ["default_Face", "default_Mirror", "default_Side"]
    assert cfg["data"]["keypoint_names"] == ["paw"]
    assert cfg["data"]["num_keypoints"] == 1
    assert cfg["data"]["mirrored_column_matches"] == [0]
    assert cfg["model"]["losses_to_use"] == ["pca_multiview", "temporal"]
    assert set(cfg["cameras"]) == {"FaceCam", "MirrorSideCam", "SideCam"}
    assert cfg["cameras"]["SideCam"]["is_reference"] is True
    assert (mv_dir / "CollectedData_FaceCam.csv").exists()
    assert not (mv_dir / "videos" / "FaceCam.mp4").exists()
    assert (mv_dir / "videos" / "default_default_Face.mp4").exists()
    assert (mv_dir / "videos" / "default_default_Mirror.mp4").exists()
    assert (mv_dir / "videos" / "default_default_Side.mp4").exists()


def test_scaffold_multiview_intersects_camera_frame_sets(tmp_path: Path):
    projects_root = tmp_path / "projects"

    for cam, frames in {
        "FaceCam": ("img00001.png", "img00002.png"),
        "SideCam": ("img00001.png",),
    }.items():
        lp_dir = projects_root / f"LP_{cam}_test1_mv"
        frame_dir = lp_dir / "labeled-data" / f"trial_01_{cam}"
        frame_dir.mkdir(parents=True)
        for frame_name in frames:
            (frame_dir / frame_name).touch()
        (lp_dir / "videos").mkdir()
        (lp_dir / "videos" / f"{cam}.mp4").touch()
        rows = [
            "scorer,scorer,scorer,scorer",
            "bodyparts,paw,paw,nose",
            "coords,x,y,x",
        ]
        rows.extend(
            f"labeled-data/trial_01_{cam}/{frame_name},1,2,3"
            for frame_name in frames
        )
        (lp_dir / f"CollectedData_{cam}.csv").write_text("\n".join(rows), encoding="utf-8")
        (lp_dir / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "data": {"data_dir": str(lp_dir), "csv_file": f"CollectedData_{cam}.csv"},
                    "model": {"losses_to_use": ["pca_singleview"]},
                    "losses": {"pca_singleview": {"log_weight": 5.0}},
                    "eval": {},
                }
            ),
            encoding="utf-8",
        )

    config_path = scaffold_multiview_from_single_projects(
        cameras=["FaceCam", "SideCam"],
        tag="test1_mv",
        projects_root=projects_root,
        ref_camera="SideCam",
    )

    mv_dir = config_path.parent
    face_df = pd.read_csv(mv_dir / "CollectedData_FaceCam.csv", header=[0, 1, 2], index_col=0)
    side_df = pd.read_csv(mv_dir / "CollectedData_SideCam.csv", header=[0, 1, 2], index_col=0)

    assert list(face_df.index) == ["labeled-data/trial_01_FaceCam/img00001.png"]
    assert list(side_df.index) == ["labeled-data/trial_01_SideCam/img00001.png"]
    assert (mv_dir / "labeled-data" / "trial_01_FaceCam" / "img00001.png").exists()
    assert not (mv_dir / "labeled-data" / "trial_01_FaceCam" / "img00002.png").exists()


# ─────────────────────────────────────────────────────────────────────────────
# Row 6+7: lp_builder uses get_configured_trial_dirs / respects selected_trials
# ─────────────────────────────────────────────────────────────────────────────

def test_collect_mp4s_respects_selected_trials(tmp_path: Path):
    """_collect_mp4s must only gather MP4s from trials listed in selected_trials."""
    from behavior_pipeline.pipeline.lp_builder import _collect_mp4s

    experiment_dir = tmp_path / "experiment"
    for name in ["trial_1", "trial_2", "trial_3"]:
        td = experiment_dir / name
        td.mkdir(parents=True)
        (td / "FaceCam.mp4").touch()

    cfg = {"paths": {"selected_trials": ["trial_1", "trial_3"]}}
    result = _collect_mp4s(experiment_dir, ["FaceCam"], cfg=cfg)
    parent_names = {p.parent.name for p in result}
    assert parent_names == {"trial_1", "trial_3"}


def test_collect_mp4s_without_cfg_includes_all_trials(tmp_path: Path):
    """Without cfg (or no selected_trials), all trials must be included."""
    from behavior_pipeline.pipeline.lp_builder import _collect_mp4s

    experiment_dir = tmp_path / "experiment"
    for name in ["trial_1", "trial_2"]:
        td = experiment_dir / name
        td.mkdir(parents=True)
        (td / "FaceCam.mp4").touch()

    result = _collect_mp4s(experiment_dir, ["FaceCam"], cfg=None)
    parent_names = {p.parent.name for p in result}
    assert parent_names == {"trial_1", "trial_2"}


def test_collect_lp_csvs_respects_selected_trials(tmp_path: Path):
    """_collect_lp_csvs must only gather CSVs from trials listed in selected_trials."""
    from behavior_pipeline.pipeline.lp_builder import _collect_lp_csvs

    experiment_dir = tmp_path / "experiment"
    for name in ["trial_1", "trial_2", "trial_3"]:
        td = experiment_dir / name
        (td / "FaceCam.mp4").parent.mkdir(parents=True)
        (td / "FaceCam.mp4").touch()
        pose2d = td / "pose-2d"
        pose2d.mkdir(parents=True)
        (pose2d / "FaceCam.csv").write_text("data", encoding="utf-8")

    cfg = {"paths": {"selected_trials": ["trial_2"]}}
    result = _collect_lp_csvs(experiment_dir, cfg=cfg)
    parent_names = {p.parent.parent.name for p in result}
    assert parent_names == {"trial_2"}


def test_collect_lp_csvs_excludes_tag_scoped_subdirs(tmp_path: Path):
    """pose-2d/<tag>/*.csv must NOT be collected — only direct pose-2d/*.csv."""
    from behavior_pipeline.pipeline.lp_builder import _collect_lp_csvs

    experiment_dir = tmp_path / "experiment"
    td = experiment_dir / "trial_1"
    (td / "FaceCam.mp4").parent.mkdir(parents=True)
    (td / "FaceCam.mp4").touch()
    pose2d = td / "pose-2d"
    pose2d.mkdir(parents=True)
    (pose2d / "FaceCam.csv").write_text("good", encoding="utf-8")
    tag_sub = pose2d / "my_tag"
    tag_sub.mkdir()
    (tag_sub / "FaceCam.csv").write_text("bad", encoding="utf-8")

    result = _collect_lp_csvs(experiment_dir, cfg=None)
    assert len(result) == 1
    assert result[0].parent.name == "pose-2d"
