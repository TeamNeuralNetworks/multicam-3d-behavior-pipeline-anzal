from pathlib import Path

import pandas as pd
import yaml

from behavior_pipeline.pipeline.lp_builder import build_lp_from_dlc


def test_build_lp_preserves_dlc_frame_folder_paths(tmp_path: Path):
    dlc_project = tmp_path / "FaceCam_dlc-auto_builder-2026-06-12"
    frame_dir = dlc_project / "labeled-data" / "11-14-48_FaceCam"
    frame_dir.mkdir(parents=True)
    for frame_name in ("img00014.png", "img00631.png"):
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
