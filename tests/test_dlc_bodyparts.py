import sys
import types
from pathlib import Path

import pytest
import yaml

import behavior_pipeline.pipeline as pipeline_pkg
from behavior_pipeline.pipeline import orchestrator
from behavior_pipeline.core import hardware, utils, state, env


def _paths(tmp_path: Path) -> dict:
    trial_dir = tmp_path / "run_20260610_133113"
    trial_dir.mkdir()
    (trial_dir / "SideCam.mp4").touch()

    projects_root = tmp_path / "projects"
    projects_root.mkdir()

    return {
        "analysis_root": trial_dir,
        "labeling_trial_dir": trial_dir,
        "projects_root": projects_root,
        "dlc_projects_root": projects_root,
        "raw_root": tmp_path / "raw",
        "calibration_root": tmp_path / "calibration",
    }


def test_dlc_setup_uses_top_level_bodyparts(monkeypatch, tmp_path: Path):
    paths = _paths(tmp_path)
    extract_calls = []

    def create_new_project(project, experimenter, videos, working_directory, copy_videos):
        project_dir = Path(working_directory) / f"{project}-{experimenter}-2026-06-10"
        project_dir.mkdir()
        config_path = project_dir / "config.yaml"
        config_path.write_text("bodyparts: []\nskeleton: []\n", encoding="utf-8")
        return str(config_path)

    fake_dlc = types.SimpleNamespace(
        create_new_project=create_new_project,
        extract_frames=lambda *args, **kwargs: extract_calls.append((args, kwargs)),
    )
    monkeypatch.setitem(sys.modules, "deeplabcut", fake_dlc)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)

    cfg = {
        "bodyparts": ["head_bar", "left_paw", "right_paw"],
        "annotation": {"num_frames": 250, "scorer": "unknown_scorer"},
        "cameras": ["SideCam"],
        "reference_camera": "SideCam",
    }

    assert orchestrator._dispatch("dlc-setup", cfg, paths, tmp_path) is True

    dlc_cfg_path = next(paths["projects_root"].glob("SideCam*/config.yaml"))
    dlc_cfg = yaml.safe_load(dlc_cfg_path.read_text(encoding="utf-8"))

    assert dlc_cfg["bodyparts"] == ["head_bar", "left_paw", "right_paw"]
    assert dlc_cfg["skeleton"] == [["head_bar", "left_paw"], ["left_paw", "right_paw"]]
    assert extract_calls[0][1]["algo"] == "uniform"


def test_dlc_setup_frame_selection_kmean_maps_to_dlc_kmeans(monkeypatch, tmp_path: Path):
    paths = _paths(tmp_path)
    extract_calls = []

    def create_new_project(project, experimenter, videos, working_directory, copy_videos):
        project_dir = Path(working_directory) / f"{project}-{experimenter}-2026-06-10"
        project_dir.mkdir()
        config_path = project_dir / "config.yaml"
        config_path.write_text("bodyparts: []\nskeleton: []\n", encoding="utf-8")
        return str(config_path)

    fake_dlc = types.SimpleNamespace(
        create_new_project=create_new_project,
        extract_frames=lambda *args, **kwargs: extract_calls.append((args, kwargs)),
    )
    monkeypatch.setitem(sys.modules, "deeplabcut", fake_dlc)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)

    cfg = {
        "bodyparts": ["head_bar", "left_paw", "right_paw"],
        "annotation": {"num_frames": 250, "scorer": "unknown_scorer"},
        "cameras": ["SideCam"],
        "reference_camera": "SideCam",
    }

    assert orchestrator._dispatch("dlc-setup", cfg, paths, tmp_path, frame_selection="kmean") is True

    assert extract_calls[0][1]["algo"] == "kmeans"


def test_extract_dlc_frames_mixed_splits_and_deduplicates(tmp_path: Path):
    project_dir = tmp_path / "SideCam_DLC-unknown_scorer-2026-06-10"
    config_path = project_dir / "config.yaml"
    frame_dir = project_dir / "labeled-data" / "SideCam"
    frame_dir.mkdir(parents=True)
    config_path.write_text("numframes2pick: 4\n", encoding="utf-8")
    calls = []

    def extract_frames(config, mode, algo, userfeedback):
        with config_path.open(encoding="utf-8") as fh:
            numframes = yaml.safe_load(fh)["numframes2pick"]
        calls.append((algo, numframes))
        if algo == "uniform":
            for frame_name in ("img00000.png", "img00010.png"):
                (frame_dir / frame_name).write_text("uniform", encoding="utf-8")
        elif algo == "kmeans":
            for frame_name in ("img00010.png", "img00020.png", "img00030.png"):
                (frame_dir / frame_name).write_text("kmeans", encoding="utf-8")

    fake_dlc = types.SimpleNamespace(extract_frames=extract_frames)

    from behavior_pipeline.pipeline.steps import dlc
    dlc._extract_dlc_frames(
        deeplabcut_module=fake_dlc,
        config_path=config_path,
        num_frames=4,
        frame_selection="mixed",
    )

    assert calls == [("uniform", 2), ("kmeans", 2)]
    assert sorted(path.name for path in frame_dir.glob("img*.png")) == [
        "img00000.png",
        "img00010.png",
        "img00020.png",
        "img00030.png",
    ]
    assert yaml.safe_load(config_path.read_text(encoding="utf-8"))["numframes2pick"] == 4


def test_dlc_label_rejects_empty_bodyparts_before_gui(tmp_path: Path):
    paths = _paths(tmp_path)
    project_dir = paths["projects_root"] / "SideCam_DLC-unknown_scorer-2026-06-10"
    project_dir.mkdir()
    (project_dir / "config.yaml").write_text("bodyparts: []\n", encoding="utf-8")

    cfg = {
        "bodyparts": ["head_bar", "left_paw", "right_paw"],
        "cameras": ["SideCam"],
        "reference_camera": "SideCam",
    }

    with pytest.raises(ValueError, match="has no bodyparts"):
        orchestrator._dispatch("dlc-label", cfg, paths, tmp_path)


def test_dlc_label_launches_trial_folder_with_blocking_napari(monkeypatch, tmp_path: Path):
    paths = _paths(tmp_path)
    project_dir = paths["projects_root"] / "SideCam_DLC-unknown_scorer-2026-06-10"
    frame_dir = project_dir / "labeled-data" / "trial_a_SideCam"
    frame_dir.mkdir(parents=True)
    (frame_dir / "img00001.png").touch()
    stale_dir = project_dir / "labeled-data" / "SideCam"
    stale_dir.mkdir()
    (stale_dir / "img99999.png").touch()
    config_path = project_dir / "config.yaml"
    video_path = paths["analysis_root"] / "trial_a_SideCam.mp4"
    video_path.touch()
    config_path.write_text(
        yaml.safe_dump(
            {
                "bodyparts": ["head_bar", "left_paw", "right_paw"],
                "video_sets": {str(video_path): {"crop": "0, 1, 0, 1"}},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)

    calls = []

    def fake_run(cmd, check, env):
        calls.append({"cmd": cmd, "check": check, "env": env})

    monkeypatch.setattr(orchestrator.subprocess, "run", fake_run)

    cfg = {
        "bodyparts": ["head_bar", "left_paw", "right_paw"],
        "cameras": ["SideCam"],
        "reference_camera": "SideCam",
    }

    assert orchestrator._dispatch("dlc-label", cfg, paths, tmp_path) is True
    assert len(calls) == 1
    script = calls[0]["cmd"][2]
    assert "deeplabcut.label_frames(cfg_path, image_folder='trial_a_SideCam')" in script
    assert "napari.run()" in script
    assert calls[0]["env"]["QT_OPENGL"] == "software"
    assert calls[0]["env"]["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert calls[0]["env"]["MESA_LOADER_DRIVER_OVERRIDE"] == "llvmpipe"
    assert calls[0]["env"]["MPLCONFIGDIR"] == "/tmp/behavior_pipeline_matplotlib"
    restored_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert restored_cfg["video_sets"] == {str(video_path): {"crop": "0, 1, 0, 1"}}
    assert stale_dir.exists()


def test_dlc_setup_syncs_existing_bodypart_mismatch(monkeypatch, tmp_path: Path):
    paths = _paths(tmp_path)
    project_dir = paths["projects_root"] / "SideCam_DLC-unknown_scorer-2026-06-10"
    project_dir.mkdir()
    config_path = project_dir / "config.yaml"
    config_path.write_text(
        "bodyparts:\n- old_point\n",
        encoding="utf-8",
    )
    
    # We do not fail on require_env, we should expect it to pass and the env to be requested
    monkeypatch.setattr(
        orchestrator,
        "_require_env",
        lambda *args, **kwargs: None,
    )
    
    # Mock extract_frames so it doesn't fail
    fake_dlc = types.SimpleNamespace(
        extract_frames=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "deeplabcut", fake_dlc)

    cfg = {
        "bodyparts": ["head_bar", "left_paw", "right_paw"],
        "annotation": {"num_frames": 250, "scorer": "unknown_scorer"},
        "cameras": ["SideCam"],
        "reference_camera": "SideCam",
    }

    # Should succeed
    orchestrator._dispatch("dlc-setup", cfg, paths, tmp_path)
    
    # The config should now be synced
    dlc_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert dlc_cfg["bodyparts"] == ["head_bar", "left_paw", "right_paw"]


def test_build_secondary_uses_registered_dlc_env(monkeypatch, tmp_path: Path):
    paths = _paths(tmp_path)
    calls = []
    monkeypatch.setattr(
        "behavior_pipeline.pipeline.steps.dlc._require_env",
        lambda *args, **kwargs: calls.append(args),
    )

    fake_builder = types.SimpleNamespace(
        auto_build_dlc=lambda **kwargs: calls.append(("auto_build_dlc", kwargs)),
    )
    monkeypatch.setattr(pipeline_pkg, "dlc_builder", fake_builder, raising=False)
    monkeypatch.setitem(sys.modules, "behavior_pipeline.pipeline.dlc_builder", fake_builder)

    cfg = {
        "cameras": ["SideCam", "FaceCam"],
        "reference_camera": "SideCam",
    }

    assert orchestrator._dispatch("build-secondary", cfg, paths, tmp_path) is True
    assert calls[0] == ("deeplabcut", "build-secondary", "DEEPLABCUT")
    assert calls[1][0] == "auto_build_dlc"
    assert calls[1][1]["cfg"] is cfg


def test_dlc_label_heals_canonical_config_uses_single_layer_for_h5_and_includes_outliers(monkeypatch, tmp_path: Path):
    import pandas as pd

    paths = _paths(tmp_path)
    project_dir = paths["projects_root"] / "SideCam_DLC-unknown_scorer-2026-06-10"
    frame_dir = project_dir / "labeled-data" / "trial_a_SideCam"
    frame_dir.mkdir(parents=True)
    (frame_dir / "img00001.png").touch()

    outlier_dir = project_dir / "labeled-data" / "outliers_20261215_100000"
    outlier_dir.mkdir(parents=True)
    (outlier_dir / "img00010.png").touch()

    # Pre-populate CollectedData_unknown_scorer.h5 in trial_a_SideCam so force=True reopens an existing .h5 folder.
    cols = pd.MultiIndex.from_tuples(
        [("unknown_scorer", "head_bar", "x"), ("unknown_scorer", "head_bar", "y")],
        names=["scorer", "bodyparts", "coords"],
    )
    idx = pd.MultiIndex.from_tuples([("labeled-data", "trial_a_SideCam", "img00001.png")])
    pd.DataFrame([[10.0, 20.0]], index=idx, columns=cols).to_hdf(
        frame_dir / "CollectedData_unknown_scorer.h5",
        key="df_with_missing",
        mode="w",
    )

    config_path = project_dir / "config.yaml"
    video_path = paths["analysis_root"] / "trial_a_SideCam.mp4"
    video_path.touch()
    # Intentionally write minimal config lacking pcutoff/colormap/alphavalue.
    config_path.write_text(
        yaml.safe_dump(
            {
                "bodyparts": ["head_bar", "left_paw", "right_paw"],
                "video_sets": {str(video_path): {"crop": "0, 1, 0, 1"}},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    calls = []
    monkeypatch.setattr(orchestrator.subprocess, "run", lambda cmd, check, env: calls.append(cmd[2]))

    cfg = {
        "bodyparts": ["head_bar", "left_paw", "right_paw"],
        "cameras": ["SideCam"],
        "reference_camera": "SideCam",
    }

    assert orchestrator._dispatch("dlc-label", cfg, paths, tmp_path, force=True) is True
    assert len(calls) == 2

    trial_script = next(c for c in calls if "trial_a_SideCam" in c)
    outlier_script = next(c for c in calls if "outliers_20261215_100000" in c)
    # Folder with existing .h5 -> launched via single-layer launch_napari(files=[...])
    assert "launch_napari" in trial_script
    # Unlabeled outliers_* folder without .h5 -> included and launched via deeplabcut.label_frames
    assert "deeplabcut.label_frames(cfg_path, image_folder='outliers_20261215_100000')" in outlier_script

    healed_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert healed_cfg["pcutoff"] == 0.6
    assert healed_cfg["colormap"] == "rainbow"
    assert healed_cfg["alphavalue"] == 0.7
    assert (frame_dir / "CollectedData_unknown_scorer.csv").is_file()


def test_dlc_label_fast_fails_on_immediate_first_folder_startup_crash(monkeypatch, tmp_path: Path):
    import subprocess as stdlib_subprocess

    paths = _paths(tmp_path)
    project_dir = paths["projects_root"] / "SideCam_DLC-unknown_scorer-2026-06-10"
    video_sets = {}
    for trial_name in ("trial_a_SideCam", "trial_b_SideCam"):
        fdir = project_dir / "labeled-data" / trial_name
        fdir.mkdir(parents=True)
        (fdir / "img00001.png").touch()
        vpath = paths["analysis_root"] / f"{trial_name}.mp4"
        vpath.touch()
        video_sets[str(vpath)] = {"crop": "0, 1, 0, 1"}

    (project_dir / "config.yaml").write_text(
        yaml.safe_dump({"bodyparts": ["head_bar"], "video_sets": video_sets}),
        encoding="utf-8",
    )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    attempts = []

    def crashing_napari(cmd, check, env):
        attempts.append(cmd)
        raise stdlib_subprocess.CalledProcessError(-6, cmd)

    monkeypatch.setattr(orchestrator.subprocess, "run", crashing_napari)

    cfg = {
        "bodyparts": ["head_bar"],
        "cameras": ["SideCam"],
        "reference_camera": "SideCam",
    }

    assert orchestrator._dispatch("dlc-label", cfg, paths, tmp_path) is False
    assert len(attempts) == 1


def test_dlc_builder_reuses_existing_secondary_camera_dlc_project(monkeypatch, tmp_path: Path):
    import cv2
    import numpy as np
    import pandas as pd
    from behavior_pipeline.pipeline import dlc_builder

    analysis_root = tmp_path / "analysis"
    trial_dir = analysis_root / "trial_01"
    trial_dir.mkdir(parents=True)
    for cam in ("SideCam", "FaceCam"):
        writer = cv2.VideoWriter(
            str(trial_dir / f"{cam}.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            30.0,
            (64, 48),
        )
        assert writer.isOpened()
        try:
            for idx in range(6):
                writer.write(np.full((48, 64, 3), idx * 20, dtype=np.uint8))
        finally:
            writer.release()

    projects_root = tmp_path / "projects"
    side_proj = projects_root / "SideCam_DLC-alice-2026-12-15"
    face_proj = projects_root / "FaceCam_DLC-alice-2026-12-15"
    side_labeled = side_proj / "labeled-data" / "trial_01_SideCam"
    side_labeled.mkdir(parents=True)
    (face_proj / "labeled-data").mkdir(parents=True)
    cv2.imwrite(
        str(side_labeled / "img00003.png"),
        np.zeros((48, 64, 3), dtype=np.uint8),
    )
    cols = pd.MultiIndex.from_tuples(
        [("alice", "nose", "x"), ("alice", "nose", "y"), ("alice", "paw", "x"), ("alice", "paw", "y")],
        names=["scorer", "bodyparts", "coords"],
    )
    idx = pd.MultiIndex.from_tuples([("labeled-data", "trial_01_SideCam", "img00003.png")])
    pd.DataFrame([[10.0, 20.0, 30.0, 40.0]], index=idx, columns=cols).to_csv(
        side_labeled / "CollectedData_alice.csv"
    )

    (side_proj / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "Task": "SideCam_DLC",
                "scorer": "alice",
                "bodyparts": ["nose", "paw"],
                "skeleton": [["nose", "paw"]],
                "video_sets": {str(trial_dir / "SideCam.mp4"): {"crop": "0, 64, 0, 48"}},
            }
        ),
        encoding="utf-8",
    )
    (face_proj / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "Task": "FaceCam_DLC",
                "scorer": "alice",
                "bodyparts": ["nose", "paw"],
                "video_sets": {},
            }
        ),
        encoding="utf-8",
    )

    created_projects = []
    fake_dlc = types.SimpleNamespace(
        create_new_project=lambda *args, **kwargs: created_projects.append((args, kwargs)),
    )
    monkeypatch.setitem(sys.modules, "deeplabcut", fake_dlc)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._is_deeplabcut_importable", lambda: True)

    pipeline_cfg = {
        "bodyparts": ["nose", "paw"],
        "cameras": ["SideCam", "FaceCam"],
        "reference_camera": "SideCam",
        "annotation": {"backend": "dlc", "scorer": "alice"},
    }
    config_yml = tmp_path / "config.yml"
    config_yml.write_text(yaml.safe_dump(pipeline_cfg), encoding="utf-8")

    dlc_builder.auto_build_dlc(
        analysis_root=analysis_root,
        projects_root=projects_root,
        config_path=config_yml,
        ref_camera="SideCam",
        cfg=pipeline_cfg,
    )

    assert created_projects == []
    assert not list(projects_root.glob("FaceCam_dlc-auto_builder-*"))
    assert (face_proj / "labeled-data" / "trial_01_FaceCam" / "img00003.png").is_file()
    healed_face = yaml.safe_load((face_proj / "config.yaml").read_text(encoding="utf-8"))
    assert healed_face["pcutoff"] == 0.6

