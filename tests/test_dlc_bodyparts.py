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
