import sys
import types
from pathlib import Path

import pytest
import yaml

import behavior_pipeline.pipeline as pipeline_pkg
from behavior_pipeline.pipeline import orchestrator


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

    def create_new_project(project, experimenter, videos, working_directory, copy_videos):
        project_dir = Path(working_directory) / f"{project}-{experimenter}-2026-06-10"
        project_dir.mkdir()
        config_path = project_dir / "config.yaml"
        config_path.write_text("bodyparts: []\nskeleton: []\n", encoding="utf-8")
        return str(config_path)

    fake_dlc = types.SimpleNamespace(
        create_new_project=create_new_project,
        extract_frames=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "deeplabcut", fake_dlc)
    monkeypatch.setattr(orchestrator, "_require_env", lambda *args, **kwargs: None)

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
    assert dlc_cfg["skeleton"] == [["head_bar", "left_paw"]]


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
        orchestrator,
        "_require_env",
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
