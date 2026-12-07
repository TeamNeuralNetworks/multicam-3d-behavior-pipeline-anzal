import pytest
import shutil
import subprocess
import types
from pathlib import Path
from unittest.mock import patch, MagicMock

import behavior_pipeline.pipeline as pipeline_pkg
from behavior_pipeline.pipeline import orchestrator
from behavior_pipeline.core import hardware, utils, state, env


def test_gpu_squeeze_prompt_triggers_and_adjusts_batch_size(monkeypatch, tmp_path):
    """Verifies that _dispatch('train') queries user to halve batch size for small GPUs."""
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    
    # Mock paths
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    face_lp = projects_root / "LP_FaceCam_default"
    face_lp.mkdir()
    (face_lp / "config.yaml").write_text("model:\n  model_type: heatmap\n", encoding="utf-8")
    
    cfg = {"cameras": ["FaceCam"], "paths": {"projects_root": str(projects_root), "active_analysis_root": "default"}}
    paths = {
        "analysis_root": tmp_path, 
        "projects_root": projects_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path
    }
    
    # Simulate a 4000 MiB GPU
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 4000, 4000))
    
    # Mock input to say 'y'
    import builtins
    monkeypatch.setattr(builtins, "input", lambda _: "y")
    import sys
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    
    # Mock subprocess.Popen to capture the command
    mock_popen = MagicMock()
    # Popen needs to return an object with a poll() method
    mock_proc = MagicMock()
    mock_proc.poll.return_value = 0  # Finished immediately
    mock_proc.wait.return_value = 0
    mock_proc.returncode = 0
    mock_popen.return_value = mock_proc
    monkeypatch.setattr(subprocess, "Popen", mock_popen)
    
    # Run dispatch
    orchestrator._dispatch("train", cfg, paths, tmp_path)
    
    # Check that Popen was called
    assert mock_popen.called
    
    # The command should contain 'training.train_batch_size=' override because we halved it
    cmd_args = mock_popen.call_args[0][0]
    cmd_str = " ".join(cmd_args)
    assert "training.train_batch_size=" in cmd_str


def test_predict_pristine_config_override(monkeypatch, tmp_path):
    """Verifies predict uses Hydra overrides instead of patching config.yaml on disk."""
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 4000, 4000))
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    
    outputs_base = tmp_path / "outputs"
    outputs_base.mkdir()
    
    model_0 = outputs_base / "default" / "single" / "model_0" / "FaceCam"
    model_0.mkdir(parents=True)
    (model_0 / "config.yaml").write_text("data:\n  keypoint_names: [a, b]\n", encoding="utf-8")
    (model_0 / "train_status.json").write_text('{"status": "COMPLETED", "progress": {"completed": 750, "total": 750}}', encoding="utf-8")
    (model_0 / "fake.ckpt").touch()
    
    # Create a dummy trial dir to process
    trial_dir = tmp_path / "trial_01"
    trial_dir.mkdir(exist_ok=True)
    (trial_dir / "FaceCam.mp4").touch()
    from behavior_pipeline.utils import path_utils
    monkeypatch.setattr(path_utils, "get_trial_dirs", lambda *args: [trial_dir])
    
    cfg = {"cameras": ["FaceCam"], "paths": {"projects_root": str(projects_root), "active_analysis_root": "default"}}
    paths = {
        "analysis_root": tmp_path, 
        "projects_root": projects_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
        "predict_trial_dirs": [trial_dir]
    }
    
    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass

    from behavior_pipeline.core.provenance import input_identity
    from tests.pose_fixtures import write_prediction

    monkeypatch.setattr("behavior_pipeline.pipeline.batch_convert.probe_frames_fast", lambda video: 2)
    popen_calls = []

    def fake_popen(cmd, env, stdout, stderr):
        popen_calls.append(cmd)
        out_idx = cmd.index("--output_dirs")
        end_idx = cmd.index("--skip_viz") if "--skip_viz" in cmd else len(cmd)
        video_paths = [Path(p) for p in cmd[4:out_idx]]
        out_paths = [Path(p) for p in cmd[out_idx + 1 : end_idx]]
        for vp, od in zip(video_paths, out_paths):
            od.mkdir(parents=True, exist_ok=True)
            write_prediction(od / f"{vp.stem}.csv")
            import json
            (od / "prediction_inputs.json").write_text(json.dumps({"inputs": [input_identity(vp)]}))
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    
    orchestrator._dispatch("predict", cfg, paths, tmp_path)
    
    # Ensure prediction uses the internal explicit-output launcher without patching config.yaml.
    assert popen_calls
    cmd_args = popen_calls[0]
    cmd_str = " ".join(cmd_args)
    assert "behavior_pipeline.pipeline.lp_predict_video" in cmd_str
    assert "--output_dirs" in cmd_args
    assert "data.csv_file=" not in cmd_str


def test_dlc_label_warns_empty_png(monkeypatch, tmp_path, caplog):
    """Verifies dlc-label warns if no labeled-data images exist."""
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    projects_root = tmp_path / "projects"
    dlc_proj = projects_root / "SideCam_DLC-scorer-2026-06-10"
    dlc_proj.mkdir(parents=True)
    (dlc_proj / "config.yaml").write_text("bodyparts:\n  - head_bar\n", encoding="utf-8")
    
    # We intentionally do not create PNGs inside labeled-data
    (dlc_proj / "labeled-data").mkdir()
    
    cfg = {"cameras": ["SideCam"], "reference_camera": "SideCam"}
    paths = {
        "analysis_root": tmp_path, 
        "projects_root": projects_root, 
        "dlc_projects_root": projects_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }
    
    # Avoid actual GUI launch
    fake_dlc = types.SimpleNamespace(label_frames=MagicMock())
    import sys
    monkeypatch.setitem(sys.modules, "deeplabcut", fake_dlc)
    monkeypatch.setitem(sys.modules, "deeplabcut.gui", MagicMock())
    monkeypatch.setitem(sys.modules, "deeplabcut.gui.widgets", MagicMock())
    monkeypatch.setitem(sys.modules, "napari", MagicMock())
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    
    orchestrator._dispatch("dlc-label", cfg, paths, tmp_path)
    
    # Should log a warning
    assert "No extracted PNG frames found" in caplog.text


def test_triangulate_validates_toml_syntax(monkeypatch, tmp_path):
    """Verifies triangulate catches malformed TOML files."""
    pytest.importorskip("toml")
    calib_root = tmp_path / "calibration"
    calib_root.mkdir()
    (calib_root / "config.toml").write_text('[pipeline]\n', encoding="utf-8")
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args: None)
    
    # Write a purposely broken TOML
    bad_toml = calib_root / "calibration.toml"
    bad_toml.write_text("this is [ not valid toml = = ", encoding="utf-8")
    
    cfg = {"cameras": ["SideCam"]}
    paths = {
        "analysis_root": tmp_path,
        "projects_root": tmp_path / "projects",
        "raw_root": tmp_path,
        "calibration_root": calib_root,
    }
    
    # dispatch should fail with a ValueError due to TOML syntax error
    with pytest.raises(ValueError, match="Syntax error in TOML"):
        orchestrator._dispatch("triangulate", cfg, paths, tmp_path)
import pytest
from pathlib import Path
from behavior_pipeline.utils.path_utils import robust_resolve

def test_robust_resolve_absolute(tmp_path):
    abs_path = tmp_path / "foo"
    assert robust_resolve(str(abs_path)) == abs_path

def test_robust_resolve_cwd_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bar").mkdir()
    assert robust_resolve("bar") == tmp_path / "bar"

def test_robust_resolve_config_relative(tmp_path):
    config_dir = tmp_path / "cfg"
    config_dir.mkdir()
    (config_dir / "models").mkdir()
    # It should prioritize config_dir
    assert robust_resolve("models", config_dir) == config_dir / "models"

def test_robust_resolve_fuzzy_already_inside(tmp_path, monkeypatch):
    target = tmp_path / "analysis"
    target.mkdir()
    trial = target / "trial_01"
    trial.mkdir()
    monkeypatch.chdir(trial)
    
    # User asks for "analysis", but they are currently inside it!
    assert robust_resolve("analysis") == target

def test_robust_resolve_fuzzy_parent(tmp_path, monkeypatch):
    target = tmp_path / "models"
    target.mkdir()
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    trial = analysis / "trial_01"
    trial.mkdir()
    monkeypatch.chdir(trial)
    
    # User asks for "models", which is in tmp_path (2 levels up)
    assert robust_resolve("models") == target
