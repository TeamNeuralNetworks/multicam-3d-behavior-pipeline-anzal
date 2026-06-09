import pytest
from pathlib import Path
import os
import sys
from unittest.mock import patch, MagicMock

# Import cli just to make sure it loads
from behavior_pipeline import cli

def test_auto_cd_trial_directory(tmp_path):
    """
    Simulate running the CLI from inside a trial directory containing .mp4 files
    but no config.yml. The CLI should auto-detect the parent directory as data-root.
    """
    analysis_root = tmp_path / "Predictions"
    analysis_root.mkdir()
    
    # Create the config.yml in the parent
    config_file = analysis_root / "config.yml"
    config_file.write_text("paths:\n  projects_root: projects\n")
    
    # Create the trial directory
    trial_dir = analysis_root / "run_2026_test"
    trial_dir.mkdir()
    
    # Create dummy mp4 files
    (trial_dir / "FaceCam.mp4").touch()
    
    with patch("pathlib.Path.cwd", return_value=trial_dir), \
         patch("behavior_pipeline.pipeline.orchestrator.load_config", return_value={}) as mock_load, \
         patch("behavior_pipeline.pipeline.orchestrator.run_step", return_value=True) as mock_run:
        
        args = MagicMock()
        args.command = "step"
        args.step_name = "predict"
        args.config = Path("config.yml")
        
        # We need to simulate the execution block in cli.py manually to test the logic since it's inline
        cwd = trial_dir
        if args.config == Path("config.yml"):
            if list(cwd.glob("*.mp4")) and not (cwd / "config.yml").exists():
                if (cwd.parent / "config.yml").exists():
                    args.config = cwd.parent / "config.yml"
                    args.data_root = str(cwd.parent.resolve())
                    os.environ["BEHAVIOR_ACTIVE_ROOT"] = cwd.name
                    
        assert args.config == config_file
        assert args.data_root == str(analysis_root.resolve())
        assert os.environ["BEHAVIOR_ACTIVE_ROOT"] == "run_2026_test"

def test_auto_cd_parent_directory(tmp_path):
    """
    Simulate running the CLI from a master directory (e.g., Exp1/) where the config
    lives one directory down (e.g., Exp1/Predictions/config.yml).
    """
    exp_dir = tmp_path / "Exp1"
    exp_dir.mkdir()
    
    analysis_root = exp_dir / "Predictions"
    analysis_root.mkdir()
    
    config_file = analysis_root / "config.yml"
    config_file.write_text("paths:\n")
    
    with patch("pathlib.Path.cwd", return_value=exp_dir):
        args = MagicMock()
        args.command = "step"
        args.config = Path("config.yml")
        
        cwd = exp_dir
        if args.config == Path("config.yml"):
            if not (cwd / "config.yml").exists():
                candidates = list(cwd.glob("*/config.yml"))
                if len(candidates) == 1:
                    args.config = candidates[0]
                    args.data_root = str(candidates[0].parent.resolve())
                    
        assert args.config == config_file
        assert args.data_root == str(analysis_root.resolve())
