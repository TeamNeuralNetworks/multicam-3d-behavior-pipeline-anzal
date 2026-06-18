import pytest
from pathlib import Path
from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, get_trial_dirs
from behavior_pipeline.pipeline.orchestrator import resolve_paths

def test_get_trial_dirs_filtering(tmp_path: Path):
    """
    Test that get_trial_dirs strictly excludes metadata directories
    and correctly includes legitimate trial directories containing videos.
    """
    analysis_root = tmp_path / "run_20260609_144811"
    analysis_root.mkdir()
    
    # 1. Create a valid trial directory (contains mp4)
    trial_1 = analysis_root / "12-20-00"
    trial_1.mkdir()
    (trial_1 / "FaceCam.mp4").touch()
    
    # 2. Create another valid trial directory (contains avi)
    trial_2 = analysis_root / "13-10-00"
    trial_2.mkdir()
    (trial_2 / "SideCam.avi").touch()
    
    # 3. Create a reserved internal directory that SHOULD BE EXCLUDED (even if it has mp4s)
    labeled_videos = analysis_root / "labeled_videos"
    labeled_videos.mkdir()
    (labeled_videos / "FaceCam_labeled.mp4").touch()
    
    # 4. Create another reserved directory
    pose_2d = analysis_root / "pose-2d"
    pose_2d.mkdir()
    (pose_2d / "test.csv").touch()
    
    # 5. Create an empty directory (should be excluded because no video files)
    empty_trial = analysis_root / "14-00-00"
    empty_trial.mkdir()
    (empty_trial / "config.txt").touch()
    
    # 6. Create a loose MP4 file directly in analysis root (enables flat-directory mode)
    (analysis_root / "loose.mp4").touch()
    
    # Run the function
    valid_dirs = get_trial_dirs(analysis_root)
    
    # Assertions
    # We should have 3 valid dirs now: 12-20-00, 13-10-00, and the root itself (run_20260609_144811)
    assert len(valid_dirs) == 3
    
    # Ensure ONLY the valid ones are captured
    names = [d.name for d in valid_dirs]
    assert "12-20-00" in names
    assert "13-10-00" in names
    assert "run_20260609_144811" in names  # The flat analysis root
    
    # Ensure reserved and invalid are completely ignored
    assert "labeled_videos" not in names
    assert "pose-2d" not in names
    assert "14-00-00" not in names
    assert "loose.mp4" not in names


def test_resolve_paths_uses_flat_active_root_for_labeling(tmp_path: Path):
    """
    If active_analysis_root already points at a trial folder, dlc-setup should
    use it directly even when legacy annotation.labeling_* fields are absent.
    """
    trial_dir = tmp_path / "run_20260610_133113"
    trial_dir.mkdir()
    (trial_dir / "SideCam.mp4").touch()

    cfg = {
        "paths": {
            "analysis_roots": {"run_20260610_133113": str(trial_dir)},
            "active_analysis_root": "run_20260610_133113",
        },
        "annotation": {"num_frames": 250, "scorer": "unknown_scorer"},
    }

    paths = resolve_paths(cfg)

    assert paths["analysis_root"] == trial_dir.resolve()
    assert paths["labeling_trial_dir"] == trial_dir.resolve()


def test_get_configured_trial_dirs_filters_selected_trials(tmp_path: Path):
    analysis_root = tmp_path / "run"
    selected_a = analysis_root / "mouse_a" / "trial_01"
    selected_b = analysis_root / "mouse_b" / "trial_02"
    skipped = analysis_root / "mouse_c" / "trial_03"
    for trial_dir in (selected_a, selected_b, skipped):
        trial_dir.mkdir(parents=True)
        (trial_dir / "SideCam.mp4").touch()

    cfg = {
        "annotation": {
            "labeling_trials": [
                "mouse_a/trial_01",
                "trial_02",
            ]
        }
    }

    assert get_configured_trial_dirs(analysis_root, cfg) == [selected_a, selected_b]


def test_get_configured_trial_dirs_rejects_missing_selection(tmp_path: Path):
    analysis_root = tmp_path / "run"
    trial_dir = analysis_root / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "SideCam.mp4").touch()

    cfg = {"paths": {"selected_trials": ["missing_trial"]}}

    with pytest.raises(FileNotFoundError, match="missing_trial"):
        get_configured_trial_dirs(analysis_root, cfg)


def test_resolve_paths_exposes_multiple_selected_trials(tmp_path: Path):
    analysis_root = tmp_path / "run"
    trial_a = analysis_root / "trial_a"
    trial_b = analysis_root / "trial_b"
    trial_c = analysis_root / "trial_c"
    for trial_dir in (trial_a, trial_b, trial_c):
        trial_dir.mkdir(parents=True)
        (trial_dir / "SideCam.mp4").touch()

    cfg = {
        "paths": {"analysis_root": str(analysis_root)},
        "annotation": {"labeling_trial": ["trial_a", "trial_b"]},
    }

    paths = resolve_paths(cfg)

    assert paths["labeling_trial_dir"] == trial_a.resolve()
    assert paths["selected_trial_dirs"] == [trial_a, trial_b]


def test_resolve_paths_carries_transient_config_path(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    config_path.touch()

    paths = resolve_paths({"paths": {"config_path": str(config_path)}})

    assert paths["config_path"] == config_path.resolve()
