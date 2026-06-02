import pytest
import subprocess
from unittest.mock import patch
from behavior_pipeline.core.ingest import validate_trial_sync, get_video_frame_count

def test_validate_trial_sync_success(tmp_path):
    # Mock subprocess.run for ffprobe to return '100'
    with patch("subprocess.run") as mock_run:
        mock_run.return_value.stdout = "100\n"
        
        # Create a fake times.txt with 100 lines
        txt_path = tmp_path / "times.txt"
        txt_path.write_text("x\n" * 100)
        video_path = tmp_path / "video.mp4"
        
        # Assert validation passes
        assert validate_trial_sync(video_path, txt_path) is True

def test_validate_trial_sync_mismatch(tmp_path):
    # Mock ffprobe returning '100'
    with patch("subprocess.run") as mock_run:
        mock_run.return_value.stdout = "100\n"
        
        # Create a fake times.txt with 99 lines
        txt_path = tmp_path / "times.txt"
        txt_path.write_text("x\n" * 99)
        video_path = tmp_path / "video.mp4"
        
        # Assert validation fails
        assert validate_trial_sync(video_path, txt_path) is False

def test_validate_trial_sync_ffprobe_failure(tmp_path):
    # Mock ffprobe to throw CalledProcessError
    with patch("subprocess.run") as mock_run:
        mock_run.side_effect = subprocess.CalledProcessError(1, "ffprobe")
        
        txt_path = tmp_path / "times.txt"
        txt_path.write_text("x\n" * 100)
        video_path = tmp_path / "video.mp4"
        
        # Assert validation fails gracefully and returns False rather than crashing
        assert validate_trial_sync(video_path, txt_path) is False
