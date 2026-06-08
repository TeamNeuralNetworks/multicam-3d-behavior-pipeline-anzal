import pytest
from behavior_pipeline.core.state import PipelineState

def test_state_initialization(tmp_path):
    """Test state loads empty defaults if file doesn't exist."""
    state_file = tmp_path / "pipeline_state.json"
    state = PipelineState(state_file)
    
    assert state.get_conversion_status("nonexistent.mp4") is None
    assert state.get_training_info("nonexistent_proj") == {}

def test_conversion_updates(tmp_path):
    """Test atomic programmatic updates for file conversions."""
    state_file = tmp_path / "pipeline_state.json"
    state = PipelineState(state_file)
    
    video_key = "2026-05-08/Experiment_1/Trial_1/FaceCam.mp4"
    
    # Update and verify
    state.update_conversion_status(video_key, "in_progress")
    assert state.get_conversion_status(video_key) == "in_progress"
    assert state.is_converted(video_key) is False
    
    # Mark completed
    state.update_conversion_status(video_key, "completed")
    assert state.is_converted(video_key) is True
    
    # Test persistence by reloading
    state2 = PipelineState(state_file)
    assert state2.is_converted(video_key) is True

def test_training_updates(tmp_path):
    """Test programmatic updates for Lightning Pose training state."""
    state_file = tmp_path / "pipeline_state.json"
    state = PipelineState(state_file)
    
    proj = "LP_SideCam"
    
    state.update_training_status(proj, "in_progress", completed_epochs=50)
    info = state.get_training_info(proj)
    
    assert info["status"] == "in_progress"
    assert info["completed_epochs"] == 50
    
    state.update_training_status(proj, "completed", completed_epochs=300)
    
    # Test persistence
    state2 = PipelineState(state_file)
    info2 = state2.get_training_info(proj)
    
    assert info2["status"] == "completed"
    assert info2["completed_epochs"] == 300
