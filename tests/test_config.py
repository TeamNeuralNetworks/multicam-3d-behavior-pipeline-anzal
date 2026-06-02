import pytest
import subprocess
from behavior_pipeline.core.config import get_hardware_defaults

def test_hardware_defaults_multi_gpu(mocker):
    """Test environment with multiple GPUs (e.g., HPC node)."""
    mocker.patch("os.cpu_count", return_value=32)
    mock_run = mocker.patch("subprocess.run")
    
    # Simulate 4 GPUs output from nvidia-smi
    mock_run.return_value.stdout = "GPU 0\nGPU 1\nGPU 2\nGPU 3\n"
    
    defaults = get_hardware_defaults()
    assert defaults["ffmpeg_workers"] == 24  # 75% of 32
    assert defaults["gpus"] == 4
    assert defaults["train_batch_size"] == 16

def test_hardware_defaults_single_gpu(mocker):
    """Test standard local workstation with 1 GPU."""
    mocker.patch("os.cpu_count", return_value=16)
    mock_run = mocker.patch("subprocess.run")
    
    # Simulate 1 GPU output
    mock_run.return_value.stdout = "GPU 0\n"
    
    defaults = get_hardware_defaults()
    assert defaults["ffmpeg_workers"] == 12  # 75% of 16
    assert defaults["gpus"] == 1
    assert defaults["train_batch_size"] == 16

def test_hardware_defaults_cpu_only(mocker):
    """Test laptop/server with no GPUs available."""
    mocker.patch("os.cpu_count", return_value=4)
    # Simulate nvidia-smi not found
    mocker.patch("subprocess.run", side_effect=FileNotFoundError)
    
    defaults = get_hardware_defaults()
    assert defaults["ffmpeg_workers"] == 3  # 75% of 4
    assert defaults["gpus"] == 0
    assert defaults["train_batch_size"] == 4

def test_hardware_defaults_fallback_cpu_count(mocker):
    """Test edge case where os.cpu_count() returns None."""
    mocker.patch("os.cpu_count", return_value=None)
    mocker.patch("subprocess.run", side_effect=FileNotFoundError)
    
    defaults = get_hardware_defaults()
    # It should fallback to 4 CPUs inside the function, thus 3 workers
    assert defaults["ffmpeg_workers"] == 3
    assert defaults["gpus"] == 0
