import pytest
pytest.importorskip("cv2")

from pathlib import Path
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np

from behavior_pipeline.pipeline import active_learning

@pytest.fixture
def mock_csv_data(tmp_path):
    """Create mock DLC-style CSV predictions for multiple cameras."""
    cameras = ["SideCam", "FaceCam"]
    trial_dir = tmp_path / "run_test" / "trial"
    trial_dir.mkdir(parents=True)
    
    # Create mock MP4s
    for cam in cameras:
        (trial_dir / f"{cam}.mp4").touch()
        
    # Create mock prediction CSVs
    n_frames = 100
    
    for cam in cameras:
        # Create a multi-index dataframe mimicking DLC/LP output
        columns = pd.MultiIndex.from_product(
            [["scorer"], ["head_bar", "left_paw"], ["x", "y", "likelihood"]],
            names=["scorer", "bodyparts", "coords"]
        )
        df = pd.DataFrame(np.ones((n_frames, 6)), columns=columns)
        
        # Inject bad likelihoods at specific frames
        # Frame 10 is bad in SideCam
        if cam == "SideCam":
            df.loc[10, ("scorer", "left_paw", "likelihood")] = 0.2
        # Frame 20 is bad in FaceCam
        if cam == "FaceCam":
            df.loc[20, ("scorer", "head_bar", "likelihood")] = 0.1
            
        df.to_csv(trial_dir / f"{cam}.csv")
        
    return trial_dir, cameras

@patch("behavior_pipeline.pipeline.active_learning.cv2")
def test_extract_diverse_outliers(mock_cv2, mock_csv_data, tmp_path):
    trial_dir, cameras = mock_csv_data
    analysis_root = tmp_path / "run_test"
    
    paths = {
        "projects_root": tmp_path / "projects"
    }
    
    cfg = {
        "outlier_threshold": 0.6,
        "outlier_max_frames": 5,
        "reference_camera": "SideCam"
    }
    
    # Mock cv2.VideoCapture and imwrite so it doesn't crash reading empty mp4s
    mock_cap = MagicMock()
    mock_cv2.VideoCapture.return_value = mock_cap
    mock_cap.read.return_value = (True, np.zeros((10, 10, 3)))
    
    success = active_learning.extract_diverse_outliers(
        analysis_root=analysis_root,
        cameras=cameras,
        paths=paths,
        cfg=cfg
    )
    
    assert success is True
    
    # Verify that it tried to write PNGs to the projects_root
    assert mock_cv2.imwrite.called
    
    # Verify it created the timestamped labeled-data folders
    projects_dir = paths["projects_root"]
    sidecam_labeled = projects_dir / "SideCam_DLC" / "labeled-data"
    assert sidecam_labeled.exists()
    
    # Find the outliers folder
    outlier_folders = list(sidecam_labeled.glob("outliers_*"))
    assert len(outlier_folders) == 1
    
    # Since we mocked imwrite, no actual PNGs are there, but we can verify the cv2 calls
    calls = mock_cv2.imwrite.call_args_list
    # Should extract frame 10 and 20 for both cameras (4 writes total)
    assert len(calls) == 4
    
    filenames_written = [call[0][0] for call in calls]
    assert any("img00010.png" in f for f in filenames_written)
    assert any("img00020.png" in f for f in filenames_written)


@patch("behavior_pipeline.pipeline.active_learning.cv2")
def test_extract_diverse_outliers_reads_model_slot_predictions(mock_cv2, tmp_path):
    cameras = ["SideCam"]
    analysis_root = tmp_path / "run"
    trial_dir = analysis_root / "trial_01"
    pred_dir = trial_dir / "predictions" / "default" / "model_0"
    pred_dir.mkdir(parents=True)
    (trial_dir / "SideCam.mp4").touch()

    columns = pd.MultiIndex.from_product(
        [["scorer"], ["head_bar"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    df = pd.DataFrame(np.ones((30, 3)), columns=columns)
    df.loc[12, ("scorer", "head_bar", "likelihood")] = 0.1
    df.to_csv(pred_dir / "SideCam.csv")

    paths = {"projects_root": tmp_path / "projects"}
    cfg = {
        "paths": {"model_tag": "default"},
        "outlier_threshold": 0.6,
        "outlier_max_frames": 5,
        "reference_camera": "SideCam",
    }

    mock_cap = MagicMock()
    mock_cv2.VideoCapture.return_value = mock_cap
    mock_cap.read.return_value = (True, np.zeros((10, 10, 3)))

    assert active_learning.extract_diverse_outliers(analysis_root, cameras, paths, cfg) is True
    assert mock_cv2.imwrite.called
    assert any("img00012.png" in call[0][0] for call in mock_cv2.imwrite.call_args_list)
