"""
tests/test_batch_convert.py
===========================
Unit tests for behavior_pipeline.pipeline.batch_convert

Covers:
    - Smart Sync Nearest-Neighbor alignment (calculate_frame_mapping)
"""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from behavior_pipeline.pipeline.batch_convert import calculate_frame_mapping

def test_calculate_frame_mapping_nearest_neighbor(tmp_path):
    """
    Test that calculate_frame_mapping correctly duplicates frames when a target
    camera drops a frame, aligning exactly with the baseline's system_time.
    """
    trial_dir = tmp_path / "trial_01"
    trial_dir.mkdir()

    # Baseline (Master) camera: 0, 33, 66, 100 ms
    baseline_avi = trial_dir / "SideCam.avi"
    baseline_avi.touch()
    
    baseline_tsv_content = (
        "0 0.000 0.000\n"
        "1 0.033 0.033\n"
        "2 0.066 0.066\n"
        "3 0.100 0.100\n"
    )
    (trial_dir / "SideCam-relative times.txt").write_text(baseline_tsv_content)

    # Target camera: dropped frame at 66ms. It only has 0, 33, 100
    target_avi = trial_dir / "FaceCam.avi"
    target_avi.touch()

    target_tsv_content = (
        "0 0.000 0.000\n"
        "1 0.033 0.033\n"
        "2 0.100 0.100\n"
    )
    (trial_dir / "FaceCam-relative times.txt").write_text(target_tsv_content)

    # Run the alignment
    mappings = calculate_frame_mapping(trial_dir, baseline_avi)

    assert baseline_avi in mappings
    assert target_avi in mappings

    # Baseline should just map 1:1
    assert mappings[baseline_avi] == [0, 1, 2, 3]

    # Target should duplicate index 1 (the 33ms frame) to cover the missing 66ms frame
    assert mappings[target_avi] == [0, 1, 1, 2]

def test_calculate_frame_mapping_missing_tsv(tmp_path):
    """
    Test that it gracefully returns an empty dict if any TSV is missing,
    falling back to standard ingest logic.
    """
    trial_dir = tmp_path / "trial_02"
    trial_dir.mkdir()

    baseline_avi = trial_dir / "SideCam.avi"
    baseline_avi.touch()
    target_avi = trial_dir / "FaceCam.avi"
    target_avi.touch()

    # Create baseline TSV, but omit target TSV
    (trial_dir / "SideCam-relative times.txt").write_text("0 0.000 0.000\n")

    mappings = calculate_frame_mapping(trial_dir, baseline_avi)
    assert mappings == {}
