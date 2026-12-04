"""
tests/test_batch_convert.py
===========================
Unit tests for behavior_pipeline.pipeline.batch_convert

Covers:
    - Smart Sync Nearest-Neighbor alignment (calculate_frame_mapping)
    - FFmpeg subprocess security (-nostdin, -loglevel error, timeout kill-switches)
"""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from unittest.mock import patch, MagicMock
import subprocess
from behavior_pipeline.pipeline import batch_convert
from behavior_pipeline.pipeline.batch_convert import calculate_frame_mapping, convert_avi_to_mp4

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
    When a camera's TSV is missing the function should skip that camera only
    (per-camera degradation) rather than abandoning the whole trial.
    The baseline camera (SideCam) still gets a mapping; FaceCam is absent.
    """
    trial_dir = tmp_path / "trial_02"
    trial_dir.mkdir()

    baseline_avi = trial_dir / "SideCam.avi"
    baseline_avi.touch()
    target_avi = trial_dir / "FaceCam.avi"
    target_avi.touch()

    # Create baseline TSV, but omit target TSV for FaceCam
    (trial_dir / "SideCam-relative times.txt").write_text("0 0.000 0.000\n")

    mappings = calculate_frame_mapping(trial_dir, baseline_avi)
    # SideCam gets mapped (identity); FaceCam is absent (will tail-crop)
    assert baseline_avi in mappings
    assert target_avi not in mappings


def test_run_batch_ingestion_keeps_single_dropzone_layout(monkeypatch, tmp_path):
    source = tmp_path / "raw"
    trial = source / "2024-01-15" / "experiment_a" / "trial_a"
    trial.mkdir(parents=True)
    (trial / "SideCam.avi").touch()
    analysis = tmp_path / "analysis"
    seen = []

    monkeypatch.setattr(batch_convert, "_check_fftools", lambda: None)

    def fake_discover(trial_dir, trial_converted, smart_sync=False, ref_cam=None):
        seen.append((trial_dir, trial_converted))
        return []

    monkeypatch.setattr(batch_convert, "discover_trial_tasks", fake_discover)

    batch_convert.run_batch_ingestion(
        source_root=source,
        analysis_root=analysis,
        max_workers=1,
    )

    assert seen == [(trial, analysis / "2024-01-15" / "experiment_a" / "trial_a")]


def test_run_batch_ingestion_namespaces_multiple_dropzones(monkeypatch, tmp_path):
    source_a = tmp_path / "day_a"
    source_b = tmp_path / "day_b"
    trial_a = source_a / "experiment" / "trial_1"
    trial_b = source_b / "experiment" / "trial_1"
    trial_a.mkdir(parents=True)
    trial_b.mkdir(parents=True)
    (trial_a / "SideCam.avi").touch()
    (trial_b / "SideCam.avi").touch()
    analysis = tmp_path / "analysis"
    seen = []

    monkeypatch.setattr(batch_convert, "_check_fftools", lambda: None)

    def fake_discover(trial_dir, trial_converted, smart_sync=False, ref_cam=None):
        seen.append((trial_dir, trial_converted))
        return []

    monkeypatch.setattr(batch_convert, "discover_trial_tasks", fake_discover)

    batch_convert.run_batch_ingestion(
        source_root=[source_a, source_b],
        analysis_root=analysis,
        max_workers=1,
    )

    assert seen == [
        (trial_a, analysis / "day_a" / "experiment" / "trial_1"),
        (trial_b, analysis / "day_b" / "experiment" / "trial_1"),
    ]

@patch("subprocess.run")
def test_ffmpeg_standard_security_flags(mock_run, tmp_path):
    """Test that standard FFmpeg encoding uses -nostdin to prevent TTY locking."""
    src = tmp_path / "src.avi"
    dst = tmp_path / "dst.mp4"
    src.touch()

    convert_avi_to_mp4(src, dst, crf=15, gop=1, pix_fmt="yuv420p")
    
    assert mock_run.called
    cmd = mock_run.call_args[0][0]
    assert "-nostdin" in cmd, "Standard FFmpeg MUST use -nostdin to prevent terminal freezing."

@patch("subprocess.Popen")
def test_ffmpeg_smartsync_security_flags(mock_popen, tmp_path, monkeypatch):
    """Test that piped FFmpeg uses -nostdin and -loglevel error to prevent deadlocks."""
    mock_cv2 = MagicMock()
    monkeypatch.setitem(sys.modules, "cv2", mock_cv2)
    src = tmp_path / "src.avi"
    dst = tmp_path / "dst.mp4"
    src.touch()
    
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, MagicMock())
    mock_cv2.VideoCapture.return_value = mock_cap
    
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_popen.return_value = mock_proc

    convert_avi_to_mp4(src, dst, crf=15, gop=1, pix_fmt="yuv420p", frame_mapping=[0, 1])
    
    assert mock_popen.called
    cmd = mock_popen.call_args[0][0]
    
    assert "-nostdin" in cmd, "Piped FFmpeg MUST use -nostdin to prevent terminal freezing."
    assert "-loglevel" in cmd and "error" in cmd, "Piped FFmpeg MUST suppress progress bar (-loglevel error) to prevent stderr pipe deadlocks."


def test_conversion_keeps_previous_video_and_recoverable_encode_when_publish_is_denied(tmp_path, monkeypatch):
    from behavior_pipeline.pipeline import batch_convert

    source = tmp_path / "source.avi"
    destination = tmp_path / "published.mp4"
    source.write_bytes(b"source")
    destination.write_bytes(b"previous")
    monkeypatch.setattr(batch_convert.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(batch_convert, "count_frames", lambda _path: 10)

    def convert(_source, target, *_args, **_kwargs):
        target.write_bytes(b"new valid encode")

    replace = Path.replace

    def deny(self, target):
        if target == destination:
            raise PermissionError("locked destination")
        return replace(self, target)

    monkeypatch.setattr(batch_convert, "convert_avi_to_mp4", convert)
    monkeypatch.setattr(Path, "replace", deny)
    result = batch_convert.process_one_avi(
        source, destination, 10, MagicMock(), crf=15, gop=1, force=True, avi_frame_count=10,
    )
    assert result.startswith("[FAILED]")
    assert destination.read_bytes() == b"previous"
    assert [path.read_bytes() for path in tmp_path.glob("bp_conv_*.mp4")] == [b"new valid encode"]
