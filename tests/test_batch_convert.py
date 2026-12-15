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

def test_calculate_frame_mapping_rejects_excessive_residual(tmp_path):
    """Reject a missing frame when its nearest neighbor exceeds tolerance."""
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

    with pytest.raises(ValueError, match="residual.*exceeds"):
        calculate_frame_mapping(trial_dir, baseline_avi)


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


def _format_aol_row(frame_1based: int, t_sec: float) -> str:
    rel_ms = t_sec * 1000.0
    whole = int(t_sec)
    frac = int(round((t_sec - whole) * 10000))
    if frac == 10000:
        whole += 1
        frac = 0
    mm, ss = divmod(whole, 60)
    return f"{frame_1based}\t{rel_ms:.3f}\t15-12-2026;11:{29 + mm:02d}:{ss:02d}.{frac:04d}\n"


def test_calculate_frame_mapping_trims_230fps_start_and_stop_overhang(tmp_path):
    """
    Reproduces 230 fps AOL trials where SideCam records extra leading/trailing
    frames outside FaceCam's active interval (~52 ms tail overhang).
    """
    trial_dir = tmp_path / "11-29-35"
    trial_dir.mkdir()

    side_avi = trial_dir / "SideCam.avi"
    face_avi = trial_dir / "FaceCam.avi"
    side_avi.touch()
    face_avi.touch()

    dt = 1.0 / 230.0  # ~4.3478 ms per frame
    # SideCam runs frames 0..249 (250 frames total).
    side_times = [idx * dt for idx in range(250)]
    # FaceCam starts 3 frames later and stops 12 frames earlier (~52.17 ms tail overhang): 235 frames.
    face_times = [idx * dt + 0.0002 for idx in range(3, 238)]

    (trial_dir / "SideCam-relative times.txt").write_text(
        "".join(_format_aol_row(i + 1, t - side_times[0]) for i, t in enumerate(side_times)),
        encoding="utf-8",
    )
    # Write wall-clock strings sharing the same absolute clock epoch for both cameras:
    (trial_dir / "SideCam-relative times.txt").write_text(
        "".join(_format_aol_row(i + 1, t) for i, t in enumerate(side_times)),
        encoding="utf-8",
    )
    (trial_dir / "FaceCam-relative times.txt").write_text(
        "".join(_format_aol_row(i + 1, t) for i, t in enumerate(face_times)),
        encoding="utf-8",
    )

    mappings = calculate_frame_mapping(trial_dir, side_avi, cam_frame_counts={side_avi: 250, face_avi: 235})
    assert len(mappings[side_avi]) == 235
    assert len(mappings[face_avi]) == 235
    assert mappings[side_avi][0] == 3
    assert mappings[side_avi][-1] == 237
    assert mappings[face_avi] == list(range(235))


def test_calculate_frame_mapping_omits_isolated_dropped_pulses_and_clamps_stop_flush_rows(tmp_path):
    trial_dir = tmp_path / "trial_drop"
    trial_dir.mkdir()
    side_avi = trial_dir / "SideCam.avi"
    face_avi = trial_dir / "FaceCam.avi"
    side_avi.touch()
    face_avi.touch()

    dt = 0.005  # 200 fps (5 ms interval > 2 ms tolerance)
    # SideCam video has 100 frames, plus 2 extra stop-flush rows in the timestamp file (102 rows).
    side_times = [idx * dt for idx in range(102)]
    # FaceCam dropped hardware pulses 30 and 70 -> 98 recorded frames.
    face_times = [idx * dt for idx in range(100) if idx not in (30, 70)]

    (trial_dir / "SideCam-relative times.txt").write_text(
        "".join(_format_aol_row(i + 1, t) for i, t in enumerate(side_times)),
        encoding="utf-8",
    )
    (trial_dir / "FaceCam-relative times.txt").write_text(
        "".join(_format_aol_row(i + 1, t) for i, t in enumerate(face_times)),
        encoding="utf-8",
    )

    mappings = calculate_frame_mapping(
        trial_dir,
        side_avi,
        cam_frame_counts={side_avi: 100, face_avi: 98},
    )
    assert len(mappings[side_avi]) == 98
    assert len(mappings[face_avi]) == 98
    assert 30 not in mappings[side_avi]
    assert 70 not in mappings[side_avi]
    assert mappings[face_avi] == list(range(98))


def test_batch_ingest_converts_and_quarantines_desynced_trial_and_activates_healthy_sibling(monkeypatch, tmp_path):
    import cv2
    import yaml
    from behavior_pipeline import cli

    raw_root = tmp_path / "raw" / "2026-12-15" / "Exp2"
    out_root = tmp_path / "workspace"

    def _write_avi_pair(tdir: Path, face_offset_s: float) -> None:
        tdir.mkdir(parents=True, exist_ok=True)
        for cam in ("SideCam", "FaceCam"):
            writer = cv2.VideoWriter(
                str(tdir / f"{cam}.avi"),
                cv2.VideoWriter_fourcc(*"MJPG"),
                30.0,
                (32, 32),
            )
            assert writer.isOpened()
            try:
                for f_idx in range(25):
                    writer.write(np.full((32, 32, 3), f_idx * 8, dtype=np.uint8))
            finally:
                writer.release()
        dt = 0.050  # 50 ms frame spacing
        (tdir / "SideCam-relative times.txt").write_text(
            "".join(_format_aol_row(i + 1, i * dt) for i in range(25)),
            encoding="utf-8",
        )
        (tdir / "FaceCam-relative times.txt").write_text(
            "".join(_format_aol_row(i + 1, i * dt + face_offset_s) for i in range(25)),
            encoding="utf-8",
        )
        # Orphan timestamp sidecar without a FrontCam.avi video stream:
        (tdir / "FrontCam-relative times.txt").write_text(
            "".join(_format_aol_row(i + 1, i * dt) for i in range(25)),
            encoding="utf-8",
        )

    _write_avi_pair(raw_root / "trial_good", face_offset_s=0.0005)  # 0.5 ms <= 2 ms tolerance
    _write_avi_pair(raw_root / "trial_bad", face_offset_s=0.0200)   # 20.0 ms > 2 ms tolerance on every frame

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "behavior-pipeline",
            "ingest",
            "--dropzone",
            str(raw_root.parents[1]),
            "--output",
            str(out_root),
            "--workers",
            "1",
        ],
    )
    cli.main()

    cfg_path = out_root / "config.yml"
    assert cfg_path.is_file()
    saved_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    # Auto-scoped cameras to actual discovered video streams (FrontCam excluded).
    assert sorted(saved_cfg["cameras"]) == ["FaceCam", "SideCam"]
    assert saved_cfg["reference_camera"] == "SideCam"
    active_key = saved_cfg["paths"]["active_analysis_root"]
    active_run = Path(saved_cfg["paths"]["analysis_roots"][active_key])
    assert active_run.is_dir()

    good_conv = active_run / "2026-12-15" / "Exp2" / "trial_good"
    bad_conv = active_run / "2026-12-15" / "Exp2" / "trial_bad"
    # Both trials had their videos converted to MP4 (no raw videos thrown away):
    for tconv in (good_conv, bad_conv):
        assert (tconv / "SideCam.mp4").is_file()
        assert (tconv / "FaceCam.mp4").is_file()
    # Only trial_bad is quarantined; trial_good is verified and active:
    assert (good_conv / ".preflight_ok").is_file()
    assert not (good_conv / ".preflight_failed").exists()
    assert (bad_conv / ".preflight_failed").is_file()


def test_setup_logger_silences_third_party_debug_loggers(tmp_path):
    import logging
    from behavior_pipeline.utils.log_utils import setup_logging

    setup_logging(log_file=tmp_path / "pipeline_run.log")
    assert logging.getLogger("matplotlib").level >= logging.WARNING
    assert logging.getLogger("matplotlib.font_manager").level >= logging.WARNING
    assert logging.getLogger("PIL").level >= logging.WARNING

