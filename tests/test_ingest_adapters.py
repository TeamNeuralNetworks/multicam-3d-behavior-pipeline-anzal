"""
Unit tests for behavior_pipeline.pipeline.ingest_adapters and integration with
batch_convert and preflight across bonsai_tsv, generic_table, and video_only
synchronization modes and arbitrary-depth directory structures.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from behavior_pipeline.pipeline import batch_convert
from behavior_pipeline.pipeline.ingest_adapters import (
    CANONICAL_SYNC_COLUMNS,
    SyncSpec,
    detect_sync_file_format,
    discover_flexible_trials,
    find_sync_sidecar,
    inspect_sync_candidates,
    match_camera_from_stem,
    parse_sync_table,
)
from behavior_pipeline.pipeline.preflight import IngestError, SyncError, verify_trial_sync


def test_sync_spec_from_cfg_variants_and_validation():
    default_spec = SyncSpec.from_cfg(None)
    assert default_spec.mode == "bonsai_tsv"
    assert default_spec.tolerance_ms == pytest.approx(2.0)
    assert default_spec.time_unit == "s"

    csv_spec = SyncSpec.from_cfg(
        {
            "sync": {
                "mode": "generic_table",
                "pattern": "{camera}_sync.csv",
                "delimiter": ",",
                "timestamp_col": "timestamp_us",
                "frame_col": "frame_id",
                "time_unit": "us",
                "tolerance_ms": 4.5,
            }
        }
    )
    assert csv_spec.mode == "generic_table"
    assert csv_spec.timestamp_col == "timestamp_us"
    assert csv_spec.frame_col == "frame_id"
    assert csv_spec.unit_scale == pytest.approx(1e-6)
    assert csv_spec.tolerance_s == pytest.approx(0.0045)

    str_spec = SyncSpec.from_cfg({"conversion": {"sync": "video_only"}})
    assert str_spec.mode == "video_only"

    with pytest.raises(ValueError, match="Unsupported SyncSpec.mode"):
        SyncSpec(mode="unknown_mode")
    with pytest.raises(ValueError, match="Unsupported SyncSpec.time_unit"):
        SyncSpec(time_unit="hours")
    with pytest.raises(ValueError, match="non-negative"):
        SyncSpec(tolerance_ms=-0.5)


def test_parse_sync_table_bonsai_tsv_numeric_and_spinnaker_datetime(tmp_path: Path):
    num_tsv = tmp_path / "SideCam-relative times.txt"
    num_tsv.write_text(
        "0 0.000 100.000\n1 0.010 100.010\n2 0.020 100.020\n",
        encoding="utf-8",
    )
    df_num = parse_sync_table(num_tsv, SyncSpec(mode="bonsai_tsv"))
    assert list(df_num.columns) == CANONICAL_SYNC_COLUMNS
    assert df_num["frame_index"].tolist() == [0, 1, 2]
    assert np.allclose(df_num["system_time"], [100.0, 100.010, 100.020])

    dt_tsv = tmp_path / "FaceCam-relative times.txt"
    dt_tsv.write_text(
        "0 0.000 15-01-2025;12:00:00.0000\n"
        "1 0.005 15-01-2025;12:00:00.0050\n",
        encoding="utf-8",
    )
    df_dt = parse_sync_table(dt_tsv, SyncSpec(mode="bonsai_tsv"))
    assert list(df_dt.columns) == CANONICAL_SYNC_COLUMNS
    assert (df_dt["system_time"].iloc[1] - df_dt["system_time"].iloc[0]) == pytest.approx(
        0.005, abs=1e-6
    )


def test_parse_sync_table_generic_headered_ms_and_headerless_us_ns(tmp_path: Path):
    # 1. Headered CSV in milliseconds with named columns
    csv_ms = tmp_path / "Overhead_timestamps.csv"
    csv_ms.write_text(
        "frame_idx,hardware_ms\n0,5000.0\n1,5020.5\n2,5041.0\n",
        encoding="utf-8",
    )
    spec_ms = SyncSpec(
        mode="generic_table",
        pattern="{camera}_timestamps.csv",
        timestamp_col="hardware_ms",
        frame_col="frame_idx",
        time_unit="ms",
    )
    found_ms = find_sync_sidecar(tmp_path, "Overhead", spec_ms)
    assert found_ms == csv_ms
    df_ms = parse_sync_table(csv_ms, spec_ms)
    assert list(df_ms.columns) == CANONICAL_SYNC_COLUMNS
    assert df_ms["frame_index"].tolist() == [0, 1, 2]
    assert np.allclose(df_ms["system_time"], [5.0, 5.0205, 5.041])
    assert np.allclose(df_ms["relative_time"], [0.0, 0.0205, 0.041])

    # 2. Headerless TSV in microseconds using column indices
    tsv_us = tmp_path / "Lateral_timestamps.tsv"
    tsv_us.write_text(
        "0\t0\t2000000\n1\t5000\t2005000\n2\t10000\t2010000\n",
        encoding="utf-8",
    )
    spec_us = SyncSpec(
        mode="generic_table",
        timestamp_col=2,
        frame_col=0,
        time_unit="us",
    )
    df_us = parse_sync_table(tsv_us, spec_us)
    assert np.allclose(df_us["system_time"], [2.0, 2.005, 2.010])
    assert np.allclose(df_us["relative_time"], [0.0, 0.005, 0.010])

    # 3. Single-column headered CSV in nanoseconds with frame_col=None
    csv_ns = tmp_path / "Bottom_sync.csv"
    csv_ns.write_text(
        "trigger_ns\n1000000000\n1010000000\n1020000000\n",
        encoding="utf-8",
    )
    spec_ns = SyncSpec(
        mode="generic_table",
        timestamp_col="trigger_ns",
        frame_col=None,
        time_unit="ns",
    )
    df_ns = parse_sync_table(csv_ns, spec_ns)
    assert df_ns["frame_index"].tolist() == [0, 1, 2]
    assert np.allclose(df_ns["system_time"], [1.0, 1.01, 1.02])


def test_preflight_honors_generic_table_tolerance_and_virtual_cameras(tmp_path: Path):
    trial_dir = tmp_path / "trial_generic"
    trial_dir.mkdir()
    for cam in ("Overhead", "Lateral"):
        (trial_dir / f"{cam}.mp4").touch()

    # Lateral drifts by 3.5 ms (3500 us) relative to Overhead
    (trial_dir / "Overhead_ts.csv").write_text(
        "frame,ts_us\n0,1000000\n1,1020000\n2,1040000\n",
        encoding="utf-8",
    )
    (trial_dir / "Lateral_ts.csv").write_text(
        "frame,ts_us\n0,1003500\n1,1023500\n2,1043500\n",
        encoding="utf-8",
    )

    base_cfg = {
        "cameras": ["Overhead", "Lateral", "MirrorLeft", "MirrorRight"],
        "reference_camera": "Overhead",
        "strict_sync": True,
        "virtual_cameras": {
            "MirrorLeft": {"source_camera": "Overhead", "crop": [0, 0, 300, 400], "flip_horizontal": True},
            "MirrorRight": {"source_camera": "Overhead", "crop": [300, 0, 600, 400], "flip_horizontal": True},
        },
        "sync": {
            "mode": "generic_table",
            "pattern": "{camera}_ts.csv",
            "timestamp_col": "ts_us",
            "frame_col": "frame",
            "time_unit": "us",
            "tolerance_ms": 2.0,
        },
    }
    cfg_strict_path = tmp_path / "config_strict.yml"
    cfg_strict_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    with patch("behavior_pipeline.pipeline.batch_convert.count_frames", return_value=3):
        with pytest.raises(SyncError, match="3.500 ms"):
            verify_trial_sync(trial_dir, cfg_strict_path)
    assert (trial_dir / ".preflight_failed").exists()

    # Relaxing tolerance_ms to 5.0 ms allows the 3.5 ms offset to pass cleanly
    relaxed_cfg = dict(base_cfg)
    relaxed_cfg["sync"] = dict(base_cfg["sync"], tolerance_ms=5.0)
    with patch("behavior_pipeline.pipeline.batch_convert.count_frames", return_value=3):
        verify_trial_sync(trial_dir, relaxed_cfg)
    assert (trial_dir / ".preflight_ok").exists()
    assert not (trial_dir / ".preflight_failed").exists()


def test_preflight_video_only_mode_verifies_frame_counts(tmp_path: Path, monkeypatch):
    import numpy as np
    monkeypatch.setattr(batch_convert, "probe_video_timeline", lambda _: (np.arange(120) / 30, 30.0))
    trial_dir = tmp_path / "trial_vid_only"
    trial_dir.mkdir()
    (trial_dir / "CamA.mp4").touch()
    (trial_dir / "CamB.mp4").touch()

    cfg = {
        "cameras": ["CamA", "CamB", "CamA_Mirror"],
        "reference_camera": "CamA",
        "virtual_cameras": {
            "CamA_Mirror": {"source_camera": "CamA", "crop": [0, 0, 320, 240], "flip_horizontal": True}
        },
        "sync": {"mode": "video_only"},
    }

    # Matching frame counts -> .preflight_ok without any TSV sidecars
    with patch("behavior_pipeline.pipeline.batch_convert.probe_frames_fast", return_value=120):
        verify_trial_sync(trial_dir, cfg)
    assert (trial_dir / ".preflight_ok").exists()

    # Mismatched frame counts -> SyncError + .preflight_failed
    def _unequal_frames(p: Path) -> int:
        return 120 if p.name == "CamA.mp4" else 118

    with patch("behavior_pipeline.pipeline.batch_convert.probe_frames_fast", side_effect=_unequal_frames):
        with pytest.raises(SyncError, match="video_only frame count mismatch"):
            verify_trial_sync(trial_dir, cfg)
    assert (trial_dir / ".preflight_failed").exists()

    # Missing physical MP4 -> IngestError
    (trial_dir / "CamB.mp4").unlink()
    with patch("behavior_pipeline.pipeline.batch_convert.probe_frames_fast", return_value=120):
        with pytest.raises(IngestError, match="MP4 missing"):
            verify_trial_sync(trial_dir, cfg)


def test_discover_flexible_trials_arbitrary_depths_and_extensions(tmp_path: Path):
    root_a = tmp_path / "drop_a"
    root_b = tmp_path / "drop_b"

    # Depth 1 (.mp4), Depth 3 (.mkv), Depth 5 (.mov), plus reserved directory ignored
    t_flat = root_a / "session_flat"
    t_mid = root_a / "cohort1" / "mouse2" / "trial_01"
    t_deep = root_b / "2025" / "rig_alpha" / "mouse9" / "day3" / "trial_07"
    reserved = root_a / "outputs" / "stale"

    for d in (t_flat, t_mid, t_deep, reserved):
        d.mkdir(parents=True)

    (t_flat / "Overhead.mp4").touch()
    (t_flat / "preview_clip.mp4").touch()  # Unrelated clip filtered out by camera_names
    (t_mid / "Overhead_raw.mkv").touch()
    (t_mid / "LateralLeft_raw.mkv").touch()
    (t_deep / "LateralRight.mov").touch()
    (reserved / "Overhead.mp4").touch()

    found = discover_flexible_trials(
        source_roots=[root_a, root_b],
        video_extensions=(".avi", ".mp4", ".mkv", ".mov"),
        require_date_hierarchy=False,
        camera_names=["Overhead", "LateralLeft", "LateralRight"],
    )

    rel_targets = [item["target_rel_path"].as_posix() for item in found]
    assert rel_targets == [
        "drop_a/cohort1/mouse2/trial_01",
        "drop_a/session_flat",
        "drop_b/2025/rig_alpha/mouse9/day3/trial_07",
    ]
    flat_entry = next(item for item in found if item["trial_dir"] == t_flat)
    assert flat_entry["video_files"] == [t_flat / "Overhead.mp4"]
    assert flat_entry["cameras"] == {"Overhead": t_flat / "Overhead.mp4"}

    # Token boundary safety: SideCam must not falsely match MirrorSideCam
    assert match_camera_from_stem("MirrorSideCam_01", ["SideCam"]) is None
    assert match_camera_from_stem("MirrorSideCam_01", ["SideCam", "MirrorSideCam"]) == "MirrorSideCam"


def test_discover_flexible_trials_optional_date_hierarchy_enforcement(tmp_path: Path):
    root = tmp_path / "raw"
    valid_trial = root / "2025-04-12" / "exp1" / "trial1"
    invalid_trial = root / "undated_folder" / "exp1" / "trial1"
    for d in (valid_trial, invalid_trial):
        d.mkdir(parents=True)
        (d / "SideCam.avi").touch()

    strict_found = discover_flexible_trials(
        source_roots=[root],
        require_date_hierarchy=True,
    )
    assert [item["trial_dir"] for item in strict_found] == [valid_trial]

    flex_found = discover_flexible_trials(
        source_roots=[root],
        require_date_hierarchy=False,
    )
    assert {item["trial_dir"] for item in flex_found} == {valid_trial, invalid_trial}


def test_batch_convert_smart_sync_and_flexible_extensions(monkeypatch, tmp_path: Path):
    raw_root = tmp_path / "raw_rig"
    trial_src = raw_root / "mouseA" / "trial_01"
    trial_src.mkdir(parents=True)

    cam_a = trial_src / "Overhead.mkv"
    cam_b = trial_src / "Lateral.mov"
    cam_a.touch()
    cam_b.touch()

    # Lateral has the same four frames with a slight clock offset
    (trial_src / "Overhead_ts.csv").write_text(
        "frame,ts_ms\n0,0.0\n1,20.0\n2,40.0\n3,60.0\n",
        encoding="utf-8",
    )
    (trial_src / "Lateral_ts.csv").write_text(
        "frame,ts_ms\n0,0.3\n1,20.3\n2,40.3\n3,60.3\n",
        encoding="utf-8",
    )

    spec = SyncSpec(
        mode="generic_table",
        pattern="{camera}_ts.csv",
        timestamp_col="ts_ms",
        frame_col="frame",
        time_unit="ms",
    )
    mappings = batch_convert.calculate_frame_mapping(
        trial_src,
        cam_a,
        sync_spec=spec,
        video_extensions=(".mkv", ".mov"),
        camera_names=["Overhead", "Lateral"],
    )
    assert mappings[cam_a] == [0, 1, 2, 3]
    assert mappings[cam_b] == [0, 1, 2, 3]

    # video_only smart sync returns empty mapping cleanly
    assert (
        batch_convert.calculate_frame_mapping(
            trial_src,
            cam_a,
            sync_spec=SyncSpec(mode="video_only"),
            video_extensions=(".mkv", ".mov"),
        )
        == {}
    )

    # Full run_batch_ingestion with flexible_layout + multi-extension discovery
    analysis_root = tmp_path / "analysis"
    encoded_pairs = []
    monkeypatch.setattr(batch_convert, "_check_fftools", lambda: None)
    monkeypatch.setattr(batch_convert, "count_frames", lambda p: 4)

    def fake_convert(src_avi, dst_mp4, *args, **kwargs):
        encoded_pairs.append((src_avi.name, dst_mp4.name, kwargs.get("frame_mapping")))
        dst_mp4.write_bytes(b"mp4data")

    monkeypatch.setattr(batch_convert, "convert_avi_to_mp4", fake_convert)

    _, stats = batch_convert.run_batch_ingestion(
        source_root=raw_root,
        analysis_root=analysis_root,
        max_workers=1,
        smart_sync=False,
        ref_cam="Overhead",
        flexible_layout=True,
        sync_spec=spec,
        camera_names=["Overhead", "Lateral"],
    )
    assert stats["total"] == 2
    assert stats["completed"] == 2
    converted_trial = analysis_root / "mouseA" / "trial_01"
    assert (converted_trial / "Overhead.mp4").exists()
    assert (converted_trial / "Lateral.mp4").exists()
    # Generic CSV sidecars mirrored into converted trial directory
    assert (converted_trial / "Overhead_ts.csv").exists()
    assert (converted_trial / "Lateral_ts.csv").exists()


def test_aol_tsv_preset_and_auto_detection_with_distractor_files(tmp_path: Path):
    trial = tmp_path / "2026-05-08" / "experiment_1" / "09-35-24"
    trial.mkdir(parents=True)
    aol_rows = (
        "1\t0.000\t08-05-2026;09:35:26.3120\n"
        "2\t4.346\t08-05-2026;09:35:26.3160\n"
        "3\t8.692\t08-05-2026;09:35:26.3200\n"
        "4\t13.042\t08-05-2026;09:35:26.3250\n"
    )
    for cam in ("FaceCam", "FrontCam", "SideCam"):
        (trial / f"{cam}.mp4").write_bytes(b"mp4")
        (trial / f"{cam}-relative times.txt").write_text(aol_rows, encoding="utf-8")

    # Non-camera auxiliary file + pipeline report (which must be ignored)
    (trial / "encoder_log.txt").write_text(
        "09:35:26:082 78602786502 46.2989 -0.0382\n"
        "09:35:26:092 78602796518 46.2989 -0.0382\n",
        encoding="utf-8",
    )
    (trial / "sync_drift_report.csv").write_text("camera,frame_index,drift_ms\n", encoding="utf-8")

    report = inspect_sync_candidates(tmp_path, ["FaceCam", "FrontCam", "SideCam", "MirrorSideCam"])
    assert report["trial_count"] == 1
    patterns = [c["pattern"] for c in report["candidates"]]
    assert patterns == ["{camera}-relative times.txt", "encoder_log.txt"]
    assert report["candidates"][0]["is_camera_sidecar"] is True
    assert report["candidates"][0]["matched_cameras"] == ["FaceCam", "FrontCam", "SideCam"]
    assert report["candidates"][1]["is_camera_sidecar"] is False

    det = report["detection"]
    assert det is not None
    assert det["parse_ok"] is True
    assert det["recommended_mode"] == "aol_tsv"
    assert det["delimiter_key"] == "tab"
    assert det["has_header"] is False
    assert det["frame_col_1based"] == 1
    assert det["timestamp_col_1based"] == 3
    assert det["is_datetime"] is True
    assert 220.0 <= det["estimated_fps"] <= 250.0

    # Parse via SyncSpec(mode="aol_tsv") and verify relative_time ms -> seconds scaling
    spec = SyncSpec(mode="aol_tsv")
    parsed = parse_sync_table(trial / "FaceCam-relative times.txt", spec)
    assert parsed["frame_index"].tolist() == [1, 2, 3, 4]
    assert parsed["relative_time"].iloc[1] == pytest.approx(0.004346, abs=1e-7)
    assert (parsed["system_time"].iloc[1] - parsed["system_time"].iloc[0]) == pytest.approx(0.004, abs=1e-6)


def test_detect_sync_file_format_separators_and_manual_overrides(tmp_path: Path):
    semi_file = tmp_path / "CamA_sync.txt"
    semi_file.write_text("1;5000.0;10000.0\n2;5005.0;10005.0\n3;5010.0;10010.0\n", encoding="utf-8")
    det_semi = detect_sync_file_format(semi_file)
    assert det_semi["delimiter_key"] == "semicolon"
    assert det_semi["frame_col_1based"] == 1
    assert det_semi["timestamp_col_1based"] == 3
    assert det_semi["inferred_time_unit"] == "ms"
    assert det_semi["estimated_fps"] == pytest.approx(200.0, abs=1.0)

    # Override timestamp_col to 0-based col 1 (Column 2) and frame_col to None
    det_override = detect_sync_file_format(semi_file, delimiter=";", frame_col="none", timestamp_col=1, time_unit="ms")
    assert det_override["frame_col"] is None
    assert det_override["frame_col_1based"] is None
    assert det_override["timestamp_col_1based"] == 2
    assert det_override["parse_ok"] is True

    # Manual column override on aol_tsv falls back cleanly to flexible column parsing
    df_override = parse_sync_table(
        semi_file,
        SyncSpec(mode="aol_tsv", delimiter=";", frame_col=None, timestamp_col=1, time_unit="ms"),
    )
    assert df_override["frame_index"].tolist() == [0, 1, 2]
    assert np.allclose(df_override["system_time"], [5.0, 5.005, 5.010])
