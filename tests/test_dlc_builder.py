from pathlib import Path

from behavior_pipeline.pipeline.dlc_builder import _resolve_secondary_video


def test_resolve_secondary_video_uses_mirror_video_when_present(tmp_path: Path):
    (tmp_path / "SideCam.mp4").touch()
    mirror_video = tmp_path / "MirrorSideCam.mp4"
    mirror_video.touch()

    resolved, used_fallback = _resolve_secondary_video(tmp_path, "MirrorSideCam")

    assert resolved == mirror_video
    assert used_fallback is False


def test_resolve_secondary_video_falls_back_to_sidecam_for_mirror(tmp_path: Path):
    side_video = tmp_path / "SideCam.mp4"
    side_video.touch()

    resolved, used_fallback = _resolve_secondary_video(tmp_path, "MirrorSideCam")

    assert resolved == side_video
    assert used_fallback is True


def test_resolve_secondary_video_missing_non_mirror_returns_none(tmp_path: Path):
    (tmp_path / "SideCam.mp4").touch()

    resolved, used_fallback = _resolve_secondary_video(tmp_path, "FaceCam")

    assert resolved is None
    assert used_fallback is False
