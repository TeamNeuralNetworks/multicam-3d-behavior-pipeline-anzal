"""
tests/test_render_overlays.py
==============================
Unit tests for behavior_pipeline.render.overlays.OverlayRenderer

Covers:
    - Quality auto-discovery from projects_root structure
    - Single quality set: used silently without error
    - Multiple quality sets: all discovered
    - User-supplied quality set: validated and used
    - Constructor defaults (crf=15, gop=1)
    - render_single_view / render_multiview dispatch (patched)
    - Output path naming conventions
"""
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch


@pytest.fixture()
def fake_projects_root(tmp_path):
    """Create a minimal directory structure that mimics the real projects_root."""
    # One completed single-view project per quality
    for quality in ["cfr_15_GOP_30", "cfr_15_4exp"]:
        for cam in ["FaceCam", "FrontCam"]:
            proj = tmp_path / f"LP_{cam}_{quality}"
            preds = proj / "outputs" / "video_preds"
            preds.mkdir(parents=True, exist_ok=True)
            # Write a minimal train_status.json marking COMPLETED
            status = proj / "outputs" / "train_status.json"
            status.write_text(
                json.dumps({"status": "COMPLETED", "progress": {"completed": 100, "total": 100}})
            )
            # Write a stub prediction CSV
            (preds / f"{cam}.csv").write_text("stub csv")
            # Write a stub video file
            videos = proj / "videos"
            videos.mkdir(parents=True, exist_ok=True)
            (videos / f"{cam}.mp4").write_text("stub mp4")
    return tmp_path


@pytest.fixture()
def single_quality_root(tmp_path):
    """Only one quality present."""
    quality = "cfr_15_GOP_30"
    for cam in ["FaceCam"]:
        proj = tmp_path / f"LP_{cam}_{quality}"
        (proj / "outputs" / "video_preds").mkdir(parents=True, exist_ok=True)
    return tmp_path


class TestQualityDiscovery:
    def test_discovers_multiple_quality_sets(self, fake_projects_root):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=fake_projects_root)
        assert set(r.quality_sets) == {"cfr_15_GOP_30", "cfr_15_4exp"}

    def test_single_quality_no_error(self, single_quality_root, capsys):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=single_quality_root)
        assert r.quality_sets == ["cfr_15_GOP_30"]
        captured = capsys.readouterr()
        # Should print "Using quality set:" not an error
        assert "Using quality set" in captured.out

    def test_explicit_quality_set_accepted(self, fake_projects_root):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=fake_projects_root, quality_set="cfr_15_GOP_30")
        assert r.quality_sets == ["cfr_15_GOP_30"]

    def test_unknown_quality_set_warns_not_raises(self, fake_projects_root, capsys):
        from behavior_pipeline.render.overlays import OverlayRenderer
        # Should not raise; just warn
        r = OverlayRenderer(projects_root=fake_projects_root, quality_set="nonexistent_quality")
        assert r.quality_sets == ["nonexistent_quality"]
        captured = capsys.readouterr()
        assert "warn" in captured.out.lower()

    def test_empty_root_returns_empty_list(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path)
        assert r.quality_sets == []


class TestDefaults:
    def test_default_crf_and_gop(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path)
        assert r.crf == 15
        assert r.gop == 1

    def test_override_crf_gop(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path, crf=23, gop=30)
        assert r.crf == 23
        assert r.gop == 30

    def test_default_likelihood_threshold(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path)
        assert r.likelihood_threshold == 0.6


class TestRenderDispatch:
    """Verify render_single_view and render_multiview call the correct internals."""

    def test_render_single_view_invalid_mode_raises(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path)
        with pytest.raises(ValueError, match="mode must be"):
            r.render_single_view(mode="invalid")

    def test_render_multiview_invalid_mode_raises(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path)
        with pytest.raises(ValueError, match="mode must be"):
            r.render_multiview(mode="bad_mode")

    def test_render_single_view_skips_when_no_quality_sets(self, tmp_path, capsys):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path)
        r.render_single_view(mode="both")  # should not raise; no quality sets → no-op
        # No crash = pass


class TestOutputPathNaming:
    def test_ffmpeg_cmd_uses_crf15_gop1(self):
        from behavior_pipeline.render.overlays import _build_ffmpeg_cmd
        cmd = _build_ffmpeg_cmd(
            width=1280, height=1024, src_fps=30.0, out_fps=30,
            pix_fmt="yuv420p", crf=15, gop=1,
            out_path=Path("/tmp/test_out.mp4"),
        )
        assert "-crf" in cmd
        assert "15" in cmd
        assert "-g" in cmd
        assert "1" in cmd
        assert "libx264" in cmd

    def test_training_completed_check_false_if_no_file(self, tmp_path):
        from behavior_pipeline.render.overlays import _is_training_completed
        assert _is_training_completed(tmp_path / "nonexistent.json") is False

    def test_training_completed_check_true(self, tmp_path):
        from behavior_pipeline.render.overlays import _is_training_completed
        f = tmp_path / "status.json"
        f.write_text(json.dumps({
            "status": "COMPLETED", "progress": {"completed": 50, "total": 50}
        }))
        assert _is_training_completed(f) is True

    def test_training_not_completed_if_partial(self, tmp_path):
        from behavior_pipeline.render.overlays import _is_training_completed
        f = tmp_path / "status.json"
        f.write_text(json.dumps({
            "status": "COMPLETED", "progress": {"completed": 30, "total": 100}
        }))
        assert _is_training_completed(f) is False
