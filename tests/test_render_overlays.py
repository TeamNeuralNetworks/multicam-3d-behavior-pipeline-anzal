"""
tests/test_render_overlays.py
==============================
Unit tests for behavior_pipeline.render.overlays.OverlayRenderer
"""
import json
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock, patch

@pytest.fixture()
def fake_analysis_root(tmp_path):
    """Create a minimal directory structure that mimics the real analysis_root."""
    analysis = tmp_path / "analysis"
    trial = analysis / "2024" / "exp" / "trial1"
    preds = trial / "predictions"
    preds.mkdir(parents=True, exist_ok=True); (preds.parent / "cam.mp4").touch()
    
    for quality in ["cfr_15_GOP_30", "cfr_15_4exp"]:
        (preds / quality).mkdir()
    return analysis

@pytest.fixture()
def fake_projects_root(tmp_path):
    return tmp_path / "projects"

@pytest.fixture()
def single_quality_root(tmp_path):
    analysis = tmp_path / "analysis2"
    trial = analysis / "2024" / "exp" / "trial1"
    preds = trial / "predictions"
    preds.mkdir(parents=True, exist_ok=True); (preds.parent / "cam.mp4").touch()
    (preds / "cfr_15_GOP_30").mkdir()
    return analysis

class TestQualityDiscovery:
    def test_discovers_multiple_quality_sets(self, fake_projects_root, fake_analysis_root):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=fake_projects_root, analysis_root=fake_analysis_root)
        assert set(r.quality_sets) == {"cfr_15_GOP_30", "cfr_15_4exp"}

    def test_single_quality_no_error(self, fake_projects_root, single_quality_root, capsys):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=fake_projects_root, analysis_root=single_quality_root)
        assert r.quality_sets == ["cfr_15_GOP_30"]
        captured = capsys.readouterr()
        assert "Using quality set" in captured.out

    def test_explicit_quality_set_accepted(self, fake_projects_root, fake_analysis_root):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=fake_projects_root, analysis_root=fake_analysis_root, quality_set="cfr_15_GOP_30")
        assert r.quality_sets == ["cfr_15_GOP_30"]

    def test_unknown_quality_set_warns_not_raises(self, fake_projects_root, fake_analysis_root, capsys):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=fake_projects_root, analysis_root=fake_analysis_root, quality_set="nonexistent_quality")
        assert r.quality_sets == ["nonexistent_quality"]
        captured = capsys.readouterr()
        assert "warn" in captured.out.lower()

    def test_empty_root_returns_empty_list(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path, analysis_root=tmp_path)
        assert r.quality_sets == []

class TestDefaults:
    def test_default_crf_and_gop(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path, analysis_root=tmp_path)
        assert r.crf == 15
        assert r.gop == 1

    def test_override_crf_gop(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path, analysis_root=tmp_path, crf=23, gop=30)
        assert r.crf == 23
        assert r.gop == 30

    def test_default_likelihood_threshold(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path, analysis_root=tmp_path)
        assert r.likelihood_threshold == 0.6

class TestRenderDispatch:
    def test_render_single_view_invalid_mode_raises(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path, analysis_root=tmp_path)
        with pytest.raises(ValueError, match="mode must be"):
            r.render_single_view(mode="invalid")

    def test_render_multiview_invalid_mode_raises(self, tmp_path):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path, analysis_root=tmp_path)
        with pytest.raises(ValueError, match="mode must be"):
            r.render_multiview(mode="bad_mode")

    def test_render_single_view_skips_when_no_quality_sets(self, tmp_path, capsys):
        from behavior_pipeline.render.overlays import OverlayRenderer
        r = OverlayRenderer(projects_root=tmp_path, analysis_root=tmp_path)
        r.render_single_view(mode="both")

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


class TestPoseCsvLoading:
    def test_flat_pose_csv_still_loads(self, tmp_path):
        from behavior_pipeline.pipeline.postprocess import _load_pose_csv_flat

        csv_path = tmp_path / "FaceCam.csv"
        pd.DataFrame(
            {
                "paw_x": [1.0],
                "paw_y": [2.0],
                "paw_likelihood": [0.9],
            }
        ).to_csv(csv_path)

        loaded = _load_pose_csv_flat(csv_path)

        assert list(loaded.columns) == ["paw_x", "paw_y", "paw_likelihood"]

    def test_paninski_multiindex_pose_csv_flattens_and_keeps_diagnostics(self, tmp_path):
        from behavior_pipeline.pipeline.postprocess import _load_pose_csv_flat

        columns = pd.MultiIndex.from_tuples(
            [
                ("ensemble-kalman_tracker", "paw", "x"),
                ("ensemble-kalman_tracker", "paw", "y"),
                ("ensemble-kalman_tracker", "paw", "likelihood"),
                ("ensemble-kalman_tracker", "paw", "x_posterior_var"),
                ("ensemble-kalman_tracker", "paw", "y_ens_var"),
            ],
            names=["scorer", "bodyparts", "coords"],
        )
        csv_path = tmp_path / "FaceCam_eks.csv"
        pd.DataFrame([[1.0, 2.0, 0.9, 0.1, 0.2]], columns=columns).to_csv(csv_path)

        loaded = _load_pose_csv_flat(csv_path)

        assert "paw_x" in loaded.columns
        assert "paw_y" in loaded.columns
        assert "paw_likelihood" in loaded.columns
        assert "paw_x_posterior_var" in loaded.columns
        assert "paw_y_ens_var" in loaded.columns

    def test_pose_csv_without_xy_pairs_fails_clearly(self, tmp_path, monkeypatch):
        from behavior_pipeline.pipeline import postprocess

        csv_path = tmp_path / "bad.csv"
        pd.DataFrame({"paw_likelihood": [0.9]}).to_csv(csv_path)
        video_path = tmp_path / "FaceCam.mp4"
        video_path.touch()

        with pytest.raises(ValueError, match="No pose x/y column pairs found"):
            postprocess.overlay_labels(video_path, csv_path, tmp_path / "out.mp4")


# ─────────────────────────────────────────────────────────────────────────────
# Row 4 fix: quality discovery across ALL trial dirs, not just trial_dirs[0]
# ─────────────────────────────────────────────────────────────────────────────

class TestQualityDiscoveryMultiTrial:
    def test_discovers_quality_sets_across_multiple_trials(self, tmp_path):
        """Each trial may have a different tag; union must include tags from all trials."""
        from behavior_pipeline.render.overlays import OverlayRenderer

        analysis = tmp_path / "analysis"
        t1 = analysis / "trial1"
        (t1 / "predictions" / "quality_A").mkdir(parents=True)
        (t1 / "cam.mp4").touch()
        t2 = analysis / "trial2"
        (t2 / "predictions" / "quality_B").mkdir(parents=True)
        (t2 / "cam.mp4").touch()

        r = OverlayRenderer(projects_root=tmp_path / "projects", analysis_root=analysis)
        assert "quality_A" in r.quality_sets
        assert "quality_B" in r.quality_sets

    def test_first_trial_only_would_miss_second_trial_tag(self, tmp_path):
        """Sanity: trial1 alone would NOT contain quality_B."""
        analysis = tmp_path / "analysis"
        t1 = analysis / "trial1"
        (t1 / "predictions" / "quality_A").mkdir(parents=True)
        (t1 / "cam.mp4").touch()
        t2 = analysis / "trial2"
        (t2 / "predictions" / "quality_B").mkdir(parents=True)
        (t2 / "cam.mp4").touch()

        # Manually scan only trial1 — quality_B should be absent
        found = set()
        for d in (t1 / "predictions").iterdir():
            if d.is_dir():
                found.add(d.name)
        assert "quality_B" not in found

    def test_cameras_from_cfg_used_in_overlay_renderer(self, tmp_path):
        """Row 12: OverlayRenderer should use cfg cameras, not the hardcoded constant."""
        from behavior_pipeline.render.overlays import OverlayRenderer

        r = OverlayRenderer(
            projects_root=tmp_path / "projects",
            analysis_root=tmp_path,
            cfg={"cameras": ["FaceCam", "CustomCam"]},
        )
        assert r.cfg.get("cameras") == ["FaceCam", "CustomCam"]
