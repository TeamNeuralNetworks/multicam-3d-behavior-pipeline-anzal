"""
tests/test_cli_render.py
=========================
CLI routing tests for `behavior-pipeline render`.

Covers:
    - Argument parsing: --quality (optional), --mode, --filter, --quality-markers
    - Default values: crf=15, gop=1, output-fps=30, likelihood-threshold=0.6
    - Dispatch to OverlayRenderer.render_single_view / render_multiview / render_quality_markers
    - --dry-run flag passes through to render_quality_markers
"""
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path


def _run_cli(*args):
    """Helper: parse CLI args without actually running any rendering."""
    import sys
    from behavior_pipeline.cli import main
    with patch("sys.argv", ["behavior-pipeline"] + list(args)):
        with patch("behavior_pipeline.cli._handle_render") as mock_handler:
            try:
                main()
            except SystemExit:
                pass
            return mock_handler


class TestRenderCLIParsing:
    def test_render_defaults(self):
        import sys
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "render"]):
            with patch("behavior_pipeline.cli._handle_render") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.quality is None
                assert args.mode == "singleview"
                assert args.filter == "both"
                assert args.crf == 15
                assert args.gop == 1
                assert args.output_fps == 30
                assert args.likelihood_threshold == 0.6
                assert args.quality_markers is False
                assert args.dry_run is False

    def test_render_explicit_quality(self):
        import sys
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "render", "--quality", "cfr_15_GOP_30"]):
            with patch("behavior_pipeline.cli._handle_render") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.quality == "cfr_15_GOP_30"

    def test_render_multiview_mode(self):
        import sys
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "render", "--mode", "multiview"]):
            with patch("behavior_pipeline.cli._handle_render") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.mode == "multiview"

    def test_render_filter_raw(self):
        import sys
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "render", "--filter", "raw"]):
            with patch("behavior_pipeline.cli._handle_render") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.filter == "raw"

    def test_render_quality_markers_flag(self):
        import sys
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "render", "--quality-markers"]):
            with patch("behavior_pipeline.cli._handle_render") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.quality_markers is True

    def test_render_dry_run_flag(self):
        import sys
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "render", "--quality-markers", "--dry-run"]):
            with patch("behavior_pipeline.cli._handle_render") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.dry_run is True

    def test_render_custom_crf_gop(self):
        import sys
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "render", "--crf", "23", "--gop", "30"]):
            with patch("behavior_pipeline.cli._handle_render") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.crf == 23
                assert args.gop == 30


class TestRenderDispatch:
    def test_single_view_render_called(self, tmp_path):
        import sys
        from behavior_pipeline.cli import _handle_render
        args = MagicMock()
        args.quality = None
        args.mode = "singleview"
        args.filter = "both"
        args.quality_markers = False
        args.config = tmp_path / "config.yml"
        args.projects_root = tmp_path
        args.crf = 15
        args.gop = 1
        args.output_fps = 30
        args.likelihood_threshold = 0.6
        cfg = {"paths": {"active_analysis_root": "default", "analysis_roots": {"default": str(tmp_path)}}}

        with patch("behavior_pipeline.render.overlays.OverlayRenderer") as MockRenderer:
            instance = MockRenderer.return_value
            _handle_render(args, cfg)
            instance.render_single_view.assert_called_once_with(mode="both")
            instance.render_multiview.assert_not_called()

    def test_multiview_render_called(self, tmp_path):
        import sys
        from behavior_pipeline.cli import _handle_render
        args = MagicMock()
        args.quality = None
        args.mode = "multiview"
        args.filter = "eks"
        args.quality_markers = False
        args.config = tmp_path / "config.yml"
        args.projects_root = tmp_path
        args.crf = 15
        args.gop = 1
        args.output_fps = 30
        args.likelihood_threshold = 0.6
        cfg = {"paths": {"active_analysis_root": "default", "analysis_roots": {"default": str(tmp_path)}}}

        with patch("behavior_pipeline.render.overlays.OverlayRenderer") as MockRenderer:
            instance = MockRenderer.return_value
            _handle_render(args, cfg)
            instance.render_multiview.assert_called_once_with(mode="eks")

    def test_quality_markers_called(self, tmp_path):
        import sys
        from behavior_pipeline.cli import _handle_render
        args = MagicMock()
        args.quality = None
        args.mode = "singleview"
        args.filter = "both"
        args.quality_markers = True
        args.config = tmp_path / "config.yml"
        args.projects_root = tmp_path
        args.crf = 15
        args.gop = 1
        args.output_fps = 30
        args.likelihood_threshold = 0.6
        args.dry_run = False
        cfg = {"paths": {"active_analysis_root": "default", "analysis_roots": {"default": str(tmp_path)}}}

        with patch("behavior_pipeline.render.overlays.OverlayRenderer") as MockRenderer:
            instance = MockRenderer.return_value
            _handle_render(args, cfg)
            instance.render_quality_markers.assert_called_once()
