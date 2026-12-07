"""
tests/test_cli_evaluate.py + tests/test_cli_visualize.py
==========================================================
Combined CLI routing tests for evaluate and visualize-3d subcommands.
"""
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# evaluate subcommand
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluateCLI:
    def test_evaluate_defaults(self):
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "evaluate"]):
            with patch("behavior_pipeline.cli._handle_evaluate") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.metric == "compression"
                assert args.mode == "singleview"
                assert args.baseline == "test_raw"
                assert args.outdir == Path("outputs/evaluation")
                assert args.camera_comparison is False
                assert args.model_comparison is False

    def test_evaluate_gradient_metric(self):
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "evaluate", "--metric", "gradient"]):
            with patch("behavior_pipeline.cli._handle_evaluate") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.metric == "gradient"

    def test_evaluate_camera_comparison_flag(self):
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "evaluate", "--camera-comparison"]):
            with patch("behavior_pipeline.cli._handle_evaluate") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.camera_comparison is True

    def test_evaluate_model_comparison_flag(self):
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "evaluate", "--model-comparison"]):
            with patch("behavior_pipeline.cli._handle_evaluate") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.model_comparison is True

    def test_evaluate_multiview_mode(self):
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "evaluate", "--mode", "multiview"]):
            with patch("behavior_pipeline.cli._handle_evaluate") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.mode == "multiview"

    def test_evaluate_compression_calls_evaluator(self, tmp_path):
        import yaml
        from behavior_pipeline.cli import _handle_evaluate

        cfg = {
            "paths": {"analysis_roots": {"test_raw": "", "cfr15": ""}},
            "annotation": {"bodyparts": ["head_bar"]},
        }
        cfg_path = tmp_path / "config.yml"
        cfg_path.write_text(yaml.dump(cfg))

        args = MagicMock()
        args.metric = "compression"
        args.config = cfg_path
        args.mode = "singleview"
        args.baseline = "test_raw"
        args.outdir = tmp_path / "eval"
        args.camera_comparison = False
        args.model_comparison = False
        args.slot_comparison = False
        args.export_errors_csv = False
        args.compare_mode = None

        with patch("behavior_pipeline.analytics.metrics.CompressionEvaluator") as MockEval:
            instance = MockEval.return_value
            _handle_evaluate(args, cfg)
            instance.run.assert_called_once_with(
                camera_comparison=False,
                model_comparison=False,
                slot_comparison=False,
                export_errors_csv=False,
                compare_mode=None,
            )

    def test_evaluate_gradient_calls_static_plot(self, tmp_path):
        from behavior_pipeline.cli import _handle_evaluate

        args = MagicMock()
        args.metric = "gradient"
        args.input_csv = tmp_path / "trial_.csv"
        args.outdir = tmp_path / "out"

        with patch("behavior_pipeline.analytics.metrics.generate_static_gradient_plot") as mock_plot:
            _handle_evaluate(args, {})
            mock_plot.assert_called_once_with(
                input_csv=args.input_csv,
                out_dir=args.outdir,
            )


# ─────────────────────────────────────────────────────────────────────────────
# visualize-3d subcommand
# ─────────────────────────────────────────────────────────────────────────────

class TestVisualize3DCLI:
    def test_visualize_defaults(self, tmp_path):
        from behavior_pipeline.cli import main
        csv = tmp_path / "trial_.csv"
        csv.write_text("stub")
        with patch("sys.argv", ["behavior-pipeline", "visualize-3d", "--input", str(csv)]):
            with patch("behavior_pipeline.cli._handle_visualize_3d") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.parallel in (False, None)
                assert args.anipose_viz is False
                assert args.anipose_dir is None
                assert args.trail_len == 230
                assert args.outdir == Path("outputs/3d_triangulation")

    def test_visualize_parallel_flag(self, tmp_path):
        from behavior_pipeline.cli import main
        csv = tmp_path / "trial_.csv"
        csv.write_text("stub")
        with patch("sys.argv", [
            "behavior-pipeline", "visualize-3d", "--input", str(csv), "--parallel"
        ]):
            with patch("behavior_pipeline.cli._handle_visualize_3d") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.parallel is True

    def test_visualize_anipose_viz_flag(self, tmp_path):
        from behavior_pipeline.cli import main
        csv = tmp_path / "trial_.csv"
        anipose_dir = tmp_path / "anipose"
        csv.write_text("stub")
        with patch("sys.argv", [
            "behavior-pipeline", "visualize-3d", "--input", str(csv),
            "--anipose-viz", "--anipose-dir", str(anipose_dir),
        ]):
            with patch("behavior_pipeline.cli._handle_visualize_3d") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.anipose_viz is True
                assert args.anipose_dir == anipose_dir

    def test_visualize_anipose_viz_without_dir_exits(self, tmp_path):
        """_handle_visualize_3d should call sys.exit(1) if anipose_viz but no anipose_dir."""
        import sys
        from behavior_pipeline.cli import _handle_visualize_3d

        args = MagicMock()
        args.anipose_viz = True
        args.anipose_dir = None
        args.input = tmp_path / "trial_.csv"
        args.outdir = tmp_path / "out"
        args.trail_len = 230
        args.fps = 60.0
        args.parallel = False
        args.n_workers = None

        with pytest.raises(SystemExit):
            _handle_visualize_3d(args, {})

    def test_visualize_calls_plot_3d_trajectory(self, tmp_path):
        from behavior_pipeline.cli import _handle_visualize_3d

        csv = tmp_path / "trial_.csv"
        csv.write_text("stub")

        args = MagicMock()
        args.input = csv
        args.outdir = tmp_path / "out"
        args.trail_len = 230
        args.fps = 60.0
        args.parallel = True
        args.n_workers = 4
        args.anipose_viz = False
        args.anipose_dir = None

        with patch("behavior_pipeline.analytics.kinematics.plot_3d_trajectory") as mock_plot:
            _handle_visualize_3d(args, {})
            mock_plot.assert_called_once_with(
                input_csv=csv,
                out_dir=args.outdir,
                trail_len=230,
                fps=60.0,
                parallel=True,
                n_workers=4,
                anipose_viz=False,
                anipose_project_dir=None,
            )


# ─────────────────────────────────────────────────────────────────────────────
# New evaluate flags: --slot-comparison, --compare-mode, --export-errors-csv
# ─────────────────────────────────────────────────────────────────────────────

class TestNewEvaluateFlags:
    def test_slot_comparison_flag_parsed(self):
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "evaluate", "--slot-comparison"]):
            with patch("behavior_pipeline.cli._handle_evaluate") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.slot_comparison is True

    def test_compare_mode_flag_parsed(self):
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "evaluate", "--compare-mode", "multiview"]):
            with patch("behavior_pipeline.cli._handle_evaluate") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.compare_mode == "multiview"

    def test_export_errors_csv_flag_parsed(self):
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "evaluate", "--export-errors-csv"]):
            with patch("behavior_pipeline.cli._handle_evaluate") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.export_errors_csv is True

    def test_evaluate_defaults_include_new_flags(self):
        from behavior_pipeline.cli import main
        with patch("sys.argv", ["behavior-pipeline", "evaluate"]):
            with patch("behavior_pipeline.cli._handle_evaluate") as mock_h:
                main()
                args = mock_h.call_args[0][0]
                assert args.slot_comparison is False
                assert args.compare_mode is None
                assert args.export_errors_csv is False

    def test_handle_evaluate_passes_new_flags_to_run(self, tmp_path):
        import yaml
        from behavior_pipeline.cli import _handle_evaluate

        cfg = {
            "paths": {"analysis_roots": {"test_raw": "", "cfr15": ""}},
            "annotation": {"bodyparts": ["head_bar"]},
        }
        cfg_path = tmp_path / "config.yml"
        cfg_path.write_text(yaml.dump(cfg))

        args = MagicMock()
        args.metric = "compression"
        args.config = cfg_path
        args.mode = "singleview"
        args.baseline = "test_raw"
        args.outdir = tmp_path / "eval"
        args.camera_comparison = False
        args.model_comparison = False
        args.slot_comparison = True
        args.export_errors_csv = True
        args.compare_mode = "multiview"

        with patch("behavior_pipeline.analytics.metrics.CompressionEvaluator") as MockEval:
            instance = MockEval.return_value
            _handle_evaluate(args, cfg)
            instance.run.assert_called_once_with(
                camera_comparison=False,
                model_comparison=False,
                slot_comparison=True,
                export_errors_csv=True,
                compare_mode="multiview",
            )
