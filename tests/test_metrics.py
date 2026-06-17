"""
tests/test_metrics.py
======================
Unit tests for behavior_pipeline.analytics.metrics
"""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock
import yaml


@pytest.fixture()
def minimal_config(tmp_path):
    """Write a minimal config.yml and return its path."""
    analysis_root = tmp_path / "analysis"
    trial_dir = analysis_root / "2024" / "exp" / "trial"
    preds = trial_dir / "predictions"
    preds.mkdir(parents=True, exist_ok=True); (preds.parent / "cam.mp4").touch()
    (preds / "test_raw").mkdir()
    (preds / "test_raw" / "fake.csv").touch()
    (preds / "cfr_15_GOP_30").mkdir()
    (preds / "cfr_15_GOP_30" / "fake.csv").touch()

    cfg = {
        "paths": {
            "active_analysis_root": "default",
            "analysis_roots": {"default": str(analysis_root)}
        },
        "annotation": {"bodyparts": ["head_bar", "left_paw"]},
    }
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text(yaml.dump(cfg))
    return cfg_path


@pytest.fixture()
def minimal_lp_csv(tmp_path):
    """Create a minimal 3-level MultiIndex CSV for testing."""
    scorer = "lp"
    bodyparts = ["head_bar", "left_paw"]
    coords = ["x", "y", "likelihood"]
    columns = pd.MultiIndex.from_tuples(
        [(scorer, bp, c) for bp in bodyparts for c in coords],
        names=["scorer", "bodyparts", "coords"],
    )
    df = pd.DataFrame(
        np.random.rand(100, len(columns)),
        columns=columns,
    )
    # Force likelihoods above threshold for most rows
    for bp in bodyparts:
        df[(scorer, bp, "likelihood")] = 0.9
    csv_path = tmp_path / "preds.csv"
    df.to_csv(csv_path)
    return csv_path


class TestCompressionEvaluatorInit:
    def test_loads_config(self, minimal_config):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=minimal_config)
        assert ev.bodyparts == ["head_bar", "left_paw"]

    def test_missing_config_raises(self, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        with pytest.raises(FileNotFoundError):
            CompressionEvaluator(config_path=tmp_path / "missing.yml")

    def test_qualities_excludes_baseline(self, minimal_config):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=minimal_config, baseline="test_raw")
        assert "test_raw" not in ev.qualities
        assert "cfr_15_GOP_30" in ev.qualities

    def test_plot_labels_includes_baseline_first(self, minimal_config):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=minimal_config)
        assert ev.plot_labels[0] == "test_raw"

    def test_outdir_created(self, minimal_config, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        out = tmp_path / "new_eval_dir"
        CompressionEvaluator(config_path=minimal_config, outdir=out)
        assert out.exists()


class TestCSVHelpers:
    def test_parse_lp_csv_returns_dataframe(self, minimal_lp_csv):
        from behavior_pipeline.analytics.metrics import _parse_lp_csv
        result = _parse_lp_csv(minimal_lp_csv)
        assert result is not None
        df, meta = result
        assert isinstance(df, pd.DataFrame)
        assert isinstance(meta, dict)
        assert len(df) == 100

    def test_parse_lp_csv_loads_sidecar(self, minimal_lp_csv):
        from behavior_pipeline.analytics.metrics import _parse_lp_csv
        import json
        
        sidecar = minimal_lp_csv.with_name(f"{minimal_lp_csv.stem}.metadata.json")
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump({"model_tag": "sidecar_tester"}, f)
            
        result = _parse_lp_csv(minimal_lp_csv)
        assert result is not None
        _, meta = result
        assert meta.get("model_tag") == "sidecar_tester"

    def test_parse_lp_csv_missing_returns_none(self, tmp_path):
        from behavior_pipeline.analytics.metrics import _parse_lp_csv
        assert _parse_lp_csv(tmp_path / "missing.csv") is None

    def test_get_bodypart_coords_extracts_correctly(self, minimal_lp_csv):
        from behavior_pipeline.analytics.metrics import _parse_lp_csv, _get_bodypart_coords
        df, _ = _parse_lp_csv(minimal_lp_csv)
        x, y, lk = _get_bodypart_coords(df, "head_bar")
        assert len(x) == 100
        assert len(y) == 100
        assert len(lk) == 100
        assert all(lk > 0)

    def test_get_bodypart_coords_missing_raises(self, minimal_lp_csv):
        from behavior_pipeline.analytics.metrics import _parse_lp_csv, _get_bodypart_coords
        df, _ = _parse_lp_csv(minimal_lp_csv)
        with pytest.raises(ValueError, match="Could not find"):
            _get_bodypart_coords(df, "nonexistent_bodypart")


class TestRaincloudDataPrep:
    def test_raincloud_runs_without_display(self, tmp_path):
        """Raincloud plot should render without raising (matplotlib Agg backend)."""
        from behavior_pipeline.analytics.metrics import _raincloud_plot
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        df = pd.DataFrame({
            "Quality": ["raw"] * 50 + ["cfr15"] * 50,
            "Error": np.abs(np.random.randn(100)),
        })
        fig, ax = plt.subplots()
        _raincloud_plot(ax, df, "Quality", "Error", ["raw", "cfr15"])
        plt.close(fig)

    def test_raincloud_constant_values_handled(self, tmp_path):
        """Constant column (e.g. baseline = 0) should use dashed line, not crash."""
        from behavior_pipeline.analytics.metrics import _raincloud_plot
        import matplotlib.pyplot as plt
        df = pd.DataFrame({"Quality": ["raw"] * 20, "Error": [0.0] * 20})
        fig, ax = plt.subplots()
        _raincloud_plot(ax, df, "Quality", "Error", ["raw"])
        plt.close(fig)


class TestStaticGradientPlot:
    def test_generates_output_file(self, tmp_path):
        from behavior_pipeline.analytics.metrics import generate_static_gradient_plot

        # Create a minimal pose-3d CSV
        df = pd.DataFrame({
            "head_bar_x": np.random.rand(30),
            "head_bar_y": np.random.rand(30),
            "head_bar_z": np.random.rand(30),
            "left_paw_x": np.random.rand(30),
            "left_paw_y": np.random.rand(30),
            "left_paw_z": np.random.rand(30),
            "right_paw_x": np.random.rand(30),
            "right_paw_y": np.random.rand(30),
            "right_paw_z": np.random.rand(30),
        })
        csv_path = tmp_path / "trial_.csv"
        df.to_csv(csv_path, index=False)

        out_dir = tmp_path / "output"
        generate_static_gradient_plot(input_csv=csv_path, out_dir=out_dir)
        assert (out_dir / "3d_trajectory_static.png").exists()
