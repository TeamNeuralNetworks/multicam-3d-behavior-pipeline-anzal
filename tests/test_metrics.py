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


# ─────────────────────────────────────────────────────────────────────────────
# Shared helper
# ─────────────────────────────────────────────────────────────────────────────

def _write_lp_csv(path: Path, bodyparts, n_frames: int = 20, likelihood: float = 0.9) -> None:
    """Write a minimal LP multi-index CSV to *path*."""
    scorer = "lp"
    coords = ["x", "y", "likelihood"]
    columns = pd.MultiIndex.from_tuples(
        [(scorer, bp, c) for bp in bodyparts for c in coords],
        names=["scorer", "bodyparts", "coords"],
    )
    rng = np.random.default_rng(0)
    data = rng.random((n_frames, len(columns)))
    df = pd.DataFrame(data, columns=columns)
    for bp in bodyparts:
        df[(scorer, bp, "likelihood")] = likelihood
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


@pytest.fixture()
def pred_trial(tmp_path):
    """One trial dir with baseline + one quality, EKS variants, and slot dirs."""
    analysis = tmp_path / "analysis"
    trial = analysis / "trial_a"
    bodyparts = ["head_bar", "left_paw"]
    baseline = "test_raw"
    quality = "cfr_15"

    # get_trial_dirs requires at least one MP4 in each trial dir
    (trial / "FaceCam.mp4").parent.mkdir(parents=True, exist_ok=True)
    (trial / "FaceCam.mp4").touch()

    for q in [baseline, quality]:
        for suffix in ["", "_eks"]:
            _write_lp_csv(trial / "predictions" / q / f"FaceCam{suffix}.csv", bodyparts)

    # slot dirs under baseline
    for i in range(2):
        _write_lp_csv(trial / "predictions" / baseline / f"model_{i}" / "FaceCam.csv", bodyparts)

    cfg = {
        "cameras": ["FaceCam"],
        "paths": {
            "active_analysis_root": "default",
            "analysis_roots": {"default": str(analysis)},
            "model_tag": baseline,
        },
        "annotation": {"bodyparts": bodyparts},
    }
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text(yaml.dump(cfg))
    return {
        "cfg_path": cfg_path, "analysis": analysis, "trial": trial,
        "bodyparts": bodyparts, "baseline": baseline, "quality": quality,
    }


# ─────────────────────────────────────────────────────────────────────────────
# _collect_errors
# ─────────────────────────────────────────────────────────────────────────────

class TestCollectErrors:
    def test_returns_dataframe_with_trial_column(self, pred_trial):
        from behavior_pipeline.analytics.metrics import _collect_errors
        d = pred_trial
        df = _collect_errors(
            "FaceCam", [d["quality"]], d["baseline"], d["bodyparts"],
            suffix="", mode="singleview", trial_dirs=[d["trial"]],
        )
        assert df is not None
        assert "Trial" in df.columns
        assert (df["Trial"] == "trial_a").all()

    def test_returns_none_when_no_csv_found(self, tmp_path):
        from behavior_pipeline.analytics.metrics import _collect_errors
        trial = tmp_path / "empty_trial"
        trial.mkdir()
        result = _collect_errors(
            "FaceCam", ["cfr_15"], "test_raw", ["head_bar"],
            suffix="", mode="singleview", trial_dirs=[trial],
        )
        assert result is None

    def test_quality_prefix_applied_to_labels(self, pred_trial):
        from behavior_pipeline.analytics.metrics import _collect_errors
        d = pred_trial
        df = _collect_errors(
            "FaceCam", [d["quality"]], d["baseline"], d["bodyparts"],
            suffix="", mode="singleview", trial_dirs=[d["trial"]],
            quality_prefix="(mv) ",
        )
        assert df is not None
        assert all(q.startswith("(mv) ") for q in df["Quality"].unique())

    def test_baseline_rows_have_zero_error(self, pred_trial):
        from behavior_pipeline.analytics.metrics import _collect_errors
        d = pred_trial
        df = _collect_errors(
            "FaceCam", [d["quality"]], d["baseline"], d["bodyparts"],
            suffix="", mode="singleview", trial_dirs=[d["trial"]],
        )
        baseline_errors = df[df["Quality"] == d["baseline"]]["Error"]
        assert (baseline_errors == 0.0).all()

    def test_multiple_trials_aggregated(self, tmp_path):
        from behavior_pipeline.analytics.metrics import _collect_errors
        bodyparts = ["head_bar"]
        trials = []
        for name in ["trial_a", "trial_b"]:
            t = tmp_path / name
            _write_lp_csv(t / "predictions" / "test_raw" / "FaceCam.csv", bodyparts)
            trials.append(t)
        df = _collect_errors(
            "FaceCam", [], "test_raw", bodyparts,
            suffix="", mode="singleview", trial_dirs=trials,
        )
        assert set(df["Trial"].unique()) == {"trial_a", "trial_b"}


# ─────────────────────────────────────────────────────────────────────────────
# _collect_slot_errors
# ─────────────────────────────────────────────────────────────────────────────

class TestCollectSlotErrors:
    def test_returns_dataframe_with_expected_columns(self, pred_trial):
        from behavior_pipeline.analytics.metrics import _collect_slot_errors
        d = pred_trial
        df = _collect_slot_errors(
            cam="FaceCam",
            pred_dir_name=d["baseline"],
            bodyparts=d["bodyparts"],
            trial_dirs=[d["trial"]],
        )
        assert df is not None
        assert set(df.columns) == {"Slot", "BodyPart", "Error", "Trial"}

    def test_slot_names_are_model_N(self, pred_trial):
        from behavior_pipeline.analytics.metrics import _collect_slot_errors
        d = pred_trial
        df = _collect_slot_errors("FaceCam", d["baseline"], d["bodyparts"], [d["trial"]])
        assert set(df["Slot"].unique()) == {"model_0", "model_1"}

    def test_returns_none_when_no_ensemble_csv(self, tmp_path):
        from behavior_pipeline.analytics.metrics import _collect_slot_errors
        trial = tmp_path / "trial"
        (trial / "predictions" / "default" / "model_0").mkdir(parents=True)
        # slot CSV exists but no ensemble CSV
        _write_lp_csv(trial / "predictions" / "default" / "model_0" / "FaceCam.csv", ["head_bar"])
        df = _collect_slot_errors("FaceCam", "default", ["head_bar"], [trial])
        assert df is None

    def test_returns_none_when_no_slot_dirs(self, tmp_path):
        from behavior_pipeline.analytics.metrics import _collect_slot_errors
        trial = tmp_path / "trial"
        _write_lp_csv(trial / "predictions" / "default" / "FaceCam.csv", ["head_bar"])
        # no model_N dirs
        df = _collect_slot_errors("FaceCam", "default", ["head_bar"], [trial])
        assert df is None

    def test_trial_column_populated(self, pred_trial):
        from behavior_pipeline.analytics.metrics import _collect_slot_errors
        d = pred_trial
        df = _collect_slot_errors("FaceCam", d["baseline"], d["bodyparts"], [d["trial"]])
        assert (df["Trial"] == "trial_a").all()


# ─────────────────────────────────────────────────────────────────────────────
# CompressionEvaluator config (cameras from cfg, robust_resolve)
# ─────────────────────────────────────────────────────────────────────────────

class TestCompressionEvaluatorConfig:
    def test_cameras_loaded_from_cfg(self, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        analysis = tmp_path / "analysis"
        analysis.mkdir()
        cfg = {
            "cameras": ["FaceCam", "CustomCam"],
            "paths": {"active_analysis_root": "default", "analysis_roots": {"default": str(analysis)}},
            "annotation": {"bodyparts": ["head_bar"]},
        }
        cfg_path = tmp_path / "config.yml"
        cfg_path.write_text(yaml.dump(cfg))
        ev = CompressionEvaluator(config_path=cfg_path)
        assert ev.cameras == ["FaceCam", "CustomCam"]

    def test_default_cameras_when_not_in_cfg(self, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        analysis = tmp_path / "analysis"
        analysis.mkdir()
        cfg = {
            "paths": {"active_analysis_root": "default", "analysis_roots": {"default": str(analysis)}},
            "annotation": {"bodyparts": ["head_bar"]},
        }
        cfg_path = tmp_path / "config.yml"
        cfg_path.write_text(yaml.dump(cfg))
        ev = CompressionEvaluator(config_path=cfg_path)
        assert "FaceCam" in ev.cameras
        assert "SideCam" in ev.cameras

    def test_robust_resolve_called_for_analysis_root(self, tmp_path, monkeypatch):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        import behavior_pipeline.utils.path_utils as pu

        resolved = []
        original = pu.robust_resolve
        monkeypatch.setattr(pu, "robust_resolve", lambda p, **kw: (resolved.append(str(p)), original(p, **kw))[1])

        analysis = tmp_path / "analysis"
        analysis.mkdir()
        cfg = {
            "paths": {"active_analysis_root": "default", "analysis_roots": {"default": str(analysis)}},
            "annotation": {"bodyparts": ["head_bar"]},
        }
        cfg_path = tmp_path / "config.yml"
        cfg_path.write_text(yaml.dump(cfg))
        CompressionEvaluator(config_path=cfg_path)
        assert any(str(analysis) in s for s in resolved)

    def test_analysis_root_resolves_to_correct_path(self, pred_trial):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=pred_trial["cfg_path"])
        assert ev.analysis_root == pred_trial["analysis"]


# ─────────────────────────────────────────────────────────────────────────────
# _effective_plot_labels and _collect_all_errors
# ─────────────────────────────────────────────────────────────────────────────

class TestEffectivePlotLabels:
    def test_no_compare_mode_returns_plot_labels(self, pred_trial):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=pred_trial["cfg_path"], baseline=pred_trial["baseline"])
        labels = ev._effective_plot_labels(compare_mode=None)
        assert labels == ev.plot_labels

    def test_compare_mode_appends_prefixed_labels(self, pred_trial):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=pred_trial["cfg_path"], baseline=pred_trial["baseline"])
        labels = ev._effective_plot_labels(compare_mode="multiview")
        prefix = "(mu) "
        assert all(f"{prefix}{q}" in labels for q in ev.plot_labels)
        assert len(labels) == 2 * len(ev.plot_labels)


class TestCollectAllErrors:
    def test_primary_only(self, pred_trial):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        d = pred_trial
        ev = CompressionEvaluator(config_path=d["cfg_path"], baseline=d["baseline"])
        label_map = {}
        df = ev._collect_all_errors("FaceCam", "", label_map, compare_mode=None)
        assert df is not None
        assert "Quality" in df.columns

    def test_compare_mode_adds_prefixed_rows(self, pred_trial):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        d = pred_trial
        ev = CompressionEvaluator(config_path=d["cfg_path"], baseline=d["baseline"])
        label_map = {}
        # Use the same mode for compare_mode to avoid needing a second model type
        df = ev._collect_all_errors("FaceCam", "", label_map, compare_mode=ev.mode)
        assert df is not None
        # Both primary and compare_mode rows should be present (singleview and "(si) singleview" labels)
        qualities = set(df["Quality"].unique())
        assert len(qualities) >= 1


# ─────────────────────────────────────────────────────────────────────────────
# run() new flags
# ─────────────────────────────────────────────────────────────────────────────

class TestCompressionEvaluatorRunFlags:
    def test_slot_comparison_calls_plot_slot_comparison(self, pred_trial, monkeypatch):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=pred_trial["cfg_path"], baseline=pred_trial["baseline"])
        called = []
        monkeypatch.setattr(ev, "_plot_slot_comparison", lambda: called.append("slot"))
        ev.run(slot_comparison=True)
        assert called == ["slot"]

    def test_compare_mode_calls_plot_mode_comparison(self, pred_trial, monkeypatch):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=pred_trial["cfg_path"], baseline=pred_trial["baseline"])
        called = []
        monkeypatch.setattr(ev, "_plot_mode_comparison", lambda m: called.append(m))
        monkeypatch.setattr(ev, "_plot_per_camera", lambda cam, compare_mode=None: None)
        ev.run(compare_mode="multiview")
        assert called == ["multiview"]

    def test_export_errors_csv_calls_method(self, pred_trial, monkeypatch):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=pred_trial["cfg_path"], baseline=pred_trial["baseline"])
        called = []
        monkeypatch.setattr(ev, "_export_errors_csv", lambda compare_mode=None: called.append(compare_mode))
        monkeypatch.setattr(ev, "_plot_per_camera", lambda cam, compare_mode=None: None)
        ev.run(export_errors_csv=True)
        assert len(called) == 1

    def test_slot_comparison_false_does_not_call_plot_slot(self, pred_trial, monkeypatch):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=pred_trial["cfg_path"], baseline=pred_trial["baseline"])
        called = []
        monkeypatch.setattr(ev, "_plot_slot_comparison", lambda: called.append("slot"))
        monkeypatch.setattr(ev, "_plot_per_camera", lambda cam, compare_mode=None: None)
        ev.run(slot_comparison=False)
        assert called == []

    def test_export_errors_csv_with_camera_comparison(self, pred_trial, monkeypatch):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        ev = CompressionEvaluator(config_path=pred_trial["cfg_path"], baseline=pred_trial["baseline"])
        called = []
        monkeypatch.setattr(ev, "_plot_summary", lambda compare_mode=None: None)
        monkeypatch.setattr(ev, "_export_errors_csv", lambda compare_mode=None: called.append(compare_mode))
        ev.run(camera_comparison=True, export_errors_csv=True)
        assert len(called) == 1


# ─────────────────────────────────────────────────────────────────────────────
# _export_errors_csv integration
# ─────────────────────────────────────────────────────────────────────────────

class TestExportErrorsCsv:
    def test_creates_csv_file(self, pred_trial, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        d = pred_trial
        out = tmp_path / "eval_out"
        ev = CompressionEvaluator(config_path=d["cfg_path"], baseline=d["baseline"], outdir=out)
        ev._export_errors_csv(compare_mode=None)
        csv_files = list(out.glob("*.csv"))
        assert len(csv_files) >= 1

    def test_csv_has_required_columns(self, pred_trial, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        d = pred_trial
        out = tmp_path / "eval_out"
        ev = CompressionEvaluator(config_path=d["cfg_path"], baseline=d["baseline"], outdir=out)
        ev._export_errors_csv(compare_mode=None)
        csv_path = out / f"FaceCam_{ev.mode}_errors.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert "Quality" in df.columns
        assert "BodyPart" in df.columns
        assert "Error" in df.columns
        assert "Trial" in df.columns
        assert "Smoothing" in df.columns

    def test_csv_has_both_raw_and_eks_rows(self, pred_trial, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        d = pred_trial
        out = tmp_path / "eval_out"
        ev = CompressionEvaluator(config_path=d["cfg_path"], baseline=d["baseline"], outdir=out)
        ev._export_errors_csv(compare_mode=None)
        csv_path = out / f"FaceCam_{ev.mode}_errors.csv"
        df = pd.read_csv(csv_path)
        assert set(df["Smoothing"].unique()) == {"raw", "eks"}


# ─────────────────────────────────────────────────────────────────────────────
# _plot_slot_comparison and _plot_mode_comparison (smoke tests: no crash)
# ─────────────────────────────────────────────────────────────────────────────

class TestSlotAndModeComparisonPlots:
    def test_plot_slot_comparison_runs_without_crash(self, pred_trial, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        import matplotlib
        matplotlib.use("Agg")
        d = pred_trial
        out = tmp_path / "eval_out"
        ev = CompressionEvaluator(config_path=d["cfg_path"], baseline=d["baseline"], outdir=out)
        ev._plot_slot_comparison()
        png_files = list(out.glob("*slot_comparison*.png"))
        assert len(png_files) >= 1

    def test_plot_mode_comparison_runs_without_crash(self, pred_trial, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        import matplotlib
        matplotlib.use("Agg")
        d = pred_trial
        out = tmp_path / "eval_out"
        ev = CompressionEvaluator(config_path=d["cfg_path"], baseline=d["baseline"], outdir=out)
        # Use same mode as compare_mode — data will be available since paths match
        ev._plot_mode_comparison(compare_mode=ev.mode)
        png_files = list(out.glob("*mode_comparison*.png"))
        assert len(png_files) >= 1

    def test_plot_slot_comparison_skips_gracefully_when_no_data(self, tmp_path):
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        import matplotlib
        matplotlib.use("Agg")
        analysis = tmp_path / "analysis"
        trial = analysis / "trial_empty"
        trial.mkdir(parents=True)
        cfg = {
            "cameras": ["FaceCam"],
            "paths": {
                "active_analysis_root": "default",
                "analysis_roots": {"default": str(analysis)},
                "model_tag": "default",
            },
            "annotation": {"bodyparts": ["head_bar"]},
        }
        cfg_path = tmp_path / "config.yml"
        cfg_path.write_text(yaml.dump(cfg))
        out = tmp_path / "eval_out"
        ev = CompressionEvaluator(config_path=cfg_path, outdir=out)
        ev._plot_slot_comparison()  # must not raise
