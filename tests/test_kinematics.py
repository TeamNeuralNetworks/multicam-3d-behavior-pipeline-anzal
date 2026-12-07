"""
tests/test_kinematics.py
=========================
Unit tests for behavior_pipeline.analytics.kinematics

Covers:
    - plot_3d_trajectory: serial path argument passing
    - plot_3d_trajectory: parallel path flag
    - plot_3d_trajectory: anipose_viz guard (requires anipose_project_dir)
    - _render_anipose: missing directory raises FileNotFoundError
    - _render_anipose: missing config raises FileNotFoundError
    - _load_coords: correct shape and forward-fill
    - _compute_axis_limits: NaN-safe limits
"""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock


@pytest.fixture()
def minimal_pose_csv(tmp_path):
    """Create a minimal pose-3d CSV with 3 body-parts × 3 axes."""
    bps = ["head_bar", "left_paw", "right_paw"]
    n   = 50
    data = {}
    for bp in bps:
        data[f"{bp}_x"] = np.random.rand(n)
        data[f"{bp}_y"] = np.random.rand(n)
        data[f"{bp}_z"] = np.random.rand(n)
    df = pd.DataFrame(data)
    csv_path = tmp_path / "trial_.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture()
def minimal_pose_csv_with_nans(tmp_path):
    """CSV with some NaN values to test forward-fill."""
    bps = ["head_bar", "left_paw", "right_paw"]
    data = {}
    for bp in bps:
        arr = np.random.rand(30)
        arr[5:8] = np.nan
        data[f"{bp}_x"] = arr
        data[f"{bp}_y"] = np.random.rand(30)
        data[f"{bp}_z"] = np.random.rand(30)
    df = pd.DataFrame(data)
    csv_path = tmp_path / "trial_nan.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


class TestLoadCoords:
    def test_correct_shape(self, minimal_pose_csv):
        from behavior_pipeline.analytics.kinematics import _load_coords
        coords, n = _load_coords(minimal_pose_csv, ["head_bar", "left_paw", "right_paw"])
        assert n == 50
        assert coords["head_bar"].shape == (50, 3)

    def test_missing_pose_rows_remain_missing(self, minimal_pose_csv_with_nans):
        from behavior_pipeline.analytics.kinematics import _load_coords
        coords, n = _load_coords(minimal_pose_csv_with_nans, ["head_bar"])
        assert np.isnan(coords["head_bar"]).all(axis=1).any()

    def test_missing_requested_bodypart_raises_clear_error(self, minimal_pose_csv):
        from behavior_pipeline.analytics.kinematics import _load_coords
        with pytest.raises(ValueError, match="Bodypart.*missing.*left_paw_missing"):
            _load_coords(minimal_pose_csv, ["head_bar", "left_paw_missing"])


class TestComputeAxisLimits:
    def test_returns_correct_axes(self, minimal_pose_csv):
        from behavior_pipeline.analytics.kinematics import _load_coords, _compute_axis_limits
        coords, _ = _load_coords(minimal_pose_csv, ["head_bar", "left_paw"])
        limits = _compute_axis_limits(coords, ["head_bar", "left_paw"])
        assert set(limits.keys()) == {"x", "y", "z"}

    def test_nan_safe(self):
        from behavior_pipeline.analytics.kinematics import _compute_axis_limits
        coords = {
            "bp1": np.array([[np.nan, 1.0, 2.0], [3.0, 4.0, 5.0]]),
        }
        limits = _compute_axis_limits(coords, ["bp1"])
        assert np.isfinite(limits["x"][0])  # nanmin skips NaN


class TestDisplayOrientation:
    def test_orients_headbar_toes_and_right_side(self):
        from behavior_pipeline.analytics.kinematics import (
            _median_point,
            _orient_coords_for_display,
        )

        coords = {
            "head_bar": np.array([[0.0, 0.0, -5.0], [0.1, 0.0, -5.1]]),
            "left_toe": np.array([[-2.0, 1.0, 2.0], [-2.0, 1.1, 2.1]]),
            "right_toe": np.array([[-2.0, -1.0, 4.0], [-2.0, -1.1, 4.1]]),
        }
        bodyparts = ["head_bar", "left_toe", "right_toe"]

        out = _orient_coords_for_display(coords, bodyparts)
        head = _median_point(out, "head_bar")
        left = _median_point(out, "left_toe")
        right = _median_point(out, "right_toe")
        toe_mid = (left + right) / 2.0

        assert head[2] > toe_mid[2]
        assert abs((right - left)[2]) < 1e-6
        assert toe_mid[0] > head[0]
        assert right[1] > left[1]


class TestAniposeVizGuard:
    def test_anipose_viz_without_dir_raises(self, minimal_pose_csv):
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
        with pytest.raises(ValueError, match="anipose_project_dir is required"):
            plot_3d_trajectory(
                input_csv=minimal_pose_csv,
                anipose_viz=True,
                anipose_project_dir=None,
            )

    def test_anipose_viz_with_missing_dir_raises(self, tmp_path, minimal_pose_csv):
        from behavior_pipeline.analytics.kinematics import _render_anipose
        with pytest.raises(FileNotFoundError, match="not found"):
            _render_anipose(tmp_path / "nonexistent_anipose_project")

    def test_anipose_viz_with_no_config_raises(self, tmp_path, minimal_pose_csv):
        from behavior_pipeline.analytics.kinematics import _render_anipose
        # Directory exists but no config.toml or config.yaml
        project_dir = tmp_path / "empty_anipose"
        project_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="config.toml"):
            _render_anipose(project_dir)

    def test_anipose_viz_delegates_to_subprocess(self, tmp_path, minimal_pose_csv):
        from behavior_pipeline.analytics.kinematics import _render_anipose
        project_dir = tmp_path / "valid_anipose"
        project_dir.mkdir()
        (project_dir / "config.toml").write_text("[project]\ncameras = []\n")

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _render_anipose(project_dir)
            mock_run.assert_called_once()
            cmd = mock_run.call_args[0][0]
            assert cmd == ["anipose", "run-viz"]


class TestPlot3DTrajectory:
    def test_missing_input_csv_raises(self, tmp_path):
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
        with pytest.raises(FileNotFoundError):
            plot_3d_trajectory(input_csv=tmp_path / "missing.csv")

    def test_parallel_flag_dispatches_to_parallel_render(self, minimal_pose_csv, tmp_path):
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
        with patch("behavior_pipeline.analytics.kinematics._render_parallel") as mock_par:
            with patch("behavior_pipeline.analytics.kinematics._render_serial") as mock_ser:
                plot_3d_trajectory(
                    input_csv=minimal_pose_csv,
                    out_dir=tmp_path / "out",
                    parallel=True,
                    fps=60,
                )
                mock_par.assert_called_once()
                mock_ser.assert_not_called()

    def test_serial_flag_dispatches_to_serial_render(self, minimal_pose_csv, tmp_path):
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
        with patch("behavior_pipeline.analytics.kinematics._render_parallel") as mock_par:
            with patch("behavior_pipeline.analytics.kinematics._render_serial") as mock_ser:
                plot_3d_trajectory(
                    input_csv=minimal_pose_csv,
                    out_dir=tmp_path / "out",
                    parallel=False,
                    fps=60,
                )
                mock_ser.assert_called_once()
                mock_par.assert_not_called()

    def test_anipose_viz_dispatches_to_anipose(self, tmp_path, minimal_pose_csv):
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
        project_dir = tmp_path / "anipose_proj"
        project_dir.mkdir()
        (project_dir / "config.toml").write_text("[project]\n")

        with patch("behavior_pipeline.analytics.kinematics._render_anipose") as mock_ani:
            plot_3d_trajectory(
                input_csv=minimal_pose_csv,
                anipose_viz=True,
                anipose_project_dir=project_dir,
            )
            mock_ani.assert_called_once_with(project_dir)

    def test_sidecar_metadata_is_passed_to_renderers(self, tmp_path, minimal_pose_csv):
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
        import json
        
        # Create a sidecar file next to the minimal_pose_csv
        sidecar_path = minimal_pose_csv.with_name(f"{minimal_pose_csv.stem}.metadata.json")
        with open(sidecar_path, "w", encoding="utf-8") as f:
            json.dump({"model_tag": "test_metadata_tag", "fps": 37}, f)
            
        with patch("behavior_pipeline.analytics.kinematics._render_serial") as mock_ser:
            plot_3d_trajectory(
                input_csv=minimal_pose_csv,
                out_dir=tmp_path / "out",
                parallel=False,
            )
            # Assert _render_serial was called and the kwarg metadata was passed with the parsed dict
            mock_ser.assert_called_once()
            _, kwargs = mock_ser.call_args
            assert kwargs["fps"] == 37
            assert "metadata" in kwargs
            assert kwargs["metadata"] == {"model_tag": "test_metadata_tag", "fps": 37}

    def test_infers_available_bodyparts_when_defaults_are_missing(self, tmp_path):
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory

        n = 5
        csv_path = tmp_path / "_eks.csv"
        pd.DataFrame(
            {
                "head_bar_x": np.arange(n),
                "head_bar_y": np.arange(n) + 1,
                "head_bar_z": np.arange(n) + 2,
                "right_paw_x": np.arange(n) + 3,
                "right_paw_y": np.arange(n) + 4,
                "right_paw_z": np.arange(n) + 5,
                "fnum": np.arange(n),
            }
        ).to_csv(csv_path, index=False)

        with patch("behavior_pipeline.analytics.kinematics._render_static_plot") as mock_static:
            with patch("behavior_pipeline.analytics.kinematics._render_serial") as mock_serial:
                plot_3d_trajectory(
                    input_csv=csv_path,
                    out_dir=tmp_path / "out",
                    parallel=False,
                    fps=60,
                )

        assert mock_static.call_args.args[3] == ["head_bar", "right_paw"]
        assert mock_serial.call_args.args[3] == ["head_bar", "right_paw"]

    def test_drops_bodyparts_with_no_finite_3d_rows_before_rendering(self, tmp_path):
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory

        n = 5
        csv_path = tmp_path / "_eks.csv"
        pd.DataFrame(
            {
                "head_bar_x": np.arange(n),
                "head_bar_y": np.arange(n) + 1,
                "head_bar_z": np.arange(n) + 2,
                "right_paw_x": np.arange(n) + 3,
                "right_paw_y": np.arange(n) + 4,
                "right_paw_z": [np.nan] * n,
            }
        ).to_csv(csv_path, index=False)

        with patch("behavior_pipeline.analytics.kinematics._render_static_plot") as mock_static:
            with patch("behavior_pipeline.analytics.kinematics._render_serial") as mock_serial:
                plot_3d_trajectory(
                    input_csv=csv_path,
                    out_dir=tmp_path / "out",
                    parallel=False,
                    fps=60,
                )

        assert mock_static.call_args.args[3] == ["head_bar"]
        assert mock_serial.call_args.args[3] == ["head_bar"]

    def test_all_nan_pose3d_fails_before_static_plot(self, tmp_path):
        from behavior_pipeline.analytics.kinematics import plot_3d_trajectory

        n = 5
        csv_path = tmp_path / "_eks.csv"
        pd.DataFrame(
            {
                "head_bar_x": [np.nan] * n,
                "head_bar_y": [np.nan] * n,
                "head_bar_z": [np.nan] * n,
                "right_paw_x": [np.nan] * n,
                "right_paw_y": [np.nan] * n,
                "right_paw_z": [np.nan] * n,
            }
        ).to_csv(csv_path, index=False)

        with patch("behavior_pipeline.analytics.kinematics._render_static_plot") as mock_static:
            with pytest.raises(ValueError, match="Finite row counts"):
                plot_3d_trajectory(
                    input_csv=csv_path,
                    out_dir=tmp_path / "out",
                    parallel=False,
                    fps=60,
                )

        mock_static.assert_not_called()
