from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from behavior_pipeline.pipeline import eks_smoother
from behavior_pipeline.pipeline.eks_smoother import smooth_ensemble_pose_csvs


class FakeMarkerArray:
    def __init__(self, array, data_fields):
        self.array = np.asarray(array, dtype=float)
        self.data_fields = data_fields
        self.shape = self.array.shape

    def get_array(self, squeeze=False):
        return np.squeeze(self.array) if squeeze else self.array


def _prediction_csv(path: Path, rows: list[list[float]]) -> Path:
    columns = pd.MultiIndex.from_tuples(
        [
            ("scorer", "paw", "x"),
            ("scorer", "paw", "y"),
            ("scorer", "paw", "likelihood"),
        ],
        names=["scorer", "bodyparts", "coords"],
    )
    pd.DataFrame(rows, columns=columns).to_csv(path)
    return path


def _fake_paninski(monkeypatch):
    calls = {}

    def fake_ensemble(marker_array, avg_mode, var_mode):
        calls["ensemble_shape"] = marker_array.shape
        calls["ensemble_avg_mode"] = avg_mode
        calls["ensemble_var_mode"] = var_mode
        arr = marker_array.get_array()
        mean = np.nanmean(arr, axis=0, keepdims=True)
        return FakeMarkerArray(mean, data_fields=["x", "y", "likelihood"])

    def fake_smoother(
        marker_array,
        keypoint_names,
        smooth_param,
        avg_mode,
        var_mode,
    ):
        calls["smoother_shape"] = marker_array.shape
        calls["keypoint_names"] = keypoint_names
        calls["smooth_param"] = smooth_param
        calls["smoother_avg_mode"] = avg_mode
        calls["smoother_var_mode"] = var_mode
        arr = marker_array.get_array()
        mean = np.nanmean(arr, axis=0)[0]
        columns = pd.MultiIndex.from_product(
            [["ensemble-kalman_tracker"], keypoint_names, ["x", "y", "likelihood"]],
            names=["scorer", "bodyparts", "coords"],
        )
        return pd.DataFrame(mean.reshape(mean.shape[0], -1), columns=columns), [smooth_param]

    monkeypatch.setattr(
        eks_smoother,
        "_load_paninski_modules",
        lambda: (fake_smoother, FakeMarkerArray, fake_ensemble),
    )
    return calls


def test_smooth_ensemble_pose_csvs_calls_paninski_and_writes_outputs(monkeypatch, tmp_path: Path):
    calls = _fake_paninski(monkeypatch)
    csv1 = _prediction_csv(
        tmp_path / "model_0.csv",
        [[1.0, 3.0, 0.5], [5.0, 7.0, 0.7], [9.0, 11.0, 0.9]],
    )
    csv2 = _prediction_csv(
        tmp_path / "model_1.csv",
        [[3.0, 5.0, 0.9], [7.0, 9.0, 0.3], [11.0, 13.0, 0.5]],
    )
    raw_out = tmp_path / "ensemble_raw.csv"
    eks_out = tmp_path / "ensemble_eks.csv"

    smooth_ensemble_pose_csvs(
        input_csvs=[csv1, csv2],
        ensemble_raw_csv=raw_out,
        output_csv=eks_out,
        smooth_param=1e-2,
    )

    raw = pd.read_csv(raw_out, header=[0, 1, 2], index_col=0)
    eks = pd.read_csv(eks_out, header=[0, 1, 2], index_col=0)

    assert calls["smoother_shape"] == (2, 1, 3, 2, 3)
    assert calls["ensemble_shape"] == (2, 1, 3, 1, 3)
    assert calls["keypoint_names"] == ["paw", "paw_padding"]
    assert list(eks.columns.get_level_values("bodyparts").unique()) == ["paw"]
    assert calls["smoother_avg_mode"] == "mean"
    assert calls["ensemble_avg_mode"] == "mean"
    assert calls["smoother_var_mode"] == "confidence_weighted_var"
    assert raw.iloc[0].tolist() == [2.0, 4.0, 0.7]
    assert raw.iloc[1].tolist() == [6.0, 8.0, 0.5]
    assert list(eks.columns.get_level_values("coords")) == ["x", "y", "likelihood"]
    assert len(eks) == len(raw)


def test_smooth_ensemble_pose_csvs_rejects_schema_mismatch(monkeypatch, tmp_path: Path):
    _fake_paninski(monkeypatch)
    csv1 = _prediction_csv(tmp_path / "model_0.csv", [[1.0, 3.0, 0.5]])

    columns = pd.MultiIndex.from_tuples(
        [
            ("scorer", "nose", "x"),
            ("scorer", "nose", "y"),
            ("scorer", "nose", "likelihood"),
        ],
        names=["scorer", "bodyparts", "coords"],
    )
    csv2 = tmp_path / "model_1.csv"
    pd.DataFrame([[3.0, 5.0, 0.9]], columns=columns).to_csv(csv2)

    with pytest.raises(ValueError, match="schema mismatch"):
        smooth_ensemble_pose_csvs(
            input_csvs=[csv1, csv2],
            output_csv=tmp_path / "ensemble_eks.csv",
        )


def test_smooth_ensemble_pose_csvs_requires_paninski_package(monkeypatch, tmp_path: Path):
    csv1 = _prediction_csv(tmp_path / "model_0.csv", [[1.0, 3.0, 0.5]])

    def fake_import_module(name):
        raise ImportError(name)

    monkeypatch.setattr(eks_smoother.importlib, "import_module", fake_import_module)

    with pytest.raises(ImportError, match="ensemble-kalman-smoother"):
        smooth_ensemble_pose_csvs(
            input_csvs=[csv1],
            output_csv=tmp_path / "ensemble_eks.csv",
        )
