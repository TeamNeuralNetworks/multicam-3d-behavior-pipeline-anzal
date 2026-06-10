from pathlib import Path

import pandas as pd
import pytest

from behavior_pipeline.pipeline.eks_smoother import smooth_ensemble_pose_csvs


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


def test_smooth_ensemble_pose_csvs_writes_mean_and_smoothed_outputs(tmp_path: Path):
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

    assert raw.iloc[0].tolist() == [2.0, 4.0, 0.7]
    assert raw.iloc[1].tolist() == [6.0, 8.0, 0.5]
    assert list(eks.columns) == list(raw.columns)
    assert len(eks) == len(raw)


def test_smooth_ensemble_pose_csvs_uses_disagreement_as_uncertainty(tmp_path: Path):
    csv1 = _prediction_csv(
        tmp_path / "model_0.csv",
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
    )
    csv2 = _prediction_csv(
        tmp_path / "model_1.csv",
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
    )
    csv3 = _prediction_csv(
        tmp_path / "model_2.csv",
        [[0.0, 0.0, 1.0], [30.0, 30.0, 1.0], [0.0, 0.0, 1.0]],
    )

    raw_out = tmp_path / "ensemble_raw.csv"
    eks_out = tmp_path / "ensemble_eks.csv"

    smooth_ensemble_pose_csvs(
        input_csvs=[csv1, csv2, csv3],
        ensemble_raw_csv=raw_out,
        output_csv=eks_out,
        smooth_param=1e-2,
    )

    raw = pd.read_csv(raw_out, header=[0, 1, 2], index_col=0)
    eks = pd.read_csv(eks_out, header=[0, 1, 2], index_col=0)
    x_col = ("scorer", "paw", "x")

    assert raw[x_col].iloc[1] == 10.0
    assert abs(eks[x_col].iloc[1] - raw[x_col].iloc[1]) > 1.0


def test_smooth_ensemble_pose_csvs_rejects_schema_mismatch(tmp_path: Path):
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
