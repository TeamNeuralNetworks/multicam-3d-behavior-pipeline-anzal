from pathlib import Path

import pandas as pd
import pytest

from behavior_pipeline.pipeline import format_utils


def test_eks_to_anipose_filters_paninski_diagnostic_columns(tmp_path):
    columns = pd.MultiIndex.from_tuples(
        [
            ("ensemble-kalman_tracker", "paw", "x"),
            ("ensemble-kalman_tracker", "paw", "y"),
            ("ensemble-kalman_tracker", "paw", "likelihood"),
            ("ensemble-kalman_tracker", "paw", "x_posterior_var"),
            ("ensemble-kalman_tracker", "paw", "y_posterior_var"),
        ],
        names=["scorer", "bodyparts", "coords"],
    )
    input_csv = tmp_path / "FaceCam_eks.csv"
    pd.DataFrame([[1.0, 2.0, 0.9, 0.1, 0.2]], columns=columns).to_csv(input_csv)

    output_h5 = format_utils.eks_to_anipose_h5(input_csv, tmp_path / "FaceCam_eks.h5")
    converted = pd.read_hdf(output_h5, key="df_with_missing")

    assert list(converted.columns.get_level_values("coords")) == ["x", "y", "likelihood"]
    assert list(converted.columns.get_level_values("scorer").unique()) == ["EKS"]
    assert converted.iloc[0].tolist() == [1.0, 2.0, 0.9]


def test_eks_to_anipose_fails_without_canonical_pose_columns(tmp_path):
    columns = pd.MultiIndex.from_tuples(
        [
            ("ensemble-kalman_tracker", "paw", "x_posterior_var"),
            ("ensemble-kalman_tracker", "paw", "y_posterior_var"),
        ],
        names=["scorer", "bodyparts", "coords"],
    )
    input_csv = tmp_path / "FaceCam_eks.csv"
    pd.DataFrame([[0.1, 0.2]], columns=columns).to_csv(input_csv)

    with pytest.raises(ValueError, match="No canonical Anipose pose columns"):
        format_utils.eks_to_anipose_h5(input_csv, tmp_path / "FaceCam_eks.h5")


def test_pyproject_declares_required_eks_dependency_and_active_testpaths():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")

    assert '"ensemble-kalman-smoother"' in text
    assert "testpaths = [\"tests\"]" in text
