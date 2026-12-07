"""
Paninski Lab Ensemble Kalman Smoother integration.

Production smoothing in the behavior pipeline uses the official
``ensemble-kalman-smoother`` package.  This module only handles repository
CSV I/O and conversion into the package's ``MarkerArray`` representation.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from behavior_pipeline.utils.log_utils import run_summary

logger = logging.getLogger(__name__)

PANINSKI_EKS_FUNCTION = "eks.singlecam_smoother.ensemble_kalman_smoother_singlecam"


def _load_paninski_modules():
    """Return official Paninski EKS entry points or raise an actionable error."""
    try:
        singlecam = importlib.import_module("eks.singlecam_smoother")
        marker_array = importlib.import_module("eks.marker_array")
        core = importlib.import_module("eks.core")
    except ImportError as exc:
        raise ImportError(
            "The official Paninski Lab 'ensemble-kalman-smoother' package is required "
            "for `behavior-pipeline step eks`. Run this step in the "
            "'bp_lightning-pose-eks' environment or reinstall ensemble-kalman-smoother."
        ) from exc

    return (
        singlecam.ensemble_kalman_smoother_singlecam,
        marker_array.MarkerArray,
        core.ensemble,
    )


def _load_prediction_csv(input_csv: Path) -> tuple[pd.DataFrame, bool]:
    """Load a prediction CSV and return ``(dataframe, is_multiindex)``."""
    try:
        peek = pd.read_csv(input_csv, header=None, nrows=3, index_col=0)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Input CSV is completely empty: {input_csv}") from exc

    coord_values = {"x", "y", "z", "likelihood", "error", "nll"}
    if len(peek) < 3:
        is_multiindex = False
    else:
        row2_vals = {str(v).strip().lower() for v in peek.iloc[2].values}
        is_multiindex = str(peek.index[2]).lower() == "coords" or (
            bool(row2_vals & coord_values) and len(row2_vals) <= len(coord_values) + 2
        )

    if is_multiindex:
        return pd.read_csv(input_csv, header=[0, 1, 2], index_col=0), True
    return pd.read_csv(input_csv, index_col=0), False


def _validate_prediction_frames(frames: list[pd.DataFrame], csv_paths: list[Path]) -> None:
    base = frames[0]
    for frame in frames[1:]:
        if list(frame.columns) != list(base.columns):
            raise ValueError(f"Prediction CSV schema mismatch while ensembling: {csv_paths}")
        if list(frame.index) != list(base.index):
            raise ValueError(f"Prediction CSV frame index mismatch while ensembling: {csv_paths}")


def _multiindex_keypoints(frame: pd.DataFrame) -> tuple[str, list[str]]:
    scorers = frame.columns.get_level_values(0).unique().tolist()
    scorer = scorers[0] if scorers else "scorer"
    body_parts: list[str] = []
    for bp in frame.columns.get_level_values(1).tolist():
        if bp not in body_parts:
            body_parts.append(bp)
    return scorer, body_parts


def _flat_keypoints(frame: pd.DataFrame) -> list[str]:
    body_parts: list[str] = []
    for col in frame.columns:
        col = str(col)
        for suffix in ("_x", "_y", "_likelihood"):
            if col.endswith(suffix):
                bp = col[: -len(suffix)]
                if bp not in body_parts:
                    body_parts.append(bp)
    return body_parts


def _frames_to_marker_array(
    frames: list[pd.DataFrame],
    is_multiindex: bool,
    marker_array_class,
) -> tuple[object, list[str], str]:
    """Convert same-schema prediction frames to Paninski MarkerArray format."""
    if is_multiindex:
        scorer, keypoints = _multiindex_keypoints(frames[0])
    else:
        scorer = "scorer"
        keypoints = _flat_keypoints(frames[0])

    if not keypoints:
        raise ValueError("Prediction CSVs contain no x/y/likelihood keypoint columns.")

    n_models = len(frames)
    n_frames = len(frames[0])
    data = np.zeros((n_models, 1, n_frames, len(keypoints), 3), dtype=float)

    for model_idx, frame in enumerate(frames):
        numeric = frame.apply(pd.to_numeric, errors="coerce")
        for keypoint_idx, keypoint in enumerate(keypoints):
            if is_multiindex:
                x_col = (scorer, keypoint, "x")
                y_col = (scorer, keypoint, "y")
                likelihood_col = (scorer, keypoint, "likelihood")
            else:
                x_col = f"{keypoint}_x"
                y_col = f"{keypoint}_y"
                likelihood_col = f"{keypoint}_likelihood"

            if x_col not in numeric.columns or y_col not in numeric.columns:
                raise ValueError(f"Prediction CSV is missing x/y columns for keypoint '{keypoint}'.")

            data[model_idx, 0, :, keypoint_idx, 0] = numeric[x_col].to_numpy(dtype=float)
            data[model_idx, 0, :, keypoint_idx, 1] = numeric[y_col].to_numpy(dtype=float)
            if likelihood_col in numeric.columns:
                data[model_idx, 0, :, keypoint_idx, 2] = numeric[likelihood_col].to_numpy(dtype=float)
            else:
                data[model_idx, 0, :, keypoint_idx, 2] = 1.0

    return marker_array_class(data, data_fields=["x", "y", "likelihood"]), keypoints, scorer


def _marker_array_to_prediction_df(
    marker_array,
    keypoints: list[str],
    index: pd.Index,
    scorer: str,
    is_multiindex: bool,
    fields: tuple[str, ...] = ("x", "y", "likelihood"),
) -> pd.DataFrame:
    data_fields = list(getattr(marker_array, "data_fields", fields))
    arr = marker_array.get_array(squeeze=True)

    if arr.ndim == 2:
        arr = arr[:, None, :]
    elif arr.ndim == 4:
        arr = arr[0]

    values = []
    columns = []
    for keypoint_idx, keypoint in enumerate(keypoints):
        for field in fields:
            if field not in data_fields:
                continue
            field_idx = data_fields.index(field)
            values.append(arr[:, keypoint_idx, field_idx])
            if is_multiindex:
                columns.append((scorer, keypoint, field))
            else:
                columns.append(f"{keypoint}_{field}")

    matrix = np.vstack(values).T if values else np.empty((len(index), 0))
    if is_multiindex:
        column_index = pd.MultiIndex.from_tuples(
            columns,
            names=["scorer", "bodyparts", "coords"],
        )
    else:
        column_index = columns
    return pd.DataFrame(matrix, columns=column_index, index=index)


def smooth_pose_csv(
    input_csv: "str | Path",
    output_csv: "str | Path",
    smooth_param: float = 1e-2,
    coord_suffixes: Optional[List[str]] = None,
) -> Path:
    """Smooth a single prediction CSV using official Paninski Lab EKS."""
    return smooth_ensemble_pose_csvs(
        input_csvs=[input_csv],
        output_csv=output_csv,
        ensemble_raw_csv=None,
        smooth_param=smooth_param,
        coord_suffixes=coord_suffixes,
    )


def smooth_ensemble_pose_csvs(
    input_csvs: List["str | Path"],
    output_csv: "str | Path",
    ensemble_raw_csv: Optional["str | Path"] = None,
    smooth_param: float = 1e-2,
    coord_suffixes: Optional[List[str]] = None,
) -> Path:
    """Smooth model-slot prediction CSVs with official Paninski Lab EKS."""
    del coord_suffixes  # Paninski EKS smooths the standard x/y coordinate fields.

    if not input_csvs:
        raise FileNotFoundError("No prediction CSVs supplied for ensemble smoothing.")

    paninski_smoother, marker_array_class, paninski_ensemble = _load_paninski_modules()

    csv_paths = [Path(path).resolve() for path in input_csvs]
    for path in csv_paths:
        if not path.exists():
            raise FileNotFoundError(f"Input CSV not found: {path}")

    loaded = [_load_prediction_csv(path) for path in csv_paths]
    frames = [item[0] for item in loaded]
    is_multiindex = loaded[0][1]
    if any(item[1] != is_multiindex for item in loaded):
        raise ValueError(f"Mixed prediction CSV header styles cannot be ensembled: {csv_paths}")

    _validate_prediction_frames(frames, csv_paths)

    marker_array, keypoints, scorer = _frames_to_marker_array(
        frames=frames,
        is_multiindex=is_multiindex,
        marker_array_class=marker_array_class,
    )

    logger.info(
        "Applying Paninski Lab EKS to %d model prediction(s), %d keypoint(s) (smooth_param=%s)",
        len(csv_paths),
        len(keypoints),
        smooth_param,
    )

    ensemble_marker_array = paninski_ensemble(
        marker_array,
        avg_mode="mean",
        var_mode="confidence_weighted_var",
    )
    ensemble_mean = _marker_array_to_prediction_df(
        ensemble_marker_array,
        keypoints=keypoints,
        index=frames[0].index,
        scorer=scorer,
        is_multiindex=is_multiindex,
        fields=("x", "y", "likelihood"),
    )

    if len(frames[0]) < 2:
        raise ValueError("EKS needs at least two video frames to estimate a trajectory.")
    smoother_input = marker_array
    smoother_keypoints = keypoints
    # Paninski's single-camera implementation squeezes singleton axes before
    # transposing. An independent duplicate preserves the keypoint axis.
    if len(keypoints) == 1:
        smoother_input = marker_array_class(np.repeat(marker_array.get_array(), 2, axis=3),
                                             data_fields=marker_array.data_fields)
        smoother_keypoints = [keypoints[0], f"{keypoints[0]}_padding"]
    smoothed_df, _smooth_params = paninski_smoother(
        marker_array=smoother_input,
        keypoint_names=smoother_keypoints,
        smooth_param=smooth_param,
        avg_mode="mean",
        var_mode="confidence_weighted_var",
    )
    if len(keypoints) == 1:
        smoothed_df = smoothed_df.loc[:, smoothed_df.columns.get_level_values("bodyparts") == keypoints[0]]
    smoothed_df.index = frames[0].index

    output_csv = Path(output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if ensemble_raw_csv is not None:
        ensemble_raw_csv = Path(ensemble_raw_csv).resolve()
        ensemble_raw_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp_raw = ensemble_raw_csv.with_suffix(".csv.tmp")
        ensemble_mean.to_csv(tmp_raw)
        tmp_raw.replace(ensemble_raw_csv)
        logger.info("Ensemble mean CSV written: %s", ensemble_raw_csv)

    tmp_csv = output_csv.with_suffix(".csv.tmp")
    smoothed_df.to_csv(tmp_csv)
    tmp_csv.replace(output_csv)
    logger.info("Paninski EKS CSV written: %s", output_csv)
    return output_csv
