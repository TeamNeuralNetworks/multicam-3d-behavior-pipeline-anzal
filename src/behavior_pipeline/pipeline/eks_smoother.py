"""
eks_smoother.py
===============
Ensemble Kalman Smoother (EKS) implemented natively with NumPy.

Provides a drop-in replacement for the ``eks`` conda package so that
smoothing can be run inside the standard ``lp`` environment without any
additional dependencies.

Algorithm
---------
A 1-D **Rauch-Tung-Striebel (RTS)** smoother is applied independently to
every coordinate column (x, y, ...) of every body part:

1. **Forward pass** — standard discrete Kalman filter.
   * State model: constant-velocity random walk (x_t = x_{t-1} + noise).
   * Measurement noise is *scaled by the inverse likelihood* so that
     low-confidence detections are trusted less.

2. **Backward pass** — RTS smoother equations propagate information from
   future frames back to each time step, eliminating the one-sided lag
   that the forward filter produces.

The likelihood column is preserved from the raw predictions unchanged
(smoothing modifies coordinates only, not confidence scores).

Public API
----------
``smooth_pose_csv(input_csv, output_csv, smooth_param=1e-2)``
    Read a Lightning Pose / DLC-style MultiIndex prediction CSV, apply
    per-column RTS smoothing, and write the result to ``output_csv``.

``smooth_ensemble_pose_csvs(input_csvs, output_csv, ensemble_raw_csv=None, smooth_param=1e-2)``
    Read multiple same-schema prediction CSVs, use the ensemble mean as the
    observation and model-to-model variance as measurement uncertainty, then
    write an EKS-smoothed output.

``kalman_smooth_1d(measurements, likelihoods=None, smooth_param=1e-2)``
    Smooth a single 1-D array.  Exposed for testing / custom use.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Core smoother
# ---------------------------------------------------------------------------

def kalman_smooth_1d(
    measurements: np.ndarray,
    likelihoods: Optional[np.ndarray] = None,
    measurement_variance: Optional[np.ndarray] = None,
    smooth_param: float = 1e-2,
) -> np.ndarray:
    """Apply a 1-D Rauch-Tung-Striebel Kalman smoother.

    Parameters
    ----------
    measurements:
        Raw coordinate values over time, shape ``(T,)``.
    likelihoods:
        Confidence scores ``[0, 1]`` per frame, same shape as
        *measurements*.  High likelihood → low measurement noise →
        coordinate is trusted more.  If *None*, uniform noise is used.
    measurement_variance:
        Optional per-frame observation variance. When smoothing an ensemble of
        model predictions, this is estimated from model-to-model disagreement.
    smooth_param:
        Process noise variance ``Q``.  Larger values allow faster state
        changes (less smoothing); smaller values produce smoother but
        more lagged output.  Typical range: ``1e-4`` – ``1.0``.

    Returns
    -------
    np.ndarray
        Smoothed coordinate values, same shape as *measurements*.
    """
    meas = np.asarray(measurements, dtype=float)
    T = len(meas)
    if T == 0:
        return meas.copy()

    # Measurement noise: R_t = 1 / likelihood_t  (clipped to avoid /0)
    if likelihoods is not None:
        lk = np.clip(np.asarray(likelihoods, dtype=float), 1e-6, 1.0)
        R = (1.0 / lk) ** 2          # variance proportional to 1/confidence²
    else:
        R = np.ones(T, dtype=float)
    if measurement_variance is not None:
        mv = np.nan_to_num(np.asarray(measurement_variance, dtype=float), nan=0.0, posinf=1e12)
        R = R + np.clip(mv, 0.0, None)

    Q = float(smooth_param)           # process noise variance

    # ── Forward Kalman filter ──────────────────────────────────────────────
    x = np.empty(T, dtype=float)
    P = np.empty(T, dtype=float)

    x[0] = meas[0]
    P[0] = R[0]

    for t in range(1, T):
        # Predict
        x_pred = x[t - 1]
        P_pred = P[t - 1] + Q
        # Update
        K      = P_pred / (P_pred + R[t])
        x[t]   = x_pred + K * (meas[t] - x_pred)
        P[t]   = (1.0 - K) * P_pred

    # ── Backward RTS smoother ──────────────────────────────────────────────
    xs = x.copy()
    Ps = P.copy()

    for t in range(T - 2, -1, -1):
        P_pred = P[t] + Q
        G      = P[t] / P_pred        # smoother gain
        xs[t]  = x[t]  + G * (xs[t + 1] - x[t])
        Ps[t]  = P[t]  + G ** 2 * (Ps[t + 1] - P_pred)

    return xs


# ---------------------------------------------------------------------------
# CSV-level entry point
# ---------------------------------------------------------------------------

def smooth_pose_csv(
    input_csv: "str | Path",
    output_csv: "str | Path",
    smooth_param: float = 1e-2,
    coord_suffixes: Optional[List[str]] = None,
) -> Path:
    """Smooth a Lightning Pose / DLC prediction CSV and write the result.

    Handles both:
    - **3-row MultiIndex** CSVs (scorer / bodyparts / coords header) written
      by ``litpose eval-model`` and DLC.
    - **Flat-column** CSVs (``left_paw_x``, ``left_paw_y``, ...).

    Parameters
    ----------
    input_csv:
        Path to the raw prediction CSV.
    output_csv:
        Destination path for the smoothed CSV (created / overwritten).
    smooth_param:
        Process noise passed to :func:`kalman_smooth_1d`.  Default
        ``1e-2`` works well for 30–230 FPS recordings.
    coord_suffixes:
        List of coordinate column suffixes to smooth.  Defaults to
        ``["x", "y"]``.  The ``likelihood`` column is *never* modified.

    Returns
    -------
    Path
        Resolved path of the written output CSV.
    """
    if coord_suffixes is None:
        coord_suffixes = ["x", "y"]

    input_csv  = Path(input_csv).resolve()
    output_csv = Path(output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    # ── Detect header style ───────────────────────────────────────────────
    peek = pd.read_csv(input_csv, header=None, nrows=3, index_col=0)
    _COORD_VALUES = {"x", "y", "z", "likelihood", "error", "nll"}
    row2_vals = {str(v).strip().lower() for v in peek.iloc[2].values}
    is_multiindex = bool(row2_vals & _COORD_VALUES) and len(row2_vals) <= len(_COORD_VALUES) + 2

    if is_multiindex:
        logger.debug("Detected MultiIndex header in '%s'.", input_csv.name)
        df = pd.read_csv(input_csv, header=[0, 1, 2], index_col=0)
    else:
        logger.debug("Detected flat-column header in '%s'.", input_csv.name)
        df = pd.read_csv(input_csv, index_col=0)

    # ── Smooth coordinate columns ─────────────────────────────────────────
    smoothed = df.copy()

    if is_multiindex:
        # MultiIndex: columns are (scorer, bodypart, coord) tuples
        body_parts = df.columns.get_level_values(1).unique().tolist()
        scorers    = df.columns.get_level_values(0).unique().tolist()
        scorer     = scorers[0] if scorers else "scorer"

        for bp in body_parts:
            lk_col = (scorer, bp, "likelihood")
            lk = df[lk_col].values if lk_col in df.columns else None

            for coord in coord_suffixes:
                col = (scorer, bp, coord)
                if col not in df.columns:
                    continue
                raw = df[col].values.astype(float)
                smoothed[col] = kalman_smooth_1d(raw, likelihoods=lk, smooth_param=smooth_param)
                logger.debug("  Smoothed (%s, %s, %s)", scorer, bp, coord)
    else:
        # Flat columns: e.g. left_paw_x, left_paw_y, left_paw_likelihood
        bp_names: List[str] = []
        for col in df.columns:
            for suf in coord_suffixes:
                if col.endswith(f"_{suf}"):
                    bp = col[: -(len(suf) + 1)]
                    if bp not in bp_names:
                        bp_names.append(bp)

        for bp in bp_names:
            lk_col = f"{bp}_likelihood"
            lk = df[lk_col].values if lk_col in df.columns else None

            for coord in coord_suffixes:
                col = f"{bp}_{coord}"
                if col not in df.columns:
                    continue
                raw = df[col].values.astype(float)
                smoothed[col] = kalman_smooth_1d(raw, likelihoods=lk, smooth_param=smooth_param)

    smoothed.to_csv(output_csv)
    logger.info("Smoothed CSV written: %s", output_csv)
    return output_csv


def _load_prediction_csv(input_csv: Path) -> tuple[pd.DataFrame, bool]:
    """Load a prediction CSV and return ``(dataframe, is_multiindex)``."""
    peek = pd.read_csv(input_csv, header=None, nrows=3, index_col=0)
    coord_values = {"x", "y", "z", "likelihood", "error", "nll"}
    row2_vals = {str(v).strip().lower() for v in peek.iloc[2].values}
    is_multiindex = bool(row2_vals & coord_values) and len(row2_vals) <= len(coord_values) + 2
    if is_multiindex:
        return pd.read_csv(input_csv, header=[0, 1, 2], index_col=0), True
    return pd.read_csv(input_csv, index_col=0), False


def smooth_ensemble_pose_csvs(
    input_csvs: List["str | Path"],
    output_csv: "str | Path",
    ensemble_raw_csv: Optional["str | Path"] = None,
    smooth_param: float = 1e-2,
    coord_suffixes: Optional[List[str]] = None,
) -> Path:
    """
    Smooth an ensemble of same-schema prediction CSVs.

    The model ensemble is kept intact until smoothing: the per-frame ensemble
    mean is used as the observation and the model-to-model variance is added
    to the Kalman measurement noise. This makes disagreement between models
    reduce trust in the observation rather than being erased by pre-averaging.
    """
    if coord_suffixes is None:
        coord_suffixes = ["x", "y"]
    if not input_csvs:
        raise FileNotFoundError("No prediction CSVs supplied for ensemble smoothing.")

    csv_paths = [Path(path).resolve() for path in input_csvs]
    for path in csv_paths:
        if not path.exists():
            raise FileNotFoundError(f"Input CSV not found: {path}")

    loaded = [_load_prediction_csv(path) for path in csv_paths]
    frames = [item[0] for item in loaded]
    is_multiindex = loaded[0][1]
    if any(item[1] != is_multiindex for item in loaded):
        raise ValueError(f"Mixed prediction CSV header styles cannot be ensembled: {csv_paths}")

    base = frames[0].copy()
    for frame in frames[1:]:
        if list(frame.columns) != list(base.columns):
            raise ValueError(f"Prediction CSV schema mismatch while ensembling: {csv_paths}")
        if list(frame.index) != list(base.index):
            raise ValueError(f"Prediction CSV frame index mismatch while ensembling: {csv_paths}")

    stack = np.stack([frame.astype(float).to_numpy() for frame in frames], axis=0)
    mean_values = np.nanmean(stack, axis=0)
    var_values = np.nanvar(stack, axis=0)

    ensemble_mean = base.copy()
    ensemble_mean.loc[:, :] = mean_values
    smoothed = ensemble_mean.copy()

    if is_multiindex:
        body_parts = ensemble_mean.columns.get_level_values(1).unique().tolist()
        scorers = ensemble_mean.columns.get_level_values(0).unique().tolist()
        scorer = scorers[0] if scorers else "scorer"

        for bp in body_parts:
            lk_col = (scorer, bp, "likelihood")
            lk = ensemble_mean[lk_col].values if lk_col in ensemble_mean.columns else None

            for coord in coord_suffixes:
                col = (scorer, bp, coord)
                if col not in ensemble_mean.columns:
                    continue
                col_idx = ensemble_mean.columns.get_loc(col)
                raw = ensemble_mean[col].values.astype(float)
                measurement_var = var_values[:, col_idx]
                smoothed[col] = kalman_smooth_1d(
                    raw,
                    likelihoods=lk,
                    measurement_variance=measurement_var,
                    smooth_param=smooth_param,
                )
                logger.debug(
                    "  Ensemble-smoothed (%s, %s, %s) from %d model(s)",
                    scorer,
                    bp,
                    coord,
                    len(csv_paths),
                )
    else:
        bp_names: List[str] = []
        for col in ensemble_mean.columns:
            for suf in coord_suffixes:
                if col.endswith(f"_{suf}"):
                    bp = col[: -(len(suf) + 1)]
                    if bp not in bp_names:
                        bp_names.append(bp)

        for bp in bp_names:
            lk_col = f"{bp}_likelihood"
            lk = ensemble_mean[lk_col].values if lk_col in ensemble_mean.columns else None

            for coord in coord_suffixes:
                col = f"{bp}_{coord}"
                if col not in ensemble_mean.columns:
                    continue
                col_idx = ensemble_mean.columns.get_loc(col)
                raw = ensemble_mean[col].values.astype(float)
                measurement_var = var_values[:, col_idx]
                smoothed[col] = kalman_smooth_1d(
                    raw,
                    likelihoods=lk,
                    measurement_variance=measurement_var,
                    smooth_param=smooth_param,
                )

    output_csv = Path(output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if ensemble_raw_csv is not None:
        ensemble_raw_csv = Path(ensemble_raw_csv).resolve()
        ensemble_raw_csv.parent.mkdir(parents=True, exist_ok=True)
        ensemble_mean.to_csv(ensemble_raw_csv)
        logger.info("Ensemble mean CSV written: %s", ensemble_raw_csv)
    smoothed.to_csv(output_csv)
    logger.info("Ensemble-smoothed CSV written: %s", output_csv)
    return output_csv
