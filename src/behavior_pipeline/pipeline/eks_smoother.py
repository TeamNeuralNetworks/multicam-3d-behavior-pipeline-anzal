"""
eks_smoother.py
===============
Wrapper around the official Paninski Lab Ensemble Kalman Smoother (EKS).

Provides a drop-in replacement for the native 1D smoother by bridging the
CSV data format into the `eks` package API.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

try:
    from eks.singlecamera_smoother import ensemble_kalman_smoother_singlecam
    EKS_AVAILABLE = True
except ImportError:
    EKS_AVAILABLE = False

logger = logging.getLogger(__name__)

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

    Uses the official paninski-lab/eks package.

    Parameters
    ----------
    input_csv:
        Path to the raw prediction CSV.
    output_csv:
        Destination path for the smoothed CSV (created / overwritten).
    smooth_param:
        Process noise passed to `ensemble_kalman_smoother_singlecam`. Default
        `1e-2`.
    coord_suffixes:
        Ignored for the official EKS.

    Returns
    -------
    Path
        Resolved path of the written output CSV.
    """
    if not EKS_AVAILABLE:
        raise ImportError(
            "The official 'ensemble-kalman-smoother' package is not installed.\n"
            "Please ensure you are running in the 'bp_lightning-pose-eks' environment."
        )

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

    if not is_multiindex:
        raise ValueError("The official EKS package requires DLC-style 3-row MultiIndex CSVs.")

    logger.debug("Detected MultiIndex header in '%s'.", input_csv.name)
    df = pd.read_csv(input_csv, header=[0, 1, 2], index_col=0)

    # ── Smooth coordinate columns ─────────────────────────────────────────
    body_parts = df.columns.get_level_values(1).unique().tolist()
    
    logger.info("Applying Paninski EKS to '%s' with %d bodyparts (smooth_param=%s)", 
                input_csv.name, len(body_parts), smooth_param)
                
    smoothed_df = ensemble_kalman_smoother_singlecam(
        markers_list=[df],
        bodypart_list=body_parts,
        smooth_param=smooth_param
    )

    smoothed_df.to_csv(output_csv)
    logger.info("Smoothed CSV written: %s", output_csv)
    return output_csv
