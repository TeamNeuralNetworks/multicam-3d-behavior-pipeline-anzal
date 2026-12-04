"""
format_utils.py
===============
Data format conversion utilities for the multicam tracking pipeline.

Bridges the gap between tool-specific output/input formats:

  DLC CSV  →  Lightning Pose CSV  (``dlc_to_lp_csv``)
  EKS CSV  →  Anipose HDF5        (``eks_to_anipose_h5``)

Trial-based batch helpers
-------------------------
  ``process_trial_eks2anipose`` : process an entire Trial directory,
      aligning all EKS CSVs to the same row count and converting each
      to a ``.h5`` file inside a ``pose-2d/`` subdirectory.

Error-safety additions
----------------------
  ``DataIntegrityError`` : raised when a DLC CSV's 3-row MultiIndex header
      has been corrupted (e.g. by Excel round-tripping).
  ``align_csv_dimensions`` : trims EKS prediction CSVs to a common row count
      so the Ensemble Kalman Smoother solver never crashes on frame-count
      mismatches caused by dropped frames or encoding glitches.

Dependencies
------------
  pip install pandas numpy tables  (tables is required for pandas HDF5 I/O)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from behavior_pipeline.utils.log_utils import run_summary
from behavior_pipeline.core.utils import _prediction_dir_name_from_cfg
from behavior_pipeline.utils.path_utils import trial_pred_dir, trial_pose2d_dir

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class DataIntegrityError(Exception):
    """Raised when a pipeline data file has been corrupted or reformatted.

    The most common cause is opening a DeepLabCut CSV in Microsoft Excel and
    saving it, which flattens the 3-row MultiIndex header into a single row
    that can no longer be parsed by ``pd.read_csv(..., header=[0,1,2])``.
    Re-export the raw labels directly from DeepLabCut to fix this.
    """


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_parent(path: Path) -> None:
    """Create parent directories for *path* if they do not already exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def _read_dlc_csv(csv_path: Path) -> pd.DataFrame:
    """Read a standard DeepLabCut output CSV (3 header rows).

    Returns a DataFrame with a 3-level MultiIndex column:
    ``(scorer, bodyparts, coords)``.

    Raises
    ------
    DataIntegrityError
        If the 3-row MultiIndex header cannot be parsed.  This usually means
        the file was opened and re-saved in Excel, which flattens the header.
    ValueError
        If the file does not contain exactly 3 header rows after parsing.
    """
    try:
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=[0, 1, 2])
    except pd.errors.EmptyDataError as exc:
        raise DataIntegrityError(f"File is completely empty: {csv_path}") from exc
    except (KeyError, IndexError, ValueError) as exc:
        raise DataIntegrityError(
            "MultiIndex header corrupted. This usually happens if the CSV was "
            "opened and saved in Excel. Please re-export the raw labels from "
            f"DeepLabCut.  (Original error: {exc})"
        ) from exc

    if df.columns.nlevels != 3:
        raise ValueError(
            f"Expected 3-level MultiIndex columns in DLC CSV; "
            f"got {df.columns.nlevels} levels in '{csv_path}'."
        )
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def dlc_to_lp_csv(
    input_csv: str | Path,
    output_csv: str | Path,
    scorer_override: Optional[str] = None,
    frame_dir_id: Optional[str] = None,
) -> Path:
    """Convert a DeepLabCut ``CollectedData`` CSV to Lightning Pose format.

    Lightning Pose's ``BaseTrackingDataset`` reads labeled data with
    ``pd.read_csv(..., header=[0,1,2], index_col=0)`` — the same 3-row
    MultiIndex format DLC uses — then calls ``reshape(..., -1, 2)``, which
    requires **exactly two values per keypoint (x and y)**.  Including the
    likelihood column would produce an odd number of columns and crash LP.

    This function:

    1. Reads the DLC ``CollectedData_<scorer>.csv`` (3-row MultiIndex,
       with x / y / likelihood columns).
    2. Drops every column whose coord level is ``"likelihood"``.
    3. Removes the NaN row that DLC inserts for the video filename.
    4. Filters the index to rows whose path ends in ``.png`` / ``.jpg``,
       keeping only actual labeled frames.
    5. Optionally replaces the scorer name in MultiIndex level 0.
    6. Writes the result as a valid LP CSV (3-row MultiIndex, x+y only).

    The image paths in the index are kept verbatim (relative to the DLC
    project root).  When LP's ``data_dir`` mirrors the same directory, the
    paths resolve correctly without any remapping.

    Parameters
    ----------
    input_csv:
        Path to a DLC ``CollectedData_<scorer>.csv`` (3-row MultiIndex,
        contains likelihood columns).
    output_csv:
        Destination path for the LP-compatible CSV.
    scorer_override:
        If given, replace the scorer name in MultiIndex level 0.
    frame_dir_id:
        Deprecated — has no effect.  Kept for CLI backward-compatibility.

    Returns
    -------
    Path
        Absolute path to the written LP CSV.

    Raises
    ------
    FileNotFoundError
        If *input_csv* does not exist.
    DataIntegrityError
        If the 3-row MultiIndex header cannot be parsed (e.g. Excel damage).
    ValueError
        If no x/y columns remain after dropping likelihood.
    """
    input_csv  = Path(input_csv).resolve()
    output_csv = Path(output_csv).resolve()

    if not input_csv.exists():
        raise FileNotFoundError(f"DLC CSV not found: {input_csv}")

    if frame_dir_id is not None:
        logger.warning(
            "dlc_to_lp_csv: --frame-dir-id is deprecated and ignored; "
            "image paths are read directly from the DLC CSV index."
        )

    _ensure_parent(output_csv)
    logger.info("Converting DLC CSV → LP CSV:  %s → %s", input_csv.name, output_csv.name)

    df = _read_dlc_csv(input_csv)

    # ── Optionally rename scorer ──────────────────────────────────────────────
    if scorer_override:
        df.columns = df.columns.set_levels([scorer_override], level=0)

    # ── Drop likelihood columns ───────────────────────────────────────────────
    # LP reshape(-1, 2) requires exactly 2 values (x, y) per keypoint.
    keep = [coord.lower() != "likelihood" for (_, _, coord) in df.columns]
    df   = df.loc[:, keep]

    if df.empty or df.shape[1] == 0:
        raise ValueError(
            f"No x/y columns remain after dropping likelihood in {input_csv}. "
            "Ensure the CSV is a standard DLC CollectedData file."
        )

    # ── Drop the DLC video-name row (all-NaN) ─────────────────────────────────
    df = df.dropna(how="all")

    # ── Keep only actual image rows (.png / .jpg / .jpeg) ────────────────────
    # DLC uses a 3-level row MultiIndex; the filename is in the last level.
    img_mask = df.index.get_level_values(-1).astype(str).str.lower().str.endswith((".png", ".jpg", ".jpeg"))
    df = df.loc[img_mask]

    if len(df) == 0:
        raise ValueError(
            f"No labeled-frame rows found in {input_csv} after filtering. "
            "Check that labeling was completed and the CSV was exported from DLC."
        )

    # Flatten 3-level row MultiIndex → single path string for LP compatibility.
    # E.g. ('labeled-data', 'SideCam', 'img00874.png') → 'labeled-data/SideCam/img00874.png'
    df.index = ["/".join(str(v) for v in idx) for idx in df.index]

    df.to_csv(output_csv)
    logger.info(
        "Written %d labeled frames, %d keypoints to %s",
        len(df), df.shape[1] // 2, output_csv,
    )
    return output_csv


def eks_to_anipose_h5(
    input_csv: str | Path,
    output_h5: str | Path,
    scorer: str = "EKS",
    cfg: Optional[dict] = None,
) -> Path:
    """Convert an Ensemble Kalman Smoother output CSV to Anipose-compatible HDF5.

    Anipose expects pose data stored in an HDF5 file with:
      - A 3-level MultiIndex column header: ``(scorer, bodyparts, coords)``.
      - Numeric data stored as float64.
      - The HDF5 key ``"df_with_missing"`` (the same key DLC uses).

    The EKS output CSV may be flat or DLC-style MultiIndex. Only canonical
    Anipose pose coordinates (``x``, ``y``, ``likelihood``) are written to HDF5;
    Paninski diagnostic fields are ignored.

    Parameters
    ----------
    input_csv:
        Path to the EKS output ``.csv`` file.
    output_h5:
        Destination path for the HDF5 file (``.h5`` extension enforced).
    scorer:
        Scorer label to place in the top level of the MultiIndex.
        Defaults to ``"EKS"``.

    Returns
    -------
    Path
        Absolute path to the written HDF5 file.

    Raises
    ------
    FileNotFoundError
        If *input_csv* does not exist.
    ValueError
        If the CSV cannot be parsed into the expected body-part/coord structure.
    """
    input_csv = Path(input_csv).resolve()
    output_h5 = Path(output_h5).resolve().with_suffix(".h5")

    if not input_csv.exists():
        raise FileNotFoundError(f"EKS CSV not found: {input_csv}")

    _ensure_parent(output_h5)
    logger.info("Converting EKS CSV → Anipose H5:  %s → %s", input_csv.name, output_h5.name)

    try:
        raw = pd.read_csv(input_csv, index_col=0, header=None, nrows=3)
    except pd.errors.EmptyDataError as exc:
        raise DataIntegrityError(f"Prediction CSV is completely empty: {input_csv}") from exc

    _ANIPOSE_COORD_VALUES = {"x", "y", "likelihood"}
    _COORD_VALUES = _ANIPOSE_COORD_VALUES | {
        "z",
        "zscore",
        "error",
        "nll",
        "x_posterior_var",
        "y_posterior_var",
        "likelihood_posterior_var",
        "x_ens_var",
        "y_ens_var",
        "likelihood_ens_var",
        "x_ens_median",
        "y_ens_median",
        "likelihood_ens_median",
    }
    if len(raw) < 3:
        is_multiindex = False
    else:
        row2_vals = set(str(v).strip().lower() for v in raw.iloc[2].values)
        is_multiindex = bool(row2_vals & _COORD_VALUES) and len(row2_vals) <= len(_COORD_VALUES) + 2

    if is_multiindex:
        logger.debug("Detected MultiIndex header in '%s'.", input_csv.name)
        data = pd.read_csv(input_csv, header=[0, 1, 2], index_col=0)
        # Convert all data columns to float64
        try:
            data = data.astype(np.float64)
        except ValueError as exc:
            raise ValueError(
                f"Non-numeric data found in EKS CSV '{input_csv}'. "
                "Ensure the data rows contain only numeric values."
            ) from exc
        # Ensure the top level (scorer) is updated if required
        data.columns = data.columns.set_levels([scorer], level=0)
    else:
        logger.debug("Detected flat-column header in '%s'.", input_csv.name)
        data = pd.read_csv(input_csv, index_col=0)
        try:
            data = data.astype(np.float64)
        except ValueError as exc:
            raise ValueError(
                f"Non-numeric data found in EKS CSV '{input_csv}'. "
                "Ensure the first column is the index and all remaining columns "
                "are numeric (x, y, zscore, likelihood)."
            ) from exc

        # Parse flat column names (<bodypart>_<coord>) into a MultiIndex.
        tuples: List[tuple] = []
        unparsed: List[str] = []

        for col in data.columns:
            parts = col.rsplit("_", 1)
            if len(parts) == 2 and parts[1].lower() in _COORD_VALUES:
                bodypart, coord = parts
                tuples.append((scorer, bodypart, coord.lower()))
            else:
                logger.warning(
                    "Column '%s' could not be parsed as <bodypart>_<coord>; "
                    "assigning coord='unknown'.",
                    col,
                )
                tuples.append((scorer, col, "unknown"))
                unparsed.append(col)

        if unparsed:
            logger.warning(
                "%d column(s) had unrecognised coord suffixes: %s",
                len(unparsed), unparsed[:5],
            )
        data.columns = pd.MultiIndex.from_tuples(tuples, names=["scorer", "bodyparts", "coords"])

    anipose_cols = [c for c in data.columns if str(c[2]).strip().lower() in _ANIPOSE_COORD_VALUES]
    if not anipose_cols:
        raise ValueError(
            f"No canonical Anipose pose columns found in EKS CSV '{input_csv}'. "
            "Expected coordinates named x, y, and/or likelihood."
        )
    ignored_cols = len(data.columns) - len(anipose_cols)
    if ignored_cols:
        logger.info(
            "Ignoring %d non-Anipose EKS diagnostic column(s) while writing %s.",
            ignored_cols,
            output_h5.name,
        )
    data = data.loc[:, anipose_cols]

    # --- Apply virtual/cropped camera coordinate transformation if cfg is provided ---
    if cfg is not None:
        from behavior_pipeline.core.virtual_cameras import (
            get_virtual_cameras,
            transform_virtual_2d_coords,
        )

        cam_name = input_csv.stem[:-4] if input_csv.stem.endswith("_eks") else input_csv.stem
        specs = get_virtual_cameras(cfg)
        spec = specs.get(cam_name)
        if spec is not None and (
            spec.crop is not None or spec.flip_horizontal or spec.flip_vertical
        ):
            try:
                x_cols = [c for c in data.columns if c[2] == "x"]
                y_cols = [c for c in data.columns if c[2] == "y"]
                if x_cols and y_cols:
                    data[x_cols], data[y_cols] = transform_virtual_2d_coords(
                        data[x_cols], data[y_cols], spec
                    )
                    logger.info(
                        "Applied virtual camera coordinate transform for '%s' "
                        "(source='%s', crop=%s, flip_horizontal=%s, flip_vertical=%s).",
                        cam_name,
                        spec.source_camera,
                        spec.crop,
                        spec.flip_horizontal,
                        spec.flip_vertical,
                    )
            except Exception as e:
                logger.warning("Failed to apply crop shift for '%s': %s", cam_name, e)
    # ---------------------------------------------------------------------------------

    # Write HDF5 atomically: write to a temp file then rename so a killed
    # process never leaves a half-written H5 at the real output path.
    tmp_h5 = output_h5.with_suffix(".h5.tmp")
    data.to_hdf(str(tmp_h5), key="df_with_missing", mode="w", complevel=5, complib="blosc")
    tmp_h5.replace(output_h5)
    logger.info("Written %d rows × %d columns to %s", len(data), len(data.columns), output_h5)
    return output_h5


# ---------------------------------------------------------------------------
# Step 3 — EKS matrix dimension safety
# ---------------------------------------------------------------------------

def align_csv_dimensions(csv_file_paths: List[str | Path]) -> int:
    """Trim EKS prediction CSVs to a common row count before passing to the solver.

    The Ensemble Kalman Smoother requires all input prediction CSVs to have
    the **exact** same number of rows.  Frame drops or video-encoding glitches
    can produce a 1-2 row mismatch that crashes the solver with a cryptic
    matrix-dimension error.

    This function:
    1. Reads the row count (excluding the header) of every CSV in the list.
    2. Finds the minimum length across all files.
    3. Trims trailing rows from any file that is longer than the minimum.
    4. Overwrites each file with the trimmed version.

    Parameters
    ----------
    csv_file_paths:
        List of paths to the EKS input/prediction CSV files.  All files are
        modified **in-place** so they share the minimum row count.

    Returns
    -------
    int
        The common row count after alignment (i.e. the minimum that was found).

    Raises
    ------
    ValueError
        If *csv_file_paths* contains fewer than 2 entries (nothing to align).
    FileNotFoundError
        If any path in *csv_file_paths* does not exist.
    """
    if len(csv_file_paths) < 2:
        raise ValueError(
            "align_csv_dimensions requires at least 2 CSV paths; "
            f"got {len(csv_file_paths)}."
        )

    resolved: List[Path] = []
    for p in csv_file_paths:
        rp = Path(p).resolve()
        if not rp.exists():
            raise FileNotFoundError(f"EKS CSV not found: {rp}")
        resolved.append(rp)

    # --- Pass 1: read row counts ---
    row_counts: List[int] = []
    for rp in resolved:
        n_rows = sum(1 for _ in open(rp, encoding="utf-8")) - 1  # subtract header
        row_counts.append(max(0, n_rows))
        logger.debug("  %s: %d data rows", rp.name, n_rows)

    min_rows = min(row_counts)
    max_rows = max(row_counts)

    logger.info(
        "EKS CSV alignment: row counts = %s  →  trimming to minimum = %d",
        row_counts, min_rows,
    )

    if min_rows == max_rows:
        logger.info("All EKS CSVs already have %d rows — no trimming needed.", min_rows)
        return min_rows

    # --- Pass 2: trim files that are longer than the minimum. ---
    for rp, n_rows in zip(resolved, row_counts):
        if n_rows <= min_rows:
            continue

        n_extra = n_rows - min_rows
        logger.warning(
            "Trimming '%s': removing %d trailing row(s) (%d → %d rows).",
            rp.name, n_extra, n_rows, min_rows,
        )

        try:
            df = pd.read_csv(rp, index_col=0)
        except pd.errors.EmptyDataError:
            logger.error("Skipping alignment for completely empty file: %s", rp.name)
            run_summary.add_corrupted_file(rp.name, "Completely empty file (EmptyDataError)")
            continue

        df_trimmed = df.iloc[:min_rows]
        tmp_rp = rp.with_suffix(".csv.trim_tmp")
        df_trimmed.to_csv(str(tmp_rp))
        tmp_rp.replace(rp)
        logger.info("  Trimmed and saved: %s", rp.name)

    logger.info(
        "EKS CSV alignment complete.  All %d files now have %d rows.",
        len(resolved), min_rows,
    )
    return min_rows


# ---------------------------------------------------------------------------
# Trial-based batch helper
# ---------------------------------------------------------------------------

def process_trial_eks2anipose(trial_dir: Path, scorer: str = "EKS", cfg: Optional[dict] = None) -> List[Path]:
    """Process all EKS output CSVs in a Trial directory into Anipose HDF5 files.

    This function implements the trial-based workflow for the EKS → Anipose
    conversion step:

    1. Discovers all ``.csv`` files directly inside *trial_dir* (EKS outputs).
    2. Creates a ``pose-2d/`` subdirectory inside *trial_dir*.
    3. Runs :func:`align_csv_dimensions` on the discovered CSVs to ensure all
       cameras have the same row count (required by the EKS solver).
    4. Converts each aligned CSV to a ``.h5`` file via
       :func:`eks_to_anipose_h5` and places the outputs in ``pose-2d/``.

    Parameters
    ----------
    trial_dir:
        Absolute path to a single Trial directory (the leaf of the
        ``YYYY-MM-DD / Experiment_Name / Trial_Name`` hierarchy).
        Must already exist.
    scorer:
        Scorer label written into the MultiIndex top level of every ``.h5``.
        Defaults to ``"EKS"``.

    Returns
    -------
    List[Path]
        Absolute paths to the written ``.h5`` files, one per input CSV.

    Raises
    ------
    FileNotFoundError
        If *trial_dir* does not exist.
    ValueError
        If fewer than 2 CSV files are found (``align_csv_dimensions`` requires
        at least 2 inputs).  If only 1 CSV is present the alignment step is
        skipped and conversion proceeds for that single file.
    """
    trial_dir = trial_dir.resolve()

    if not trial_dir.exists():
        raise FileNotFoundError(f"Trial directory not found: {trial_dir}")
        
    pred_dir_name = _prediction_dir_name_from_cfg(cfg) if cfg else "generic"

    pred_dir = trial_pred_dir(trial_dir, pred_dir_name)
    if not pred_dir.exists():
        logger.warning(
            "[eks2anipose] Prediction directory not found for tag '%s': %s — "
            "run `behavior-pipeline step eks` with the same tag first.",
            pred_dir_name, pred_dir,
        )
        return []

    # Prioritize _eks.csv if available, otherwise grab all CSVs
    csv_files: List[Path] = sorted(pred_dir.glob("*_eks.csv"))
    if not csv_files:
        csv_files = sorted(pred_dir.glob("*.csv"))
        # Exclude per-slot subdirectory CSVs — only grab files directly in pred_dir
        csv_files = [f for f in csv_files if f.parent == pred_dir]

    if not csv_files:
        logger.warning("[eks2anipose] No EKS CSVs found in '%s'.", pred_dir)
        return []

    logger.info(
        "[TRIAL eks2anipose] %s  (%d CSV file(s) from %s)",
        trial_dir.name, len(csv_files), pred_dir_name,
    )

    # Create tag-scoped pose-2d output subdirectory so H5 files from different
    # model tags never accumulate in the same directory and get mixed by triangulate.
    pose2d_dir = trial_pose2d_dir(trial_dir, pred_dir_name)
    pose2d_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", pose2d_dir)

    import shutil
    import tempfile
    from behavior_pipeline.core.provenance import input_identity
    from behavior_pipeline.core.utils import _write_metadata_sidecar

    output_paths: List[Path] = []
    with tempfile.TemporaryDirectory(prefix="bp-pose2d-") as workdir:
        staged_csvs = [Path(workdir) / source.name for source in csv_files]
        for source, staged in zip(csv_files, staged_csvs):
            shutil.copyfile(source, staged)
        if len(staged_csvs) >= 2:
            align_csv_dimensions(staged_csvs)
        for source, staged in zip(csv_files, staged_csvs):
            out_h5 = pose2d_dir / f"{source.stem}.h5"
            try:
                result = eks_to_anipose_h5(input_csv=staged, output_h5=out_h5, scorer=scorer, cfg=cfg)
                _write_metadata_sidecar(result, {
                    "pipeline_step": "eks2anipose", "environment_role": "orchestrator",
                    "inputs": [input_identity(path) for path in csv_files],
                })
                output_paths.append(result)
                logger.info("  Converted: %s to %s", source.name, result.name)
            except Exception as exc:
                logger.error("Failed to convert %s to Anipose H5: %s", source.name, exc)
                run_summary.add_corrupted_file(source.name, f"EKS parsing failed: {exc}", trial_dir.name)

    logger.info(
        "[TRIAL eks2anipose] Complete.  %d / %d files converted.",
        len(output_paths), len(csv_files),
    )
    return output_paths
