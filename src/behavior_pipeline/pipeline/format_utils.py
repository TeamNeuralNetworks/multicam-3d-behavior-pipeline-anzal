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
    """Read a standard DeepLabCut output CSV (3 header rows, 1-col or 3-col index).

    Returns a DataFrame with a 3-level MultiIndex column ``(scorer, bodyparts, coords)``
    and a 3-level MultiIndex row index ``('labeled-data', '<folder>', 'imgNNNNN.png')``
    whenever rows represent labeled-data frame paths.
    """
    try:
        df1 = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    except pd.errors.EmptyDataError as exc:
        raise DataIntegrityError(f"File is completely empty: {csv_path}") from exc
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise DataIntegrityError(
            "MultiIndex header corrupted. This usually happens if the CSV was "
            "opened and saved in Excel. Please re-export the raw labels from "
            f"DeepLabCut.  (Original error: {exc})"
        ) from exc

    cols = list(df1.columns)
    has_split_3col_index = (
        len(cols) >= 2
        and all(
            isinstance(c, tuple) and all(str(level).startswith("Unnamed:") for level in c)
            for c in cols[:2]
        )
    )
    if has_split_3col_index:
        try:
            df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=[0, 1, 2])
        except (KeyError, IndexError, ValueError) as exc:
            raise DataIntegrityError(
                "MultiIndex header corrupted. This usually happens if the CSV was "
                "opened and saved in Excel. Please re-export the raw labels from "
                f"DeepLabCut.  (Original error: {exc})"
            ) from exc
    else:
        df = df1
        # Normalize 1-column relative image paths ("labeled-data/<folder>/<img.png>")
        # into DLC's canonical 3-level tuple MultiIndex so downstream .get_level_values(-1) works.
        if not isinstance(df.index, pd.MultiIndex) and len(df.index) > 0:
            sample_vals = [str(v).replace("\\", "/") for v in df.index]
            if any("/" in v or v.lower().endswith((".png", ".jpg", ".jpeg")) for v in sample_vals):
                default_folder = csv_path.parent.name
                tuples = []
                for val in sample_vals:
                    parts = [p for p in val.split("/") if p]
                    if len(parts) >= 3:
                        tuples.append((parts[-3], parts[-2], parts[-1]))
                    elif len(parts) == 2:
                        tuples.append(("labeled-data", parts[0], parts[1]))
                    elif len(parts) == 1:
                        tuples.append(("labeled-data", default_folder, parts[0]))
                    else:
                        tuples.append(("labeled-data", default_folder, val))
                df.index = pd.MultiIndex.from_tuples(tuples)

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
    *,
    video_path: Optional[Path] = None,
    view_coordinates: bool = False,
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
        if len(data.columns.get_level_values(0).unique()) != 1:
            raise DataIntegrityError(f"Expected a single scorer in {input_csv}.")
        data.columns = pd.MultiIndex.from_tuples(
            [(scorer, bp, str(coord).strip().lower()) for _, bp, coord in data.columns],
            names=["scorer", "bodyparts", "coords"],
        )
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

    if not data.columns.is_unique or data.empty:
        raise DataIntegrityError(f"Empty or duplicate pose coordinates in {input_csv}.")
    for bodypart in data.columns.get_level_values("bodyparts").unique():
        if set(data[scorer, bodypart].columns) != _ANIPOSE_COORD_VALUES:
            raise DataIntegrityError(f"Missing x, y or likelihood for {bodypart!r} in {input_csv}.")

    if cfg is not None and not view_coordinates:
        from behavior_pipeline.core.virtual_cameras import get_virtual_cameras, transform_virtual_2d_coords

        camera = input_csv.stem.removesuffix("_eks")
        spec = get_virtual_cameras(cfg).get(camera)
        if spec is not None and (spec.crop or spec.flip_horizontal or spec.flip_vertical):
            shape = None
            if video_path is not None:
                from behavior_pipeline.pipeline.native_extractor import _probe_video_metadata

                _, width, height = _probe_video_metadata(video_path)
                if width <= 0 or height <= 0:
                    raise DataIntegrityError(f"Cannot determine dimensions of {video_path}.")
                shape = (height, width)
                if spec.crop and (spec.crop[2] > width or spec.crop[3] > height):
                    raise DataIntegrityError(f"Crop for {camera} exceeds video dimensions {width}x{height}.")
            x_cols = [c for c in data.columns if c[2] == "x"]
            y_cols = [c for c in data.columns if c[2] == "y"]
            data[x_cols], data[y_cols] = transform_virtual_2d_coords(data[x_cols], data[y_cols], spec, shape)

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

def validate_pose_frames(frame: pd.DataFrame, source: Path, expected_count: int | None = None) -> None:
    """Require one chronologically ordered row for each zero-based video frame."""
    indices = pd.to_numeric(frame.index, errors="coerce").to_numpy()
    if not len(indices) or not np.array_equal(indices, np.arange(len(indices))):
        raise DataIntegrityError(f"{source} must contain consecutive frame IDs starting at 0.")
    if expected_count is not None and len(indices) != expected_count:
        raise DataIntegrityError(
            f"{source} has {len(indices)} prediction rows; expected {expected_count} video frames."
        )


def align_csv_dimensions(csv_file_paths: List[str | Path]) -> int:
    """Validate frame correspondence without changing the source CSVs."""
    from behavior_pipeline.pipeline.eks_smoother import _load_prediction_csv

    if len(csv_file_paths) < 2:
        raise ValueError("At least two pose CSVs are required to compare frame correspondence.")
    expected = None
    for path in map(Path, csv_file_paths):
        frame, _ = _load_prediction_csv(path)
        validate_pose_frames(frame, path, expected)
        expected = len(frame)
    return expected


def process_trial_eks2anipose(trial_dir: Path, scorer: str = "EKS", cfg: Optional[dict] = None) -> List[Path]:
    """Publish a complete, frame-aligned set of HDF5 camera predictions for one trial."""
    import json
    import shutil
    import tempfile

    from behavior_pipeline.core.provenance import freshness, input_identity, load_workspace_locations
    from behavior_pipeline.core.virtual_cameras import (
        get_virtual_cameras,
        resolve_camera_video,
        resolve_physical_camera_mp4,
    )
    from behavior_pipeline.pipeline.batch_convert import probe_frames_fast
    from behavior_pipeline.pipeline.native_extractor import _probe_video_metadata
    from behavior_pipeline.utils.file_io import file_digest, publish_files

    trial_dir = trial_dir.resolve()
    cfg = cfg or {}
    tag = _prediction_dir_name_from_cfg(cfg)
    pred_dir = trial_pred_dir(trial_dir, tag)
    slot_dirs = sorted(d for d in pred_dir.glob("model_*") if d.is_dir()) if pred_dir.is_dir() else []
    cameras = cfg.get("cameras") or sorted(
        {csv.stem.removesuffix("_eks") for csv in pred_dir.glob("*.csv")}
        | ({csv.stem for csv in slot_dirs[0].glob("*.csv")} if len(slot_dirs) == 1 else set())
    )
    if not cameras:
        raise DataIntegrityError(f"No camera predictions found in {pred_dir}.")
    smoothing = any((pred_dir / f"{camera}_eks.csv").is_file() for camera in cameras)
    suffix = "_eks" if smoothing else ""
    sources = {}
    for camera in cameras:
        top_candidate = pred_dir / f"{camera}{suffix}.csv"
        if top_candidate.is_file():
            sources[camera] = top_candidate
        elif not smoothing and len(slot_dirs) == 1 and (slot_dirs[0] / f"{camera}.csv").is_file():
            sources[camera] = slot_dirs[0] / f"{camera}.csv"
        else:
            sources[camera] = top_candidate
    missing = [camera for camera, source in sources.items() if not source.is_file()]
    if missing:
        raise DataIntegrityError(f"Missing {'smoothed' if smoothing else 'raw'} predictions for {missing} in {pred_dir}.")

    raw_ar = (cfg.get("paths") or {}).get("analysis_root")
    locations = load_workspace_locations(Path(raw_ar)) if raw_ar and Path(raw_ar).is_dir() else {}

    destination = trial_pose2d_dir(trial_dir, tag)
    specs = get_virtual_cameras(cfg)
    with tempfile.TemporaryDirectory(prefix="bp-pose2d-") as workdir:
        staging = Path(workdir)
        snapshots = {}
        for camera, source in sources.items():
            if freshness(source, cfg, locations=locations) == "stale":
                raise DataIntegrityError(f"Stale prediction {source}. Re-run predict and EKS.")
            snap_name = f"{camera}{suffix}.csv"
            snapshot = staging / snap_name
            shutil.copyfile(source, snapshot)
            snapshots[source] = snapshot
        inputs = [input_identity(source, snapshot=snapshot) for source, snapshot in snapshots.items()]
        files = {}
        output_paths = []
        expected_count = None
        expected_bps = None
        for camera, source in sources.items():
            video = resolve_camera_video(trial_dir, camera, cfg)
            if cfg.get("cameras") and video is None:
                raise DataIntegrityError(f"No video for {camera} in {trial_dir}.")
            video_count = probe_frames_fast(video) if video else None
            spec = specs.get(camera)
            already_in_view = bool(
                spec
                and spec.source_camera != camera
                and resolve_physical_camera_mp4(trial_dir, camera, cameras) == video
            )
            if not already_in_view and spec is not None and spec.source_camera == camera and spec.crop and video:
                _, vw, vh = _probe_video_metadata(video)
                cw, ch = spec.crop[2] - spec.crop[0], spec.crop[3] - spec.crop[1]
                has_pre_split_sibling = any(
                    other.source_camera == camera
                    and other.name != camera
                    and resolve_physical_camera_mp4(trial_dir, other.name, cameras) is not None
                    for other in specs.values()
                )
                if (vw, vh) == (cw, ch) and (
                    spec.crop[0] > 0
                    or spec.crop[1] > 0
                    or (trial_dir / f"{camera}_combined.mp4").is_file()
                    or has_pre_split_sibling
                ):
                    already_in_view = True
            out_stem = f"{camera}{suffix}"
            output = eks_to_anipose_h5(snapshots[source], staging / f"{out_stem}.h5", scorer, cfg,
                                       video_path=video, view_coordinates=already_in_view)
            frame = pd.read_hdf(output, key="df_with_missing")
            validate_pose_frames(frame, source, video_count)
            validate_pose_frames(frame, source, expected_count)
            cam_bps = tuple(frame.columns.get_level_values("bodyparts").unique())
            if expected_bps is not None and cam_bps != expected_bps:
                raise DataIntegrityError(
                    f"Bodypart schema mismatch across cameras in {trial_dir}: expected {expected_bps}, got {cam_bps} for {camera}."
                )
            expected_bps = cam_bps
            expected_count = len(frame)
            sidecar = output.with_suffix(".metadata.json")
            sidecar.write_text(json.dumps({
                "pipeline_step": "eks2anipose", "environment_role": "orchestrator", "model_tag": tag,
                "inputs": inputs + ([input_identity(video)] if video else []),
                "required_input_sidecars": [entry["path"] for entry in inputs],
                "output_sha256": file_digest(output),
                "config_inputs": {"virtual_cameras": cfg.get("virtual_cameras"), "preprocess": cfg.get("preprocess")},
            }, indent=2), encoding="utf-8")
            output_paths.append(destination / output.name)
            files.update({output: destination / output.name, sidecar: destination / sidecar.name})

        old_h5 = set(destination.glob("*.h5")) - set(output_paths)
        publish_files(files, destination, remove=[path for old in old_h5
                                                   for path in (old, old.with_suffix(".metadata.json"))])
    return output_paths
