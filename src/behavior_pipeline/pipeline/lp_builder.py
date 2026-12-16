#!/usr/bin/env python3
"""
lp_builder.py  –  Lightning Pose Project Auto-Builder
======================================================

PURPOSE
-------
Scaffold a ready-to-train Lightning Pose (LP) project directory from
the converted MP4s and labelled-data CSVs produced by the upstream
pipeline stages (DLC → format conversion → EKS).

DIRECTORY LAYOUT CREATED
-------------------------
::

    model_weights/projects/LP_{cam}/
    ├── video/
    │   ├── FaceCam_trial01.mp4
    │   ├── FrontCam_trial01.mp4
    │   └── SideCam_trial01.mp4
    ├── labeled_data/
    │   ├── FaceCam_trial01.csv        ← LP-format CSVs from pose-2d/
    │   ├── FrontCam_trial01.csv
    │   └── SideCam_trial01.csv
    └── config.yaml                    ← dynamically generated LP config

DATA DECOUPLING
---------------
Note that Lightning Pose model weights (`.ckpt`), tensorboard logs (`tb_logs`), and prediction CSVs are no longer saved inside the project directory. The pipeline automatically routes them to `outputs/LP_{cam}/` to physically separate inference and training outputs from the raw dataset.

SOURCE CONVENTIONS
------------------
- MP4s are collected from all ``Trial`` subdirectories under *experiment_dir*.
- LP CSVs are collected from the ``pose-2d/`` subdirectory within each Trial
  directory, matching the EKS → Anipose conversion output schema.

CONFIG SCHEMA (config.yml)
--------------------------
::

    cameras:
      - FaceCam
      - FrontCam
      - SideCam
    reference_camera: SideCam

PUBLIC API
----------
    auto_build_lp(experiment_dir, config_path, output_lp_dir)
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def _multiview_view_name(camera: str) -> str:
    """Return the Lightning Pose multiview view token for a camera name."""
    mapping = {
        "FaceCam": "default_Face",
        "FrontCam": "default_Front",
        "SideCam": "default_Side",
        "MirrorSideCam": "default_Mirror",
    }
    if camera in mapping:
        return mapping[camera]
    stem = camera[:-3] if camera.endswith("Cam") else camera
    return f"default_{stem}"


def _multiview_view_names_map(cameras: Sequence[str]) -> Dict[str, str]:
    """Return unique Lightning Pose multiview view tokens across *cameras*."""
    raw = {cam: _multiview_view_name(cam) for cam in cameras}
    counts: Dict[str, int] = {}
    for token in raw.values():
        counts[token] = counts.get(token, 0) + 1
    return {
        cam: (f"default_{cam}" if counts[token] > 1 else token)
        for cam, token in raw.items()
    }


def _multiview_session_stem(
    video_stem: str,
    camera: str,
    fallback_cameras: Sequence[str] = (),
) -> str:
    """Return the shared video-session prefix expected by LP multiview."""
    candidates: List[str] = []
    for cam in (camera, *fallback_cameras):
        if not cam:
            continue
        candidates.extend([
            f"_{cam}",
            cam,
            f"_{cam.removesuffix('Cam')}",
            cam.removesuffix("Cam"),
        ])
    for suffix in candidates:
        if suffix and video_stem.endswith(suffix):
            session = video_stem[: -len(suffix)].strip("_")
            return session or "default"
    return "default"


def _lp_video_destinations(video_paths: Sequence[Path], camera: str) -> Dict[Path, str]:
    """Return collision-safe LP video names that retain the camera suffix.

    Trial videos conventionally share a basename such as ``SideCam.mp4``.
    Copying them into one LP ``videos`` directory by basename silently kept
    only the first trial.  Prefix the camera basename with its session folder,
    and add a stable path digest only when session folder names also collide.
    Keeping ``_<camera>`` at the end of the stem is required by Lightning
    Pose's multiview session matching.
    """
    unique_sources = {
        path.resolve(): path.resolve()
        for path in video_paths
    }
    sources = sorted(unique_sources.values(), key=lambda path: str(path))
    session_names = {
        source: re.sub(r"[^A-Za-z0-9._-]+", "_", source.parent.name).strip("._")
        or "session"
        for source in sources
    }
    session_counts: Dict[str, int] = {}
    for session in session_names.values():
        session_counts[session] = session_counts.get(session, 0) + 1

    destinations: Dict[Path, str] = {}
    for source in sources:
        session = session_names[source]
        if session_counts[session] > 1:
            digest = hashlib.sha1(str(source).encode("utf-8")).hexdigest()[:8]
            session = f"{session}_{digest}"
        destinations[source] = f"{session}_{camera}{source.suffix.lower()}"
    return destinations


def _complete_label_rows(df):
    """Keep image rows where every retained x/y coordinate is present."""
    if df.empty:
        return df
    numeric = df.apply(pd.to_numeric, errors="coerce")
    complete_mask = numeric.notna().all(axis=1)
    return df.loc[complete_mask]


def _count_complete_bodypart_rows_in_df(df: pd.DataFrame, bodyparts: List[str]) -> Dict[str, int]:
    """Count rows with complete x/y labels per requested bodypart."""
    counts = {bp: 0 for bp in bodyparts}
    if df.empty:
        return counts
    bodypart_level = 1 if df.columns.nlevels >= 2 else 0
    coord_level = df.columns.nlevels - 1
    img_mask = df.index.get_level_values(-1).astype(str).str.lower().str.endswith((".png", ".jpg", ".jpeg"))
    df = df.loc[img_mask]
    for bp in bodyparts:
        bp_cols = [
            col for col in df.columns
            if col[bodypart_level] == bp and str(col[coord_level]).lower() in {"x", "y"}
        ]
        if not bp_cols:
            continue
        bp_df = df.loc[:, bp_cols].apply(pd.to_numeric, errors="coerce")
        counts[bp] = int(bp_df.notna().all(axis=1).sum())
    return counts


def count_complete_bodypart_rows(csv_path: Path, bodyparts: List[str]) -> Dict[str, int]:
    """Read a DLC CollectedData CSV and count complete x/y labels per bodypart."""
    from . import format_utils as _fmt

    return _count_complete_bodypart_rows_in_df(_fmt._read_dlc_csv(csv_path), bodyparts)


def resolve_active_bodyparts_from_dlc_csvs(
    csv_paths: List[Path],
    bodyparts: List[str],
    *,
    min_complete_labels: int = 3,
) -> tuple[List[str], Dict[str, int]]:
    """
    Return bodyparts with enough complete x/y labels across the supplied CSVs.

    This never mutates DLC labels or source frame folders. It only decides which
    bodypart columns generated LP datasets should retain.
    """
    counts = {bp: 0 for bp in bodyparts}
    for csv_path in csv_paths:
        csv_counts = count_complete_bodypart_rows(csv_path, bodyparts)
        for bp, count in csv_counts.items():
            counts[bp] += count
    active = [bp for bp, count in counts.items() if count >= min_complete_labels]
    return active, counts


def _label_frame_key(index_value: object, cameras: List[str]) -> tuple[str, str]:
    """Map camera-specific LP image paths to a shared trial/frame key."""
    parts = Path(str(index_value)).parts
    if len(parts) >= 3 and parts[0] == "labeled-data":
        folder = parts[1]
        frame = parts[-1]
    elif len(parts) >= 2:
        folder = parts[-2]
        frame = parts[-1]
    else:
        folder = ""
        frame = str(index_value)

    for cam in sorted(cameras, key=len, reverse=True):
        matched = False
        for suffix in (f"_{cam}", cam, f"_{cam.removesuffix('Cam')}", cam.removesuffix("Cam")):
            if suffix and folder.endswith(suffix):
                folder = folder[: -len(suffix)].strip("_")
                matched = True
                break
        if matched:
            break
    return folder, frame


def _lp_keypoint_names(df: pd.DataFrame) -> List[str]:
    """Return keypoint names with x/y columns from an LP CollectedData CSV."""
    names: List[str] = []
    bodypart_level = 1 if df.columns.nlevels >= 2 else 0
    coord_level = df.columns.nlevels - 1
    for bodypart in df.columns.get_level_values(bodypart_level).unique():
        coords = {
            str(col[coord_level]).lower()
            for col in df.columns
            if col[bodypart_level] == bodypart
        }
        if {"x", "y"}.issubset(coords):
            names.append(str(bodypart))
    return names


# ══════════════════════════════════════════════════════════════════════════════
#  INTERNAL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _load_config(config_path: Path) -> tuple[List[str], str]:
    """
    Parse *config_path* (YAML) and return ``(camera_names, reference_camera)``.
    """
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cameras: List[str] = cfg["cameras"]
    ref_cam: str       = cfg["reference_camera"]

    if ref_cam not in cameras:
        raise ValueError(
            f"reference_camera '{ref_cam}' is not listed in cameras: {cameras}"
        )

    return cameras, ref_cam


def _collect_mp4s(experiment_dir: Path, cameras: List[str], cfg: Optional[dict] = None) -> List[Path]:
    """
    Collect MP4 files from configured trial directories under *experiment_dir*.

    Only files whose stem contains at least one of the camera names are
    returned; unmatched files are logged as warnings.
    Respects selected_trials when cfg is provided.
    """
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
    trial_dirs = get_configured_trial_dirs(experiment_dir, cfg)
    all_mp4s = []
    for td in trial_dirs:
        all_mp4s.extend(td.glob("*.mp4"))
    
    matched: List[Path] = []
    unmatched: List[Path] = []

    for mp4 in all_mp4s:
        if any(cam.lower() in mp4.stem.lower() for cam in cameras):
            matched.append(mp4)
        else:
            unmatched.append(mp4)

    if unmatched:
        logger.warning(
            "  %d MP4 file(s) did not match any camera name and were skipped: %s",
            len(unmatched), [p.name for p in unmatched],
        )

    return matched


def _collect_lp_csvs(experiment_dir: Path, cfg: Optional[dict] = None) -> List[Path]:
    """
    Collect LP-format CSVs from ``pose-2d/`` directories inside each trial dir.

    Explicit per-trial iteration prevents rglob from descending into tag-scoped
    subdirs (pose-2d/<tag>/*.csv) that are written by later pipeline steps.
    Respects selected_trials when cfg is provided.
    """
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
    trial_dirs = get_configured_trial_dirs(experiment_dir, cfg)
    csvs: List[Path] = []
    for td in trial_dirs:
        pose2d = td / "pose-2d"
        if pose2d.is_dir():
            csvs.extend(sorted(pose2d.glob("*.csv")))
    if not csvs:
        logger.warning(
            "  No LP CSVs found in any 'pose-2d/' subdirectory under: %s",
            experiment_dir,
        )
    return csvs


def _generate_lp_config(
    output_lp_dir: Path,
    cameras: List[str],
    ref_camera: str,
    video_dir: Path,
    labeled_data_dir: Path,
    mp4_paths: List[Path],
    csv_paths: List[Path],
) -> Path:
    """
    Generate a ``config.yaml`` for Lightning Pose and write it to
    *output_lp_dir*.

    The generated config follows the Lightning Pose project structure
    conventions, mapping camera names to their corresponding video and
    labeled-data directories.

    Returns
    -------
    Path
        Absolute path to the written ``config.yaml``.
    """
    # Build per-camera video lists (relative paths from output_lp_dir)
    cam_video_map: Dict[str, List[str]] = {cam: [] for cam in cameras}
    for mp4 in mp4_paths:
        for cam in cameras:
            if cam.lower() in mp4.stem.lower():
                rel = (video_dir / mp4.name).relative_to(output_lp_dir)
                cam_video_map[cam].append(str(rel))
                break

    # Build per-camera labeled-data lists
    cam_csv_map: Dict[str, List[str]] = {cam: [] for cam in cameras}
    for csv_path in csv_paths:
        for cam in cameras:
            if cam.lower() in csv_path.stem.lower():
                rel = (labeled_data_dir / csv_path.name).relative_to(output_lp_dir)
                cam_csv_map[cam].append(str(rel))
                break

    config_data = {
        "data": {
            "image_orig_dims": {
                "height": 256,
                "width":  256,
            },
            "image_resize_dims": {
                "height": 256,
                "width":  256,
            },
            "data_dir":          str(output_lp_dir),
            "video_dir":         str(video_dir),
            "csv_file":          [str(labeled_data_dir / p.name) for p in csv_paths],
            "num_keypoints":     None,   # update after first project inspection
            "keypoint_names":    [],     # populate from DLC label config
        },
        "cameras": {
            cam: {
                "videos":       cam_video_map.get(cam, []),
                "labeled_data": cam_csv_map.get(cam, []),
                "is_reference": cam == ref_camera,
            }
            for cam in cameras
        },
        "training": {
            "train_prob":      0.8,
            "val_prob":        0.1,
            "test_prob":       0.1,
            "train_frames":    1,
            "num_gpus":        1,
            "max_epochs":      750,
            "ckpt_every_n_epochs": 50,
        },
        "model": {
            "backbone":              "resnet50",
            "model_type":            "heatmap",
            "do_context":            False,
        },
        "losses": {
            "supervised": {
                "weight": 1.0,
            },
        },
    }

    config_path = output_lp_dir / "config.yaml"
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(config_data, fh, default_flow_style=False, sort_keys=False)

    logger.info("  LP config written: %s", config_path)
    return config_path


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def auto_build_lp(
    experiment_dir: Path,
    config_path: Path,
    output_lp_dir: Path,
) -> None:
    """
    Scaffold a Lightning Pose project directory from existing MP4s and CSVs.

    Steps
    -----
    1. Read ``config_path`` (YAML) for camera names and reference camera.
    2. Collect all MP4 files from *experiment_dir* (recursive, matched by
       camera name).
    3. Collect all LP CSVs from ``pose-2d/`` subdirectories under
       *experiment_dir* — these are produced by the ``convert`` subcommand
       (``dlc2lp`` or ``eks2anipose`` modes).
    4. Scaffold ``output_lp_dir/video/`` and ``output_lp_dir/labeled_data/``.
    5. Copy all MP4s to ``video/`` and all CSVs to ``labeled_data/``.
    6. Generate ``output_lp_dir/config.yaml`` with camera-to-directory mappings.

    Parameters
    ----------
    experiment_dir:
        Path to the experiment directory to harvest MP4s and CSVs from.
        Follows: ``YYYY-MM-DD / Experiment_Name / Trial_Name / ...``
        CSVs must be in ``Trial_Name/pose-2d/*.csv``.
    config_path:
        Absolute path to the pipeline ``config.yml``.
    output_lp_dir:
        Root directory for the scaffolded Lightning Pose project.
        Will be created if it does not exist.

    Raises
    ------
    FileNotFoundError
        If ``config_path`` or ``experiment_dir`` does not exist.
    ValueError
        If no MP4s or CSVs are found under *experiment_dir*.
    """
    experiment_dir = Path(experiment_dir).resolve()
    config_path    = Path(config_path).resolve()
    output_lp_dir  = Path(output_lp_dir).resolve()

    logger.info("=" * 72)
    logger.info("  Lightning Pose Project Auto-Builder")
    logger.info("  experiment_dir : %s", experiment_dir)
    logger.info("  output_lp_dir  : %s", output_lp_dir)
    logger.info("  config         : %s", config_path)
    logger.info("=" * 72)

    if not experiment_dir.exists():
        raise FileNotFoundError(f"experiment_dir does not exist: {experiment_dir}")

    # ── Load config ───────────────────────────────────────────────────────────
    cameras, ref_cam = _load_config(config_path)
    with config_path.open("r", encoding="utf-8") as _fh:
        _full_cfg = yaml.safe_load(_fh) or {}
    logger.info("  Cameras      : %s", cameras)
    logger.info("  Reference    : %s", ref_cam)

    # ── Collect sources ───────────────────────────────────────────────────────
    mp4_paths = _collect_mp4s(experiment_dir, cameras, cfg=_full_cfg)
    csv_paths = _collect_lp_csvs(experiment_dir, cfg=_full_cfg)

    logger.info("  Found %d MP4 file(s).", len(mp4_paths))
    logger.info("  Found %d LP CSV file(s).", len(csv_paths))

    if not mp4_paths:
        raise ValueError(
            f"No MP4 files matching camera names {cameras} found under: {experiment_dir}"
        )
    if not csv_paths:
        raise ValueError(
            f"No LP CSVs found in any 'pose-2d/' subdirectory under: {experiment_dir}\n"
            "Run the 'convert' subcommand first to generate LP-format CSVs."
        )

    # ── Scaffold output directories ───────────────────────────────────────────
    video_dir        = output_lp_dir / "video"
    labeled_data_dir = output_lp_dir / "labeled_data"
    video_dir.mkdir(parents=True, exist_ok=True)
    labeled_data_dir.mkdir(parents=True, exist_ok=True)
    logger.info("  Scaffolded: %s", output_lp_dir)

    # ── Copy MP4s ─────────────────────────────────────────────────────────────
    for mp4 in mp4_paths:
        dst = video_dir / mp4.name
        if dst.exists():
            logger.debug("  [SKIP] Video already exists: %s", dst.name)
        else:
            shutil.copyfile(mp4, dst)
            logger.info("  [VIDEO]  %s  →  video/%s", mp4.name, mp4.name)

    # ── Copy LP CSVs ──────────────────────────────────────────────────────────
    for csv_path in csv_paths:
        dst = labeled_data_dir / csv_path.name
        if dst.exists():
            logger.debug("  [SKIP] CSV already exists: %s", dst.name)
        else:
            shutil.copyfile(csv_path, dst)
            logger.info("  [CSV]    %s  →  labeled_data/%s", csv_path.name, csv_path.name)

    # ── Generate LP config.yaml ───────────────────────────────────────────────
    lp_config = _generate_lp_config(
        output_lp_dir=output_lp_dir,
        cameras=cameras,
        ref_camera=ref_cam,
        video_dir=video_dir,
        labeled_data_dir=labeled_data_dir,
        mp4_paths=mp4_paths,
        csv_paths=csv_paths,
    )

    logger.info("=" * 72)
    logger.info("  [BUILD-LP] Complete.")
    logger.info("  Videos        : %d copied to %s", len(mp4_paths), video_dir)
    logger.info("  CSVs          : %d copied to %s", len(csv_paths), labeled_data_dir)
    logger.info("  LP config     : %s", lp_config)
    logger.info("=" * 72)
    logger.info(
        "\n  Next step: review and edit '%s' to fill in\n"
        "  num_keypoints, keypoint_names, and training hyperparameters\n"
        "  before running: litpose train --config %s",
        lp_config.name, lp_config,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  DLC-NATIVE LP BUILDER  (build_lp_from_dlc)
# ══════════════════════════════════════════════════════════════════════════════

def dlc_label_folders(dlc_config: Path, trials: Sequence[Path] | None = None,
                      analysis_root: Path | None = None, *, explicit: bool = False,
                      strict_only: bool = False) -> list[Path]:
    """Collect DLC labeled sessions that belong to the requested trials (plus external training runs unless strict_only)."""
    from behavior_pipeline.pipeline.annotation_store import sync_collected_data_pair

    labeled_root = dlc_config.parent / "labeled-data"
    if not labeled_root.is_dir():
        return []
    folders = []
    for folder in sorted(labeled_root.iterdir()):
        if not folder.is_dir() or not any(folder.glob("img*.png")):
            continue
        if any(folder.glob("CollectedData_*.h5")):
            sync_collected_data_pair(folder)
        if any(folder.glob("CollectedData_*.csv")):
            folders.append(folder)
    if trials is None or analysis_root is None:
        return folders
    from behavior_pipeline.pipeline.native_extractor import _match_ref_folder_to_trial
    from behavior_pipeline.utils.path_utils import get_trial_dirs

    candidates = get_trial_dirs(analysis_root)
    all_candidates = {cand.resolve() for cand in candidates}
    eligible = {trial.resolve() for trial in trials}
    if not explicit and eligible == all_candidates:
        return folders
    with dlc_config.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    camera = re.sub(r"_dlc$", "", cfg.get("Task", ""), flags=re.IGNORECASE)
    result = []
    for folder in folders:
        trial_record = folder / "trial.json"
        if trial_record.is_file():
            import json

            try:
                payload = json.loads(trial_record.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = {}
            raw_trial = payload.get("trial") or payload.get("trial_dir")
            raw_src = payload.get("source_trial_dir")
            if raw_trial:
                trial_path = Path(str(raw_trial))
                trial = trial_path if trial_path.is_absolute() else (analysis_root / trial_path)
                resolved_trial = trial.resolve() if trial.exists() else trial
                if resolved_trial in all_candidates:
                    if resolved_trial in eligible:
                        result.append(folder)
                    continue
                if not strict_only:
                    src_dir = Path(str(raw_src)) if raw_src else (trial_path if trial_path.is_absolute() else None)
                    if src_dir is None or not (src_dir / ".preflight_failed").exists():
                        result.append(folder)
                continue
        try:
            trial, _ = _match_ref_folder_to_trial(
                folder.name,
                camera,
                candidates,
                cfg,
                strict=True,
                ref_folder_dir=folder,
                analysis_root=analysis_root,
            )
        except RuntimeError as exc:
            if not strict_only and "Ambiguous" not in str(exc):
                result.append(folder)
            else:
                logger.warning("%s", exc)
            continue
        if trial.resolve() in eligible:
            result.append(folder)
    return result


def build_lp_from_dlc(
    dlc_config: Path,
    output_lp_dir: Path,
    video_dir: Optional[Path | Sequence[Path]] = None,
    image_resize: tuple[int, int] = (256, 256),
    max_epochs: int = 300,
    train_prob: float = 0.8,
    backbone: str = "resnet50_animal_ap10k",
    model_name: str = "test",
    multiview_training: bool = True,
    training_overrides: Optional[dict] = None,
    active_bodyparts: Optional[List[str]] = None,
    force: bool = False,
    trial_scope_root: Optional[Path] = None,
    label_folders: Optional[Sequence[Path]] = None,
    explicit_label_scope: bool = False,
    holdout_sessions: Sequence[str] = (),
    camera_name: Optional[str] = None,
    cfg: Optional[dict] = None,
) -> Path:
    """Scaffold a ready-to-train Lightning Pose project from a single DLC project.

    LP's ``BaseTrackingDataset`` reads labeled data with
    ``pd.read_csv(..., header=[0,1,2], index_col=0)`` and calls
    ``reshape(-1, 2)``, requiring **exactly x and y per keypoint** (no
    likelihood column).  This function:

    1. Reads the DLC ``config.yaml`` to extract bodyparts, scorer, and the
       path to the labeled video.
    2. Finds ``labeled-data/<cam>/CollectedData_<scorer>.csv`` and all
       ``img*.png`` frames.
    3. Creates *output_lp_dir* with::

           output_lp_dir/
           ├── config.yaml             ← LP Hydra config (matches config_default.yaml)
           ├── CollectedData_<cam>.csv ← LP-format CSV (x+y only, no likelihood)
           ├── labeled-data/<cam>/     ← frame PNGs copied from DLC project
           └── videos/                 ← symlinks to MP4 videos

    4. Converts the DLC CSV to LP format via :func:`format_utils.dlc_to_lp_csv`.
    5. Generates a fully-valid LP Hydra ``config.yaml``.

    Parameters
    ----------
    dlc_config:
        Path to the DLC project ``config.yaml`` (e.g.
        ``projects/SideCam_DLC-anzalks-DATE/config.yaml``).
    output_lp_dir:
        Root of the LP project to create.
    video_dir:
        Directory containing the MP4 for downstream prediction. Training-time
        prediction remains disabled because the pipeline runs inference in its
        dedicated ``predict`` step.
    image_resize:
        ``(height, width)`` to resize images during training.  Default
        ``(256, 256)`` matches LP's built-in default.
    max_epochs:
        Maximum training epochs (default 300; use 50 for a quick smoke test).
    train_prob:
        Fraction of labeled frames used for training (rest → validation).
    backbone:
        LP backbone name.  Default ``resnet50_animal_ap10k`` (pretrained on
        animal pose; works well for rodent experiments with few labeled frames).
    model_name:
        ``model.model_name`` field in the LP config (used as a subdirectory
        inside the output dir during training).

    Returns
    -------
    Path
        Absolute path to the written LP ``config.yaml``.

    Raises
    ------
    FileNotFoundError
        If *dlc_config* does not exist, or no labeled frames are found.
    ValueError
        If the DLC project has no bodyparts defined.
    """
    from . import format_utils as _fmt

    dlc_config    = Path(dlc_config).resolve()
    output_lp_dir = Path(output_lp_dir).resolve()

    if not dlc_config.exists():
        raise FileNotFoundError(f"DLC config not found: {dlc_config}")

    logger.info("=" * 72)
    logger.info("  LP Builder (from DLC project)")
    logger.info("  DLC config    : %s", dlc_config)
    logger.info("  LP output dir : %s", output_lp_dir)
    logger.info("=" * 72)

    # ── Read DLC config ───────────────────────────────────────────────────────
    with dlc_config.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh)

    if active_bodyparts is not None:
        bodyparts: List[str] = active_bodyparts
    else:
        bodyparts: List[str] = dlc_cfg.get("bodyparts", [])
    if not bodyparts:
        raise ValueError(
            f"DLC config has no bodyparts defined: {dlc_config}\n"
            "Edit the DLC config.yaml to set bodyparts before building LP."
        )
    scorer: str = dlc_cfg.get("scorer", "scorer")

    # Camera name = explicit caller override, DLC Task field, or project folder prefix.
    task: str = str(dlc_cfg.get("Task") or "")
    if camera_name:
        cam_name = str(camera_name)
    else:
        cam_name = (
            task.replace("_DLC", "").replace("_dlc", "").replace("_DLC_dlc", "").strip("_")
            or dlc_config.parent.name.split("_DLC")[0].split("_dlc")[0].split("-")[0]
            or "cam"
        )
    logger.info("  Camera name   : %s", cam_name)
    logger.info("  Bodyparts     : %s", bodyparts)
    logger.info("  Scorer        : %s", scorer)

    dlc_project_dir = dlc_config.parent

    # ── Find labeled-data frames ──────────────────────────────────────────────
    labeled_data_root = dlc_project_dir / "labeled-data"
    frame_dirs = (list(label_folders) if label_folders is not None
                  else dlc_label_folders(dlc_config))

    if not frame_dirs:
        raise FileNotFoundError(
            f"No labeled frame folders found under {labeled_data_root}.\n"
            "Run deeplabcut.extract_frames(), label the project, and save "
            "CollectedData CSVs before building LP."
        )

    frame_dirs = sorted(frame_dirs)
    frame_dir_records = []
    total_frames = 0
    for frame_dir in frame_dirs:
        frame_files = sorted(frame_dir.glob("img*.png"))
        from behavior_pipeline.pipeline.annotation_store import _select_collected_csv

        dlc_csv = _select_collected_csv(frame_dir, scorer)
        if dlc_csv is None:
            continue
        frame_dir_records.append((frame_dir, frame_files, dlc_csv))
        total_frames += len(frame_files)
        logger.info("  Frames found  : %d in '%s'", len(frame_files), frame_dir.name)
        logger.info("  DLC CSV       : %s", dlc_csv)

    if not frame_dir_records:
        raise FileNotFoundError(
            f"No CollectedData_*.csv found under labeled frame folders in {labeled_data_root}.\n"
            "Complete labeling in the DLC GUI and save before building LP."
        )
    logger.info(
        "  Labeled trials : %d folder(s), %d frame image(s)",
        len(frame_dir_records),
        total_frames,
    )

    if active_bodyparts is None:
        detected_bodyparts, bodypart_counts = resolve_active_bodyparts_from_dlc_csvs(
            [record[2] for record in frame_dir_records],
            bodyparts,
        )
        if not detected_bodyparts:
            raise ValueError(
                "No active bodyparts have at least 3 complete x/y labels. "
                f"Counts: {bodypart_counts}. LP project generation aborted."
            )
        if detected_bodyparts != bodyparts:
            dropped = set(bodyparts) - set(detected_bodyparts)
            logger.warning(
                "Auto-cleanup dropped bodyparts with fewer than 3 complete labels in %s: %s",
                dlc_config.parent.name,
                dropped,
            )
            bodyparts = detected_bodyparts
    elif not active_bodyparts:
        raise ValueError("active_bodyparts was empty. LP project generation aborted.")

    # ── Scaffold LP output directory ──────────────────────────────────────────
    lp_video_dir   = output_lp_dir / "videos"
    lp_video_dir.mkdir(parents=True, exist_ok=True)

    # ── Convert DLC CSV → LP CSV (x+y only, no likelihood) ───────────────────
    lp_csv_name = f"CollectedData_{cam_name}.csv"
    lp_csv_path = output_lp_dir / lp_csv_name

    canonical_scorer = str(scorer or "scorer")
    canonical_columns = pd.MultiIndex.from_tuples(
        [(canonical_scorer, bp, coord) for bp in bodyparts for coord in ("x", "y")],
        names=["scorer", "bodyparts", "coords"],
    )

    converted_frames = []
    for _frame_dir, _frame_files, dlc_csv in frame_dir_records:
        df = _fmt._read_dlc_csv(dlc_csv)
        keep = [
            str(bp) in bodyparts and str(coord).lower() in {"x", "y"}
            for (_, bp, coord) in df.columns
        ]
        df = df.loc[:, keep]
        if df.empty or df.shape[1] == 0:
            raise ValueError(
                f"No x/y columns remain after dropping likelihood in {dlc_csv}. "
                "Ensure the CSV is a standard DLC CollectedData file."
            )
        img_mask = df.index.get_level_values(-1).astype(str).str.lower().str.endswith((".png", ".jpg", ".jpeg"))
        df = df.loc[img_mask]
        if len(df) == 0:
            logger.warning(
                "  Skipping %s: no labeled frames found.",
                dlc_csv.parent.name,
            )
            continue

        aligned_data: Dict[tuple[str, str, str], pd.Series] = {}
        for bp in bodyparts:
            for coord in ("x", "y"):
                matching_cols = [
                    col for col in df.columns
                    if str(col[1]) == bp and str(col[2]).lower() == coord
                ]
                if not matching_cols:
                    aligned_data[(canonical_scorer, bp, coord)] = pd.Series(
                        float("nan"), index=df.index, dtype="float64"
                    )
                elif len(matching_cols) == 1:
                    aligned_data[(canonical_scorer, bp, coord)] = pd.to_numeric(
                        df[matching_cols[0]], errors="coerce"
                    )
                else:
                    sub_num = df.loc[:, matching_cols].apply(pd.to_numeric, errors="coerce")
                    aligned_data[(canonical_scorer, bp, coord)] = sub_num.bfill(axis=1).iloc[:, 0]

        norm_df = pd.DataFrame(aligned_data, index=df.index)
        norm_df.columns = canonical_columns
        norm_df = norm_df.dropna(how="all")
        if len(norm_df) == 0:
            logger.warning(
                "  Skipping %s: no labeled frames found.",
                dlc_csv.parent.name,
            )
            continue
        norm_df.index = ["/".join(str(v) for v in idx) for idx in norm_df.index]
        converted_frames.append(norm_df)

    if not converted_frames:
        raise ValueError(
            "No fully labeled frames found across any trial. "
            "Label all bodyparts in at least one frame per trial before running build-lp."
        )

    lp_df = pd.concat(converted_frames, axis=0)
    lp_df = lp_df[~lp_df.index.duplicated(keep="first")]
    lp_csv_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Copy only frames retained in the LP CSV ───────────────────────────────
    kept_rel_paths = {Path(str(idx)).as_posix() for idx in lp_df.index}
    copied = 0
    already_count = 0
    import sys as _sys
    for frame_dir, frame_files, _dlc_csv in frame_dir_records:
        lp_labeled_dir = output_lp_dir / "labeled-data" / frame_dir.name
        lp_labeled_dir.mkdir(parents=True, exist_ok=True)
        already = {f.name for f in lp_labeled_dir.glob("img*.png")}
        already_count += len(already)
        for src in frame_files:
            rel_path = (Path("labeled-data") / frame_dir.name / src.name).as_posix()
            dst = lp_labeled_dir / src.name
            if rel_path not in kept_rel_paths:
                if dst.exists():
                    dst.unlink()
                continue
            if src.name in already and not force:
                continue
            if force and dst.exists():
                dst.unlink()
            if _sys.platform != "win32":
                try:
                    dst.symlink_to(src.resolve())
                except OSError:
                    shutil.copyfile(src, dst)
            else:
                shutil.copyfile(src, dst)
            copied += 1
    logger.info("  Frames copied/symlinked : %d (already present: %d)", copied, already_count)

    lp_df.to_csv(lp_csv_path, na_rep="NaN")
    logger.info(
        "Written %d labeled frames, %d keypoints to %s",
        len(lp_df),
        lp_df.shape[1] // 2,
        lp_csv_path,
    )
    logger.info("  LP CSV        : %s", lp_csv_path)

    # ── Symlink video(s) into LP project ──────────────────────────────────────
    if video_dir is not None:
        if isinstance(video_dir, (str, Path)):
            video_roots = [Path(video_dir).resolve()]
        else:
            video_roots = [Path(root).resolve() for root in video_dir]

        found_vids = []
        for video_root in video_roots:
            find = video_root.glob if trial_scope_root is not None else video_root.rglob
            found_vids.extend(sorted(find(f"{cam_name}.mp4")))

        if not found_vids:
            from behavior_pipeline.core.virtual_cameras import resolve_camera_video
            from behavior_pipeline.pipeline.ingest_adapters import match_camera_from_stem
            from behavior_pipeline.utils.path_utils import get_trial_dirs

            configured_cams = list(dict.fromkeys([cam_name, *((cfg or {}).get("cameras") or [])]))
            for video_root in video_roots:
                trial_dirs = [video_root] if trial_scope_root is not None else get_trial_dirs(video_root)
                for td in trial_dirs:
                    resolved_vid = resolve_camera_video(td, cam_name, cfg) if cfg else None
                    if resolved_vid is not None and resolved_vid.exists():
                        found_vids.append(resolved_vid)
                        continue
                    for p in sorted(td.glob("*.mp4")):
                        if match_camera_from_stem(p.stem, configured_cams) == cam_name:
                            found_vids.append(p)
        video_destinations = _lp_video_destinations(found_vids, cam_name)
        desired_names = set(video_destinations.values())

        # The LP videos directory is generated content. Remove links left by
        # the old basename-only scheme (or trials no longer selected), so a
        # rebuild cannot silently train on an extra/stale video.
        for stale_video in lp_video_dir.glob("*.mp4"):
            if stale_video.name not in desired_names:
                stale_video.unlink()
                logger.info("  Removed stale LP video: %s", stale_video.name)

        for src_vid, dest_name in video_destinations.items():
            dest_vid = lp_video_dir / dest_name
            destination_present = dest_vid.exists() or dest_vid.is_symlink()
            points_to_source = (
                dest_vid.is_symlink()
                and dest_vid.resolve() == src_vid.resolve()
            )
            if destination_present and (
                force or (dest_vid.is_symlink() and not points_to_source)
            ):
                dest_vid.unlink()
                destination_present = False
            if not destination_present:
                # Use symlink on POSIX (fast, space-saving) and copy on Windows
                # (symlinks require elevated privileges or Developer Mode).
                import sys as _sys
                if _sys.platform != "win32":
                    try:
                        dest_vid.symlink_to(src_vid)
                        logger.info("  Video symlink : %s → %s", dest_vid.name, src_vid)
                    except OSError:
                        shutil.copyfile(src_vid, dest_vid)
                        logger.info("  Video copy    : %s ← %s", dest_vid.name, src_vid)
                else:
                    shutil.copyfile(src_vid, dest_vid)
                    logger.info("  Video copy    : %s ← %s", dest_vid.name, src_vid)

    # ── Generate LP Hydra config.yaml ─────────────────────────────────────────
    h, w = image_resize
    val_prob = (1.0 - train_prob) / 2.0

    # milestones scaled to max_epochs
    m1 = max(1, int(max_epochs * 0.50))
    m2 = max(1, int(max_epochs * 0.67))
    m3 = max(1, int(max_epochs * 0.83))

    # Search for existing checkpoint for Transfer Learning
    latest_ckpt = None
    tb_logs_dir = output_lp_dir.parent.parent / "outputs" / output_lp_dir.name / "tb_logs"
    if tb_logs_dir.exists():
        ckpt_files = list(tb_logs_dir.rglob("*.ckpt"))
        if ckpt_files:
            latest_ckpt = str(max(ckpt_files, key=lambda p: p.stat().st_mtime).resolve())
            logger.info("  Found checkpoint for transfer learning: %s", latest_ckpt)

    # Setup training overrides
    training_overrides = training_overrides or {}

    numeric_lp = lp_df.apply(pd.to_numeric, errors="coerce")
    singleview_pca_cols = [
        bp_idx
        for bp_idx in range(len(bodyparts))
        if int(numeric_lp.iloc[:, [2 * bp_idx, 2 * bp_idx + 1]].notna().all(axis=1).sum()) >= 2
    ]
    default_losses = ["pca_multiview"] if multiview_training else (
        ["pca_singleview"] if len(singleview_pca_cols) >= 2 else []
    )
    resolved_losses = list(training_overrides.get("losses_to_use", default_losses))
    if len(singleview_pca_cols) < 2 and "pca_singleview" in resolved_losses:
        resolved_losses = [loss for loss in resolved_losses if loss != "pca_singleview"]

    lp_hydra_cfg: Dict[str, object] = {
        "data": {
            "image_resize_dims": {"height": h, "width": w},
            "data_dir": str(output_lp_dir),
            "video_dir": str(lp_video_dir),
            "csv_file": lp_csv_name,
            "num_keypoints": len(bodyparts),
            "keypoint_names": bodyparts,
            "mirrored_column_matches": None,
            "columns_for_singleview_pca": singleview_pca_cols,
        },
        "training": {
            "imgaug": "dlc",
            "train_batch_size": training_overrides.get("train_batch_size", 4),
            "val_batch_size": 8,
            "test_batch_size": 8,
            "limit_train_batches": training_overrides.get("limit_train_batches", 100),
            "train_prob": train_prob,
            "val_prob": val_prob,
            "train_frames": 1,
            "num_gpus": 1,
            "unfreezing_epoch": 10,
            "min_epochs": max(20, max_epochs // 6),
            "max_epochs": max_epochs,
            "log_every_n_steps": 5,
            "check_val_every_n_epoch": 5,
            "ckpt_every_n_epochs": None,
            "early_stopping": training_overrides.get("early_stopping", True),
            "early_stop_patience": training_overrides.get("early_stop_patience", 3),
            "rng_seed_data_pt": 0,
            "rng_seed_model_pt": 0,
            "optimizer": "Adam",
            "optimizer_params": {"learning_rate": 1e-3},
            "lr_scheduler": "multisteplr",
            "lr_scheduler_params": {
                "multisteplr": {
                    "milestones": [m1, m2, m3],
                    "gamma": 0.5,
                }
            },
            "uniform_heatmaps_for_nan_keypoints": True,
        },
        "model": {
            "losses_to_use": resolved_losses,
            "backbone": backbone,
            "model_type": "heatmap",
            "heatmap_loss_type": "mse",
            "model_name": model_name,
            "checkpoint": latest_ckpt,
        },
        "dali": {
            "base": {
                "train": {"sequence_length": training_overrides.get("sequence_length", 32)},
                "predict": {"sequence_length": 96},
            },
            "context": {
                "train": {"batch_size": training_overrides.get("context_batch_size", 16)},
                "predict": {"sequence_length": 96},
            },
        },
    }
    
    if holdout_sessions:
        lp_hydra_cfg["data"]["holdout_sessions"] = list(holdout_sessions)
        # A previous checkpoint may have been trained with the held-out trials.
        lp_hydra_cfg["model"]["checkpoint"] = None

    # Conditionally add multiview losses
    losses = {
        "pca_singleview": {
            "log_weight": 5.0,
            "components_to_keep": 0.99,
            "epsilon": None,
        }
    }
    if multiview_training:
        losses["pca_multiview"] = {
            "log_weight": 5.0,
            "components_to_keep": 3,
            "epsilon": None,
        }
        losses["temporal"] = {
            "log_weight": 5.0,
            "epsilon": 20.0,
            "prob_threshold": 0.05,
        }
    lp_hydra_cfg["losses"] = losses
    
    lp_hydra_cfg.update({
        "eval": {
            "predict_vids_after_training": False,
            "test_videos_directory": str(lp_video_dir) if video_dir else str(lp_video_dir),
            "save_vids_after_training": False,
            "colormap": "cool",
            "confidence_thresh_for_vid": 0.90,
            "hydra_paths": [" "],
        },
        "callbacks": {
            "anneal_weight": {
                "attr_name": "total_unsupervised_importance",
                "init_val": 0.0,
                "increase_factor": 0.01,
                "final_val": 1.0,
                "freeze_until_epoch": 0,
            }
        },
    })

    lp_config_path = output_lp_dir / "config.yaml"
    with lp_config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(lp_hydra_cfg, fh, default_flow_style=False, sort_keys=False, allow_unicode=True)

    logger.info("=" * 72)
    logger.info("  [BUILD-LP-FROM-DLC] Complete.")
    logger.info("  LP project    : %s", output_lp_dir)
    logger.info("  Frames        : %d across %d folder(s)  (%s)", len(lp_df), len(frame_dir_records), output_lp_dir / "labeled-data")
    logger.info("  CSV           : %s", lp_csv_path)
    logger.info("  Config        : %s", lp_config_path)
    logger.info("  Keypoints     : %d  %s", len(bodyparts), bodyparts)
    logger.info("=" * 72)
    logger.info(
        "\n  Train with:\n"
        "    conda activate lp\n"
        "    litpose train %s\n"
        "\n  Predict with:\n"
        "    litpose predict <model_dir> --videos %s",
        lp_config_path, lp_video_dir,
    )

    from behavior_pipeline.core.provenance import input_identity
    from behavior_pipeline.core.utils import _write_metadata_sidecar

    original_inputs = [dlc_config, *(record[2] for record in frame_dir_records)]
    if video_dir is not None:
        original_inputs.extend(found_vids)
    _write_metadata_sidecar(lp_config_path, {
        "pipeline_step": "build-lp", "environment_role": "orchestrator",
        "inputs": [input_identity(path) for path in original_inputs],
        "dlc_labels": {"config": str(dlc_config.absolute()), "explicit": explicit_label_scope,
                       "files": [record[2].relative_to(dlc_project_dir).as_posix()
                                 for record in frame_dir_records]},
        "trial_scope": {"root": str(trial_scope_root.resolve()), "trials": [str(path) for path in video_roots]}
        if trial_scope_root is not None and video_dir is not None else None,
    })
    return lp_config_path


def _resolve_single_lp_project(projects_root: Path, camera: str, tag: str) -> Path:
    """Locate per-camera LP project directory for *camera* and *tag*."""
    tagged = projects_root / f"LP_{camera}_{tag}"
    if tagged.exists() or tag != "default":
        return tagged
    untagged = projects_root / f"LP_{camera}"
    return untagged if untagged.exists() else tagged


def scaffold_multiview_from_single_projects(
    cameras: List[str],
    tag: str,
    projects_root: Path,
    ref_camera: str,
    training_overrides: Optional[dict] = None,
    force: bool = False,
    cfg: Optional[dict] = None,
) -> Path:
    """
    Build a unified Lightning Pose multiview project from per-camera LP projects.

    The per-camera projects remain the source of converted LP CSVs, frame
    folders, and video symlinks.  This function creates one
    ``projects/multiview/LP_Multiview_<tag>`` config that Lightning Pose can
    train as a shared multiview model.
    """
    projects_root = Path(projects_root).resolve()
    tag = tag or "default"
    mv_dir = projects_root / "multiview" / f"LP_Multiview_{tag}"
    videos_dir = mv_dir / "videos"
    labeled_root = mv_dir / "labeled-data"
    mv_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)
    labeled_root.mkdir(parents=True, exist_ok=True)
    for stale_video in videos_dir.glob("*.mp4"):
        stale_video.unlink()

    ref_project = _resolve_single_lp_project(projects_root, ref_camera, tag)
    ref_config_path = ref_project / "config.yaml"
    if not ref_config_path.exists():
        raise FileNotFoundError(
            f"Reference LP project config not found for multiview scaffold: {ref_config_path}"
        )

    with ref_config_path.open("r", encoding="utf-8") as fh:
        mv_cfg = yaml.safe_load(fh) or {}

    source_csvs: Dict[str, Path] = {}
    raw_dfs: Dict[str, pd.DataFrame] = {}
    source_dfs: Dict[str, pd.DataFrame] = {}
    source_frames = {}
    source_keypoints: Dict[str, List[str]] = {}
    for cam in cameras:
        src_project = _resolve_single_lp_project(projects_root, cam, tag)
        src_csv = src_project / f"CollectedData_{cam}.csv"
        if not src_csv.exists():
            raise FileNotFoundError(f"LP CSV missing for multiview scaffold: {src_csv}")
        raw_df = pd.read_csv(src_csv, header=[0, 1, 2], index_col=0)
        raw_dfs[cam] = raw_df
        csv_df = _complete_label_rows(raw_df)
        source_csvs[cam] = src_csv
        source_dfs[cam] = csv_df
        source_keypoints[cam] = _lp_keypoint_names(raw_df)
        source_frames[cam] = {
            _label_frame_key(index_value, cameras)
            for index_value in csv_df.index
        }

    keypoint_names = source_keypoints[cameras[0]] if cameras else []
    mismatched_keypoints = {
        cam: names
        for cam, names in source_keypoints.items()
        if names != keypoint_names
    }
    if mismatched_keypoints:
        raise ValueError(
            "Multiview LP CSVs have different keypoint sets after filtering: "
            f"{mismatched_keypoints}. Rebuild/label all views with the same active bodyparts."
        )

    from behavior_pipeline.pipeline.native_extractor import _find_camera_dlc_config

    extra_synced_pngs_by_cam: Dict[str, Dict[tuple[str, str], Tuple[str, Path]]] = {c: {} for c in cameras}
    common_frame_keys = set.intersection(*source_frames.values()) if source_frames else set()
    if not common_frame_keys and raw_dfs:
        partial_dfs: Dict[str, pd.DataFrame] = {}
        partial_frames: Dict[str, set] = {}
        for cam, raw_df in raw_dfs.items():
            numeric = raw_df.apply(pd.to_numeric, errors="coerce")
            part_df = raw_df.loc[numeric.notna().any(axis=1)]
            partial_dfs[cam] = part_df
            partial_frames[cam] = {
                _label_frame_key(index_value, cameras)
                for index_value in part_df.index
            }
        partial_common = set.intersection(*partial_frames.values()) if partial_frames else set()
        if partial_common:
            logger.info(
                "  Multiview scaffold using %d synchronized frame(s) with partial view occlusions.",
                len(partial_common),
            )
            source_dfs = partial_dfs
            common_frame_keys = partial_common
        else:
            # Tier 3: Disjoint or unequal per-camera labeled frames where synchronized PNGs
            # exist on disk across all cameras (e.g. frames labeled in one camera view only).
            union_keys = set.union(*partial_frames.values()) if partial_frames else set()
            disk_frames_by_cam: Dict[str, Dict[tuple[str, str], Tuple[str, Path]]] = {}
            for cam in cameras:
                cam_disk: Dict[tuple[str, str], Tuple[str, Path]] = {}
                search_roots: List[Path] = []
                lp_labeled = _resolve_single_lp_project(projects_root, cam, tag) / "labeled-data"
                if lp_labeled.is_dir():
                    search_roots.append(lp_labeled)
                dlc_cfg_p = _find_camera_dlc_config(projects_root, cam)
                if dlc_cfg_p is not None and (dlc_cfg_p.parent / "labeled-data").is_dir():
                    search_roots.append(dlc_cfg_p.parent / "labeled-data")
                for l_root in search_roots:
                    for sub_d in sorted(l_root.iterdir()):
                        if not sub_d.is_dir():
                            continue
                        for img_p in sorted(sub_d.glob("img*.png")):
                            rel_idx = f"labeled-data/{sub_d.name}/{img_p.name}"
                            fkey = _label_frame_key(rel_idx, cameras)
                            if fkey not in cam_disk:
                                cam_disk[fkey] = (sub_d.name, img_p)
                disk_frames_by_cam[cam] = cam_disk

            valid_union = {
                fkey
                for fkey in union_keys
                if all(fkey in partial_frames[c] or fkey in disk_frames_by_cam[c] for c in cameras)
            }
            if valid_union:
                logger.warning(
                    "  Multiview scaffold found 0 overlapping labeled frames across all cameras; "
                    "aligning %d synchronized frame(s) labeled in subset(s) of cameras using NaN padding.",
                    len(valid_union),
                )
                augmented_dfs: Dict[str, pd.DataFrame] = {}
                for cam in cameras:
                    part_df = partial_dfs[cam].copy()
                    existing_keys = {_label_frame_key(idx_v, cameras) for idx_v in part_df.index}
                    missing_keys = sorted(valid_union - existing_keys)
                    if missing_keys:
                        new_rows_idx: List[str] = []
                        for m_key in missing_keys:
                            folder_name, img_p = disk_frames_by_cam[cam][m_key]
                            rel_idx = f"labeled-data/{folder_name}/{img_p.name}"
                            new_rows_idx.append(rel_idx)
                            extra_synced_pngs_by_cam[cam][m_key] = (folder_name, img_p)
                        nan_df = pd.DataFrame(
                            float("nan"),
                            index=new_rows_idx,
                            columns=part_df.columns,
                        )
                        part_df = pd.concat([part_df, nan_df], axis=0)
                    augmented_dfs[cam] = part_df
                source_dfs = augmented_dfs
                common_frame_keys = valid_union

    if not common_frame_keys:
        raise ValueError(
            "No common fully labeled frames were found across camera LP CSVs. "
            "Finish labels for the same frame numbers in every camera view before building multiview."
        )

    ordered_common_keys = sorted(common_frame_keys)

    held_out = set()
    for cam in cameras:
        config_file = _resolve_single_lp_project(projects_root, cam, tag) / "config.yaml"
        if config_file.is_file():
            camera_config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
            held_out.update(camera_config.get("data", {}).get("holdout_sessions", []))
    if held_out:
        mv_cfg["data"]["holdout_sessions"] = sorted(held_out)
        mv_cfg["model"]["checkpoint"] = None

    from behavior_pipeline.pipeline.native_extractor import _virtual_camera_source_map

    virtual_source_map = _virtual_camera_source_map(cfg or {"cameras": list(cameras)})
    view_name_by_cam = _multiview_view_names_map(cameras)
    view_names = [view_name_by_cam[cam] for cam in cameras]

    # Detect labeled-data subfolder names shared by multiple cameras (e.g. outliers_*)
    # so they can be namespaced per camera under LP_Multiview_<tag>/labeled-data/.
    folder_cam_owners: Dict[str, List[str]] = {}
    for cam in cameras:
        seen_cam_folders: set[str] = set()
        src_labeled_root = _resolve_single_lp_project(projects_root, cam, tag) / "labeled-data"
        if src_labeled_root.is_dir():
            for d in src_labeled_root.iterdir():
                if d.is_dir():
                    seen_cam_folders.add(d.name)
        for folder_name, _ in extra_synced_pngs_by_cam.get(cam, {}).values():
            seen_cam_folders.add(folder_name)
        for fname in seen_cam_folders:
            folder_cam_owners.setdefault(fname, []).append(cam)

    csv_files: List[str] = []
    camera_block: Dict[str, Dict[str, object]] = {}
    kept_dfs_by_cam: Dict[str, pd.DataFrame] = {}

    for cam in cameras:
        view_name = view_name_by_cam[cam]
        src_project = _resolve_single_lp_project(projects_root, cam, tag)
        if not src_project.exists():
            raise FileNotFoundError(
                f"Single-view LP project required for multiview scaffold is missing: {src_project}"
            )

        src_csv = source_csvs[cam]
        dst_csv = mv_dir / src_csv.name
        csv_df = source_dfs[cam]

        key_to_index_val: Dict[tuple[str, str], object] = {}
        for index_value in csv_df.index:
            fkey = _label_frame_key(index_value, cameras)
            if fkey in common_frame_keys and fkey not in key_to_index_val:
                key_to_index_val[fkey] = index_value

        ordered_indices = [key_to_index_val[k] for k in ordered_common_keys]
        kept_df = csv_df.loc[ordered_indices].copy()

        # Map shared folder names (such as outliers_*) to camera-namespaced folder names.
        src_labeled_root = src_project / "labeled-data"
        source_labeled_dirs = (
            sorted(d for d in src_labeled_root.iterdir() if d.is_dir())
            if src_labeled_root.exists()
            else []
        )
        all_cam_folder_names = {d.name for d in source_labeled_dirs} | {
            folder_name for folder_name, _ in extra_synced_pngs_by_cam.get(cam, {}).values()
        }
        folder_rename_map: Dict[str, str] = {}
        for fname in sorted(all_cam_folder_names):
            if len(folder_cam_owners.get(fname, [])) > 1:
                folder_rename_map[fname] = f"{fname}_{cam}"
            else:
                folder_rename_map[fname] = fname

        kept_src_frame_paths = {
            Path(str(index_value)).as_posix()
            for index_value in kept_df.index
        }

        if any(k != v for k, v in folder_rename_map.items()):
            remapped_index: List[str] = []
            for idx_val in kept_df.index:
                parts = list(Path(str(idx_val)).parts)
                if len(parts) >= 3 and parts[0] == "labeled-data" and parts[1] in folder_rename_map:
                    parts[1] = folder_rename_map[parts[1]]
                    remapped_index.append("/".join(parts))
                else:
                    remapped_index.append(Path(str(idx_val)).as_posix())
            kept_df.index = remapped_index

        kept_df.to_csv(dst_csv, na_rep="NaN")
        kept_dfs_by_cam[cam] = kept_df
        csv_files.append(dst_csv.name)

        labeled_dirs: List[str] = []
        for src_dir in source_labeled_dirs:
            dst_folder_name = folder_rename_map.get(src_dir.name, src_dir.name)
            dst_dir = labeled_root / dst_folder_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src_frame in sorted(src_dir.glob("img*.png")):
                dst_frame = dst_dir / src_frame.name
                src_rel_path = (Path("labeled-data") / src_dir.name / src_frame.name).as_posix()
                if src_rel_path not in kept_src_frame_paths:
                    if dst_frame.exists() or dst_frame.is_symlink():
                        dst_frame.unlink()
                    continue
                if (dst_frame.exists() or dst_frame.is_symlink()) and not force:
                    continue
                if force and (dst_frame.exists() or dst_frame.is_symlink()):
                    dst_frame.unlink()
                try:
                    dst_frame.symlink_to(src_frame.resolve())
                except OSError:
                    shutil.copyfile(src_frame, dst_frame)
            labeled_dirs.append(f"labeled-data/{dst_folder_name}")

        for folder_name, src_frame in extra_synced_pngs_by_cam.get(cam, {}).values():
            dst_folder_name = folder_rename_map.get(folder_name, folder_name)
            dst_dir = labeled_root / dst_folder_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_frame = dst_dir / src_frame.name
            if force and (dst_frame.exists() or dst_frame.is_symlink()):
                dst_frame.unlink()
            if not (dst_frame.exists() or dst_frame.is_symlink()):
                try:
                    dst_frame.symlink_to(src_frame.resolve())
                except OSError:
                    shutil.copyfile(src_frame, dst_frame)
            rel_dir_entry = f"labeled-data/{dst_folder_name}"
            if rel_dir_entry not in labeled_dirs:
                labeled_dirs.append(rel_dir_entry)

        src_video_root = src_project / "videos"
        video_names: List[str] = []
        source_videos = sorted(src_video_root.glob("*.mp4")) if src_video_root.exists() else []
        fallback_cams: Tuple[str, ...] = ()
        if not source_videos:
            fallback_src_cam = virtual_source_map.get(cam)
            if fallback_src_cam and fallback_src_cam != cam:
                fb_video_root = _resolve_single_lp_project(projects_root, fallback_src_cam, tag) / "videos"
                source_videos = sorted(fb_video_root.glob("*.mp4")) if fb_video_root.exists() else []
                fallback_cams = (fallback_src_cam,)
        for src_video in source_videos:
            session_stem = _multiview_session_stem(
                src_video.stem,
                cam,
                fallback_cameras=fallback_cams,
            )
            dst_video = videos_dir / f"{session_stem}_{view_name}{src_video.suffix}"
            if force and (dst_video.exists() or dst_video.is_symlink()):
                dst_video.unlink()
            if not (dst_video.exists() or dst_video.is_symlink()):
                try:
                    dst_video.symlink_to(src_video.resolve())
                except OSError:
                    shutil.copyfile(src_video, dst_video)
            video_names.append(dst_video.name)

        camera_block[cam] = {
            "videos": video_names,
            "labeled_data": labeled_dirs,
            "is_reference": cam == ref_camera,
        }

    num_keypoints = len(keypoint_names)
    per_cam_bp_counts = {
        cam: [
            int(
                kept_dfs_by_cam[cam]
                .apply(pd.to_numeric, errors="coerce")
                .iloc[:, [2 * bp_idx, 2 * bp_idx + 1]]
                .notna()
                .all(axis=1)
                .sum()
            )
            for bp_idx in range(num_keypoints)
        ]
        for cam in cameras
    }
    co_observed_bp_counts = [
        int(
            np.logical_and.reduce(
                [
                    kept_dfs_by_cam[cam]
                    .apply(pd.to_numeric, errors="coerce")
                    .iloc[:, [2 * bp_idx, 2 * bp_idx + 1]]
                    .notna()
                    .all(axis=1)
                    .to_numpy(dtype=bool)
                    for cam in cameras
                ]
            ).sum()
        )
        for bp_idx in range(num_keypoints)
    ]
    singleview_pca_cols = [
        bp_idx
        for bp_idx in range(num_keypoints)
        if all(per_cam_bp_counts[cam][bp_idx] >= 2 for cam in cameras)
    ]
    multiview_match_cols = [
        bp_idx
        for bp_idx in range(num_keypoints)
        if all(per_cam_bp_counts[cam][bp_idx] >= 1 for cam in cameras)
    ]
    has_cross_view_co_observations = bool(
        multiview_match_cols
        and any(co_observed_bp_counts[bp_idx] >= 1 for bp_idx in multiview_match_cols)
    )

    data_cfg = mv_cfg.setdefault("data", {})
    data_cfg["data_dir"] = str(mv_dir)
    data_cfg["video_dir"] = str(videos_dir)
    data_cfg["csv_file"] = csv_files
    data_cfg["view_names"] = view_names
    data_cfg["keypoint_names"] = keypoint_names
    data_cfg["num_keypoints"] = num_keypoints
    data_cfg["columns_for_singleview_pca"] = singleview_pca_cols
    data_cfg["mirrored_column_matches"] = multiview_match_cols
    mv_cfg["cameras"] = camera_block

    # Scale down batch sizes to prevent GPU OOM during multiview temporal training
    training_overrides = training_overrides or {}
    if "training" in mv_cfg:
        mv_cfg["training"]["train_batch_size"] = training_overrides.get(
            "train_batch_size", max(1, mv_cfg["training"].get("train_batch_size", 4) // len(cameras))
        )
        mv_cfg["training"]["val_batch_size"] = max(1, mv_cfg["training"].get("val_batch_size", 8) // len(cameras))
        mv_cfg["training"]["test_batch_size"] = max(1, mv_cfg["training"].get("test_batch_size", 8) // len(cameras))
    
    if "dali" in mv_cfg:
        if "base" in mv_cfg["dali"] and "train" in mv_cfg["dali"]["base"]:
            seq_len = mv_cfg["dali"]["base"]["train"].get("sequence_length", 32)
            mv_cfg["dali"]["base"]["train"]["sequence_length"] = training_overrides.get(
                "sequence_length", max(16, seq_len // len(cameras))
            )
        if "context" in mv_cfg["dali"] and "train" in mv_cfg["dali"]["context"]:
            ctx_batch = mv_cfg["dali"]["context"]["train"].get("batch_size", 16)
            mv_cfg["dali"]["context"]["train"]["batch_size"] = training_overrides.get(
                "context_batch_size", max(4, ctx_batch // len(cameras))
            )

    losses = mv_cfg.setdefault("losses", {})
    losses["pca_multiview"] = {
        "log_weight": 5.0,
        "components_to_keep": 3,
        "epsilon": None,
    }
    losses["temporal"] = {
        "log_weight": 5.0,
        "epsilon": 20.0,
        "prob_threshold": 0.05,
    }
    model_cfg = mv_cfg.setdefault("model", {})
    configured_mv_losses = list(training_overrides.get("losses_to_use", ["pca_multiview", "temporal"]))
    if not has_cross_view_co_observations and "pca_multiview" in configured_mv_losses:
        logger.warning(
            "  Omitting 'pca_multiview' from multiview losses_to_use because no "
            "simultaneously labeled cross-camera keypoint observations exist."
        )
        configured_mv_losses = [loss for loss in configured_mv_losses if loss != "pca_multiview"]
    model_cfg["losses_to_use"] = configured_mv_losses
    eval_cfg = mv_cfg.setdefault("eval", {})
    eval_cfg["test_videos_directory"] = str(videos_dir)

    mv_config_path = mv_dir / "config.yaml"
    with mv_config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(mv_cfg, fh, default_flow_style=False, sort_keys=False, allow_unicode=True)

    logger.info("  Multiview LP project: %s", mv_dir)
    logger.info("  Multiview CSVs      : %s", csv_files)
    logger.info("  Multiview Config    : %s", mv_config_path)
    from behavior_pipeline.core.provenance import input_identity
    from behavior_pipeline.core.utils import _write_metadata_sidecar

    _write_metadata_sidecar(mv_config_path, {
        "pipeline_step": "build-lp", "environment_role": "orchestrator",
        "inputs": [input_identity(path) for cam in cameras
                   if (path := _resolve_single_lp_project(projects_root, cam, tag) / "config.yaml").is_file()],
    })
    return mv_config_path
