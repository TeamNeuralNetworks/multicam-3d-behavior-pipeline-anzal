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

    output_lp_dir/
    ├── video/
    │   ├── FaceCam_trial01.mp4
    │   ├── FrontCam_trial01.mp4
    │   └── SideCam_trial01.mp4
    ├── labeled_data/
    │   ├── FaceCam_trial01.csv        ← LP-format CSVs from pose-2d/
    │   ├── FrontCam_trial01.csv
    │   └── SideCam_trial01.csv
    └── config.yaml                    ← dynamically generated LP config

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

import logging
import shutil
from pathlib import Path
from typing import Dict, List

import yaml

logger = logging.getLogger(__name__)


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


def _collect_mp4s(experiment_dir: Path, cameras: List[str]) -> List[Path]:
    """
    Recursively collect all MP4 files under *experiment_dir*.

    Only files whose stem contains at least one of the camera names are
    returned; unmatched files are logged as warnings.
    """
    all_mp4s = sorted(experiment_dir.rglob("*.mp4"))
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


def _collect_lp_csvs(experiment_dir: Path) -> List[Path]:
    """
    Collect all LP-format CSVs from ``pose-2d/`` subdirectories under
    *experiment_dir*.

    This matches the output schema from ``format_utils.process_trial_eks2anipose``
    / ``format_utils.dlc_to_lp_csv``, which writes converted CSVs into::

        YYYY-MM-DD / Experiment / Trial / pose-2d / *.csv
    """
    csvs = sorted(experiment_dir.rglob("pose-2d/*.csv"))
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
    logger.info("  Cameras      : %s", cameras)
    logger.info("  Reference    : %s", ref_cam)

    # ── Collect sources ───────────────────────────────────────────────────────
    mp4_paths = _collect_mp4s(experiment_dir, cameras)
    csv_paths = _collect_lp_csvs(experiment_dir)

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
            shutil.copy2(mp4, dst)
            logger.info("  [VIDEO]  %s  →  video/%s", mp4.name, mp4.name)

    # ── Copy LP CSVs ──────────────────────────────────────────────────────────
    for csv_path in csv_paths:
        dst = labeled_data_dir / csv_path.name
        if dst.exists():
            logger.debug("  [SKIP] CSV already exists: %s", dst.name)
        else:
            shutil.copy2(csv_path, dst)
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
