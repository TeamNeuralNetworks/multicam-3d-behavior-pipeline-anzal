#!/usr/bin/env python3
"""
dlc_builder.py  –  DeepLabCut Project Auto-Builder for Secondary Cameras
=========================================================================

PURPOSE
-------
Automate the creation of DeepLabCut (DLC) projects for every camera view
**except** the reference camera, whose DLC project must already exist and
have frames extracted.

WORKFLOW
--------
Given an ``analysis_root`` structured as::

    analysis_root / YYYY-MM-DD / Experiment / Trial /
        {CameraName}.mp4
        ...

This module:

1. Reads ``config.yml`` to get the ordered camera list and reference camera
   name (``reference_camera``).
2. For each non-reference camera, calls
   ``deeplabcut.create_new_project(..., copy_videos=False)`` to scaffold a
   new DLC project directory.
3. Uses :func:`modules.preprocess.extract_synchronized_frames` to copy only
   frames that exist in **all** camera views simultaneously, enforcing strict
   software synchronisation.

CONFIG SCHEMA (config.yml)
--------------------------
::

    cameras:
      - FaceCam
      - FrontCam
      - SideCam
    reference_camera: SideCam

IMPORTANT
---------
This module imports ``deeplabcut`` at call time (not at import time), so it
can be imported in any conda environment without crashing.  The function
raises ``ImportError`` with a helpful message if DLC is not available.

PUBLIC API
----------
    auto_build_dlc(analysis_root, config_path, ref_camera)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import yaml

from . import preprocess as _pre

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
    ref_cam: str = cfg["reference_camera"]

    if ref_cam not in cameras:
        raise ValueError(
            f"reference_camera '{ref_cam}' is not listed in cameras: {cameras}"
        )

    return cameras, ref_cam


def _find_ref_dlc_project(analysis_root: Path, ref_camera: str) -> Optional[Path]:
    """
    Walk *analysis_root* to locate an existing DLC project config for
    *ref_camera*.

    DLC project configs are identified by the pattern::

        analysis_root/**/config.yaml

    where the parent directory name contains the reference camera name.

    Returns the first matching ``config.yaml``, or ``None`` if not found.
    """
    for config_file in analysis_root.rglob("config.yaml"):
        # DLC project folders are typically named:
        #   {ProjectName}-{Experimenter}-{Date}/config.yaml
        if ref_camera.lower() in config_file.parent.name.lower():
            logger.debug("  Found ref-cam DLC project: %s", config_file)
            return config_file

    # Broader fallback: any config.yaml at depth ≤ 3 under analysis_root
    for config_file in analysis_root.rglob("config.yaml"):
        rel_depth = len(config_file.relative_to(analysis_root).parts)
        if rel_depth <= 4:
            logger.debug(
                "  Ref-cam DLC project not found by name; using first "
                "config.yaml found: %s", config_file,
            )
            return config_file

    return None


def _collect_mp4s_for_camera(analysis_root: Path, camera_name: str) -> List[Path]:
    """
    Return all MP4 files under *analysis_root* whose stem contains *camera_name*.
    """
    return sorted(
        p for p in analysis_root.rglob("*.mp4")
        if camera_name.lower() in p.stem.lower()
    )


def _collect_extracted_frame_dirs(
    analysis_root: Path,
    ref_camera: str,
) -> List[Path]:
    """
    Return directories under *analysis_root* that contain extracted reference
    camera frames (img*.png or img*.jpg files inside a ``labeled-data/`` tree).
    """
    frame_dirs: List[Path] = []
    for candidate in analysis_root.rglob("img*.png"):
        parent = candidate.parent
        if parent not in frame_dirs:
            frame_dirs.append(parent)
    for candidate in analysis_root.rglob("img*.jpg"):
        parent = candidate.parent
        if parent not in frame_dirs:
            frame_dirs.append(parent)
    return frame_dirs


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def auto_build_dlc(
    analysis_root: Path,
    config_path: Path,
    ref_camera: str,
) -> None:
    """
    Scaffold DLC projects for all non-reference cameras and synchronise frames.

    For the **reference camera** (``ref_camera``), an existing DLC project
    must already be present inside *analysis_root* with labelled frames
    extracted.  This function locates that project automatically by scanning
    for ``config.yaml`` files whose parent directory name contains the
    reference camera name.

    For every **secondary camera** (all cameras listed in ``config.yml``
    except *ref_camera*):

    1. Creates a new DLC project via ``deeplabcut.create_new_project`` with
       ``copy_videos=False`` (videos stay in-place inside *analysis_root*).
    2. Calls :func:`modules.preprocess.extract_synchronized_frames` to copy
       only frames present in every camera view simultaneously, enforcing
       strict hardware-drop-safe synchronisation.

    Parameters
    ----------
    analysis_root:
        Root of the analysis tree (H.264 MP4 working derivatives).
        Must follow: ``YYYY-MM-DD / Experiment / Trial / {Camera}.mp4``
    config_path:
        Absolute path to the pipeline ``config.yml``.
    ref_camera:
        Name of the reference camera (overrides ``reference_camera`` in
        ``config.yml`` if provided).  DLC project for this camera must
        already exist inside *analysis_root*.

    Raises
    ------
    ImportError
        If ``deeplabcut`` is not installed in the active environment.
    FileNotFoundError
        If ``config_path`` does not exist, or if no DLC project is found for
        the reference camera.
    """
    # ── Late import: DLC is only available in the dlc conda environment ───────
    try:
        import deeplabcut  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "deeplabcut is not installed in the current environment.\n"
            "Activate the DLC conda environment before running build-dlc:\n"
            "    conda activate dlc\n"
            "    python run_pipeline.py build-dlc ..."
        ) from exc

    analysis_root = Path(analysis_root).resolve()
    config_path   = Path(config_path).resolve()

    logger.info("=" * 72)
    logger.info("  DLC Auto-Builder")
    logger.info("  analysis_root : %s", analysis_root)
    logger.info("  config        : %s", config_path)
    logger.info("  ref_camera    : %s", ref_camera)
    logger.info("=" * 72)

    # ── Load config ───────────────────────────────────────────────────────────
    cameras, cfg_ref_cam = _load_config(config_path)

    # CLI --ref-camera overrides config; validate it is in the list
    if ref_camera not in cameras:
        raise ValueError(
            f"--ref-camera '{ref_camera}' is not listed in config cameras: {cameras}"
        )

    secondary_cameras = [c for c in cameras if c != ref_camera]
    logger.info("  Reference camera   : %s", ref_camera)
    logger.info("  Secondary cameras  : %s", secondary_cameras)

    # ── Find the existing ref-cam DLC project ─────────────────────────────────
    ref_dlc_config = _find_ref_dlc_project(analysis_root, ref_camera)
    if ref_dlc_config is None:
        raise FileNotFoundError(
            f"No DLC project config.yaml found for reference camera '{ref_camera}' "
            f"under: {analysis_root}\n"
            "Extract frames for the reference camera first using DLC's GUI or "
            "deeplabcut.extract_frames()."
        )
    logger.info("  Ref-cam DLC project: %s", ref_dlc_config)

    # ── Collect reference frame directories ───────────────────────────────────
    ref_frame_dirs = _collect_extracted_frame_dirs(analysis_root, ref_camera)
    if not ref_frame_dirs:
        raise FileNotFoundError(
            f"No extracted frame images (img*.png / img*.jpg) found under "
            f"{analysis_root} for reference camera '{ref_camera}'.\n"
            "Run deeplabcut.extract_frames() on the reference camera project first."
        )
    logger.info("  Found %d ref-cam frame directory(s).", len(ref_frame_dirs))

    # ── Create DLC projects and sync frames for each secondary camera ─────────
    for sec_cam in secondary_cameras:
        logger.info("\n  [BUILD-DLC] Processing secondary camera: %s", sec_cam)

        # Collect MP4s belonging to this secondary camera
        sec_mp4s = _collect_mp4s_for_camera(analysis_root, sec_cam)
        if not sec_mp4s:
            logger.warning(
                "  No MP4 files found for camera '%s' under %s — skipping.",
                sec_cam, analysis_root,
            )
            continue

        logger.info("  Found %d MP4 file(s) for %s.", len(sec_mp4s), sec_cam)

        # ── Create new DLC project for secondary camera ───────────────────────
        project_name = f"{sec_cam}_dlc"
        experimenter = "auto_builder"

        # deeplabcut.create_new_project returns the path to the new config.yaml
        new_dlc_config = deeplabcut.create_new_project(
            project=project_name,
            experimenter=experimenter,
            videos=[str(v) for v in sec_mp4s],
            working_directory=str(analysis_root),
            copy_videos=False,
        )
        logger.info("  Created DLC project: %s", new_dlc_config)

        # ── Synchronise frames: copy only frames present in every view ────────
        # Build per-camera output directories inside the new DLC project's
        # labeled-data folder, mirroring the reference structure.
        new_project_dir = Path(new_dlc_config).parent
        labeled_data_dir = new_project_dir / "labeled-data"

        for ref_dir in ref_frame_dirs:
            # Create a matching subdir for the secondary camera
            sec_out_dir = labeled_data_dir / ref_dir.name
            ref_out_dir = labeled_data_dir / f"{ref_dir.name}_ref_sync"

            # Per-trial secondary MP4 directory that matches the ref frame subdir
            # (best-effort match by directory name similarity)
            trial_name = ref_dir.name
            sec_trial_mp4_dir = next(
                (p.parent for p in sec_mp4s if trial_name in str(p)),
                None,
            )
            if sec_trial_mp4_dir is None:
                logger.warning(
                    "  Could not match ref frame dir '%s' to a secondary MP4 "
                    "for camera '%s' — skipping this trial.", trial_name, sec_cam,
                )
                continue

            # extract_synchronized_frames:
            #   reference_dir   = ref camera's extracted frame dir
            #   target_dirs     = [secondary camera MP4 parent dir]
            #   output_dirs     = [ref output, secondary output]
            try:
                n_kept, n_dropped = _pre.extract_synchronized_frames(
                    reference_dir=ref_dir,
                    target_dirs=[sec_trial_mp4_dir],
                    output_dirs=[ref_out_dir, sec_out_dir],
                )
                logger.info(
                    "  Frame sync for '%s' trial '%s': "
                    "%d kept, %d dropped.",
                    sec_cam, trial_name, n_kept, n_dropped,
                )
            except Exception as exc:
                logger.error(
                    "  Frame sync failed for camera '%s', trial '%s': %s",
                    sec_cam, trial_name, exc,
                )

    logger.info("\n[BUILD-DLC] Complete.")
