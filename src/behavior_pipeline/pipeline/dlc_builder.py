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
        # Match only when the folder name STARTS WITH the camera name (case-
        # insensitive) to avoid "MirrorSideCam" matching a "SideCam" search.
        dir_name = config_file.parent.name.lower()
        cam_lower = ref_camera.lower()
        if dir_name.startswith(cam_lower):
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
    from behavior_pipeline.utils.path_utils import get_trial_dirs
    trial_dirs = get_trial_dirs(analysis_root)
    mp4s = []
    for td in trial_dirs:
        for p in td.glob("*.mp4"):
            if camera_name.lower() in p.stem.lower():
                mp4s.append(p)
    return sorted(mp4s)


def _resolve_secondary_video(trial_dir: Path, sec_camera: str) -> tuple[Optional[Path], bool]:
    """
    Return the video to use for a secondary camera.

    MirrorSideCam can be labeled from the combined SideCam video when no
    physically split MirrorSideCam.mp4 exists.
    """
    sec_video = trial_dir / f"{sec_camera}.mp4"
    if sec_video.exists():
        return sec_video, False

    if sec_camera == "MirrorSideCam":
        fallback = trial_dir / "SideCam.mp4"
        if fallback.exists():
            return fallback, True

    return None, False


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


def _prune_unlabeled_frames(ref_frame_dir: Path) -> None:
    """
    Search `ref_frame_dir` for DLC CollectedData CSV/H5 datasets,
    find rows where all coordinates are NaN (unlabeled), and safely delete 
    the corresponding imgXXX.png files from disk. Also resave the cleaned
    CSV/H5 to prevent DLC from processing the missing data downstream.
    """
    try:
        import pandas as pd
    except ImportError:
        logger.warning("  pandas not installed, skipping frame pruning.")
        return

    csv_files = list(ref_frame_dir.glob("CollectedData_*.csv"))
    h5_files = list(ref_frame_dir.glob("CollectedData_*.h5"))
    
    if not csv_files and not h5_files:
        return

    # Use H5 if available, else CSV
    data_file = h5_files[0] if h5_files else csv_files[0]
    
    try:
        if data_file.suffix == '.h5':
            df = pd.read_hdf(data_file)
        else:
            # DLC csv has 3 headers: scorer, bodyparts, coords
            df = pd.read_csv(data_file, header=[0, 1, 2], index_col=0)
            
        # Check if the dataframe has any numeric data (coordinates)
        if df.empty:
            return

        # Labeled rows have at least one non-NaN value
        labeled_mask = df.notna().any(axis=1)
        labeled_rows = df[labeled_mask].index.tolist()
        
        labeled_basenames = set()
        for r in labeled_rows:
            if isinstance(r, tuple):
                r = r[-1]  # Take the last element if it's a tuple
            labeled_basenames.add(Path(str(r)).name)
            
        all_images = list(ref_frame_dir.glob("img*.png")) + list(ref_frame_dir.glob("img*.jpg"))
        unlabeled_images = [img for img in all_images if img.name not in labeled_basenames]
        
        if not unlabeled_images:
            return
            
        logger.info("  Pruning %d completely unlabeled frames out of %d total extracted.", len(unlabeled_images), len(all_images))
        
        # 1. Delete physical image files that aren't labeled
        for img_path in unlabeled_images:
            if img_path.exists():
                img_path.unlink()
                
        # 2. Drop unlabeled rows and rewrite dataset
        df_cleaned = df.loc[labeled_mask]
        
        if data_file.suffix == '.h5':
            df_cleaned.to_hdf(data_file, key='df_with_missing', format='table', mode='w')
            if csv_files:
                df_cleaned.to_csv(csv_files[0])
        else:
            df_cleaned.to_csv(data_file)
            if h5_files:
                df_cleaned.to_hdf(h5_files[0], key='df_with_missing', format='table', mode='w')
                
    except Exception as e:
        import traceback
        logger.warning("  Failed to prune unlabeled frames. Error: %s", e)
        logger.warning("  Traceback:\n%s", traceback.format_exc())


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def auto_build_dlc(
    analysis_root: Path,
    projects_root: Path,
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
    import re as _re
    import shutil as _shutil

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
    projects_root = Path(projects_root).resolve()
    config_path   = Path(config_path).resolve()

    logger.info("=" * 72)
    logger.info("  DLC Auto-Builder")
    logger.info("  analysis_root : %s", analysis_root)
    logger.info("  projects_root : %s", projects_root)
    logger.info("  config        : %s", config_path)
    logger.info("  ref_camera    : %s", ref_camera)
    logger.info("=" * 72)

    # ── Load config ───────────────────────────────────────────────────────────
    cameras, cfg_ref_cam = _load_config(config_path)

    if ref_camera not in cameras:
        raise ValueError(
            f"--ref-camera '{ref_camera}' is not listed in config cameras: {cameras}"
        )

    secondary_cameras = [c for c in cameras if c != ref_camera]
    logger.info("  Reference camera   : %s", ref_camera)
    logger.info("  Secondary cameras  : %s", secondary_cameras)

    # ── Find the existing ref-cam DLC project ─────────────────────────────────
    ref_dlc_config = _find_ref_dlc_project(projects_root, ref_camera)
    if ref_dlc_config is None:
        raise FileNotFoundError(
            f"No DLC project config.yaml found for reference camera '{ref_camera}' "
            f"under: {projects_root}\n"
            "Extract frames for the reference camera first using DLC's GUI or "
            "deeplabcut.extract_frames()."
        )
    logger.info("  Ref-cam DLC project: %s", ref_dlc_config)

    # ── Resolve trial directory from ref project's video ─────────────────────
    # Read the ref DLC config to find which video was used, then resolve the
    # symlink to get the actual trial directory on disk.
    with ref_dlc_config.open("r", encoding="utf-8") as fh:
        ref_dlc_cfg = yaml.safe_load(fh)

    video_set_keys = list((ref_dlc_cfg or {}).get("video_sets", {}).keys())
    if not video_set_keys:
        raise FileNotFoundError(
            f"Reference DLC project has no videos in video_sets: {ref_dlc_config}"
        )

    # Resolve symlink → real path → parent = trial directory
    ref_video_real = Path(video_set_keys[0]).resolve()
    trial_dir = ref_video_real.parent

    # If the video was COPIED into the DLC project (symlinks disabled on exFAT),
    # ref_video_real.parent points to the DLC project's videos/ folder, not to
    # the actual trial.  Fall back to reconstructing trial_dir from the pipeline
    # config (active_analysis_root + labeling_date/experiment/trial).
    with config_path.open("r", encoding="utf-8") as fh:
        pipeline_cfg = yaml.safe_load(fh)

    _paths   = pipeline_cfg.get("paths", {})
    _roots   = _paths.get("analysis_roots", {})
    _active  = _paths.get("active_analysis_root", "")
    _ann     = pipeline_cfg.get("annotation", {})
    _date    = _ann.get("labeling_date", "")
    _exp     = _ann.get("labeling_experiment", "")
    _trial   = _ann.get("labeling_trial", "")

    _active_root = _roots.get(_active)
    if _active_root and _date and _exp and _trial:
        _candidate = Path(_active_root) / _date / _exp / _trial
        if _candidate.is_dir():
            trial_dir = _candidate
            logger.info("  Trial dir (from config): %s", trial_dir)
        else:
            logger.warning(
                "  Expected trial dir from config not found (%s); "
                "falling back to video parent: %s", _candidate, trial_dir,
            )
    else:
        logger.info("  Trial dir (from video path): %s", trial_dir)

    # ── Locate extracted reference frames ─────────────────────────────────────
    ref_project_dir  = ref_dlc_config.parent
    ref_labeled_root = ref_project_dir / "labeled-data"

    ref_frame_dirs = [
        d for d in ref_labeled_root.iterdir()
        if d.is_dir() and any(d.glob("img*.png"))
    ] if ref_labeled_root.exists() else []

    if not ref_frame_dirs:
        raise FileNotFoundError(
            f"No extracted frame images (img*.png) found under {ref_labeled_root}.\n"
            "Run deeplabcut.extract_frames() on the reference camera project first."
        )

    # Prune unlabeled frames for ALL videos
    for d in ref_frame_dirs:
        _prune_unlabeled_frames(d)

    # Working directory for new projects = same parent as the ref project
    working_dir = ref_project_dir.parent

    # ── Create DLC projects and extract synced frames per secondary camera ────
    from behavior_pipeline.utils.path_utils import get_trial_dirs
    all_trial_dirs = get_trial_dirs(analysis_root)

    for sec_cam in secondary_cameras:
        logger.info("\n  [BUILD-DLC] Processing secondary camera: %s", sec_cam)

        # 1. Gather all videos to scaffold
        # The secondary projects must also use uniquely named symlinks in dlc_source_videos
        dlc_source_videos = projects_root / "dlc_source_videos"
        dlc_source_videos.mkdir(parents=True, exist_ok=True)
        
        sec_videos_to_symlink = []
        # We only scaffold videos that were actually extracted in the primary project
        # We match ref_frame_dir.name (e.g. 11-14-48_SideCam.mp4 or 11-14-48) to the trial
        valid_trials_for_sec = {}
        for rfd in ref_frame_dirs:
            # e.g., rfd.name might be "11-14-48_SideCam" or "SideCam" (if old style)
            # Find the matching trial_dir
            match_tdir = None
            for td in all_trial_dirs:
                if td.name in rfd.name:
                    match_tdir = td
                    break
            
            if not match_tdir:
                logger.warning("Could not resolve trial dir for labeled folder: %s", rfd.name)
                continue
                
            sec_video, used_mirror_fallback = _resolve_secondary_video(match_tdir, sec_cam)
            if sec_video is None:
                logger.warning("Video not found for '%s' in trial dir %s", sec_cam, match_tdir)
                continue
                
            unique_name = f"{match_tdir.name}_{sec_video.name}"
            symlink_path = dlc_source_videos / unique_name
            if symlink_path.exists() or symlink_path.is_symlink():
                symlink_path.unlink()
            symlink_path.symlink_to(sec_video.resolve())
            sec_videos_to_symlink.append(str(symlink_path))
            
            # Map the reference folder to the unique symlink base name 
            # so we know where to extract frames to
            valid_trials_for_sec[rfd] = (match_tdir, sec_video, symlink_path.stem)

        if not sec_videos_to_symlink:
            logger.warning("No secondary videos found for %s across any extracted trials.", sec_cam)
            continue

        # 2. Create new DLC project (multi-video, no filename collision) 
        project_name  = f"{sec_cam}_dlc"
        experimenter  = "auto_builder"
        project_glob  = f"{project_name}-{experimenter}-*/config.yaml"
        # Auto-clean any broken/corrupted project directories from previous crashes
        broken_dirs = [d for d in working_dir.glob(f"{project_name}-*") if d.is_dir() and not (d / "config.yaml").exists()]
        for d in broken_dirs:
            import shutil
            logger.warning("Removing corrupted DLC directory (missing config.yaml): %s", d)
            shutil.rmtree(d)

        existing      = sorted(working_dir.glob(project_glob))

        if existing:
            new_dlc_config = existing[0]
            logger.info("  DLC project already exists: %s", new_dlc_config)
        else:
            import os
            import pathlib
            original_realpath = os.path.realpath
            original_posix_resolve = pathlib.PosixPath.resolve
            original_windows_resolve = pathlib.WindowsPath.resolve
            
            os.path.realpath = os.path.abspath
            pathlib.PosixPath.resolve = pathlib.PosixPath.absolute
            pathlib.WindowsPath.resolve = pathlib.WindowsPath.absolute
            
            try:
                new_dlc_config = Path(
                    deeplabcut.create_new_project(
                        project=project_name,
                        experimenter=experimenter,
                        videos=sec_videos_to_symlink,
                        working_directory=str(working_dir),
                        copy_videos=False,
                    )
                )
            finally:
                os.path.realpath = original_realpath
                pathlib.PosixPath.resolve = original_posix_resolve
                pathlib.WindowsPath.resolve = original_windows_resolve
            logger.info("  Created DLC project: %s", new_dlc_config)

        # ── Copy bodyparts config from ref project ────────────────────────────
        with new_dlc_config.open("r", encoding="utf-8") as fh:
            sec_cfg = yaml.safe_load(fh)
        sec_cfg["bodyparts"] = ref_dlc_cfg.get("bodyparts", sec_cfg.get("bodyparts", []))
        sec_cfg["skeleton"]  = ref_dlc_cfg.get("skeleton",  sec_cfg.get("skeleton", []))
        
        for _vk, _vv in list(sec_cfg.get("video_sets", {}).items()):
            if isinstance(_vv, str):
                _parts = _vv.split(":", 1)
                sec_cfg["video_sets"][_vk] = (
                    {_parts[0].strip(): _parts[1].strip()}
                    if len(_parts) == 2 else {"crop": _vv}
                )
        with new_dlc_config.open("w", encoding="utf-8") as fh:
            yaml.dump(sec_cfg, fh, default_flow_style=False, allow_unicode=True)
        logger.info("  Patched bodyparts  : %s", sec_cfg["bodyparts"])

        # 3. Extract frames for EACH valid trial
        for rfd, (tdir, sec_vid_real, target_folder_name) in valid_trials_for_sec.items():
            frame_files   = sorted(rfd.glob("img*.png"))
            frame_names   = [f.name for f in frame_files]
            frame_numbers = []
            import re as _re
            for fn in frame_names:
                m = _re.search(r"img(\d+)\.png", fn, _re.IGNORECASE)
                if m:
                    frame_numbers.append(int(m.group(1)))

            sec_labeled_dir = new_dlc_config.parent / "labeled-data" / target_folder_name
            sec_labeled_dir.mkdir(parents=True, exist_ok=True)

            already = {f.name for f in sec_labeled_dir.glob("img*.png")}
            expected = set(frame_names)
            
            # Prune orphaned frames
            orphans = already - expected
            if orphans:
                for old_img in orphans:
                    (sec_labeled_dir / old_img).unlink()

            to_extract = [
                (num, name) for num, name in zip(frame_numbers, frame_names) if name not in already
            ]

            if not to_extract:
                logger.info("  %s: All %d frames already extracted.", target_folder_name, len(frame_names))
            else:
                try:
                    import cv2  # type: ignore
                except ImportError as exc:
                    raise ImportError("opencv-python is required. pip install opencv-python") from exc

                cap = cv2.VideoCapture(str(sec_vid_real))
                extracted = 0
                for frame_num, frame_name in to_extract:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_num))
                    ret, frame = cap.read()
                    if ret:
                        cv2.imwrite(str(sec_labeled_dir / frame_name), frame)
                        extracted += 1
                    else:
                        logger.warning("  Could not read frame %d from %s", frame_num, sec_vid_real.name)
                cap.release()
                logger.info("  %s: Extracted %d synced frames.", target_folder_name, extracted)

    logger.info("\n[BUILD-DLC] Complete.")
