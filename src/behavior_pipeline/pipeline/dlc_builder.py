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
import copy
import re as _re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

import yaml

from . import preprocess as _pre

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  INTERNAL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _merge_config(base: dict, override: dict) -> dict:
    """Return base config with in-memory CLI/session overrides applied."""
    merged = copy.deepcopy(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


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


def _is_dlc_project_config(config_file: Path) -> bool:
    """Return True if *config_file* is a DeepLabCut config rather than an LP Hydra config."""
    parent_lower = config_file.parent.name.lower()
    if parent_lower.startswith("lp_") or "multiview" in [p.lower() for p in config_file.parts]:
        return False
    try:
        with config_file.open("r", encoding="utf-8") as fh:
            parsed = yaml.safe_load(fh) or {}
    except Exception:
        return False
    if not isinstance(parsed, dict):
        return False
    return any(key in parsed for key in ("Task", "project_path", "video_sets", "bodyparts"))


def _find_ref_dlc_project(analysis_root: Path, ref_camera: str) -> Optional[Path]:
    """
    Walk *analysis_root* to locate an existing DLC project config for
    *ref_camera*.

    Returns the matching ``config.yaml``, or ``None`` if not found.
    """
    from behavior_pipeline.pipeline.native_extractor import _find_camera_dlc_config

    direct = _find_camera_dlc_config(analysis_root, ref_camera)
    if direct is not None and _is_dlc_project_config(direct):
        logger.debug("  Found ref-cam DLC project: %s", direct)
        return direct

    cam_lower = ref_camera.lower()
    valid_prefixes = (f"{cam_lower}_dlc", f"{cam_lower}-")
    for config_file in sorted(analysis_root.rglob("config.yaml")):
        dir_name = config_file.parent.name.lower()
        if (dir_name == cam_lower or dir_name.startswith(valid_prefixes)) and _is_dlc_project_config(config_file):
            logger.debug("  Found ref-cam DLC project: %s", config_file)
            return config_file

    # Broader fallback: any genuine DLC config.yaml at depth <= 4 under analysis_root
    for config_file in sorted(analysis_root.rglob("config.yaml")):
        rel_depth = len(config_file.relative_to(analysis_root).parts)
        if rel_depth <= 4 and _is_dlc_project_config(config_file):
            logger.debug(
                "  Ref-cam DLC project not found by name; using first "
                "DLC config.yaml found: %s", config_file,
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


def _resolve_secondary_video(
    trial_dir: Path,
    sec_camera: str,
    cfg: Optional[dict] = None,
) -> tuple[Optional[Path], bool]:
    """
    Return the video to use for a secondary camera.

    MirrorSideCam (and configured virtual cameras) can be labeled from the
    combined physical source camera video when no physically split MP4 exists.
    """
    sec_video = trial_dir / f"{sec_camera}.mp4"
    if sec_video.exists():
        return sec_video, False

    if cfg:
        from behavior_pipeline.pipeline.native_extractor import resolve_camera_video_path

        resolved, used_fb = resolve_camera_video_path(trial_dir, sec_camera, cfg)
        if resolved is not None:
            return resolved, used_fb

    if sec_camera == "MirrorSideCam":
        fallback = trial_dir / "SideCam.mp4"
        if fallback.exists():
            return fallback, True

    return None, False


def _resolve_ref_frame_trial(
    ref_frame_dir: Path,
    all_trial_dirs: List[Path],
    fallback_trial_dir: Path,
    dlc_cfg_path: Optional[Path] = None,
    analysis_root: Optional[Path] = None,
) -> Path:
    """
    Map a reference DLC labeled-data folder back to its source trial.
    """
    from behavior_pipeline.pipeline.native_extractor import _read_trial_record

    recorded = _read_trial_record(ref_frame_dir, all_trial_dirs, analysis_root)
    if recorded is not None:
        return recorded

    if dlc_cfg_path and dlc_cfg_path.exists():
        import yaml
        with open(dlc_cfg_path, 'r') as f:
            cfg = yaml.safe_load(f)
        videos = list(cfg.get("video_sets", {}).keys())
        stems_seen = {}
        for vid in videos:
            stem = Path(vid).stem
            parent_dir = Path(vid).resolve().parent
            if stem == ref_frame_dir.name:
                for td in all_trial_dirs:
                    if td.resolve() == parent_dir:
                        return td

            count = stems_seen.get(stem, 0)
            folder_name = stem if count == 0 else f"{stem}{count}"
            stems_seen[stem] = count + 1
            if folder_name == ref_frame_dir.name:
                for td in all_trial_dirs:
                    if td.resolve() == parent_dir:
                        return td
        if len(all_trial_dirs) > 1:
            raise RuntimeError(
                "Could not map reference labeled-data folder "
                f"'{ref_frame_dir.name}' to a configured video in {dlc_cfg_path}. "
                "This is usually a stale generic DLC folder from a previous "
                "multi-trial extraction; rerun dlc-setup so frames are placed "
                "under trial-scoped folders such as '<trial>_<camera>'."
            )

    # Fallback to loose name matching if dlc_cfg_path is not provided
    for trial_dir in all_trial_dirs:
        if trial_dir.name in ref_frame_dir.name:
            return trial_dir

    fallback_trial_dir = Path(fallback_trial_dir).resolve()
    for trial_dir in all_trial_dirs:
        if trial_dir.resolve() == fallback_trial_dir:
            return trial_dir

    if len(all_trial_dirs) == 1:
        return all_trial_dirs[0]

    raise RuntimeError(
        "Could not map reference labeled-data folder "
        f"'{ref_frame_dir.name}' to any trial under the active analysis root. "
        f"The reference DLC config points at {fallback_trial_dir}, but that "
        "directory is not one of the discovered trials."
    )


def _read_dlc_csv(csv_file: Path):
    """
    Read a DLC CollectedData CSV with either a single path index or DLC's
    split ``labeled-data,<camera>,imgNNNNN.png`` row index.
    """
    import pandas as pd

    df = pd.read_csv(csv_file, header=[0, 1, 2], index_col=0)
    unnamed_prefix = "Unnamed:"
    columns = list(df.columns)
    if len(columns) >= 2:
        first_two_are_split_index = all(
            all(str(level).startswith(unnamed_prefix) for level in col)
            for col in columns[:2]
        )
        if first_two_are_split_index:
            df = pd.read_csv(csv_file, header=[0, 1, 2], index_col=[0, 1, 2])
    return df


def _read_dlc_collected_data(data_file: Path, csv_fallback: Optional[Path] = None):
    """
    Read a DLC CollectedData HDF/CSV file, recovering corrupted HDF files from
    the neighboring CSV when available.
    """
    import pandas as pd

    if data_file.suffix == ".h5":
        try:
            return pd.read_hdf(data_file), data_file
        except Exception as exc:
            if csv_fallback is None:
                raise
            logger.warning(
                "  Could not read DLC HDF5 labels (%s); recovering from CSV %s.",
                exc,
                csv_fallback,
            )
            return _read_dlc_csv(csv_fallback), csv_fallback

    return _read_dlc_csv(data_file), data_file


def _labeled_frame_basenames(df) -> set[str]:
    """
    Return image basenames for rows with at least one labeled coordinate.
    """
    import pandas as pd

    if df.empty:
        return set()

    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    labeled_mask = numeric_df.notna().any(axis=1)
    labeled_rows = df[labeled_mask].index.tolist()

    labeled_basenames = set()
    for row in labeled_rows:
        if isinstance(row, tuple):
            row = row[-1]
        labeled_basenames.add(Path(str(row)).name)
    return labeled_basenames


def _complete_labeled_frame_basenames(df, min_bodypart_labels: int = 2) -> set[str]:
    """
    Return image basenames complete across usable bodyparts.

    Bodyparts with fewer than ``min_bodypart_labels`` complete x/y rows are
    ignored, so one never-labelled bodypart does not erase all usable frames.
    """
    import pandas as pd

    if df.empty:
        return set()

    active_columns = []
    bodypart_level = 1 if df.columns.nlevels >= 2 else 0
    coord_level = df.columns.nlevels - 1
    def _level_value(column, level):
        return column[level] if isinstance(column, tuple) else column

    for bodypart in df.columns.get_level_values(bodypart_level).unique():
        bp_cols = [
            col for col in df.columns
            if _level_value(col, bodypart_level) == bodypart
            and str(_level_value(col, coord_level)).lower() in {"x", "y"}
        ]
        if not bp_cols:
            continue
        bp_df = df.loc[:, bp_cols].apply(pd.to_numeric, errors="coerce")
        complete_count = int(bp_df.notna().all(axis=1).sum())
        if complete_count >= min_bodypart_labels:
            active_columns.extend(bp_cols)

    if not active_columns:
        return set()

    coord_df = df.loc[:, active_columns]
    numeric_df = coord_df.apply(pd.to_numeric, errors="coerce")
    labeled_mask = numeric_df.notna().all(axis=1)
    labeled_rows = df[labeled_mask].index.tolist()

    labeled_basenames = set()
    for row in labeled_rows:
        if isinstance(row, tuple):
            row = row[-1]
        labeled_basenames.add(Path(str(row)).name)
    return labeled_basenames


def _labeled_frame_names_from_dir(ref_frame_dir: Path) -> List[str]:
    """
    Read labeled frame basenames from a DLC labeled-data directory.

    Prefers CSV over HDF5: CSV reading is pure pandas (thread-safe), while
    PyTables/libhdf5 is not thread-safe and can segfault on corrupted H5 files.
    """
    csv_files = list(ref_frame_dir.glob("CollectedData_*.csv"))
    h5_files = list(ref_frame_dir.glob("CollectedData_*.h5"))
    if not csv_files and not h5_files:
        return []

    # Prefer CSV when available — avoids PyTables thread-safety issues and
    # segfaults from corrupted H5 attribute metadata.
    data_file = csv_files[0] if csv_files else h5_files[0]
    csv_fallback = csv_files[0] if csv_files else None
    try:
        df, _ = _read_dlc_collected_data(data_file, csv_fallback)
    except Exception as exc:
        logger.warning("  Could not read label data from %s: %s", ref_frame_dir, exc)
        return []

    names = sorted(_labeled_frame_basenames(df))
    return names


def _complete_labeled_frame_names_from_dir(ref_frame_dir: Path, min_bodypart_labels: int = 2) -> List[str]:
    """
    Read fully labeled frame basenames from a DLC labeled-data directory.
    """
    csv_files = list(ref_frame_dir.glob("CollectedData_*.csv"))
    h5_files = list(ref_frame_dir.glob("CollectedData_*.h5"))
    if not csv_files and not h5_files:
        return []

    data_file = csv_files[0] if csv_files else h5_files[0]
    csv_fallback = csv_files[0] if csv_files else None
    try:
        df, _ = _read_dlc_collected_data(data_file, csv_fallback)
    except Exception as exc:
        logger.warning("  Could not read label data from %s: %s", ref_frame_dir, exc)
        return []

    names = sorted(_complete_labeled_frame_basenames(df, min_bodypart_labels=min_bodypart_labels))
    if names and all(name.lower().startswith("img") for name in names):
        return names

    if csv_fallback is not None and data_file.suffix == ".h5":
        csv_df = _read_dlc_csv(csv_fallback)
        csv_names = sorted(_complete_labeled_frame_basenames(csv_df, min_bodypart_labels=min_bodypart_labels))
        if csv_names and all(name.lower().startswith("img") for name in csv_names):
            logger.warning(
                "  HDF5 label index in %s does not contain complete image names; using CSV labels from %s.",
                data_file,
                csv_fallback,
            )
            return csv_names

    return names


def _repair_malformed_h5_from_csv(ref_frame_dir: Path) -> None:
    """
    Rewrite a readable-but-malformed DLC HDF5 file from its CSV companion.
    """
    csv_files = list(ref_frame_dir.glob("CollectedData_*.csv"))
    h5_files = list(ref_frame_dir.glob("CollectedData_*.h5"))
    if not csv_files or not h5_files:
        return

    try:
        h5_df, _ = _read_dlc_collected_data(h5_files[0], None)
        h5_names = sorted(_labeled_frame_basenames(h5_df))
    except Exception:
        h5_names = []

    if h5_names and all(name.lower().startswith("img") for name in h5_names):
        return

    csv_df = _read_dlc_csv(csv_files[0])
    csv_names = _labeled_frame_basenames(csv_df)
    if not csv_names:
        return

    h5_tmp = h5_files[0].with_name(f"{h5_files[0].name}.tmp")
    csv_df.to_hdf(h5_tmp, key='df_with_missing', format='fixed', mode='w')
    h5_tmp.replace(h5_files[0])
    logger.warning("  Repaired malformed DLC HDF5 labels from CSV: %s", h5_files[0])


def _restore_missing_frame_images(frame_dir: Path, video_path: Path, frame_names: List[str]) -> None:
    """
    Recreate missing DLC frame PNGs from their source video.
    """
    missing_names = [name for name in frame_names if not (frame_dir / name).exists()]
    if not missing_names:
        return

    if not video_path.exists():
        logger.warning("  Cannot restore missing frame images; video not found: %s", video_path)
        return

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ImportError("opencv-python is required. pip install opencv-python") from exc

    import re as _re

    cap = cv2.VideoCapture(str(video_path))
    restored = 0
    for frame_name in missing_names:
        match = _re.search(r"img(\d+)\.png", frame_name, _re.IGNORECASE)
        if not match:
            continue
        frame_num = int(match.group(1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_num))
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(str(frame_dir / frame_name), frame)
            restored += 1
        else:
            logger.warning("  Could not restore frame %d from %s", frame_num, video_path.name)
    cap.release()

    logger.warning("  Restored %d missing reference frame image(s) in %s.", restored, frame_dir)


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

    data_file = csv_files[0] if csv_files else h5_files[0]
    
    try:
        df, data_file = _read_dlc_collected_data(
            data_file,
            csv_files[0] if csv_files else None,
        )
            
        # Check if the dataframe has any numeric data (coordinates)
        if df.empty:
            return

        labeled_basenames = _labeled_frame_basenames(df)
        if (
            labeled_basenames
            and not any(name.lower().startswith("img") for name in labeled_basenames)
            and csv_files
        ):
            csv_df = _read_dlc_csv(csv_files[0])
            csv_basenames = _labeled_frame_basenames(csv_df)
            if csv_basenames and all(name.lower().startswith("img") for name in csv_basenames):
                logger.warning(
                    "  HDF5 label index does not contain image names; recovering labels from CSV %s.",
                    csv_files[0],
                )
                df = csv_df
                data_file = csv_files[0]
                labeled_basenames = csv_basenames
            
        all_images = list(ref_frame_dir.glob("img*.png")) + list(ref_frame_dir.glob("img*.jpg"))
        unlabeled_images = [img for img in all_images if img.name not in labeled_basenames]
        
        if not unlabeled_images:
            if data_file.suffix == '.csv' and h5_files and labeled_basenames:
                h5_tmp = h5_files[0].with_name(f"{h5_files[0].name}.tmp")
                df.to_hdf(h5_tmp, key='df_with_missing', format='fixed', mode='w')
                h5_tmp.replace(h5_files[0])
                logger.warning("  Repaired DLC HDF5 labels from CSV: %s", h5_files[0])
            return

        if not labeled_basenames:
            logger.warning(
                "  Label file for %s contains no labeled frame rows; skipping "
                "pruning to avoid deleting all extracted images.",
                ref_frame_dir,
            )
            return
            
        logger.info("  Pruning %d completely unlabeled frames out of %d total extracted.", len(unlabeled_images), len(all_images))

        # Rewrite labels first. Only delete images after every label file has
        # been safely replaced, so a failed HDF write cannot desync labels/images.
        labeled_mask = [Path(str(row[-1] if isinstance(row, tuple) else row)).name in labeled_basenames for row in df.index]
        df_cleaned = df.loc[labeled_mask]

        written_tmp_files = []
        if data_file.suffix == '.h5':
            h5_tmp = data_file.with_name(f"{data_file.name}.tmp")
            df_cleaned.to_hdf(h5_tmp, key='df_with_missing', format='fixed', mode='w')
            written_tmp_files.append((h5_tmp, data_file))
            if csv_files:
                csv_tmp = csv_files[0].with_name(f"{csv_files[0].name}.tmp")
                df_cleaned.to_csv(csv_tmp)
                written_tmp_files.append((csv_tmp, csv_files[0]))
        else:
            csv_tmp = data_file.with_name(f"{data_file.name}.tmp")
            df_cleaned.to_csv(csv_tmp)
            written_tmp_files.append((csv_tmp, data_file))
            if h5_files:
                h5_tmp = h5_files[0].with_name(f"{h5_files[0].name}.tmp")
                df_cleaned.to_hdf(h5_tmp, key='df_with_missing', format='fixed', mode='w')
                written_tmp_files.append((h5_tmp, h5_files[0]))

        for tmp_path, target_path in written_tmp_files:
            tmp_path.replace(target_path)

        for img_path in unlabeled_images:
            if img_path.exists():
                img_path.unlink()

    except Exception as e:
        import traceback
        logger.warning("  Failed to prune unlabeled frames. Error: %s", e)
        logger.warning("  Traceback:\n%s", traceback.format_exc())


def _extract_trial_frames(
    rfd: Path,
    tdir: Path,
    sec_vid_real: Path,
    target_folder_name: str,
    sec_project_dir: Path,
    ref_camera: str,
    force: bool,
) -> bool:
    """Extract synced secondary frames for one trial. Returns True if any frames exist after extraction.

    Safe to call from multiple threads: each invocation opens its own VideoCapture handle
    and writes to a unique sec_labeled_dir (keyed by target_folder_name).
    """
    frame_files = sorted(rfd.glob("img*.png"))
    frame_names = [f.name for f in frame_files]

    labeled_frame_names = _labeled_frame_names_from_dir(rfd)
    if not labeled_frame_names:
        logger.warning("  Skipping %s: No labeled frames found.", target_folder_name)
        return False
    if frame_names and set(labeled_frame_names) != set(frame_names):
        logger.warning(
            "  Restricting %s to labeled frames (%d/%d frames have at least one label).",
            target_folder_name, len(labeled_frame_names), len(frame_names),
        )
        frame_names = labeled_frame_names

    if not frame_names:
        frame_names = labeled_frame_names
        if frame_names:
            logger.warning(
                "  Reference PNGs missing in %s; using %d frame names from CollectedData labels.",
                rfd, len(frame_names),
            )

    if frame_names:
        ref_video_for_trial, _ = _resolve_secondary_video(tdir, ref_camera)
        if ref_video_for_trial is not None:
            _restore_missing_frame_images(rfd, ref_video_for_trial, frame_names)

    frame_numbers = []
    for fn in frame_names:
        m = _re.search(r"img(\d+)\.png", fn, _re.IGNORECASE)
        if not m:
            raise RuntimeError(f"Could not parse DLC frame number from {rfd / fn}")
        frame_numbers.append(int(m.group(1)))

    sec_labeled_dir = sec_project_dir / "labeled-data" / target_folder_name
    sec_labeled_dir.mkdir(parents=True, exist_ok=True)

    already = {f.name for f in sec_labeled_dir.glob("img*.png")}
    orphans = already - set(frame_names)
    for old_img in orphans:
        (sec_labeled_dir / old_img).unlink()

    to_extract = [
        (num, name) for num, name in zip(frame_numbers, frame_names)
        if force or name not in already
    ]

    if not to_extract:
        logger.info("  %s: All %d frames already extracted.", target_folder_name, len(frame_names))
        return bool(frame_names)

    if force:
        logger.info("  %s: Force-refreshing %d synced frame(s).", target_folder_name, len(to_extract))

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ImportError("opencv-python is required. pip install opencv-python") from exc

    cap = cv2.VideoCapture(str(sec_vid_real))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_of_range = [num for num, _ in to_extract if frame_count and num >= frame_count]
    if out_of_range:
        cap.release()
        raise RuntimeError(
            f"{sec_vid_real} has {frame_count} frames but secondary "
            f"extraction requested frame(s) up to {max(out_of_range)}."
        )

    extracted = 0
    to_extract.sort(key=lambda x: x[0])
    current_frame_idx = -1

    for frame_num, frame_name in to_extract:
        while current_frame_idx < frame_num:
            ret, frame = cap.read()
            current_frame_idx += 1
            if not ret:
                break
        if ret and frame is not None:
            cv2.imwrite(str(sec_labeled_dir / frame_name), frame)
            extracted += 1
        else:
            logger.warning("  Could not read frame %d from %s", frame_num, sec_vid_real.name)
            break

    cap.release()
    logger.info("  %s: Extracted %d synced frames.", target_folder_name, extracted)
    return extracted > 0 or any((sec_labeled_dir / name).exists() for name in frame_names)


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def auto_build_dlc(
    analysis_root: Path,
    projects_root: Path,
    config_path: Path,
    ref_camera: str,
    force: bool = False,
    cfg: Optional[dict] = None,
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
    from behavior_pipeline.pipeline.steps.dlc import (
        _has_valid_dlc_env,
        _is_deeplabcut_importable,
    )

    analysis_root = Path(analysis_root).resolve()
    projects_root = Path(projects_root).resolve()
    config_path   = Path(config_path).resolve()

    file_cfg: dict = {}
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as fh:
            file_cfg = yaml.safe_load(fh) or {}
    elif cfg is None:
        raise FileNotFoundError(f"Config file not found: {config_path}")

    pipeline_cfg = _merge_config(file_cfg, cfg or {})
    backend = str((pipeline_cfg.get("annotation") or {}).get("backend") or "").strip().lower()

    if backend == "native" or (not _is_deeplabcut_importable() and not _has_valid_dlc_env()):
        from behavior_pipeline.pipeline import native_extractor as _native

        native_cfg = dict(pipeline_cfg)
        native_cfg["reference_camera"] = ref_camera
        logger.info("[BUILD-DLC] Delegating secondary frame extraction to native_extractor.")
        _native.scaffold_and_extract_secondary(
            analysis_root=analysis_root,
            projects_root=projects_root,
            cfg=native_cfg,
            force=force,
        )
        return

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

    logger.info("=" * 72)
    logger.info("  DLC Auto-Builder")
    logger.info("  analysis_root : %s", analysis_root)
    logger.info("  projects_root : %s", projects_root)
    logger.info("  config        : %s", config_path)
    logger.info("  ref_camera    : %s", ref_camera)
    logger.info("=" * 72)

    cameras = list(pipeline_cfg.get("cameras") or [])
    if not cameras:
        raise ValueError(f"No cameras configured in {config_path}")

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

    configured_folder_names = set()
    stems_seen = {}
    for vid in video_set_keys:
        stem = Path(vid).stem
        configured_folder_names.add(stem)
        count = stems_seen.get(stem, 0)
        configured_folder_names.add(stem if count == 0 else f"{stem}{count}")
        stems_seen[stem] = count + 1

    candidate_ref_frame_dirs = [
        d for d in ref_labeled_root.iterdir()
        if d.is_dir() and (any(d.glob("img*.png")) or any(d.glob("CollectedData_*.*")))
    ] if ref_labeled_root.exists() else []

    ref_frame_dirs = [
        d for d in candidate_ref_frame_dirs
        if d.name in configured_folder_names
    ]

    # Include orphan labeled-data folders that have saved labels (CollectedData CSV)
    # but are absent from video_sets.  This happens when dlc-setup is re-run with
    # a narrower labeling_trials filter — video_sets is overwritten but labeled frames
    # remain on disk. We must include them so build-secondary copies all labeled frames
    # into secondary camera projects, not just the subset currently in video_sets.
    orphan_labeled = [
        d for d in candidate_ref_frame_dirs
        if d.name not in configured_folder_names
        and any(d.glob("CollectedData_*.csv"))
    ]
    if orphan_labeled:
        logger.warning(
            "  [build-secondary] %d reference labeled-data folder(s) with saved labels "
            "not in video_sets — including them so all frames transfer to secondary projects. "
            "Run dlc-setup to rebuild video_sets from the current trial list.",
            len(orphan_labeled),
        )
        ref_frame_dirs = ref_frame_dirs + orphan_labeled

    true_stale = [
        d for d in candidate_ref_frame_dirs
        if d not in ref_frame_dirs
    ]
    for stale_dir in sorted(true_stale):
        logger.warning(
            "  Ignoring stale reference labeled-data folder (no labels, not in video_sets): %s",
            stale_dir,
        )

    if not ref_frame_dirs:
        raise FileNotFoundError(
            f"No configured extracted frame folders or CollectedData files found under {ref_labeled_root}.\n"
            "Run behavior-pipeline step dlc-setup so reference frames are "
            "extracted into trial-scoped folders matching DLC video_sets."
        )

    # Prune unlabeled frames for ALL videos
    for d in ref_frame_dirs:
        _prune_unlabeled_frames(d)

    # Working directory for new projects = same parent as the ref project
    working_dir = ref_project_dir.parent

    # ── Create DLC projects and extract synced frames per secondary camera ────
    from behavior_pipeline.pipeline.native_extractor import (
        _disambiguated_trial_labels,
        _write_trial_record,
    )
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, get_trial_dirs
    eligible_trials = set(get_configured_trial_dirs(analysis_root, pipeline_cfg))
    if not eligible_trials:
        raise FileNotFoundError(f"No eligible trials for building secondary projects under {analysis_root}.")
    all_trial_dirs = get_trial_dirs(analysis_root)
    trial_labels = _disambiguated_trial_labels(all_trial_dirs, analysis_root)
    built_secondary_cameras = set()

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
            match_tdir = _resolve_ref_frame_trial(
                ref_frame_dir=rfd,
                all_trial_dirs=all_trial_dirs,
                fallback_trial_dir=trial_dir,
                dlc_cfg_path=ref_dlc_config,
                analysis_root=analysis_root,
            )
                
            if match_tdir not in eligible_trials:
                continue
            sec_video, used_mirror_fallback = _resolve_secondary_video(
                match_tdir,
                sec_cam,
                cfg=pipeline_cfg,
            )
            if sec_video is None:
                logger.warning("Video not found for '%s' in trial dir %s", sec_cam, match_tdir)
                continue
                
            tlabel = trial_labels.get(match_tdir) or trial_labels.get(match_tdir.resolve()) or match_tdir.name
            unique_name = f"{tlabel}_{sec_cam}.mp4"
            symlink_path = dlc_source_videos / unique_name
            if symlink_path.exists() or symlink_path.is_symlink():
                symlink_path.unlink()
            try:
                symlink_path.symlink_to(sec_video.resolve())
            except OSError:
                shutil.copy2(sec_video.resolve(), symlink_path)
            sec_videos_to_symlink.append(str(symlink_path))
            
            is_outlier = rfd.name.lower().startswith("outliers")
            if is_outlier:
                ref_suffix = f"_{ref_camera}"
                target_stem = f"{rfd.name[: -len(ref_suffix)]}_{sec_cam}" if rfd.name.endswith(ref_suffix) else rfd.name
            else:
                target_stem = symlink_path.stem
            valid_trials_for_sec[rfd] = (match_tdir, sec_video, target_stem)

        if not sec_videos_to_symlink:
            logger.warning("No secondary videos found for %s across any extracted trials.", sec_cam)
            continue

        # 2. Reuse any existing project for this camera (whether created by Web UI /
        # native_extractor as <Cam>_DLC-<scorer>-* or by DLC as <Cam>_dlc-auto_builder-*)
        # to prevent duplicate camera project directories.
        from behavior_pipeline.pipeline.native_extractor import (
            _clean_broken_project_dirs,
            _find_camera_dlc_config,
            ensure_canonical_dlc_config,
        )

        project_name = f"{sec_cam}_dlc"
        experimenter = str(ref_dlc_cfg.get("scorer") or "auto_builder")
        _clean_broken_project_dirs(working_dir, sec_cam)
        existing_cfg = _find_camera_dlc_config(working_dir, sec_cam)

        if existing_cfg is not None:
            new_dlc_config = existing_cfg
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
            sec_cfg = yaml.safe_load(fh) or {}
        sec_cfg = ensure_canonical_dlc_config(
            sec_cfg,
            project_dir=new_dlc_config.parent,
            bodyparts=ref_dlc_cfg.get("bodyparts", sec_cfg.get("bodyparts", [])),
            skeleton=ref_dlc_cfg.get("skeleton", sec_cfg.get("skeleton", [])),
        )
        existing_video_sets = sec_cfg.get("video_sets", {}) or {}
        default_video_meta = {"crop": "0, 1, 0, 1"}
        if existing_video_sets:
            first_video_meta = next(iter(existing_video_sets.values()))
            if isinstance(first_video_meta, dict):
                default_video_meta = first_video_meta
        sec_cfg["video_sets"] = {
            str(Path(video)): dict(default_video_meta)
            for video in sec_videos_to_symlink
        }
        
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

        # 3. Extract frames for EACH valid trial — parallelised across trials.
        # Worker cap: 4 for rotational HDD (avoid seek thrashing), 8 for SSD/NVMe/network.
        # Each thread opens its own VideoCapture and writes to a unique sec_labeled_dir,
        # so there are no shared-state conflicts.
        camera_has_synced_frames = False

        try:
            from behavior_pipeline.pipeline.adopt.probe import _is_rotational
            _first_vid = next(iter(valid_trials_for_sec.values()))[1]
            _rotational = _is_rotational(_first_vid)
        except Exception:
            _rotational = True  # conservative fallback

        _max_workers = 4 if _rotational else min(len(valid_trials_for_sec), 8)
        sec_project_dir = new_dlc_config.parent
        for _rfd, (_tdir, _sec_vid_real, _target_folder_name) in valid_trials_for_sec.items():
            _write_trial_record(
                sec_project_dir / "labeled-data" / _target_folder_name,
                _tdir,
                analysis_root,
                sec_cam,
            )

        errors: list = []
        with ThreadPoolExecutor(max_workers=_max_workers) as pool:
            futures = {
                pool.submit(
                    _extract_trial_frames,
                    rfd, tdir, sec_vid_real, target_folder_name,
                    sec_project_dir, ref_camera, force,
                ): target_folder_name
                for rfd, (tdir, sec_vid_real, target_folder_name) in valid_trials_for_sec.items()
            }
            for future in as_completed(futures):
                trial_name = futures[future]
                try:
                    if future.result():
                        camera_has_synced_frames = True
                except Exception as exc:
                    errors.append(f"  {trial_name}: {exc}")

        if errors:
            raise RuntimeError(
                f"build-secondary failed for {len(errors)} trial(s):\n" + "\n".join(errors)
            )

        if camera_has_synced_frames:
            built_secondary_cameras.add(sec_cam)

    if secondary_cameras and not built_secondary_cameras:
        raise RuntimeError(
            "build-secondary did not create or update any secondary DLC projects. "
            "Check that the active analysis root contains secondary camera videos "
            "matching config.yml and that the reference labeled-data folders can "
            "be mapped to trial directories."
        )

    logger.info("\n[BUILD-DLC] Complete.")
