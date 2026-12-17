"""
annotation_store.py
===================
Synchronized multi-camera keypoint annotation store for browser-based labeling.

Provides session discovery, multi-camera frame metadata and keypoint retrieval,
and process-safe atomic persistence to DeepLabCut-compatible 3-level MultiIndex
``CollectedData_<scorer>.csv`` files directly consumable by ``lp_builder``.
"""

from __future__ import annotations

from datetime import datetime
import logging
import math
import os
from pathlib import Path
import re
import struct
import threading
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import yaml

from behavior_pipeline.utils.file_io import locked_path
from behavior_pipeline.utils.path_utils import robust_resolve

logger = logging.getLogger(__name__)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
_FRAME_NUM_RE = re.compile(r"img(\d+)", re.IGNORECASE)
_PNG_SIG = b"\x89PNG\r\n\x1a\n"

_CACHE_GUARD = threading.RLock()
_SYNC_PAIR_CACHE: Dict[str, Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]] = {}
_CSV_PARSE_CACHE: Dict[
    str,
    Tuple[int, int, Optional[str], List[str], Dict[str, Dict[str, Tuple[float, float]]]],
] = {}
_IMAGE_DIM_CACHE: Dict[str, Tuple[int, int, int, int]] = {}


def _stat_stamp(path: Path) -> Optional[Tuple[int, int]]:
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(st.st_mtime_ns), int(st.st_size))


def _frame_sort_key(frame_name: str) -> Tuple[int, int, str]:
    """Deterministic sort key ordering frames numerically by index then name."""
    match = _FRAME_NUM_RE.search(frame_name)
    if match:
        return (0, int(match.group(1)), frame_name)
    return (1, 0, frame_name)


def _validate_frame_name(frame_name: str) -> str:
    """Validate that *frame_name* is a plain filename without traversal."""
    cleaned = str(frame_name or "").strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or Path(cleaned).name != cleaned
    ):
        raise ValueError(f"Invalid frame filename: {frame_name!r}")
    return cleaned


def _configured_cameras(projects_root: Path, cfg: Optional[dict]) -> List[str]:
    """Return ordered camera list from *cfg* or discovered DLC project folders."""
    cameras = [str(c) for c in ((cfg or {}).get("cameras") or []) if str(c).strip()]
    if cameras:
        return cameras

    discovered: List[str] = []
    if projects_root.is_dir():
        for cfg_file in sorted(projects_root.glob("*/config.yaml")):
            try:
                with cfg_file.open("r", encoding="utf-8") as fh:
                    dlc_cfg = yaml.safe_load(fh) or {}
            except Exception:
                continue
            if "project_path" not in dlc_cfg and "Task" not in dlc_cfg:
                continue
            task = str(dlc_cfg.get("Task") or "")
            cam = (
                task.replace("_DLC", "")
                .replace("_dlc", "")
                .strip("_")
            )
            if not cam:
                cam = cfg_file.parent.name.split("_DLC")[0].split("_dlc")[0].split("-")[0]
            if cam and cam not in discovered:
                discovered.append(cam)
    return discovered


def _find_camera_project_dir(projects_root: Path, camera: str) -> Optional[Path]:
    """Locate the DLC project directory for *camera* under *projects_root*."""
    if not projects_root.is_dir():
        return None
    cam_lower = camera.lower()
    valid_prefixes = (f"{cam_lower}_dlc", f"{cam_lower}-")
    for cfg_file in sorted(projects_root.glob(f"{camera}*/config.yaml")):
        dir_lower = cfg_file.parent.name.lower()
        if dir_lower == cam_lower or dir_lower.startswith(valid_prefixes):
            return cfg_file.parent
    return None


def _folder_to_session_id(
    folder_name: str,
    camera: Optional[str],
    all_cameras: Sequence[str],
) -> str:
    """Normalize a camera-specific ``labeled-data/<folder>`` name to a shared session ID."""
    ordered_cams: List[str] = []
    if camera:
        ordered_cams.append(camera)
    for c in sorted(all_cameras, key=len, reverse=True):
        if c not in ordered_cams:
            ordered_cams.append(c)

    for cam in ordered_cams:
        suffix = f"_{cam}"
        if folder_name.endswith(suffix) and len(folder_name) > len(suffix):
            return folder_name[: -len(suffix)]
        if folder_name == cam:
            return "default"

    return folder_name


def _normalize_session_id(session_id: str, all_cameras: Sequence[str]) -> str:
    """Normalize caller-supplied *session_id* to canonical camera-neutral form."""
    cleaned = str(session_id or "").strip()
    if cleaned in {"", ".", ".."} or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid session_id: {session_id!r}")
    return _folder_to_session_id(cleaned, None, all_cameras)


def _read_dlc_csv_flexible(csv_path: Path) -> pd.DataFrame:
    """Read a DLC CollectedData CSV supporting 3-column or 1-column row indices."""
    df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    cols = list(df.columns)
    if len(cols) >= 2 and all(
        all(str(level).startswith("Unnamed:") for level in col)
        for col in cols[:2]
    ):
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=[0, 1, 2])
    return df


def _normalize_dlc_dataframe_for_storage(df: pd.DataFrame, folder_name: str) -> pd.DataFrame:
    """Ensure canonical 3-level ``(scorer, bodyparts, coords)`` columns (x/y) and 3-tuple row MultiIndex."""
    work = df.copy()
    if work.columns.nlevels == 4 and "individuals" in (work.columns.names or []):
        ind_vals = list(dict.fromkeys(work.columns.get_level_values("individuals").astype(str)))
        if len(ind_vals) <= 1:
            work = work.droplevel("individuals", axis=1)
    if work.columns.nlevels >= 3:
        keep_cols = [
            col for col in work.columns
            if str(col[-1]).lower() in {"x", "y"}
            and not any(str(lv).startswith("Unnamed:") for lv in col)
        ]
        if keep_cols:
            work = work.loc[:, keep_cols]
            work.columns = pd.MultiIndex.from_tuples(
                [(str(c[0]), str(c[-2]), str(c[-1]).lower()) for c in work.columns],
                names=["scorer", "bodyparts", "coords"],
            )

    new_tuples: List[Tuple[str, str, str]] = [
        ("labeled-data", folder_name, _row_frame_name(entry))
        for entry in work.index
    ]
    if new_tuples:
        work.index = pd.MultiIndex.from_tuples(new_tuples, names=[None, None, None])
    else:
        work.index = pd.MultiIndex.from_arrays([[], [], []], names=[None, None, None])
    return work


def _write_csv_atomic(df: pd.DataFrame, csv_path: Path) -> None:
    """Atomically write *df* to *csv_path*."""
    tmp_csv = csv_path.parent / f".{csv_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        df.to_csv(tmp_csv)
        tmp_csv.replace(csv_path)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)


def _filter_labeled_storage_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only image rows with at least one finite coordinate."""
    if df.empty:
        return df
    img_mask = [
        Path(_row_frame_name(idx)).suffix.lower() in _IMAGE_EXTS
        for idx in df.index
    ]
    filtered = df.loc[img_mask]
    if filtered.empty:
        return filtered
    numeric = filtered.apply(pd.to_numeric, errors="coerce")
    finite_mask = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)).any(axis=1)
    return filtered.loc[finite_mask]


def _write_hdf_atomic(df: pd.DataFrame, h5_path: Path) -> bool:
    """Atomically write *df* to *h5_path* under DLC's canonical ``df_with_missing`` key."""
    tmp_h5 = h5_path.parent / f".{h5_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.h5"
    try:
        df.to_hdf(tmp_h5, key="df_with_missing", mode="w")
        tmp_h5.replace(h5_path)
        return True
    except ImportError:
        logger.debug("PyTables unavailable; skipping companion H5 write for %s", h5_path)
        return False
    except Exception as exc:
        logger.warning("Could not write companion H5 file %s: %s", h5_path, exc)
        return False
    finally:
        if tmp_h5.exists():
            tmp_h5.unlink(missing_ok=True)


def _read_hdf_collected(h5_path: Path) -> Optional[pd.DataFrame]:
    """Read a DLC CollectedData H5 file across ``df_with_missing`` or fallback keys."""
    for key in ("df_with_missing", "keypoints", None):
        try:
            return pd.read_hdf(h5_path, key=key) if key else pd.read_hdf(h5_path)
        except ImportError:
            logger.debug("PyTables unavailable; skipping CollectedData H5 read for %s", h5_path)
            return None
        except (KeyError, ValueError):
            continue
        except Exception as exc:
            logger.warning("Could not read CollectedData H5 %s: %s", h5_path, exc)
            return None
    return None


def sync_collected_data_pair(frame_dir: Path) -> List[Path]:
    """Keep ``CollectedData_<scorer>.csv`` and ``CollectedData_<scorer>.h5`` synchronized in *frame_dir*.

    ``napari-deeplabcut`` reads and merges strictly from ``CollectedData_*.h5`` while
    ``lp_builder`` and browser sessions consume ``CollectedData_*.csv``. Synchronizing
    whichever side is newer prevents silent label loss when switching between the
    Web UI and ``behavior-pipeline step dlc-label``.
    """
    if not frame_dir.is_dir():
        return []

    stems: Set[str] = set()
    for p in frame_dir.glob("CollectedData_*.csv"):
        if p.is_file():
            stems.add(p.stem)
    for p in frame_dir.glob("CollectedData_*.h5"):
        if p.is_file():
            stems.add(p.stem)

    for stem in sorted(stems):
        csv_path = frame_dir / f"{stem}.csv"
        h5_path = frame_dir / f"{stem}.h5"
        cache_key = f"{frame_dir.resolve()}::{stem}"
        pre_csv_stamp = _stat_stamp(csv_path)
        pre_h5_stamp = _stat_stamp(h5_path)
        if pre_csv_stamp is not None and pre_h5_stamp is not None:
            with _CACHE_GUARD:
                if _SYNC_PAIR_CACHE.get(cache_key) == (pre_csv_stamp, pre_h5_stamp):
                    continue
        lock_target = frame_dir / f".{stem}.csv"
        try:
            with locked_path(lock_target):
                has_csv = csv_path.is_file()
                has_h5 = h5_path.is_file()
                csv_stat = csv_path.stat() if has_csv else None
                h5_stat = h5_path.stat() if has_h5 else None
                cur_stamps = (
                    (int(csv_stat.st_mtime_ns), int(csv_stat.st_size)) if csv_stat else None,
                    (int(h5_stat.st_mtime_ns), int(h5_stat.st_size)) if h5_stat else None,
                )
                if cur_stamps[0] is not None and cur_stamps[1] is not None:
                    with _CACHE_GUARD:
                        if _SYNC_PAIR_CACHE.get(cache_key) == cur_stamps:
                            continue

                if has_h5 and (not has_csv or h5_stat.st_mtime > csv_stat.st_mtime + 0.05):
                    h5_df = _read_hdf_collected(h5_path)
                    if h5_df is not None:
                        norm_df = _filter_labeled_storage_rows(
                            _normalize_dlc_dataframe_for_storage(h5_df, frame_dir.name)
                        )
                        if not norm_df.empty:
                            _write_csv_atomic(norm_df, csv_path)
                        else:
                            csv_path.unlink(missing_ok=True)
                            h5_path.unlink(missing_ok=True)
                elif has_csv and (not has_h5 or csv_stat.st_mtime > h5_stat.st_mtime + 0.05):
                    try:
                        csv_df = _read_dlc_csv_flexible(csv_path)
                    except pd.errors.EmptyDataError:
                        csv_df = pd.DataFrame()
                    if not csv_df.empty:
                        norm_df = _filter_labeled_storage_rows(
                            _normalize_dlc_dataframe_for_storage(csv_df, frame_dir.name)
                        )
                        if not norm_df.empty:
                            needs_csv_rewrite = (
                                not isinstance(csv_df.index, pd.MultiIndex)
                                or csv_df.index.nlevels != 3
                                or any(str(idx[1]) != frame_dir.name for idx in csv_df.index)
                            )
                            if needs_csv_rewrite:
                                _write_csv_atomic(norm_df, csv_path)
                            _write_hdf_atomic(norm_df, h5_path)
                        else:
                            csv_path.unlink(missing_ok=True)
                            h5_path.unlink(missing_ok=True)
                    else:
                        csv_path.unlink(missing_ok=True)
                        h5_path.unlink(missing_ok=True)
                elif has_h5 and has_csv:
                    h5_df = _read_hdf_collected(h5_path)
                    try:
                        csv_df = _read_dlc_csv_flexible(csv_path)
                    except pd.errors.EmptyDataError:
                        csv_df = pd.DataFrame()

                    if h5_df is not None:
                        norm_h5 = _filter_labeled_storage_rows(
                            _normalize_dlc_dataframe_for_storage(h5_df, frame_dir.name)
                        )
                        if norm_h5.empty and h5_stat.st_mtime_ns >= csv_stat.st_mtime_ns:
                            csv_path.unlink(missing_ok=True)
                            h5_path.unlink(missing_ok=True)
                        elif not norm_h5.empty:
                            csv_needs_canonical = (
                                csv_df.empty
                                or not isinstance(csv_df.index, pd.MultiIndex)
                                or csv_df.index.nlevels != 3
                                or any(str(idx[1]) != frame_dir.name for idx in csv_df.index)
                                or len(csv_df) != len(norm_h5)
                            )
                            if csv_needs_canonical:
                                if h5_stat.st_mtime_ns >= csv_stat.st_mtime_ns:
                                    _write_csv_atomic(norm_h5, csv_path)
                                elif not csv_df.empty:
                                    norm_csv = _filter_labeled_storage_rows(
                                        _normalize_dlc_dataframe_for_storage(csv_df, frame_dir.name)
                                    )
                                    if not norm_csv.empty:
                                        _write_csv_atomic(norm_csv, csv_path)
                                        _write_hdf_atomic(norm_csv, h5_path)

                post_csv_stamp = _stat_stamp(csv_path)
                post_h5_stamp = _stat_stamp(h5_path)
                with _CACHE_GUARD:
                    if post_csv_stamp is not None and post_h5_stamp is not None:
                        _SYNC_PAIR_CACHE[cache_key] = (post_csv_stamp, post_h5_stamp)
                    else:
                        _SYNC_PAIR_CACHE.pop(cache_key, None)
        except OSError as exc:
            logger.debug("Skipping CollectedData pair sync in %s: %s", frame_dir, exc)

    return sorted(frame_dir.glob("CollectedData_*.csv"))


def _select_collected_csv(
    frame_dir: Path,
    preferred_scorer: Optional[str] = None,
) -> Optional[Path]:
    """Synchronize CollectedData pairs in *frame_dir* and return the active CSV path."""
    csv_candidates = sync_collected_data_pair(frame_dir)
    if not csv_candidates:
        return None
    if preferred_scorer:
        preferred = frame_dir / f"CollectedData_{preferred_scorer}.csv"
        if preferred in csv_candidates:
            return preferred
    return csv_candidates[0]


def _camera_preferred_scorer(proj_dir: Path, fallback_scorer: str) -> str:
    """Resolve the DLC project's configured scorer, falling back to *fallback_scorer*."""
    cfg_file = proj_dir / "config.yaml"
    if cfg_file.is_file():
        try:
            with cfg_file.open("r", encoding="utf-8") as fh:
                dlc_cfg = yaml.safe_load(fh) or {}
            if dlc_cfg.get("scorer"):
                return str(dlc_cfg["scorer"])
        except Exception:
            pass
    return fallback_scorer


def _row_frame_name(row_index_entry: object) -> str:
    """Extract the image basename (e.g. ``img00010.png``) from a CSV index entry."""
    if isinstance(row_index_entry, tuple):
        return Path(str(row_index_entry[-1])).name
    return Path(str(row_index_entry)).name


def _parse_existing_csv(
    csv_path: Path,
) -> Tuple[Optional[str], List[str], Dict[str, Dict[str, Tuple[float, float]]]]:
    """Parse an existing CollectedData CSV into ``(scorer, bodyparts, rows_by_frame)``."""
    if not csv_path.is_file():
        return None, [], {}

    resolved_key = str(csv_path.resolve())
    stamp = _stat_stamp(csv_path)
    if stamp is not None:
        with _CACHE_GUARD:
            cached = _CSV_PARSE_CACHE.get(resolved_key)
            if cached is not None and (cached[0], cached[1]) == stamp:
                return (
                    cached[2],
                    list(cached[3]),
                    {fn: dict(bpm) for fn, bpm in cached[4].items()},
                )

    try:
        df = _read_dlc_csv_flexible(csv_path)
    except pd.errors.EmptyDataError:
        return None, [], {}

    if df.columns.nlevels < 3:
        raise ValueError(f"Expected 3-level MultiIndex header in {csv_path}.")

    csv_scorer: Optional[str] = None
    csv_bodyparts: List[str] = []
    bp_x_col_idx: Dict[str, int] = {}
    bp_y_col_idx: Dict[str, int] = {}
    for col_idx, col in enumerate(df.columns):
        sc, bp, coord = str(col[0]), str(col[1]), str(col[2]).lower()
        if coord in {"x", "y"}:
            if csv_scorer is None and not sc.startswith("Unnamed:"):
                csv_scorer = sc
            if not bp.startswith("Unnamed:"):
                if bp not in csv_bodyparts:
                    csv_bodyparts.append(bp)
                if coord == "x" and bp not in bp_x_col_idx:
                    bp_x_col_idx[bp] = col_idx
                elif coord == "y" and bp not in bp_y_col_idx:
                    bp_y_col_idx[bp] = col_idx

    rows_by_frame: Dict[str, Dict[str, Tuple[float, float]]] = {}
    if not df.empty:
        num_matrix = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        for row_i, idx_entry in enumerate(df.index):
            fname = _row_frame_name(idx_entry)
            if Path(fname).suffix.lower() not in _IMAGE_EXTS:
                continue
            row_vals = num_matrix[row_i]
            bp_coords: Dict[str, Tuple[float, float]] = {}
            for bp in csv_bodyparts:
                xi = bp_x_col_idx.get(bp)
                yi = bp_y_col_idx.get(bp)
                xv = float(row_vals[xi]) if xi is not None else np.nan
                yv = float(row_vals[yi]) if yi is not None else np.nan
                bp_coords[bp] = (xv, yv)
            rows_by_frame[fname] = bp_coords

    if stamp is not None:
        with _CACHE_GUARD:
            _CSV_PARSE_CACHE[resolved_key] = (
                stamp[0],
                stamp[1],
                csv_scorer,
                list(csv_bodyparts),
                {fn: dict(bpm) for fn, bpm in rows_by_frame.items()},
            )

    return csv_scorer, csv_bodyparts, rows_by_frame


def _count_labeled_frames_in_map(
    rows_by_frame: Dict[str, Dict[str, Tuple[float, float]]],
) -> int:
    """Count frames having at least one finite coordinate."""
    count = 0
    for bp_map in rows_by_frame.values():
        if any(
            math.isfinite(x_val) and math.isfinite(y_val)
            for x_val, y_val in bp_map.values()
        ):
            count += 1
    return count


def _read_image_dimensions(image_path: Path) -> Tuple[int, int]:
    """Return ``(width, height)`` for *image_path*, reading PNG headers directly when possible."""
    stamp = _stat_stamp(image_path)
    if stamp is None:
        return (0, 0)
    cache_key = str(image_path)
    with _CACHE_GUARD:
        cached = _IMAGE_DIM_CACHE.get(cache_key)
        if cached is not None and (cached[0], cached[1]) == stamp:
            return (cached[2], cached[3])

    dims: Tuple[int, int] = (0, 0)
    try:
        with image_path.open("rb") as fh:
            header = fh.read(24)
        if len(header) >= 24 and header[:8] == _PNG_SIG and header[12:16] == b"IHDR":
            width, height = struct.unpack(">II", header[16:24])
            dims = (int(width), int(height))
    except OSError:
        return (0, 0)

    if dims == (0, 0):
        try:
            import cv2  # type: ignore

            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim >= 2:
                height, width = img.shape[:2]
                dims = (int(width), int(height))
        except Exception:
            pass

    if dims != (0, 0):
        with _CACHE_GUARD:
            _IMAGE_DIM_CACHE[cache_key] = (stamp[0], stamp[1], dims[0], dims[1])
    return dims


def _resolve_metadata_from_cfg_and_projects(
    projects_root: Path,
    cfg: Optional[dict],
    cameras: Sequence[str],
) -> Tuple[List[str], List[List[str]], str]:
    """Resolve ``(bodyparts, skeleton, scorer)`` across *cfg* and DLC configs."""
    cfg = cfg or {}
    ann_cfg = cfg.get("annotation") or {}

    bodyparts = [str(bp) for bp in (cfg.get("bodyparts") or ann_cfg.get("bodyparts") or [])]
    raw_skeleton = cfg.get("skeleton") if cfg.get("skeleton") is not None else ann_cfg.get("skeleton")
    scorer = str(ann_cfg.get("scorer") or cfg.get("scorer") or "")

    ref_cam = str(cfg.get("reference_camera") or (cameras[0] if cameras else ""))
    ordered_cams = ([ref_cam] if ref_cam else []) + [c for c in cameras if c != ref_cam]

    for cam in ordered_cams:
        proj_dir = _find_camera_project_dir(projects_root, cam)
        if proj_dir is None:
            continue
        cfg_file = proj_dir / "config.yaml"
        if not cfg_file.is_file():
            continue
        try:
            with cfg_file.open("r", encoding="utf-8") as fh:
                dlc_cfg = yaml.safe_load(fh) or {}
        except Exception:
            continue
        if not bodyparts and dlc_cfg.get("bodyparts"):
            bodyparts = [str(bp) for bp in dlc_cfg["bodyparts"]]
        if raw_skeleton is None and dlc_cfg.get("skeleton"):
            raw_skeleton = dlc_cfg["skeleton"]
        if not scorer and dlc_cfg.get("scorer"):
            scorer = str(dlc_cfg["scorer"])

    if not scorer:
        scorer = "scorer"

    bp_set = set(bodyparts)
    skeleton: List[List[str]] = []
    if isinstance(raw_skeleton, list) and raw_skeleton:
        for edge in raw_skeleton:
            if (
                isinstance(edge, (list, tuple))
                and len(edge) == 2
                and str(edge[0]) in bp_set
                and str(edge[1]) in bp_set
            ):
                skeleton.append([str(edge[0]), str(edge[1])])
    if not skeleton and len(bodyparts) >= 2:
        skeleton = [[bodyparts[i], bodyparts[i + 1]] for i in range(len(bodyparts) - 1)]

    return bodyparts, skeleton, scorer


def _find_session_folder_for_camera(
    project_dir: Path,
    camera: str,
    norm_session_id: str,
    all_cameras: Sequence[str],
) -> Optional[Path]:
    """Locate an existing ``labeled-data`` subfolder matching *norm_session_id*."""
    labeled_root = project_dir / "labeled-data"
    if not labeled_root.is_dir():
        return None

    # Prefer exact <session>_<camera> when present, then any matching normalized folder.
    preferred = labeled_root / f"{norm_session_id}_{camera}"
    if preferred.is_dir():
        return preferred

    direct = labeled_root / norm_session_id
    if direct.is_dir():
        return direct

    for sub in sorted(labeled_root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        if _folder_to_session_id(sub.name, camera, all_cameras) == norm_session_id:
            return sub
    return None


def _clean_keypoints_for_frame(
    bodyparts: Sequence[str],
    saved_frame_coords: Dict[str, Tuple[float, float]],
) -> Dict[str, Dict[str, Optional[float]]]:
    keypoints: Dict[str, Dict[str, Optional[float]]] = {}
    for bp in bodyparts:
        raw_xy = saved_frame_coords.get(bp)
        if raw_xy is None:
            keypoints[bp] = {"x": None, "y": None}
        else:
            rx, ry = raw_xy
            x_clean = float(rx) if math.isfinite(rx) else None
            y_clean = float(ry) if math.isfinite(ry) else None
            if x_clean is None or y_clean is None:
                keypoints[bp] = {"x": None, "y": None}
            else:
                keypoints[bp] = {"x": x_clean, "y": y_clean}
    return keypoints


def _resolve_analysis_root_from_cfg(cfg: Optional[dict]) -> Optional[Path]:
    """Return configured ``analysis_root`` when explicitly present in *cfg* and existing on disk."""
    if not isinstance(cfg, dict):
        return None
    p_cfg = cfg.get("paths")
    if not isinstance(p_cfg, dict):
        return None
    has_explicit_root = bool(
        p_cfg.get("analysis_root")
        or p_cfg.get("active_analysis_root")
        or p_cfg.get("config_path")
    )
    if not has_explicit_root:
        return None
    try:
        from behavior_pipeline.core.config import resolve_paths

        ar = resolve_paths(cfg).get("analysis_root")
        if ar is not None:
            ar_path = Path(ar)
            if ar_path.is_dir():
                return ar_path.resolve()
    except Exception:
        pass
    return None


def _resolve_trial_dir_for_session(
    projects_root: Path,
    analysis_root: Path,
    norm_sid: str,
    cameras: Sequence[str],
) -> Optional[Path]:
    """Map *norm_sid* back to its source trial directory under *analysis_root* when possible."""
    from behavior_pipeline.core.utils import _relative_path_slug
    from behavior_pipeline.pipeline.native_extractor import (
        _disambiguated_trial_labels,
        _read_trial_record,
    )
    from behavior_pipeline.utils.path_utils import get_trial_dirs

    all_trial_dirs = get_trial_dirs(analysis_root)
    if not all_trial_dirs:
        return None

    for cam in cameras:
        proj_dir = _find_camera_project_dir(projects_root, cam)
        if proj_dir is None:
            continue
        fdir = _find_session_folder_for_camera(proj_dir, cam, norm_sid, cameras)
        if fdir is not None:
            recorded = _read_trial_record(fdir, all_trial_dirs, analysis_root)
            if recorded is not None:
                return recorded

    labels = _disambiguated_trial_labels(all_trial_dirs, analysis_root)
    by_label = [td for td in all_trial_dirs if labels.get(td) == norm_sid]
    if len(by_label) == 1:
        return by_label[0]

    by_name = [td for td in all_trial_dirs if td.name == norm_sid]
    if len(by_name) == 1:
        return by_name[0]

    if norm_sid.lower().startswith("outliers_"):
        slug_matches: List[Tuple[int, Path]] = []
        for td in all_trial_dirs:
            try:
                slug = _relative_path_slug(td.resolve(), analysis_root.resolve())
            except ValueError:
                continue
            if slug and (norm_sid.startswith(f"outliers_{slug}_") or norm_sid == f"outliers_{slug}"):
                slug_matches.append((len(slug), td))
        if slug_matches:
            slug_matches.sort(key=lambda item: item[0], reverse=True)
            return slug_matches[0][1]

    return None


def _materialize_missing_camera_frames(
    projects_root: Path,
    cfg: dict,
    analysis_root: Path,
    trial_dir: Path,
    camera: str,
    norm_sid: str,
    missing_frame_names: Sequence[str],
    all_cameras: Sequence[str],
    bodyparts: Sequence[str],
    skeleton: Sequence[Sequence[str]],
    default_scorer: str,
) -> List[str]:
    """Extract *missing_frame_names* for *camera* from *trial_dir* video in a single sweep."""
    if not missing_frame_names or not bodyparts:
        return []
    from behavior_pipeline.pipeline.native_extractor import (
        _extract_frames_to_dir,
        _probe_video_metadata,
        _write_trial_record,
        resolve_camera_video_path,
    )

    vid_path, _ = resolve_camera_video_path(trial_dir, camera, cfg)
    if vid_path is None or not vid_path.is_file():
        return []

    idx_to_name: Dict[int, str] = {}
    for fname in missing_frame_names:
        m = _FRAME_NUM_RE.search(fname)
        if m:
            idx_to_name[int(m.group(1))] = fname
    if not idx_to_name:
        return []

    try:
        total_frames, _, _ = _probe_video_metadata(vid_path)
    except Exception:
        total_frames = 0
    if total_frames > 0:
        idx_to_name = {idx: fn for idx, fn in idx_to_name.items() if 0 <= idx < total_frames}
    if not idx_to_name:
        return []

    try:
        proj_dir, _ = _ensure_camera_project_dir(
            projects_root,
            camera,
            bodyparts,
            skeleton,
            default_scorer,
        )
        frame_dir = _resolve_or_create_session_folder(
            projects_root,
            proj_dir,
            camera,
            norm_sid,
            all_cameras,
        )
        _write_trial_record(frame_dir, trial_dir, analysis_root, camera)
        return _extract_frames_to_dir(
            vid_path,
            sorted(idx_to_name.keys()),
            frame_dir,
            force=False,
            frame_name_map=idx_to_name,
        )
    except Exception as exc:
        logger.debug("Could not auto-materialize frames for %s in %s: %s", camera, norm_sid, exc)
        return []


def list_annotation_sessions(projects_root: Path, cfg: dict) -> list[dict]:
    """Discover all trial and outlier annotation sessions across configured cameras.

    Returns a list of session dictionaries::

        {
            "session_id": str,
            "trial_name": str,
            "is_outlier": bool,
            "cameras_present": list[str],
            "frames": list[str],
            "labeled_frames_by_camera": dict[str, int],
            "total_frames": int,
        }
    """
    cfg = cfg or {}
    projects_root = robust_resolve(str(projects_root)) if not isinstance(projects_root, Path) else projects_root.resolve()
    if not projects_root.is_dir():
        return []

    cameras = _configured_cameras(projects_root, cfg)
    bodyparts, skeleton, default_scorer = _resolve_metadata_from_cfg_and_projects(projects_root, cfg, cameras)
    sessions_map: Dict[str, dict] = {}
    cam_frames_by_sid: Dict[str, Dict[str, Set[str]]] = {}
    cam_labeled_by_sid: Dict[str, Dict[str, Set[str]]] = {}

    for cam in cameras:
        proj_dir = _find_camera_project_dir(projects_root, cam)
        if proj_dir is None:
            continue
        cam_scorer = _camera_preferred_scorer(proj_dir, default_scorer)
        labeled_root = proj_dir / "labeled-data"
        if not labeled_root.is_dir():
            continue

        for sub in sorted(labeled_root.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue

            disk_image_names: Set[str] = {
                entry.name
                for entry in sub.iterdir()
                if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTS
            }
            image_names: Set[str] = set(disk_image_names)

            selected_csv = _select_collected_csv(sub, cam_scorer)
            labeled_names_for_cam: Set[str] = set()
            if selected_csv is not None:
                _, _, rows_by_frame = _parse_existing_csv(selected_csv)
                image_names |= set(rows_by_frame.keys())
                labeled_names_for_cam = {
                    fname
                    for fname, bp_map in rows_by_frame.items()
                    if any(
                        math.isfinite(x_val) and math.isfinite(y_val)
                        for x_val, y_val in bp_map.values()
                    )
                }
            labeled_count = len(labeled_names_for_cam)

            if not image_names:
                continue

            sid = _folder_to_session_id(sub.name, cam, cameras)
            is_outlier = sid.lower().startswith("outliers") or sub.name.lower().startswith("outliers")

            record = sessions_map.get(sid)
            if record is None:
                record = {
                    "session_id": sid,
                    "trial_name": sid,
                    "is_outlier": is_outlier,
                    "cameras_present": [],
                    "_frame_set": set(),
                    "labeled_frames_by_camera": {c: 0 for c in cameras},
                }
                sessions_map[sid] = record

            if is_outlier:
                record["is_outlier"] = True
            if cam not in record["cameras_present"]:
                record["cameras_present"].append(cam)
            record["_frame_set"].update(image_names)
            cam_frames_by_sid.setdefault(sid, {}).setdefault(cam, set()).update(disk_image_names)
            cam_labeled_by_sid.setdefault(sid, {}).setdefault(cam, set()).update(labeled_names_for_cam)
            record["labeled_frames_by_camera"][cam] = (
                record["labeled_frames_by_camera"].get(cam, 0) + labeled_count
            )

    analysis_root = _resolve_analysis_root_from_cfg(cfg)
    if analysis_root is not None:
        for sid, rec in sessions_map.items():
            trial_dir = _resolve_trial_dir_for_session(projects_root, analysis_root, sid, cameras)
            if trial_dir is not None:
                try:
                    rec["trial_rel_path"] = trial_dir.resolve().relative_to(analysis_root.resolve()).as_posix()
                except ValueError:
                    rec["trial_rel_path"] = None
                if not rec["is_outlier"]:
                    rec["trial_name"] = trial_dir.name
            if not (cameras and bodyparts):
                continue
            all_sid_frames = rec["_frame_set"]
            per_cam = cam_frames_by_sid.get(sid, {})
            cams_missing = [
                cam for cam in cameras
                if len(all_sid_frames - per_cam.get(cam, set())) > 0
            ]
            if not cams_missing or trial_dir is None:
                continue
            for cam in cams_missing:
                missing_names = sorted(all_sid_frames - per_cam.get(cam, set()), key=_frame_sort_key)
                written = _materialize_missing_camera_frames(
                    projects_root=projects_root,
                    cfg=cfg,
                    analysis_root=analysis_root,
                    trial_dir=trial_dir,
                    camera=cam,
                    norm_sid=sid,
                    missing_frame_names=missing_names,
                    all_cameras=cameras,
                    bodyparts=bodyparts,
                    skeleton=skeleton,
                    default_scorer=default_scorer,
                )
                if written and cam not in rec["cameras_present"]:
                    rec["cameras_present"].append(cam)
            rec["cameras_present"] = [c for c in cameras if c in rec["cameras_present"]]

    results: List[dict] = []
    # Order standard trial sessions before outlier sessions, then alphabetically.
    ordered_sids = sorted(
        sessions_map.keys(),
        key=lambda k: (1 if sessions_map[k]["is_outlier"] else 0, k),
    )
    for sid in ordered_sids:
        rec = sessions_map[sid]
        sorted_frames = sorted(rec["_frame_set"], key=_frame_sort_key)
        per_cam_labeled = cam_labeled_by_sid.get(sid, {})
        required_cams = list(rec["cameras_present"]) or list(cameras)
        any_labeled_set: Set[str] = (
            set(rec["_frame_set"]) & set().union(*per_cam_labeled.values())
            if per_cam_labeled
            else set()
        )
        fully_labeled_set: Set[str] = (
            set(rec["_frame_set"])
            & set.intersection(*(per_cam_labeled.get(c, set()) for c in required_cams))
            if required_cams
            else set()
        )
        results.append(
            {
                "session_id": rec["session_id"],
                "trial_name": rec["trial_name"],
                "trial_rel_path": rec.get("trial_rel_path"),
                "is_outlier": rec["is_outlier"],
                "cameras_present": rec["cameras_present"],
                "frames": sorted_frames,
                "fully_labeled_frames": [fn for fn in sorted_frames if fn in fully_labeled_set],
                "any_labeled_frames": [fn for fn in sorted_frames if fn in any_labeled_set],
                "labeled_frames_by_camera": rec["labeled_frames_by_camera"],
                "total_frames": len(sorted_frames),
            }
        )
    return results


def resolve_annotator_image_path(
    projects_root: Path,
    cfg: dict,
    session_id: str,
    frame_name: str,
    camera: str,
) -> Optional[Path]:
    """Fast O(1) filesystem lookup for a single camera frame image without CSV/HDF5 parsing."""
    cfg = cfg or {}
    projects_root = robust_resolve(str(projects_root)) if not isinstance(projects_root, Path) else projects_root.resolve()
    clean_frame = _validate_frame_name(frame_name)
    cameras = _configured_cameras(projects_root, cfg)
    all_cams = list(dict.fromkeys([*cameras, str(camera)]))
    norm_sid = _normalize_session_id(session_id, all_cams)

    proj_dir = _find_camera_project_dir(projects_root, camera)
    if proj_dir is not None:
        frame_dir = _find_session_folder_for_camera(proj_dir, camera, norm_sid, all_cams)
        if frame_dir is not None:
            candidate = frame_dir / clean_frame
            if candidate.is_file():
                return candidate.resolve()

    analysis_root = _resolve_analysis_root_from_cfg(cfg)
    if analysis_root is not None:
        trial_dir = _resolve_trial_dir_for_session(projects_root, analysis_root, norm_sid, all_cams)
        if trial_dir is not None:
            bodyparts, skeleton, scorer = _resolve_metadata_from_cfg_and_projects(
                projects_root, cfg, all_cams
            )
            _materialize_missing_camera_frames(
                projects_root=projects_root,
                cfg=cfg,
                analysis_root=analysis_root,
                trial_dir=trial_dir,
                camera=camera,
                norm_sid=norm_sid,
                missing_frame_names=[clean_frame],
                all_cameras=all_cams,
                bodyparts=bodyparts,
                skeleton=skeleton,
                default_scorer=scorer,
            )
            proj_dir = _find_camera_project_dir(projects_root, camera)
            if proj_dir is not None:
                frame_dir = _find_session_folder_for_camera(proj_dir, camera, norm_sid, all_cams)
                if frame_dir is not None and (frame_dir / clean_frame).is_file():
                    return (frame_dir / clean_frame).resolve()
    return None


def get_session_all_frames_annotations(
    projects_root: Path,
    cfg: dict,
    session_id: str,
) -> dict:
    """Return bulk image metadata and keypoints for all frames in *session_id* in one pass."""
    cfg = cfg or {}
    projects_root = robust_resolve(str(projects_root)) if not isinstance(projects_root, Path) else projects_root.resolve()
    cameras = _configured_cameras(projects_root, cfg)
    norm_sid = _normalize_session_id(session_id, cameras)
    bodyparts, skeleton, scorer = _resolve_metadata_from_cfg_and_projects(
        projects_root,
        cfg,
        cameras,
    )

    frame_dirs_by_cam: Dict[str, Optional[Path]] = {}
    rows_by_cam: Dict[str, Dict[str, Dict[str, Tuple[float, float]]]] = {}
    all_frames_set: Set[str] = set()
    images_by_cam: Dict[str, Set[str]] = {}

    for cam in cameras:
        proj_dir = _find_camera_project_dir(projects_root, cam)
        if proj_dir is None:
            frame_dirs_by_cam[cam] = None
            rows_by_cam[cam] = {}
            images_by_cam[cam] = set()
            continue
        fdir = _find_session_folder_for_camera(proj_dir, cam, norm_sid, cameras)
        frame_dirs_by_cam[cam] = fdir
        if fdir is None:
            rows_by_cam[cam] = {}
            images_by_cam[cam] = set()
            continue
        cam_imgs = {
            entry.name
            for entry in fdir.iterdir()
            if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTS
        }
        images_by_cam[cam] = cam_imgs
        all_frames_set.update(cam_imgs)

        cam_scorer = _camera_preferred_scorer(proj_dir, scorer)
        selected_csv = _select_collected_csv(fdir, cam_scorer)
        if selected_csv is not None:
            _, _, rmap = _parse_existing_csv(selected_csv)
            rows_by_cam[cam] = rmap
            all_frames_set.update(rmap.keys())
        else:
            rows_by_cam[cam] = {}

    if not all_frames_set:
        raise FileNotFoundError(
            f"Session '{norm_sid}' was not found under {projects_root}."
        )

    analysis_root = _resolve_analysis_root_from_cfg(cfg)
    if analysis_root is not None and bodyparts:
        cams_missing = [
            cam for cam in cameras
            if len(all_frames_set - images_by_cam.get(cam, set())) > 0
        ]
        if cams_missing:
            trial_dir = _resolve_trial_dir_for_session(projects_root, analysis_root, norm_sid, cameras)
            if trial_dir is not None:
                for cam in cams_missing:
                    missing_names = sorted(all_frames_set - images_by_cam.get(cam, set()), key=_frame_sort_key)
                    written = _materialize_missing_camera_frames(
                        projects_root=projects_root,
                        cfg=cfg,
                        analysis_root=analysis_root,
                        trial_dir=trial_dir,
                        camera=cam,
                        norm_sid=norm_sid,
                        missing_frame_names=missing_names,
                        all_cameras=cameras,
                        bodyparts=bodyparts,
                        skeleton=skeleton,
                        default_scorer=scorer,
                    )
                    if written:
                        proj_dir = _find_camera_project_dir(projects_root, cam)
                        if proj_dir is not None:
                            fdir = _find_session_folder_for_camera(proj_dir, cam, norm_sid, cameras)
                            frame_dirs_by_cam[cam] = fdir
                            if fdir is not None:
                                images_by_cam[cam] = {
                                    entry.name
                                    for entry in fdir.iterdir()
                                    if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTS
                                }

    sorted_frames = sorted(all_frames_set, key=_frame_sort_key)
    frames_payload: Dict[str, dict] = {}
    for fname in sorted_frames:
        cams_for_frame: Dict[str, dict] = {}
        for cam in cameras:
            fdir = frame_dirs_by_cam.get(cam)
            img_path = (fdir / fname) if fdir is not None else None
            stamp = _stat_stamp(img_path) if img_path is not None else None
            exists = stamp is not None
            width, height = _read_image_dimensions(img_path) if (img_path is not None and exists) else (0, 0)
            saved_coords = rows_by_cam.get(cam, {}).get(fname, {})
            cams_for_frame[cam] = {
                "image_path": str(img_path.resolve()) if (img_path is not None and exists) else "",
                "exists": exists,
                "width": width,
                "height": height,
                "mtime_ns": stamp[0] if stamp is not None else 0,
                "keypoints": _clean_keypoints_for_frame(bodyparts, saved_coords),
            }
        frames_payload[fname] = {"cameras": cams_for_frame}

    return {
        "session_id": norm_sid,
        "bodyparts": bodyparts,
        "skeleton": skeleton,
        "scorer": scorer,
        "cameras": cameras,
        "frame_names": sorted_frames,
        "frames": frames_payload,
    }


def get_multicam_frame_annotations(
    projects_root: Path,
    cfg: dict,
    session_id: str,
    frame_name: str,
) -> dict:
    """Return image metadata and keypoint coordinates across all cameras for one frame."""
    cfg = cfg or {}
    projects_root = robust_resolve(str(projects_root)) if not isinstance(projects_root, Path) else projects_root.resolve()
    clean_frame = _validate_frame_name(frame_name)

    cameras = _configured_cameras(projects_root, cfg)
    norm_sid = _normalize_session_id(session_id, cameras)
    bodyparts, skeleton, scorer = _resolve_metadata_from_cfg_and_projects(
        projects_root,
        cfg,
        cameras,
    )

    found_any = False
    raw_by_cam: Dict[str, Tuple[Optional[Path], Dict[str, Tuple[float, float]]]] = {}
    missing_img_cams: List[str] = []

    for cam in cameras:
        proj_dir = _find_camera_project_dir(projects_root, cam)
        if proj_dir is None:
            raw_by_cam[cam] = (None, {})
            missing_img_cams.append(cam)
            continue
        frame_dir = _find_session_folder_for_camera(proj_dir, cam, norm_sid, cameras)
        if frame_dir is None:
            raw_by_cam[cam] = (None, {})
            missing_img_cams.append(cam)
            continue

        img_path = frame_dir / clean_frame
        cam_scorer = _camera_preferred_scorer(proj_dir, scorer)
        selected_csv = _select_collected_csv(frame_dir, cam_scorer)
        rows_by_frame: Dict[str, Dict[str, Tuple[float, float]]] = {}
        if selected_csv is not None:
            _, _, rows_by_frame = _parse_existing_csv(selected_csv)

        has_img = img_path.is_file()
        has_row = clean_frame in rows_by_frame
        if has_img or has_row:
            found_any = True
        if not has_img:
            missing_img_cams.append(cam)
        raw_by_cam[cam] = (img_path if has_img else None, rows_by_frame.get(clean_frame, {}))

    if not found_any:
        raise FileNotFoundError(
            f"Frame '{clean_frame}' in session '{norm_sid}' was not found under {projects_root}."
        )

    if missing_img_cams:
        analysis_root = _resolve_analysis_root_from_cfg(cfg)
        if analysis_root is not None and bodyparts:
            trial_dir = _resolve_trial_dir_for_session(projects_root, analysis_root, norm_sid, cameras)
            if trial_dir is not None:
                for cam in missing_img_cams:
                    _materialize_missing_camera_frames(
                        projects_root=projects_root,
                        cfg=cfg,
                        analysis_root=analysis_root,
                        trial_dir=trial_dir,
                        camera=cam,
                        norm_sid=norm_sid,
                        missing_frame_names=[clean_frame],
                        all_cameras=cameras,
                        bodyparts=bodyparts,
                        skeleton=skeleton,
                        default_scorer=scorer,
                    )
                    proj_dir = _find_camera_project_dir(projects_root, cam)
                    if proj_dir is not None:
                        fdir = _find_session_folder_for_camera(proj_dir, cam, norm_sid, cameras)
                        if fdir is not None and (fdir / clean_frame).is_file():
                            raw_by_cam[cam] = (fdir / clean_frame, raw_by_cam[cam][1])

    cameras_payload: Dict[str, dict] = {}
    for cam in cameras:
        img_path, saved_frame_coords = raw_by_cam[cam]
        stamp = _stat_stamp(img_path) if img_path is not None else None
        exists = stamp is not None
        width, height = _read_image_dimensions(img_path) if (img_path is not None and exists) else (0, 0)
        cameras_payload[cam] = {
            "image_path": str(img_path.resolve()) if (img_path is not None and exists) else "",
            "exists": exists,
            "width": width,
            "height": height,
            "mtime_ns": stamp[0] if stamp is not None else 0,
            "keypoints": _clean_keypoints_for_frame(bodyparts, saved_frame_coords),
        }

    return {
        "session_id": norm_sid,
        "frame_name": clean_frame,
        "bodyparts": bodyparts,
        "skeleton": skeleton,
        "scorer": scorer,
        "cameras": cameras_payload,
    }


def _coerce_xy_pair(raw_point: object) -> Tuple[float, float]:
    """Convert a keypoint payload into ``(x, y)`` floats or ``(np.nan, np.nan)``."""
    if raw_point is None:
        return (np.nan, np.nan)

    if isinstance(raw_point, dict):
        raw_x = raw_point.get("x")
        raw_y = raw_point.get("y")
    elif isinstance(raw_point, (list, tuple)) and len(raw_point) >= 2:
        raw_x, raw_y = raw_point[0], raw_point[1]
    else:
        raise ValueError(f"Unsupported keypoint coordinate representation: {raw_point!r}")

    if raw_x is None or raw_y is None:
        return (np.nan, np.nan)

    x_val = float(raw_x)
    y_val = float(raw_y)
    if not (math.isfinite(x_val) and math.isfinite(y_val)):
        return (np.nan, np.nan)
    return (x_val, y_val)


def _ensure_camera_project_dir(
    projects_root: Path,
    camera: str,
    bodyparts: Sequence[str],
    skeleton: Sequence[Sequence[str]],
    scorer: str,
) -> Tuple[Path, str]:
    """Locate or scaffold a DLC project directory for *camera*, returning ``(dir, scorer)``."""
    from behavior_pipeline.pipeline.native_extractor import (
        CANONICAL_DLC_CONFIG_DEFAULTS,
        ensure_canonical_dlc_config,
    )

    proj_dir = _find_camera_project_dir(projects_root, camera)
    date_str = datetime.now().strftime("%Y-%m-%d")
    if proj_dir is None:
        proj_dir = projects_root / f"{camera}_DLC-{scorer}-{date_str}"
        proj_dir.mkdir(parents=True, exist_ok=True)
        (proj_dir / "labeled-data").mkdir(parents=True, exist_ok=True)
        (proj_dir / "videos").mkdir(parents=True, exist_ok=True)
        dlc_cfg = ensure_canonical_dlc_config(
            None,
            task=f"{camera}_DLC",
            scorer=scorer,
            date_str=date_str,
            project_dir=proj_dir,
            video_sets={},
            bodyparts=list(bodyparts),
            skeleton=[list(edge) for edge in skeleton],
            numframes2pick=250,
        )
        with (proj_dir / "config.yaml").open("w", encoding="utf-8") as fh:
            yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
        return proj_dir, scorer

    cfg_path = proj_dir / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}
    cam_scorer = str(dlc_cfg.get("scorer") or scorer)
    missing_defaults = any(k not in dlc_cfg or dlc_cfg[k] is None for k in CANONICAL_DLC_CONFIG_DEFAULTS)
    if missing_defaults:
        healed_cfg = ensure_canonical_dlc_config(dlc_cfg, scorer=cam_scorer, project_dir=proj_dir)
        with cfg_path.open("w", encoding="utf-8") as fh:
            yaml.dump(healed_cfg, fh, default_flow_style=False, sort_keys=False)
    return proj_dir, cam_scorer


def _resolve_or_create_session_folder(
    projects_root: Path,
    proj_dir: Path,
    camera: str,
    norm_sid: str,
    all_cameras: Sequence[str],
) -> Path:
    """Resolve existing session subfolder for *camera* or create canonical folder."""
    existing = _find_session_folder_for_camera(proj_dir, camera, norm_sid, all_cameras)
    if existing is not None:
        return existing

    # Check if sibling cameras store this outlier session without a camera suffix.
    if norm_sid.lower().startswith("outliers"):
        for other_cam in all_cameras:
            if other_cam == camera:
                continue
            other_proj = _find_camera_project_dir(projects_root, other_cam)
            if other_proj is not None and (other_proj / "labeled-data" / norm_sid).is_dir():
                target = proj_dir / "labeled-data" / norm_sid
                target.mkdir(parents=True, exist_ok=True)
                return target

    target = proj_dir / "labeled-data" / f"{norm_sid}_{camera}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_multicam_frame_annotations(
    projects_root: Path,
    cfg: dict,
    session_id: str,
    frame_name: str,
    annotations_by_camera: dict[str, dict[str, dict]],
) -> dict:
    """Atomically persist multi-camera keypoint annotations for *frame_name*.

    Writes ``CollectedData_<scorer>.csv`` in each camera's ``labeled-data``
    subfolder using the exact 3-level MultiIndex column header
    ``(scorer, bodyparts, coords)`` and 3-tuple row MultiIndex
    ``("labeled-data", folder_name, frame_name)`` required by ``lp_builder``.
    """
    cfg = cfg or {}
    projects_root = robust_resolve(str(projects_root)) if not isinstance(projects_root, Path) else projects_root.resolve()
    projects_root.mkdir(parents=True, exist_ok=True)
    clean_frame = _validate_frame_name(frame_name)

    configured_cams = _configured_cameras(projects_root, cfg)
    all_cams = list(dict.fromkeys(configured_cams + list((annotations_by_camera or {}).keys())))
    norm_sid = _normalize_session_id(session_id, all_cams)

    bodyparts, skeleton, default_scorer = _resolve_metadata_from_cfg_and_projects(
        projects_root,
        cfg,
        all_cams,
    )
    if not bodyparts:
        # Derive bodyparts from incoming payload if neither cfg nor DLC config had them.
        inferred: List[str] = []
        for raw_cam_data in (annotations_by_camera or {}).values():
            if not isinstance(raw_cam_data, dict):
                continue
            kp_dict = (
                raw_cam_data["keypoints"]
                if "keypoints" in raw_cam_data and isinstance(raw_cam_data["keypoints"], dict)
                else raw_cam_data
            )
            for bp_name in kp_dict:
                if str(bp_name) not in inferred:
                    inferred.append(str(bp_name))
        bodyparts = inferred

    if not bodyparts:
        raise ValueError(
            "Cannot save annotations: no bodyparts configured in config.yml or DLC projects."
        )

    saved_cameras: List[str] = []
    written_csvs: Dict[str, str] = {}
    labeled_counts: Dict[str, int] = {}

    for cam, raw_cam_payload in (annotations_by_camera or {}).items():
        if raw_cam_payload is None:
            continue
        if not isinstance(raw_cam_payload, dict):
            raise ValueError(f"Expected dictionary of keypoints for camera '{cam}'.")

        kp_payload = (
            raw_cam_payload["keypoints"]
            if "keypoints" in raw_cam_payload
            and "keypoints" not in bodyparts
            and isinstance(raw_cam_payload["keypoints"], dict)
            else raw_cam_payload
        )

        proj_dir, cam_scorer = _ensure_camera_project_dir(
            projects_root,
            cam,
            bodyparts,
            skeleton,
            default_scorer,
        )
        frame_dir = _resolve_or_create_session_folder(
            projects_root,
            proj_dir,
            cam,
            norm_sid,
            all_cams,
        )

        save_lock_target = frame_dir / ".annotation_save"
        with locked_path(save_lock_target):
            existing_csv = _select_collected_csv(frame_dir, cam_scorer)
            preferred_csv = frame_dir / f"CollectedData_{cam_scorer}.csv"
            csv_path = existing_csv if existing_csv is not None else preferred_csv
            h5_path = csv_path.with_suffix(".h5")
            csv_lock_target = frame_dir / f".{csv_path.name}"

            with locked_path(csv_lock_target):
                csv_scorer, csv_bodyparts, rows_by_frame = _parse_existing_csv(csv_path)
                active_scorer = csv_scorer or cam_scorer

                # Preserve canonical bodyparts order while keeping any extra columns if present.
                merged_bodyparts = list(bodyparts)
                for extra_bp in csv_bodyparts:
                    if extra_bp not in merged_bodyparts:
                        merged_bodyparts.append(extra_bp)

                had_frame_before = clean_frame in rows_by_frame
                prior_frame_map = dict(rows_by_frame.get(clean_frame, {}))
                updated_frame_map: Dict[str, Tuple[float, float]] = {
                    bp: prior_frame_map.get(bp, (np.nan, np.nan))
                    for bp in merged_bodyparts
                }
                for bp_key, pt_val in kp_payload.items():
                    bp_str = str(bp_key)
                    if bp_str not in merged_bodyparts:
                        raise ValueError(
                            f"Unknown bodypart '{bp_str}' for camera '{cam}'. "
                            f"Configured bodyparts: {merged_bodyparts}"
                        )
                    updated_frame_map[bp_str] = _coerce_xy_pair(pt_val)

                has_any_valid_point = any(
                    math.isfinite(xv) and math.isfinite(yv)
                    for xv, yv in updated_frame_map.values()
                )

                def _xy_same(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
                    ax_fin, ay_fin = math.isfinite(a[0]), math.isfinite(a[1])
                    bx_fin, by_fin = math.isfinite(b[0]), math.isfinite(b[1])
                    if not (ax_fin and ay_fin) and not (bx_fin and by_fin):
                        return True
                    return ax_fin and ay_fin and bx_fin and by_fin and a[0] == b[0] and a[1] == b[1]

                frame_unchanged = (
                    (not has_any_valid_point and not had_frame_before)
                    or (
                        has_any_valid_point
                        and had_frame_before
                        and all(
                            _xy_same(prior_frame_map.get(bp, (np.nan, np.nan)), updated_frame_map[bp])
                            for bp in merged_bodyparts
                        )
                    )
                )

                if has_any_valid_point:
                    rows_by_frame[clean_frame] = updated_frame_map
                else:
                    rows_by_frame.pop(clean_frame, None)

                ordered_frames = sorted(rows_by_frame.keys(), key=_frame_sort_key)
                if frame_unchanged and (bool(ordered_frames) == csv_path.is_file()):
                    if csv_path.is_file():
                        written_csvs[cam] = str(csv_path)
                    saved_cameras.append(cam)
                    labeled_counts[cam] = _count_labeled_frames_in_map(rows_by_frame)
                    continue

                columns = pd.MultiIndex.from_tuples(
                    [
                        (active_scorer, bp, coord)
                        for bp in merged_bodyparts
                        for coord in ("x", "y")
                    ],
                    names=["scorer", "bodyparts", "coords"],
                )

                cache_key = f"{frame_dir.resolve()}::{csv_path.stem}"
                resolved_csv_key = str(csv_path.resolve())
                if ordered_frames:
                    row_tuples = [
                        ("labeled-data", frame_dir.name, fn)
                        for fn in ordered_frames
                    ]
                    index = pd.MultiIndex.from_tuples(row_tuples, names=[None, None, None])
                    matrix = np.empty((len(ordered_frames), len(merged_bodyparts) * 2), dtype=np.float64)
                    for r_idx, fn in enumerate(ordered_frames):
                        f_map = rows_by_frame[fn]
                        for b_idx, bp in enumerate(merged_bodyparts):
                            xv, yv = f_map.get(bp, (np.nan, np.nan))
                            matrix[r_idx, 2 * b_idx] = xv
                            matrix[r_idx, 2 * b_idx + 1] = yv

                    out_df = pd.DataFrame(matrix, index=index, columns=columns)
                    _write_csv_atomic(out_df, csv_path)
                    _write_hdf_atomic(out_df, h5_path)
                    written_csvs[cam] = str(csv_path)

                    post_csv_stamp = _stat_stamp(csv_path)
                    post_h5_stamp = _stat_stamp(h5_path)
                    with _CACHE_GUARD:
                        if post_csv_stamp is not None:
                            _CSV_PARSE_CACHE[resolved_csv_key] = (
                                post_csv_stamp[0],
                                post_csv_stamp[1],
                                active_scorer,
                                list(merged_bodyparts),
                                {fn: dict(bpm) for fn, bpm in rows_by_frame.items()},
                            )
                        if post_csv_stamp is not None and post_h5_stamp is not None:
                            _SYNC_PAIR_CACHE[cache_key] = (post_csv_stamp, post_h5_stamp)
                else:
                    if csv_path.exists():
                        csv_path.unlink()
                    if h5_path.exists():
                        h5_path.unlink()
                    with _CACHE_GUARD:
                        _CSV_PARSE_CACHE.pop(resolved_csv_key, None)
                        _SYNC_PAIR_CACHE.pop(cache_key, None)

                saved_cameras.append(cam)
                labeled_counts[cam] = _count_labeled_frames_in_map(rows_by_frame)

    return {
        "session_id": norm_sid,
        "frame_name": clean_frame,
        "saved_cameras": saved_cameras,
        "csv_paths": written_csvs,
        "labeled_frames_by_camera": labeled_counts,
    }
