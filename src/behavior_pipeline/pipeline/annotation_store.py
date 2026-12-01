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

import fasteners
import numpy as np
import pandas as pd
import yaml

from behavior_pipeline.utils.path_utils import robust_resolve

logger = logging.getLogger(__name__)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
_FRAME_NUM_RE = re.compile(r"img(\d+)", re.IGNORECASE)
_PNG_SIG = b"\x89PNG\r\n\x1a\n"

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: Dict[str, threading.RLock] = {}


def _thread_lock_for_path(lock_path: Path) -> threading.RLock:
    """Return a process-local reentrant lock keyed by resolved *lock_path*.

    POSIX ``fcntl`` locks used by ``fasteners.InterProcessLock`` are scoped to
    processes rather than threads; acquiring this lock as the outer guard
    serializes concurrent threads within the same process before opening or
    closing the advisory lock file descriptor.
    """
    key = str(lock_path.resolve())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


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
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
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

    try:
        df = _read_dlc_csv_flexible(csv_path)
    except pd.errors.EmptyDataError:
        return None, [], {}

    if df.columns.nlevels < 3:
        raise ValueError(f"Expected 3-level MultiIndex header in {csv_path}.")

    csv_scorer: Optional[str] = None
    csv_bodyparts: List[str] = []
    for col in df.columns:
        sc, bp, coord = str(col[0]), str(col[1]), str(col[2]).lower()
        if coord in {"x", "y"}:
            if csv_scorer is None and not sc.startswith("Unnamed:"):
                csv_scorer = sc
            if bp not in csv_bodyparts and not bp.startswith("Unnamed:"):
                csv_bodyparts.append(bp)

    rows_by_frame: Dict[str, Dict[str, Tuple[float, float]]] = {}
    if df.empty:
        return csv_scorer, csv_bodyparts, rows_by_frame

    for idx_entry, row in df.iterrows():
        fname = _row_frame_name(idx_entry)
        if Path(fname).suffix.lower() not in _IMAGE_EXTS:
            continue
        bp_coords: Dict[str, Tuple[float, float]] = {}
        for bp in csv_bodyparts:
            x_val = np.nan
            y_val = np.nan
            for col in df.columns:
                if str(col[1]) == bp:
                    c_lower = str(col[2]).lower()
                    if c_lower == "x":
                        try:
                            x_val = float(row[col])
                        except (TypeError, ValueError):
                            x_val = np.nan
                    elif c_lower == "y":
                        try:
                            y_val = float(row[col])
                        except (TypeError, ValueError):
                            y_val = np.nan
            bp_coords[bp] = (x_val, y_val)
        rows_by_frame[fname] = bp_coords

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
    if not image_path.is_file():
        return (0, 0)
    try:
        with image_path.open("rb") as fh:
            header = fh.read(24)
        if len(header) >= 24 and header[:8] == _PNG_SIG and header[12:16] == b"IHDR":
            width, height = struct.unpack(">II", header[16:24])
            return (int(width), int(height))
    except OSError:
        return (0, 0)

    try:
        import cv2  # type: ignore

        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if img is not None and img.ndim >= 2:
            height, width = img.shape[:2]
            return (int(width), int(height))
    except Exception:
        pass
    return (0, 0)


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
    sessions_map: Dict[str, dict] = {}

    for cam in cameras:
        proj_dir = _find_camera_project_dir(projects_root, cam)
        if proj_dir is None:
            continue
        labeled_root = proj_dir / "labeled-data"
        if not labeled_root.is_dir():
            continue

        for sub in sorted(labeled_root.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue

            image_names: Set[str] = {
                entry.name
                for entry in sub.iterdir()
                if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTS
            }

            csv_candidates = sorted(sub.glob("CollectedData_*.csv"))
            labeled_count = 0
            if csv_candidates:
                _, _, rows_by_frame = _parse_existing_csv(csv_candidates[0])
                image_names |= set(rows_by_frame.keys())
                labeled_count = _count_labeled_frames_in_map(rows_by_frame)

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
            record["labeled_frames_by_camera"][cam] = (
                record["labeled_frames_by_camera"].get(cam, 0) + labeled_count
            )

    results: List[dict] = []
    # Order standard trial sessions before outlier sessions, then alphabetically.
    ordered_sids = sorted(
        sessions_map.keys(),
        key=lambda k: (1 if sessions_map[k]["is_outlier"] else 0, k),
    )
    for sid in ordered_sids:
        rec = sessions_map[sid]
        sorted_frames = sorted(rec["_frame_set"], key=_frame_sort_key)
        results.append(
            {
                "session_id": rec["session_id"],
                "trial_name": rec["trial_name"],
                "is_outlier": rec["is_outlier"],
                "cameras_present": rec["cameras_present"],
                "frames": sorted_frames,
                "labeled_frames_by_camera": rec["labeled_frames_by_camera"],
                "total_frames": len(sorted_frames),
            }
        )
    return results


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

    cameras_payload: Dict[str, dict] = {}
    for cam in cameras:
        proj_dir = _find_camera_project_dir(projects_root, cam)
        if proj_dir is None:
            continue
        frame_dir = _find_session_folder_for_camera(proj_dir, cam, norm_sid, cameras)
        if frame_dir is None:
            continue

        img_path = frame_dir / clean_frame
        csv_candidates = sorted(frame_dir.glob("CollectedData_*.csv"))
        rows_by_frame: Dict[str, Dict[str, Tuple[float, float]]] = {}
        if csv_candidates:
            _, _, rows_by_frame = _parse_existing_csv(csv_candidates[0])

        if not img_path.is_file() and clean_frame not in rows_by_frame:
            continue

        width, height = _read_image_dimensions(img_path)
        saved_frame_coords = rows_by_frame.get(clean_frame, {})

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

        cameras_payload[cam] = {
            "image_path": str(img_path.resolve()) if img_path.is_file() else str(img_path),
            "width": width,
            "height": height,
            "keypoints": keypoints,
        }

    if not cameras_payload:
        raise FileNotFoundError(
            f"Frame '{clean_frame}' in session '{norm_sid}' was not found under {projects_root}."
        )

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
    proj_dir = _find_camera_project_dir(projects_root, camera)
    date_str = datetime.now().strftime("%Y-%m-%d")
    if proj_dir is None:
        proj_dir = projects_root / f"{camera}_DLC-{scorer}-{date_str}"
        proj_dir.mkdir(parents=True, exist_ok=True)
        (proj_dir / "labeled-data").mkdir(parents=True, exist_ok=True)
        (proj_dir / "videos").mkdir(parents=True, exist_ok=True)
        dlc_cfg = {
            "Task": f"{camera}_DLC",
            "scorer": scorer,
            "date": date_str,
            "multianimalproject": False,
            "project_path": str(proj_dir),
            "video_sets": {},
            "bodyparts": list(bodyparts),
            "skeleton": [list(edge) for edge in skeleton],
            "numframes2pick": 250,
            "dotsize": 8,
        }
        with (proj_dir / "config.yaml").open("w", encoding="utf-8") as fh:
            yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
        return proj_dir, scorer

    cfg_path = proj_dir / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}
    cam_scorer = str(dlc_cfg.get("scorer") or scorer)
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

        preferred_csv = frame_dir / f"CollectedData_{cam_scorer}.csv"
        existing_csvs = sorted(frame_dir.glob("CollectedData_*.csv"))
        csv_path = (
            preferred_csv
            if preferred_csv.exists() or not existing_csvs
            else existing_csvs[0]
        )
        lock_path = frame_dir / f".{csv_path.name}.lock"

        with _thread_lock_for_path(lock_path), fasteners.InterProcessLock(str(lock_path)):
            csv_scorer, csv_bodyparts, rows_by_frame = _parse_existing_csv(csv_path)
            active_scorer = csv_scorer or cam_scorer

            # Preserve canonical bodyparts order while keeping any extra columns if present.
            merged_bodyparts = list(bodyparts)
            for extra_bp in csv_bodyparts:
                if extra_bp not in merged_bodyparts:
                    merged_bodyparts.append(extra_bp)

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
            if has_any_valid_point:
                rows_by_frame[clean_frame] = updated_frame_map
            else:
                rows_by_frame.pop(clean_frame, None)

            ordered_frames = sorted(rows_by_frame.keys(), key=_frame_sort_key)
            columns = pd.MultiIndex.from_tuples(
                [
                    (active_scorer, bp, coord)
                    for bp in merged_bodyparts
                    for coord in ("x", "y")
                ],
                names=["scorer", "bodyparts", "coords"],
            )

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
                tmp_path = frame_dir / f".{csv_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                try:
                    out_df.to_csv(tmp_path)
                    tmp_path.replace(csv_path)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                written_csvs[cam] = str(csv_path)
            else:
                if csv_path.exists():
                    csv_path.unlink()

            saved_cameras.append(cam)
            labeled_counts[cam] = _count_labeled_frames_in_map(rows_by_frame)

    return {
        "session_id": norm_sid,
        "frame_name": clean_frame,
        "saved_cameras": saved_cameras,
        "csv_paths": written_csvs,
        "labeled_frames_by_camera": labeled_counts,
    }
