"""
native_extractor.py
===================
DeepLabCut-free multi-camera frame selection, extraction, and project
scaffolding for browser-based annotation workflows.

This module provides deterministic frame sampling (uniform, k-means visual
diversity clustering, and mixed 50/50 sampling) using OpenCV, NumPy, and
scikit-learn without requiring an isolated DeepLabCut or GUI environment.
Generated project directories and configuration files conform strictly to the
DeepLabCut schema consumed downstream by ``lp_builder``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import yaml

from behavior_pipeline.utils.path_utils import (
    get_configured_trial_dirs,
    get_trial_dirs,
    robust_resolve,
)

logger = logging.getLogger(__name__)

_FRAME_RE = re.compile(r"^img(\d+)\.(?:png|jpg|jpeg)$", re.IGNORECASE)
_DOWNSAMPLE_DIM: Tuple[int, int] = (64, 64)
_DEFAULT_MAX_KMEANS_CANDIDATES: int = 500

CANONICAL_DLC_CONFIG_DEFAULTS: Dict[str, object] = {
    "multianimalproject": False,
    "cropping": False,
    "x1": 0,
    "x2": 640,
    "y1": 0,
    "y2": 480,
    "start": 0,
    "stop": 1,
    "numframes2pick": 250,
    "skeleton_color": "black",
    "pcutoff": 0.6,
    "dotsize": 8,
    "alphavalue": 0.7,
    "colormap": "rainbow",
    "TrainingFraction": [0.95],
    "iteration": 0,
    "default_net_type": "resnet_50",
    "default_augmenter": "default",
    "snapshotindex": -1,
    "detector_snapshotindex": -1,
    "batch_size": 8,
    "detector_batch_size": 1,
    "corner2move2": [50, 50],
    "move2corner": True,
}


def ensure_canonical_dlc_config(
    dlc_cfg: Optional[dict],
    *,
    task: Optional[str] = None,
    scorer: Optional[str] = None,
    date_str: Optional[str] = None,
    project_dir: Optional[Path] = None,
    video_sets: Optional[dict] = None,
    bodyparts: Optional[Sequence[str]] = None,
    skeleton: Optional[Sequence[Sequence[str]]] = None,
    numframes2pick: Optional[int] = None,
) -> dict:
    """Populate a single-animal DeepLabCut/napari-deeplabcut config dictionary with all required keys."""
    out = dict(dlc_cfg or {})
    if task is not None:
        out["Task"] = str(task)
    else:
        out.setdefault("Task", "DLC")
    if scorer is not None:
        out["scorer"] = str(scorer)
    else:
        out.setdefault("scorer", "scorer")
    if date_str is not None:
        out["date"] = str(date_str)
    else:
        out.setdefault("date", datetime.now().strftime("%Y-%m-%d"))
    out["multianimalproject"] = bool(out.get("multianimalproject", False))
    if project_dir is not None:
        out["project_path"] = str(project_dir)
    if video_sets is not None:
        out["video_sets"] = video_sets
    else:
        out.setdefault("video_sets", {})
    if bodyparts is not None:
        out["bodyparts"] = [str(bp) for bp in bodyparts]
    else:
        out.setdefault("bodyparts", [])
    if skeleton is not None:
        out["skeleton"] = [list(edge) for edge in skeleton]
    else:
        out.setdefault("skeleton", [])
    if numframes2pick is not None:
        out["numframes2pick"] = int(numframes2pick)

    for key, val in CANONICAL_DLC_CONFIG_DEFAULTS.items():
        if key not in out or out[key] is None:
            out[key] = list(val) if isinstance(val, list) else val
    return out


def _normalize_frame_selection(mode: Optional[str]) -> str:
    """Normalize a frame-selection mode token to canonical form."""
    token = (mode or "uniform").strip().lower().replace("-", "_")
    aliases = {
        "uniform": "uniform",
        "kmean": "kmeans",
        "kmeans": "kmeans",
        "mixed": "mixed",
    }
    if token not in aliases:
        raise ValueError(
            f"Invalid frame selection mode '{mode}'. "
            "Use one of: uniform, kmean, mixed."
        )
    return aliases[token]


def _configured_bodyparts(cfg: dict) -> List[str]:
    """Return canonical bodyparts from configuration."""
    bodyparts = (cfg or {}).get("bodyparts")
    if bodyparts is None:
        bodyparts = ((cfg or {}).get("annotation") or {}).get("bodyparts", [])
    return [str(bp) for bp in (bodyparts or [])]


def _require_configured_bodyparts(cfg: dict) -> List[str]:
    """Return canonical bodyparts or raise ValueError if absent."""
    bodyparts = _configured_bodyparts(cfg)
    if not bodyparts:
        raise ValueError(
            "No bodyparts configured. Add the canonical top-level 'bodyparts' "
            "list to config.yml before running frame extraction."
        )
    return bodyparts


def _configured_skeleton(cfg: dict, bodyparts: Sequence[str]) -> List[List[str]]:
    """Resolve skeleton edge pairs from configuration or sequential bodyparts."""
    raw_skeleton = (cfg or {}).get("skeleton")
    if raw_skeleton is None:
        raw_skeleton = ((cfg or {}).get("annotation") or {}).get("skeleton")
    bp_set = set(bodyparts)
    if isinstance(raw_skeleton, list) and raw_skeleton:
        valid_edges: List[List[str]] = []
        for edge in raw_skeleton:
            if (
                isinstance(edge, (list, tuple))
                and len(edge) == 2
                and str(edge[0]) in bp_set
                and str(edge[1]) in bp_set
            ):
                valid_edges.append([str(edge[0]), str(edge[1])])
        if valid_edges:
            return valid_edges
    if len(bodyparts) >= 2:
        return [[bodyparts[i], bodyparts[i + 1]] for i in range(len(bodyparts) - 1)]
    return []


def _virtual_camera_source_map(cfg: Optional[dict]) -> Dict[str, str]:
    """Extract mapping of virtual camera name to physical source camera name."""
    mapping: Dict[str, str] = {}
    if not cfg:
        return mapping

    # Delegate to core.virtual_cameras when available on merged branches.
    try:
        from behavior_pipeline.core.virtual_cameras import get_virtual_cameras  # type: ignore

        vc_specs = get_virtual_cameras(cfg) or {}
        for name, spec in vc_specs.items():
            src = getattr(spec, "source_camera", None)
            if src:
                mapping[str(name)] = str(src)
    except ImportError:
        pass

    raw_vc = cfg.get("virtual_cameras")
    if isinstance(raw_vc, dict):
        for cam_name, spec in raw_vc.items():
            if isinstance(spec, dict) and spec.get("source_camera"):
                mapping[str(cam_name)] = str(spec["source_camera"])
    elif isinstance(raw_vc, list):
        for item in raw_vc:
            if isinstance(item, dict) and item.get("name") and item.get("source_camera"):
                mapping[str(item["name"])] = str(item["source_camera"])

    # Legacy single-sensor dual-view fallback.
    if "MirrorSideCam" not in mapping:
        mapping["MirrorSideCam"] = "SideCam"

    return mapping


def resolve_camera_video_path(
    trial_dir: Path,
    camera: str,
    cfg: Optional[dict] = None,
) -> Tuple[Optional[Path], bool]:
    """Resolve the video path for *camera* in *trial_dir*, including virtual fallbacks.

    Returns ``(video_path, used_virtual_fallback)``.
    """
    from behavior_pipeline.core.virtual_cameras import resolve_physical_camera_mp4

    cameras = (cfg or {}).get("cameras")
    direct_mp4 = resolve_physical_camera_mp4(trial_dir, camera, cameras)
    if direct_mp4 is not None:
        return direct_mp4, False

    for ext in (".avi", ".mkv", ".mov"):
        alt = trial_dir / f"{camera}{ext}"
        if alt.exists():
            return alt, False

    source_map = _virtual_camera_source_map(cfg)
    source_cam = source_map.get(camera)
    if source_cam and source_cam != camera:
        fallback_mp4 = resolve_physical_camera_mp4(trial_dir, source_cam, cameras)
        if fallback_mp4 is not None:
            return fallback_mp4, True
        for ext in (".avi", ".mkv", ".mov"):
            alt_fb = trial_dir / f"{source_cam}{ext}"
            if alt_fb.exists():
                return alt_fb, True

    return None, False


def _probe_video_metadata(video_path: Path) -> Tuple[int, int, int]:
    """Return ``(frame_count, width, height)`` for *video_path* using OpenCV."""
    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if reported_count <= 0:
            counted = 0
            while cap.grab():
                counted += 1
            reported_count = counted
        return reported_count, width, height
    finally:
        cap.release()


def _select_uniform_from_pool(pool: Sequence[int], count: int) -> List[int]:
    """Select *count* evenly spaced unique frame indices from a sorted *pool*."""
    n_pool = len(pool)
    if count <= 0 or n_pool == 0:
        return []
    if count >= n_pool:
        return sorted(int(idx) for idx in pool)
    if count == 1:
        return [int(pool[n_pool // 2]) if n_pool > 2 else int(pool[0])]

    raw_positions = np.linspace(0, n_pool - 1, num=count)
    chosen_positions: List[int] = []
    used_positions: Set[int] = set()
    for pos_float in raw_positions:
        pos = int(round(float(pos_float)))
        pos = max(0, min(n_pool - 1, pos))
        if pos not in used_positions:
            chosen_positions.append(pos)
            used_positions.add(pos)
            continue
        # Deterministic nearest-neighbor collision resolution in pool index space.
        for offset in range(1, n_pool):
            right = pos + offset
            if right < n_pool and right not in used_positions:
                chosen_positions.append(right)
                used_positions.add(right)
                break
            left = pos - offset
            if left >= 0 and left not in used_positions:
                chosen_positions.append(left)
                used_positions.add(left)
                break

    return sorted(int(pool[p]) for p in chosen_positions)


def _sample_downsampled_frames(
    video_path: Path,
    candidate_indices: Sequence[int],
    downsample_dim: Tuple[int, int] = _DOWNSAMPLE_DIM,
) -> Tuple[List[int], np.ndarray]:
    """Decode *candidate_indices* sequentially and return 64x64 float32 vectors."""
    import cv2  # type: ignore

    ordered_targets = sorted(set(int(i) for i in candidate_indices))
    if not ordered_targets:
        return [], np.empty((0, downsample_dim[0] * downsample_dim[1]), dtype=np.float32)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path}")

    valid_indices: List[int] = []
    vectors: List[np.ndarray] = []
    current_idx = -1
    max_target = ordered_targets[-1]
    target_ptr = 0

    try:
        while current_idx < max_target and target_ptr < len(ordered_targets):
            if not cap.grab():
                break
            current_idx += 1
            if current_idx == ordered_targets[target_ptr]:
                ok, frame = cap.retrieve()
                target_ptr += 1
                if not ok or frame is None:
                    continue
                if frame.ndim == 3:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray = frame
                resized = cv2.resize(gray, downsample_dim, interpolation=cv2.INTER_AREA)
                vectors.append(resized.astype(np.float32).ravel() / 255.0)
                valid_indices.append(current_idx)
    finally:
        cap.release()

    if not vectors:
        return [], np.empty((0, downsample_dim[0] * downsample_dim[1]), dtype=np.float32)

    return valid_indices, np.vstack(vectors)


def _select_kmeans_from_pool(
    video_path: Path,
    pool: Sequence[int],
    count: int,
    *,
    allow_single_cluster: bool = False,
) -> List[int]:
    """Select *count* diverse frame indices from *pool* via KMeans clustering."""
    if not allow_single_cluster and count < 2:
        raise ValueError("K-Means clustering requires at least 2 frames per video.")
    if count <= 0 or not pool:
        return []
    if len(pool) < 2 and not allow_single_cluster:
        raise ValueError(
            f"K-Means clustering requires at least 2 available frames in {video_path} "
            f"(available={len(pool)})."
        )
    if count >= len(pool):
        # Verify frames are readable via sampling before returning all pool indices.
        valid_indices, _ = _sample_downsampled_frames(video_path, pool)
        if not allow_single_cluster and len(valid_indices) < 2:
            raise ValueError(
                f"Video {video_path} yielded fewer than 2 readable candidate frames."
            )
        return sorted(valid_indices[:count])

    max_candidates = max(_DEFAULT_MAX_KMEANS_CANDIDATES, count * 10)
    if len(pool) > max_candidates:
        candidate_indices = _select_uniform_from_pool(pool, max_candidates)
    else:
        candidate_indices = list(pool)

    valid_indices, vectors = _sample_downsampled_frames(video_path, candidate_indices)
    if not allow_single_cluster and len(valid_indices) < 2:
        raise ValueError(
            f"Video {video_path} yielded fewer than 2 readable candidate frames."
        )
    if not valid_indices:
        raise ValueError(f"No readable frames decoded from video: {video_path}")
    if count >= len(valid_indices):
        return sorted(valid_indices)

    from sklearn.cluster import KMeans

    n_clusters = min(count, len(valid_indices))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(vectors)

    chosen_positions: Set[int] = set()
    selected_indices: List[int] = []
    labels = kmeans.labels_

    for cluster_id in range(n_clusters):
        center = kmeans.cluster_centers_[cluster_id]
        dists = np.linalg.norm(vectors - center, axis=1)

        cluster_member_idxs = [
            idx for idx in np.argsort(dists)
            if labels[idx] == cluster_id and int(idx) not in chosen_positions
        ]
        if cluster_member_idxs:
            best_pos = int(cluster_member_idxs[0])
        else:
            fallback_idxs = [
                int(idx) for idx in np.argsort(dists)
                if int(idx) not in chosen_positions
            ]
            if not fallback_idxs:
                break
            best_pos = fallback_idxs[0]

        chosen_positions.add(best_pos)
        selected_indices.append(valid_indices[best_pos])

    return sorted(selected_indices)


def select_frame_indices(
    video_path: Path,
    count: int,
    mode: str = "uniform",
    exclude_indices: set[int] | None = None,
    max_frames: int | None = None,
) -> list[int]:
    """Select *count* non-overlapping frame indices from *video_path*.

    Parameters
    ----------
    video_path:
        Path to the source video file.
    count:
        Number of frame indices to select.
    mode:
        One of ``"uniform"``, ``"kmean"`` / ``"kmeans"``, or ``"mixed"``.
    exclude_indices:
        Optional set of zero-based frame indices to exclude from selection
        (used when appending additional frames to an existing session).

    Returns
    -------
    list[int]
        Sorted list of unique zero-based frame indices.
    """
    selection = _normalize_frame_selection(mode)
    if count < 0:
        raise ValueError(f"Frame count must be non-negative; got {count}.")
    if selection == "kmeans" and count < 2:
        raise ValueError("K-Means clustering requires at least 2 frames per video.")
    if count == 0:
        return []

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    total_frames, _, _ = _probe_video_metadata(video_path)
    if max_frames is not None and max_frames > 0:
        total_frames = min(total_frames, int(max_frames))
    if total_frames <= 0:
        raise ValueError(f"Video contains zero frames: {video_path}")

    excluded: Set[int] = {int(idx) for idx in (exclude_indices or set())}
    available = [idx for idx in range(total_frames) if idx not in excluded]
    if not available:
        raise ValueError(
            f"No unselected frames remain in {video_path} "
            f"(total={total_frames}, excluded={len(excluded)})."
        )

    if selection == "uniform":
        if not excluded and count > 1 and count < len(available):
            return _select_uniform_from_pool(available, count)
        if excluded and count < len(available):
            # Stratified bin midpoints avoid clustering next to previously
            # extracted boundary frames (such as index 0 and total_frames - 1).
            step = len(available) / float(count)
            picked: List[int] = []
            used: Set[int] = set()
            for b in range(count):
                mid = min(len(available) - 1, int((b + 0.5) * step))
                cand = available[mid]
                if cand not in used:
                    picked.append(cand)
                    used.add(cand)
            if len(picked) == count:
                return sorted(picked)
        return _select_uniform_from_pool(available, count)

    if selection == "kmeans":
        return _select_kmeans_from_pool(
            video_path,
            available,
            count,
            allow_single_cluster=False,
        )

    # Mixed mode: count // 2 uniform + (count - count // 2) kmeans non-overlapping.
    uniform_count = count // 2
    kmeans_count = count - uniform_count

    uniform_selected: List[int] = []
    if uniform_count > 0:
        uniform_selected = select_frame_indices(
            video_path=video_path,
            count=uniform_count,
            mode="uniform",
            exclude_indices=excluded,
        )

    remaining_pool = [
        idx for idx in available if idx not in set(uniform_selected)
    ]
    kmeans_selected: List[int] = []
    if kmeans_count > 0 and remaining_pool:
        kmeans_selected = _select_kmeans_from_pool(
            video_path,
            remaining_pool,
            kmeans_count,
            allow_single_cluster=(kmeans_count == 1),
        )

    return sorted(set(uniform_selected) | set(kmeans_selected))


def _extract_frames_to_dir(
    video_path: Path,
    frame_indices: Sequence[int],
    output_dir: Path,
    *,
    force: bool = False,
    frame_name_map: Optional[Dict[int, str]] = None,
    pad_width: int = 5,
) -> List[str]:
    """Decode *frame_indices* from *video_path* and write ``img{idx:05d}.png`` files."""
    import cv2  # type: ignore

    output_dir.mkdir(parents=True, exist_ok=True)
    unique_sorted = sorted(set(int(i) for i in frame_indices))
    if not unique_sorted:
        return []

    width = max(1, int(pad_width or 5))
    to_write: List[Tuple[int, Path]] = []
    written_names: List[str] = []
    for idx in unique_sorted:
        fname = (frame_name_map or {}).get(idx) or f"img{idx:0{width}d}.png"
        dest = output_dir / fname
        if dest.exists() and not force:
            written_names.append(fname)
        else:
            to_write.append((idx, dest))

    if not to_write:
        return sorted(written_names)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path}")

    try:
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if reported_count > 0:
            out_of_bounds = [idx for idx, _ in to_write if idx < 0 or idx >= reported_count]
            if out_of_bounds:
                raise RuntimeError(
                    f"Video {video_path} has {reported_count} frames, "
                    f"but extraction requested out-of-range frame index {max(out_of_bounds)}."
                )

        current_idx = -1
        target_map = dict(to_write)
        max_target = to_write[-1][0]

        while current_idx < max_target:
            if not cap.grab():
                break
            current_idx += 1
            if current_idx in target_map:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    raise RuntimeError(
                        f"Failed to decode frame {current_idx} from {video_path}."
                    )
                dest = target_map[current_idx]
                if not cv2.imwrite(str(dest), frame):
                    raise OSError(f"Failed to write extracted PNG image: {dest}")
                written_names.append(dest.name)
    finally:
        cap.release()

    missing = [dest.name for _, dest in to_write if not dest.exists()]
    if missing:
        raise RuntimeError(
            f"Could not extract {len(missing)} requested frame(s) from {video_path}: "
            f"{missing[:5]}"
        )

    return sorted(set(written_names))


def _create_or_fallback_video_link(
    dlc_source_videos: Path,
    unique_name: str,
    source_video: Path,
) -> str:
    """Create symlink in *dlc_source_videos*, falling back to resolved path string."""
    dlc_source_videos.mkdir(parents=True, exist_ok=True)
    symlink_path = dlc_source_videos / unique_name
    resolved_src = source_video.resolve()
    try:
        if symlink_path.exists() or symlink_path.is_symlink():
            symlink_path.unlink()
        symlink_path.symlink_to(resolved_src)
        return str(symlink_path)
    except OSError as exc:
        logger.debug(
            "Symlink creation unavailable for %s (%s); using direct file path.",
            symlink_path,
            exc,
        )
        return str(resolved_src)


def _find_camera_dlc_config(projects_root: Path, camera: str) -> Optional[Path]:
    """Locate an existing DLC ``config.yaml`` for *camera* without prefix collisions."""
    if not projects_root.exists():
        return None
    cam_lower = camera.lower()
    valid_prefixes = (f"{cam_lower}_dlc", f"{cam_lower}-")
    candidates = sorted(projects_root.glob(f"{camera}*/config.yaml"))
    for candidate in candidates:
        name_lower = candidate.parent.name.lower()
        if name_lower == cam_lower or name_lower.startswith(valid_prefixes):
            return candidate
    return None


def _clean_broken_project_dirs(projects_root: Path, camera: str) -> None:
    """Remove incomplete DLC project folders for *camera* missing ``config.yaml``."""
    if not projects_root.exists():
        return
    cam_lower = camera.lower()
    valid_prefixes = (f"{cam_lower}_dlc", f"{cam_lower}-")
    for directory in sorted(projects_root.glob(f"{camera}*")):
        if not directory.is_dir():
            continue
        name_lower = directory.name.lower()
        if not (name_lower == cam_lower or name_lower.startswith(valid_prefixes)):
            continue
        if not (directory / "config.yaml").exists():
            logger.warning(
                "Removing incomplete project directory (missing config.yaml): %s",
                directory,
            )
            shutil.rmtree(directory)


def _disambiguated_trial_labels(
    trial_dirs: Sequence[Path],
    analysis_root: Optional[Path] = None,
) -> Dict[Path, str]:
    """Return unique folder-safe labels for *trial_dirs*, preserving leaf names unless duplicate."""
    from behavior_pipeline.core.utils import _relative_path_slug

    resolved_root = analysis_root.resolve() if analysis_root is not None else None
    counts: Dict[str, int] = {}
    for td in trial_dirs:
        counts[td.name] = counts.get(td.name, 0) + 1

    labels: Dict[Path, str] = {}
    used: Set[str] = set()
    for td in trial_dirs:
        resolved_td = td.resolve()
        if counts.get(td.name, 0) <= 1 and td.name not in used:
            label = td.name
        else:
            slug = ""
            if resolved_root is not None:
                try:
                    slug = _relative_path_slug(resolved_td, resolved_root)
                except ValueError:
                    slug = ""
            if not slug or slug in used:
                digest = hashlib.sha1(str(resolved_td).encode("utf-8")).hexdigest()[:8]
                slug = f"{slug or td.name}_{digest}"
            label = slug
        used.add(label)
        labels[td] = label
        labels[resolved_td] = label
    return labels


def _write_trial_record(
    frame_dir: Path,
    trial_dir: Path,
    analysis_root: Optional[Path],
    camera: str,
) -> None:
    """Persist ``trial.json`` inside *frame_dir* for unambiguous multi-date trial provenance."""
    frame_dir.mkdir(parents=True, exist_ok=True)
    resolved_td = trial_dir.resolve()
    trial_ref = str(resolved_td)
    if analysis_root is not None:
        try:
            trial_ref = resolved_td.relative_to(analysis_root.resolve()).as_posix()
        except ValueError:
            trial_ref = str(resolved_td)
    payload = {
        "trial": trial_ref,
        "source_trial_dir": str(resolved_td),
        "camera": str(camera),
    }
    (frame_dir / "trial.json").write_text(json.dumps(payload), encoding="utf-8")


def _read_trial_record(
    frame_dir: Optional[Path],
    all_trial_dirs: Sequence[Path],
    analysis_root: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve ``trial.json`` in *frame_dir* against *all_trial_dirs* when present."""
    if frame_dir is None:
        return None
    record_file = frame_dir / "trial.json"
    if not record_file.is_file():
        return None
    try:
        payload = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    raw_trial = payload.get("trial") or payload.get("trial_dir")
    if not raw_trial:
        return None
    candidate = Path(str(raw_trial))
    if not candidate.is_absolute() and analysis_root is not None:
        candidate = analysis_root / candidate
    try:
        resolved_cand = candidate.resolve()
    except OSError:
        return None
    for td in all_trial_dirs:
        if td.resolve() == resolved_cand:
            return td
    if not Path(str(raw_trial)).is_absolute():
        rel_norm = Path(str(raw_trial)).as_posix().strip("/")
        for td in all_trial_dirs:
            if td.as_posix().endswith(f"/{rel_norm}") or td.name == rel_norm:
                return td
    return None


def _frame_indices_from_csv_files(frame_dir: Path) -> Set[int]:
    """Return integer frame indices with at least one finite coordinate in CollectedData files."""
    import pandas as pd

    indices: Set[int] = set()
    for csv_path in sorted(frame_dir.glob("CollectedData_*.csv")):
        try:
            df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
            cols = list(df.columns)
            if len(cols) >= 2 and all(
                all(str(lv).startswith("Unnamed:") for lv in col)
                for col in cols[:2]
            ):
                df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=[0, 1, 2])
        except Exception as exc:
            logger.warning("Could not parse %s while scanning frame indices: %s", csv_path, exc)
            continue

        if df.empty:
            continue
        labeled_df = df.loc[df.apply(pd.to_numeric, errors="coerce").notna().any(axis=1)]
        for row_idx in labeled_df.index:
            leaf = row_idx[-1] if isinstance(row_idx, tuple) else Path(str(row_idx)).name
            match = _FRAME_RE.match(Path(str(leaf)).name)
            if match:
                indices.add(int(match.group(1)))

    for h5_path in sorted(frame_dir.glob("CollectedData_*.h5")):
        try:
            df_h5 = pd.read_hdf(h5_path)
        except Exception:
            continue
        if df_h5.empty:
            continue
        labeled_h5 = df_h5.loc[df_h5.apply(pd.to_numeric, errors="coerce").notna().any(axis=1)]
        for row_idx in labeled_h5.index:
            leaf = row_idx[-1] if isinstance(row_idx, tuple) else Path(str(row_idx)).name
            match = _FRAME_RE.match(Path(str(leaf)).name)
            if match:
                indices.add(int(match.group(1)))
    return indices


def _frame_name_map_in_dir(frame_dir: Path) -> Tuple[Dict[int, str], int]:
    """Return ``(index_to_filename_map, pad_width)`` observed in *frame_dir*."""
    import pandas as pd

    name_map: Dict[int, str] = {}
    widths: List[int] = []
    if not frame_dir.is_dir():
        return name_map, 5

    def _record_leaf(leaf_name: str, *, prefer: bool = False) -> None:
        base = Path(str(leaf_name)).name
        match = _FRAME_RE.match(base)
        if not match:
            return
        digits = match.group(1)
        idx = int(digits)
        widths.append(len(digits))
        ext = Path(base).suffix.lower()
        canonical_png = f"img{digits}.png" if ext != ".png" else base
        if prefer or idx not in name_map:
            name_map[idx] = canonical_png

    for csv_path in sorted(frame_dir.glob("CollectedData_*.csv")):
        try:
            df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
            cols = list(df.columns)
            if len(cols) >= 2 and all(
                all(str(lv).startswith("Unnamed:") for lv in col)
                for col in cols[:2]
            ):
                df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=[0, 1, 2])
        except Exception:
            continue
        if df.empty:
            continue
        labeled_df = df.loc[df.apply(pd.to_numeric, errors="coerce").notna().any(axis=1)]
        for row_idx in labeled_df.index:
            leaf = row_idx[-1] if isinstance(row_idx, tuple) else Path(str(row_idx)).name
            _record_leaf(str(leaf), prefer=False)

    for h5_path in sorted(frame_dir.glob("CollectedData_*.h5")):
        try:
            df_h5 = pd.read_hdf(h5_path)
        except Exception:
            continue
        if df_h5.empty:
            continue
        labeled_h5 = df_h5.loc[df_h5.apply(pd.to_numeric, errors="coerce").notna().any(axis=1)]
        for row_idx in labeled_h5.index:
            leaf = row_idx[-1] if isinstance(row_idx, tuple) else Path(str(row_idx)).name
            _record_leaf(str(leaf), prefer=False)

    for entry in sorted(frame_dir.iterdir()):
        if entry.is_file():
            _record_leaf(entry.name, prefer=True)

    pad_width = max(set(widths), key=widths.count) if widths else 5
    return name_map, pad_width


def _frame_indices_in_dir(frame_dir: Path) -> Set[int]:
    """Return union of frame indices from image files and CollectedData CSVs in *frame_dir*."""
    indices: Set[int] = set()
    if not frame_dir.is_dir():
        return indices
    for entry in frame_dir.iterdir():
        if entry.is_file():
            match = _FRAME_RE.match(entry.name)
            if match:
                indices.add(int(match.group(1)))
    indices |= _frame_indices_from_csv_files(frame_dir)
    return indices



def scaffold_and_extract_reference(
    analysis_root: Path,
    projects_root: Path,
    cfg: dict,
    frame_selection: str | None = None,
    num_frames: int | None = None,
    add_frames: int = 0,
    force: bool = False,
) -> dict:
    """Scaffold a DLC-compatible reference camera project and extract frames natively.

    Parameters
    ----------
    analysis_root:
        Root directory containing trial subdirectories with camera MP4 files.
    projects_root:
        Directory where ``<ref_cam>_DLC-<scorer>-<date>`` and ``dlc_source_videos``
        are stored.
    cfg:
        Parsed pipeline configuration dictionary.
    frame_selection:
        Sampling mode (``"uniform"``, ``"kmean"``, or ``"mixed"``). Defaults to
        ``cfg["annotation"]["frame_selection"]`` or ``"uniform"``.
    num_frames:
        Total target frames across all selected trials. Defaults to
        ``cfg["annotation"]["num_frames"]`` or ``250``.
    add_frames:
        When positive, appends this many newly sampled non-overlapping frames per
        trial without overwriting existing extracted frames.
    force:
        When True (and ``add_frames == 0``), refreshes unlabeled extracted frames.

    Returns
    -------
    dict
        Summary dictionary describing the scaffolded project and extracted frames.
    """
    cfg = cfg or {}
    analysis_root = robust_resolve(str(analysis_root)) if not isinstance(analysis_root, Path) else analysis_root.resolve()
    projects_root = robust_resolve(str(projects_root)) if not isinstance(projects_root, Path) else projects_root.resolve()

    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
    if not trial_dirs:
        raise FileNotFoundError(
            f"[dlc-setup] No trials found under analysis_root: {analysis_root}. "
            "Run ingest first, or verify paths.analysis_root / paths.active_analysis_root "
            "in config.yml points to the correct directory."
        )

    bodyparts = _require_configured_bodyparts(cfg)
    skeleton = _configured_skeleton(cfg, bodyparts)

    cameras = list(cfg.get("cameras") or [])
    ref_cam = str(cfg.get("reference_camera") or (cameras[0] if cameras else "SideCam"))
    ann_cfg = cfg.get("annotation") or {}
    scorer = str(ann_cfg.get("scorer") or cfg.get("scorer") or "scorer")

    projects_root.mkdir(parents=True, exist_ok=True)
    dlc_source_videos = projects_root / "dlc_source_videos"
    dlc_source_videos.mkdir(parents=True, exist_ok=True)

    all_trial_dirs = get_trial_dirs(analysis_root)
    trial_labels = _disambiguated_trial_labels(all_trial_dirs or trial_dirs, analysis_root)

    trial_records: List[Tuple[Path, Path, str, str]] = []
    for tdir in trial_dirs:
        vpath, _ = resolve_camera_video_path(tdir, ref_cam, cfg)
        if vpath is not None and vpath.exists():
            tlabel = trial_labels.get(tdir) or trial_labels.get(tdir.resolve()) or tdir.name
            unique_name = f"{tlabel}_{ref_cam}.mp4"
            video_entry = _create_or_fallback_video_link(dlc_source_videos, unique_name, vpath)
            trial_records.append((tdir, vpath, video_entry, f"{tlabel}_{ref_cam}"))

    if not trial_records:
        raise FileNotFoundError(
            f"No videos found for camera {ref_cam} across {len(trial_dirs)} trial(s)."
        )

    _clean_broken_project_dirs(projects_root, ref_cam)

    effective_mode = frame_selection if frame_selection is not None else ann_cfg.get("frame_selection", "uniform")
    selection = _normalize_frame_selection(effective_mode)

    requested_total = int(num_frames if num_frames is not None else ann_cfg.get("num_frames", 250))
    n_videos = len(trial_records)
    frames_per_video = max(1, requested_total // n_videos)
    frames_to_pick = int(add_frames) if add_frames > 0 else frames_per_video

    if frames_to_pick < 2 and selection == "kmeans":
        raise ValueError(
            "[dlc-setup] K-Means clustering requires at least 2 frames per video."
        )

    video_sets: Dict[str, Dict[str, str]] = {}
    for _tdir, vpath, video_entry, _folder_name in trial_records:
        try:
            _, w, h = _probe_video_metadata(vpath)
            crop_str = f"0, {w}, 0, {h}" if w > 0 and h > 0 else "0, 1, 0, 1"
        except Exception:
            crop_str = "0, 1, 0, 1"
        video_sets[video_entry] = {"crop": crop_str}

    existing_cfg_path = _find_camera_dlc_config(projects_root, ref_cam)
    date_str = datetime.now().strftime("%Y-%m-%d")

    if existing_cfg_path is not None:
        project_dir = existing_cfg_path.parent
        config_path = existing_cfg_path
        with config_path.open("r", encoding="utf-8") as fh:
            dlc_cfg = yaml.safe_load(fh) or {}
        scorer = str(dlc_cfg.get("scorer") or scorer)
        date_str = str(dlc_cfg.get("date") or date_str)
        merged_video_sets = dict(dlc_cfg.get("video_sets") or {})
        merged_video_sets.update(video_sets)
        dlc_cfg = ensure_canonical_dlc_config(
            dlc_cfg,
            task=f"{ref_cam}_DLC",
            scorer=scorer,
            date_str=date_str,
            project_dir=project_dir,
            video_sets=merged_video_sets,
            bodyparts=bodyparts,
            skeleton=skeleton,
            numframes2pick=int(frames_per_video),
        )
    else:
        project_dir = projects_root / f"{ref_cam}_DLC-{scorer}-{date_str}"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "labeled-data").mkdir(parents=True, exist_ok=True)
        (project_dir / "videos").mkdir(parents=True, exist_ok=True)
        config_path = project_dir / "config.yaml"
        dlc_cfg = ensure_canonical_dlc_config(
            None,
            task=f"{ref_cam}_DLC",
            scorer=scorer,
            date_str=date_str,
            project_dir=project_dir,
            video_sets=video_sets,
            bodyparts=bodyparts,
            skeleton=skeleton,
            numframes2pick=int(frames_per_video),
        )

    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)

    extracted_by_trial: Dict[str, List[str]] = {}
    total_extracted = 0

    for tdir, vpath, _video_entry, folder_name in trial_records:
        frame_dir = project_dir / "labeled-data" / folder_name
        frame_dir.mkdir(parents=True, exist_ok=True)
        _write_trial_record(frame_dir, tdir, analysis_root, ref_cam)

        cam_frame_counts: List[int] = []
        for check_cam in (cameras or [ref_cam]):
            cam_vpath, _ = resolve_camera_video_path(tdir, str(check_cam), cfg)
            if cam_vpath is not None and cam_vpath.is_file():
                try:
                    c_frames, _, _ = _probe_video_metadata(cam_vpath)
                    if c_frames > 0:
                        cam_frame_counts.append(int(c_frames))
                except Exception:
                    pass
        common_frame_ceiling = min(cam_frame_counts) if cam_frame_counts else None

        existing_png_indices = {
            int(m.group(1))
            for p in frame_dir.glob("img*.png")
            if p.is_file() and (m := _FRAME_RE.match(p.name))
        }
        labeled_csv_indices = _frame_indices_from_csv_files(frame_dir)
        all_existing_indices = existing_png_indices | labeled_csv_indices

        if add_frames > 0:
            selected_indices = select_frame_indices(
                video_path=vpath,
                count=int(add_frames),
                mode=selection,
                exclude_indices=all_existing_indices,
                max_frames=common_frame_ceiling,
            )
            newly_written = _extract_frames_to_dir(
                vpath,
                selected_indices,
                frame_dir,
                force=False,
            )
            total_extracted += len(newly_written)
        elif force or not existing_png_indices:
            if force and existing_png_indices:
                # Preserve any frames referenced by saved labels; remove unlabeled PNGs.
                for png_path in list(frame_dir.glob("img*.png")):
                    match = _FRAME_RE.match(png_path.name)
                    if match and int(match.group(1)) not in labeled_csv_indices:
                        png_path.unlink()

            remaining_needed = max(0, frames_per_video - len(labeled_csv_indices))
            if remaining_needed > 0:
                if selection == "kmeans" and remaining_needed == 1:
                    selected_indices = select_frame_indices(
                        video_path=vpath,
                        count=1,
                        mode="uniform",
                        exclude_indices=labeled_csv_indices,
                        max_frames=common_frame_ceiling,
                    )
                else:
                    selected_indices = select_frame_indices(
                        video_path=vpath,
                        count=remaining_needed,
                        mode=selection,
                        exclude_indices=labeled_csv_indices,
                        max_frames=common_frame_ceiling,
                    )
            else:
                selected_indices = []

            indices_to_materialize = sorted(set(selected_indices) | labeled_csv_indices)
            written = _extract_frames_to_dir(
                vpath,
                indices_to_materialize,
                frame_dir,
                force=force,
            )
            total_extracted += len(selected_indices)
        else:
            logger.info(
                "[native-extractor] Trial folder '%s' already has %d frame(s); skipping.",
                folder_name,
                len(existing_png_indices),
            )

        extracted_by_trial[folder_name] = sorted(
            p.name for p in frame_dir.glob("img*.png") if p.is_file()
        )

    return {
        "reference_camera": ref_cam,
        "project_dir": str(project_dir),
        "config_path": str(config_path),
        "scorer": scorer,
        "date": date_str,
        "frame_selection": selection,
        "frames_per_video": frames_per_video,
        "trials_processed": len(trial_records),
        "extracted_by_trial": extracted_by_trial,
        "total_extracted": total_extracted,
    }


def _match_ref_folder_to_trial(
    ref_folder_name: str,
    ref_cam: str,
    all_trial_dirs: Sequence[Path],
    ref_dlc_cfg: dict,
    *,
    strict: bool = False,
    ref_folder_dir: Optional[Path] = None,
    analysis_root: Optional[Path] = None,
) -> Tuple[Path, bool]:
    """Map a reference ``labeled-data/<folder>`` directory to its source trial directory.

    Returns ``(trial_dir, is_outlier)``.
    """
    is_outlier = ref_folder_name.lower().startswith("outliers")

    # 0. Explicit trial.json provenance record inside the labeled-data folder.
    recorded = _read_trial_record(ref_folder_dir, all_trial_dirs, analysis_root)
    if recorded is not None:
        return recorded, is_outlier

    # 1. Exact stem match against video_sets entries in reference config.yaml.
    video_set_keys = list((ref_dlc_cfg.get("video_sets") or {}).keys())
    stems_seen: Dict[str, int] = {}
    for vid_str in video_set_keys:
        vid_path = robust_resolve(str(vid_str))
        stem = Path(str(vid_str)).stem
        count = stems_seen.get(stem, 0)
        collision_stem = stem if count == 0 else f"{stem}{count}"
        stems_seen[stem] = count + 1
        if ref_folder_name in (stem, collision_stem):
            resolved_parent = vid_path.parent
            for td in all_trial_dirs:
                if td.resolve() == resolved_parent:
                    return td, is_outlier
            # If symlink pointed to dlc_source_videos/<trial>_<cam>.mp4 and target moved,
            # fall through to trial-name matching below.

    # 2. Strip trailing _<ref_cam> and match against disambiguated labels or trial directory names.
    stripped = ref_folder_name
    suffix = f"_{ref_cam}"
    if stripped.endswith(suffix):
        stripped = stripped[: -len(suffix)]

    if analysis_root is not None:
        trial_labels = _disambiguated_trial_labels(all_trial_dirs, analysis_root)
        by_label = [td for td in all_trial_dirs if trial_labels.get(td) == stripped]
        if len(by_label) == 1:
            return by_label[0], is_outlier

        if is_outlier:
            from behavior_pipeline.core.utils import _relative_path_slug

            slug_matches: List[Tuple[int, Path]] = []
            for td in all_trial_dirs:
                try:
                    slug = _relative_path_slug(td.resolve(), analysis_root.resolve())
                except ValueError:
                    continue
                prefix = f"outliers_{slug}_"
                if slug and (ref_folder_name.startswith(prefix) or ref_folder_name == f"outliers_{slug}"):
                    slug_matches.append((len(slug), td))
            if slug_matches:
                slug_matches.sort(key=lambda item: item[0], reverse=True)
                top_len = slug_matches[0][0]
                best = [td for slen, td in slug_matches if slen == top_len]
                if len(best) == 1 or not strict:
                    return best[0], True

    named = [td for td in all_trial_dirs if td.name == stripped]
    if len(named) == 1 or (named and not strict):
        return named[0], is_outlier
    if strict:
        raise RuntimeError(f"Cannot identify a unique source trial for DLC labels in {ref_folder_name!r}.")

    # 3. Substring match (longest trial name first to prevent prefix ambiguity).
    for td in sorted(all_trial_dirs, key=lambda p: len(p.name), reverse=True):
        if td.name and td.name in stripped:
            return td, is_outlier

    # 4. Single-trial dataset or outlier batch deposited without trial prefix.
    if len(all_trial_dirs) == 1:
        return all_trial_dirs[0], is_outlier

    if is_outlier and all_trial_dirs:
        return all_trial_dirs[0], True

    if video_set_keys:
        fallback_parent = robust_resolve(str(video_set_keys[0])).parent
        for td in all_trial_dirs:
            if td.resolve() == fallback_parent:
                return td, is_outlier

    raise RuntimeError(
        f"Could not map reference labeled-data folder '{ref_folder_name}' "
        f"to any discovered trial directory under analysis_root."
    )


def _secondary_target_folder_name(
    ref_folder_name: str,
    trial_dir: Path,
    ref_cam: str,
    sec_cam: str,
    is_outlier: bool,
    trial_label: Optional[str] = None,
) -> str:
    """Return destination folder name under ``labeled-data/`` for *sec_cam*."""
    if is_outlier:
        ref_suffix = f"_{ref_cam}"
        if ref_folder_name.endswith(ref_suffix):
            return f"{ref_folder_name[: -len(ref_suffix)]}_{sec_cam}"
        return ref_folder_name
    base_label = trial_label or trial_dir.name
    return f"{base_label}_{sec_cam}"


def scaffold_and_extract_secondary(
    analysis_root: Path,
    projects_root: Path,
    cfg: dict,
    force: bool = False,
) -> dict:
    """Scaffold secondary camera projects and extract synchronized frame indices.

    Reads all extracted frame indices (from both ``imgXXXXX.png`` files and any
    ``CollectedData_*.csv`` rows) across all folders in the reference camera's
    ``labeled-data/`` directory (including ``outliers_*`` folders) and extracts
    the exact synchronized frame indices for every secondary camera in parallel
    via ``ThreadPoolExecutor``.
    """
    cfg = cfg or {}
    analysis_root = robust_resolve(str(analysis_root)) if not isinstance(analysis_root, Path) else analysis_root.resolve()
    projects_root = robust_resolve(str(projects_root)) if not isinstance(projects_root, Path) else projects_root.resolve()

    cameras = list(cfg.get("cameras") or [])
    if not cameras:
        raise ValueError("No cameras configured in cfg['cameras'].")

    ref_cam = str(cfg.get("reference_camera") or cameras[0])
    if ref_cam not in cameras:
        raise ValueError(
            f"reference_camera '{ref_cam}' is not listed in cameras: {cameras}"
        )

    secondary_cameras = [str(cam) for cam in cameras if str(cam) != ref_cam]
    if not secondary_cameras:
        return {
            "reference_camera": ref_cam,
            "secondary_cameras": [],
            "projects": {},
            "total_extracted": 0,
        }

    ref_dlc_config = _find_camera_dlc_config(projects_root, ref_cam)
    if ref_dlc_config is None:
        raise FileNotFoundError(
            f"No DLC project config.yaml found for reference camera '{ref_cam}' "
            f"under: {projects_root}. Run scaffold_and_extract_reference first."
        )

    with ref_dlc_config.open("r", encoding="utf-8") as fh:
        ref_dlc_cfg = yaml.safe_load(fh) or {}

    bodyparts = _configured_bodyparts(cfg) or list(ref_dlc_cfg.get("bodyparts") or [])
    if not bodyparts:
        raise ValueError(
            f"No bodyparts found in config or reference DLC config: {ref_dlc_config}"
        )
    skeleton = _configured_skeleton(cfg, bodyparts)
    if not skeleton and ref_dlc_cfg.get("skeleton"):
        skeleton = list(ref_dlc_cfg["skeleton"])

    ann_cfg = cfg.get("annotation") or {}
    scorer = str(ann_cfg.get("scorer") or cfg.get("scorer") or ref_dlc_cfg.get("scorer") or "scorer")
    date_str = str(ref_dlc_cfg.get("date") or datetime.now().strftime("%Y-%m-%d"))
    numframes2pick = int(ref_dlc_cfg.get("numframes2pick") or ann_cfg.get("num_frames", 250))

    ref_labeled_root = ref_dlc_config.parent / "labeled-data"
    if not ref_labeled_root.is_dir():
        raise FileNotFoundError(
            f"Reference labeled-data directory does not exist: {ref_labeled_root}"
        )

    eligible_trials = set(get_configured_trial_dirs(analysis_root, cfg, strict=False))
    if not eligible_trials:
        raise FileNotFoundError(
            f"[build-secondary] No trial directories found under {analysis_root}."
        )

    all_trial_dirs = get_trial_dirs(analysis_root)
    trial_labels = _disambiguated_trial_labels(all_trial_dirs, analysis_root)

    # Collect (ref_dir, trial_dir, is_outlier, sorted_frame_indices, name_map, pad_width) across all ref subfolders.
    ref_batches: List[Tuple[Path, Path, bool, List[int], Dict[int, str], int]] = []
    for sub in sorted(ref_labeled_root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        indices = sorted(_frame_indices_in_dir(sub))
        if not indices:
            continue
        ref_name_map, ref_pad_width = _frame_name_map_in_dir(sub)
        matched_trial, is_outlier = _match_ref_folder_to_trial(
            sub.name,
            ref_cam,
            all_trial_dirs,
            ref_dlc_cfg,
            ref_folder_dir=sub,
            analysis_root=analysis_root,
        )
        if matched_trial not in eligible_trials:
            continue
        # Also include any indices already present or labeled in secondary camera folders for this trial.
        tlabel_for_union = trial_labels.get(matched_trial) or trial_labels.get(matched_trial.resolve()) or matched_trial.name
        union_indices_set: Set[int] = set(indices)
        for sec_cam in secondary_cameras:
            existing_sec_cfg = _find_camera_dlc_config(projects_root, sec_cam)
            if existing_sec_cfg is None:
                continue
            target_sec_name = _secondary_target_folder_name(
                sub.name,
                matched_trial,
                ref_cam,
                sec_cam,
                is_outlier,
                trial_label=tlabel_for_union,
            )
            sec_sub = existing_sec_cfg.parent / "labeled-data" / target_sec_name
            if sec_sub.is_dir():
                sec_idxs = _frame_indices_in_dir(sec_sub)
                if sec_idxs:
                    sec_nmap, _ = _frame_name_map_in_dir(sec_sub)
                    for s_idx in sec_idxs:
                        if s_idx not in ref_name_map and s_idx in sec_nmap:
                            ref_name_map[s_idx] = sec_nmap[s_idx]
                    union_indices_set |= sec_idxs
        indices = sorted(union_indices_set)

        # Ensure any CSV-only or secondary-only frames are also restored as PNGs in reference camera if video exists.
        ref_video, _ = resolve_camera_video_path(matched_trial, ref_cam, cfg)
        if ref_video is not None and ref_video.exists():
            try:
                ref_total, _, _ = _probe_video_metadata(ref_video)
            except Exception:
                ref_total = 0
            valid_ref_indices = [i for i in indices if ref_total <= 0 or 0 <= i < ref_total]
            if valid_ref_indices:
                _extract_frames_to_dir(
                    ref_video,
                    valid_ref_indices,
                    sub,
                    force=False,
                    frame_name_map=ref_name_map,
                    pad_width=ref_pad_width,
                )
        ref_batches.append((sub, matched_trial, is_outlier, indices, ref_name_map, ref_pad_width))

    if not ref_batches:
        raise FileNotFoundError(
            f"No extracted frame images or CollectedData files found under {ref_labeled_root}."
        )

    dlc_source_videos = projects_root / "dlc_source_videos"
    dlc_source_videos.mkdir(parents=True, exist_ok=True)

    # Prepare secondary projects and extraction tasks.
    extraction_jobs: List[Tuple[str, Path, Path, List[int], Dict[int, str], int]] = []
    projects_info: Dict[str, dict] = {}

    for sec_cam in secondary_cameras:
        _clean_broken_project_dirs(projects_root, sec_cam)

        video_sets: Dict[str, Dict[str, str]] = {}
        cam_jobs: List[Tuple[str, Path, str, List[int], Path, Dict[int, str], int]] = []

        for ref_sub, trial_dir, is_outlier, indices, ref_name_map, ref_pad_width in ref_batches:
            sec_video, _ = resolve_camera_video_path(trial_dir, sec_cam, cfg)
            if sec_video is None or not sec_video.exists():
                logger.warning(
                    "[native-extractor] Video not found for secondary camera '%s' in trial '%s'.",
                    sec_cam,
                    trial_dir,
                )
                continue

            tlabel = trial_labels.get(trial_dir) or trial_labels.get(trial_dir.resolve()) or trial_dir.name
            unique_name = f"{tlabel}_{sec_cam}.mp4"
            video_entry = _create_or_fallback_video_link(
                dlc_source_videos,
                unique_name,
                sec_video,
            )
            try:
                sec_total_frames, w, h = _probe_video_metadata(sec_video)
                crop_str = f"0, {w}, 0, {h}" if w > 0 and h > 0 else "0, 1, 0, 1"
            except Exception:
                sec_total_frames, crop_str = 0, "0, 1, 0, 1"
            if video_entry not in video_sets:
                video_sets[video_entry] = {"crop": crop_str}

            sec_indices = list(indices)
            if sec_total_frames > 0:
                valid_sec = [idx for idx in sec_indices if 0 <= idx < sec_total_frames]
                if len(valid_sec) < len(sec_indices):
                    dropped_sec = sorted(set(sec_indices) - set(valid_sec))
                    logger.warning(
                        "[native-extractor] Skipping %d out-of-range frame index/indices %s for '%s' in '%s' (total_frames=%d).",
                        len(dropped_sec),
                        dropped_sec[:5],
                        sec_cam,
                        trial_dir.name,
                        sec_total_frames,
                    )
                sec_indices = valid_sec
            if not sec_indices:
                continue

            target_folder = _secondary_target_folder_name(
                ref_sub.name,
                trial_dir,
                ref_cam,
                sec_cam,
                is_outlier,
                trial_label=tlabel,
            )
            cam_jobs.append((sec_cam, sec_video, target_folder, sec_indices, trial_dir, ref_name_map, ref_pad_width))

        if not cam_jobs:
            logger.warning(
                "[native-extractor] Skipping secondary camera '%s': no matching trial videos found.",
                sec_cam,
            )
            continue

        existing_sec_cfg = _find_camera_dlc_config(projects_root, sec_cam)
        if existing_sec_cfg is not None:
            sec_project_dir = existing_sec_cfg.parent
            sec_cfg_path = existing_sec_cfg
            with sec_cfg_path.open("r", encoding="utf-8") as fh:
                sec_dlc_cfg = yaml.safe_load(fh) or {}
            cam_scorer = str(sec_dlc_cfg.get("scorer") or scorer)
            cam_date = str(sec_dlc_cfg.get("date") or date_str)
            cam_task = str(sec_dlc_cfg.get("Task") or f"{sec_cam}_DLC")
            merged_sec_video_sets = dict(sec_dlc_cfg.get("video_sets") or {})
            merged_sec_video_sets.update(video_sets)
            sec_dlc_cfg = ensure_canonical_dlc_config(
                sec_dlc_cfg,
                task=cam_task,
                scorer=cam_scorer,
                date_str=cam_date,
                project_dir=sec_project_dir,
                video_sets=merged_sec_video_sets,
                bodyparts=bodyparts,
                skeleton=skeleton,
                numframes2pick=numframes2pick,
            )
        else:
            sec_project_dir = projects_root / f"{sec_cam}_DLC-{scorer}-{date_str}"
            sec_project_dir.mkdir(parents=True, exist_ok=True)
            (sec_project_dir / "labeled-data").mkdir(parents=True, exist_ok=True)
            (sec_project_dir / "videos").mkdir(parents=True, exist_ok=True)
            sec_cfg_path = sec_project_dir / "config.yaml"
            sec_dlc_cfg = ensure_canonical_dlc_config(
                None,
                task=f"{sec_cam}_DLC",
                scorer=scorer,
                date_str=date_str,
                project_dir=sec_project_dir,
                video_sets=video_sets,
                bodyparts=bodyparts,
                skeleton=skeleton,
                numframes2pick=numframes2pick,
            )

        with sec_cfg_path.open("w", encoding="utf-8") as fh:
            yaml.dump(sec_dlc_cfg, fh, default_flow_style=False, sort_keys=False)

        projects_info[sec_cam] = {
            "project_dir": str(sec_project_dir),
            "config_path": str(sec_cfg_path),
            "folders": {},
        }

        for _cam, sec_video, rel_target_folder, indices, trial_dir, ref_name_map, ref_pad_width in cam_jobs:
            out_dir = sec_project_dir / "labeled-data" / rel_target_folder
            _write_trial_record(out_dir, trial_dir, analysis_root, sec_cam)
            # Prune stale unlabeled orphan frames that are no longer in reference indices.
            if out_dir.exists():
                expected_names = {
                    ref_name_map.get(idx) or f"img{idx:0{ref_pad_width}d}.png"
                    for idx in indices
                }
                preserved_csv_indices = _frame_indices_from_csv_files(out_dir)
                sec_name_map, _ = _frame_name_map_in_dir(out_dir)
                preserved_names = {
                    sec_name_map.get(idx) or ref_name_map.get(idx) or f"img{idx:0{ref_pad_width}d}.png"
                    for idx in preserved_csv_indices
                }
                for existing_png in list(out_dir.glob("img*.png")):
                    if existing_png.name not in expected_names and existing_png.name not in preserved_names:
                        existing_png.unlink()

            extraction_jobs.append((sec_cam, sec_video, out_dir, indices, ref_name_map, ref_pad_width))

    if not projects_info:
        raise RuntimeError(
            "build-secondary did not create or update any secondary DLC projects. "
            "Check that the active analysis root contains secondary camera videos "
            "matching config.yml and that the reference labeled-data folders can "
            "be mapped to trial directories."
        )

    max_workers = min(max(1, len(extraction_jobs)), 8)
    errors: List[str] = []
    total_extracted = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(
                _extract_frames_to_dir,
                sec_video,
                indices,
                out_dir,
                force=force,
                frame_name_map=ref_name_map,
                pad_width=ref_pad_width,
            ): (sec_cam, out_dir)
            for sec_cam, sec_video, out_dir, indices, ref_name_map, ref_pad_width in extraction_jobs
        }
        for future in as_completed(future_map):
            sec_cam, out_dir = future_map[future]
            try:
                written_names = future.result()
                projects_info[sec_cam]["folders"][out_dir.name] = written_names
                total_extracted += len(written_names)
            except Exception as exc:
                errors.append(f"{sec_cam}/{out_dir.name}: {exc}")

    if errors:
        raise RuntimeError(
            f"Synchronized secondary frame extraction failed for {len(errors)} folder(s):\n"
            + "\n".join(errors)
        )

    return {
        "reference_camera": ref_cam,
        "secondary_cameras": list(projects_info.keys()),
        "projects": projects_info,
        "total_extracted": total_extracted,
    }


def extract_synchronized_all_cameras(
    analysis_root: Path,
    projects_root: Path,
    cfg: dict,
    frame_selection: str = "mixed",
    num_frames: int | None = None,
    add_frames: int = 0,
    force: bool = False,
) -> dict:
    """Scaffold and extract synchronized frames across reference and secondary cameras."""
    ref_summary = scaffold_and_extract_reference(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        frame_selection=frame_selection,
        num_frames=num_frames,
        add_frames=add_frames,
        force=force,
    )
    sec_summary = scaffold_and_extract_secondary(
        analysis_root=analysis_root,
        projects_root=projects_root,
        cfg=cfg,
        force=force,
    )
    return {
        "reference_camera": ref_summary["reference_camera"],
        "secondary_cameras": sec_summary["secondary_cameras"],
        "frame_selection": ref_summary["frame_selection"],
        "reference": ref_summary,
        "secondary": sec_summary,
        "total_reference_extracted": ref_summary["total_extracted"],
        "total_secondary_extracted": sec_summary["total_extracted"],
    }
