"""
behavior_pipeline.web.adapters
==============================
Lazy integration adapters and standalone fallbacks for sibling subsystems:
  - `behavior_pipeline.core.virtual_cameras`
  - `behavior_pipeline.pipeline.ingest_adapters`
  - `behavior_pipeline.pipeline.native_extractor`
  - `behavior_pipeline.pipeline.annotation_store`
  - `behavior_pipeline.compute`

Every function attempts to delegate to the canonical module first and falls
back to an inline, specification-compliant implementation when that sibling
branch has not yet been merged.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import datetime
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

try:
    import fasteners
except ImportError:  # pragma: no cover
    fasteners = None

from behavior_pipeline.utils.path_utils import (
    RESERVED_DIRECTORIES,
    get_configured_trial_dirs,
    get_trial_dirs,
    trial_pose3d_dir,
)

logger = logging.getLogger(__name__)


def peer_module_status() -> Dict[str, bool]:
    """Report which optional/sibling modules are currently importable."""
    status: Dict[str, bool] = {}
    for key, mod_name in (
        ("virtual_cameras", "behavior_pipeline.core.virtual_cameras"),
        ("ingest_adapters", "behavior_pipeline.pipeline.ingest_adapters"),
        ("native_extractor", "behavior_pipeline.pipeline.native_extractor"),
        ("annotation_store", "behavior_pipeline.pipeline.annotation_store"),
        ("compute", "behavior_pipeline.compute"),
    ):
        try:
            __import__(mod_name)
            status[key] = True
        except ImportError:
            status[key] = False
    return status


# ==============================================================================
# 1. Virtual Cameras Adapter + Fallback
# ==============================================================================


@dataclass
class FallbackVirtualViewSpec:
    name: str
    source_camera: str
    crop: Optional[Tuple[int, int, int, int]] = None
    flip_horizontal: bool = False
    flip_vertical: bool = False


def get_virtual_cameras_dict(cfg: dict) -> Dict[str, Dict[str, Any]]:
    """Return normalized virtual camera mapping `{view_name: {name, source_camera, crop, flip_horizontal, flip_vertical}}`."""
    try:
        from behavior_pipeline.core import virtual_cameras as _vc  # type: ignore

        raw_specs = _vc.get_virtual_cameras(cfg or {})
        out: Dict[str, Dict[str, Any]] = {}
        for name, spec in raw_specs.items():
            if isinstance(spec, dict):
                crop_val = spec.get("crop")
                out[name] = {
                    "name": spec.get("name", name),
                    "source_camera": spec.get("source_camera", name),
                    "crop": list(crop_val) if crop_val is not None else None,
                    "flip_horizontal": bool(spec.get("flip_horizontal", False)),
                    "flip_vertical": bool(spec.get("flip_vertical", False)),
                }
            else:
                crop_val = getattr(spec, "crop", None)
                out[name] = {
                    "name": getattr(spec, "name", name),
                    "source_camera": getattr(spec, "source_camera", name),
                    "crop": list(crop_val) if crop_val is not None else None,
                    "flip_horizontal": bool(getattr(spec, "flip_horizontal", False)),
                    "flip_vertical": bool(getattr(spec, "flip_vertical", False)),
                }
        return out
    except ImportError:
        pass

    cfg = cfg or {}
    vc_raw = cfg.get("virtual_cameras")
    result: Dict[str, Dict[str, Any]] = {}

    if isinstance(vc_raw, dict) and vc_raw:
        for name, item in vc_raw.items():
            if not isinstance(item, dict):
                continue
            crop = item.get("crop")
            crop_list = [int(v) for v in crop[:4]] if isinstance(crop, (list, tuple)) and len(crop) >= 4 else None
            result[str(name)] = {
                "name": str(name),
                "source_camera": str(item.get("source_camera", name)),
                "crop": crop_list,
                "flip_horizontal": bool(item.get("flip_horizontal", False)),
                "flip_vertical": bool(item.get("flip_vertical", False)),
            }
        return result

    if isinstance(vc_raw, list) and vc_raw:
        for item in vc_raw:
            if not isinstance(item, dict) or "name" not in item:
                continue
            name = str(item["name"])
            crop = item.get("crop")
            crop_list = [int(v) for v in crop[:4]] if isinstance(crop, (list, tuple)) and len(crop) >= 4 else None
            result[name] = {
                "name": name,
                "source_camera": str(item.get("source_camera", name)),
                "crop": crop_list,
                "flip_horizontal": bool(item.get("flip_horizontal", False)),
                "flip_vertical": bool(item.get("flip_vertical", False)),
            }
        return result

    # Legacy backward compatibility with `preprocess.direct_crop` / `mirror_crop`
    cameras = cfg.get("cameras", []) or []
    pre = cfg.get("preprocess")
    if isinstance(pre, dict) and (pre or "MirrorSideCam" in cameras):
        d_crop = pre.get("direct_crop")
        m_crop = pre.get("mirror_crop")
        m_flip = bool(pre.get("mirror_flip", True))
        if isinstance(d_crop, (list, tuple)) and len(d_crop) >= 4:
            result["SideCam"] = {
                "name": "SideCam",
                "source_camera": "SideCam",
                "crop": [int(v) for v in d_crop[:4]],
                "flip_horizontal": False,
                "flip_vertical": False,
            }
        if "MirrorSideCam" in cameras or (isinstance(m_crop, (list, tuple)) and len(m_crop) >= 4):
            result["MirrorSideCam"] = {
                "name": "MirrorSideCam",
                "source_camera": "SideCam",
                "crop": [int(v) for v in m_crop[:4]] if isinstance(m_crop, (list, tuple)) and len(m_crop) >= 4 else None,
                "flip_horizontal": m_flip,
                "flip_vertical": False,
            }
    elif "MirrorSideCam" in cameras:
        result["MirrorSideCam"] = {
            "name": "MirrorSideCam",
            "source_camera": "SideCam",
            "crop": None,
            "flip_horizontal": True,
            "flip_vertical": False,
        }
    return result


def resolve_camera_video(trial_dir: Path, cam: str, cfg: dict) -> Optional[Path]:
    """Resolve physical video file for `cam` inside `trial_dir`, falling back to virtual source camera."""
    try:
        from behavior_pipeline.core import virtual_cameras as _vc  # type: ignore

        found = _vc.resolve_camera_video(Path(trial_dir), cam, cfg or {})
        if found is not None:
            return Path(found)
    except ImportError:
        pass

    trial_dir = Path(trial_dir)
    for ext in (".mp4", ".avi", ".mkv", ".mov"):
        direct = trial_dir / f"{cam}{ext}"
        if direct.exists():
            return direct
        # Also match case-insensitively or stem-prefixed files (e.g. FaceCam_001.avi)
        for cand in sorted(trial_dir.glob(f"*{ext}")):
            if cand.stem.lower() == cam.lower():
                return cand

    vc_map = get_virtual_cameras_dict(cfg or {})
    spec = vc_map.get(cam)
    if spec and spec.get("source_camera") and spec["source_camera"] != cam:
        src_cam = spec["source_camera"]
        for ext in (".mp4", ".avi", ".mkv", ".mov"):
            fallback = trial_dir / f"{src_cam}{ext}"
            if fallback.exists():
                return fallback
    return None


def probe_video_info(video_path: Path) -> Dict[str, Any]:
    """Inspect video frame count, width, height, and frame rate via OpenCV."""
    import cv2

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video stream: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return {
            "video_path": str(video_path.resolve()),
            "width": width,
            "height": height,
            "frame_count": max(frame_count, 0),
            "fps": round(fps, 4),
        }
    finally:
        cap.release()


def extract_preview_frame_jpeg(
    video_path: Path,
    frame_index: int = 0,
    crop: Optional[Tuple[int, int, int, int]] = None,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> bytes:
    """Extract a single video frame, optionally cropped and flipped, encoded as JPEG bytes."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    meta = probe_video_info(video_path)
    vid_w = int(meta.get("width") or 0)
    vid_h = int(meta.get("height") or 0)
    vid_frames = int(meta.get("frame_count") or 0)

    clamped_idx = max(0, int(frame_index))
    if vid_frames > 0 and clamped_idx >= vid_frames:
        clamped_idx = vid_frames - 1

    clamped_crop: Optional[Tuple[int, int, int, int]] = None
    if crop is not None:
        x1, y1, x2, y2 = [int(v) for v in crop]
        if vid_w > 0 and vid_h > 0:
            x1 = max(0, min(x1, vid_w - 1))
            y1 = max(0, min(y1, vid_h - 1))
            x2 = max(x1 + 1, min(x2, vid_w))
            y2 = max(y1 + 1, min(y2, vid_h))
        clamped_crop = (x1, y1, x2, y2)

    try:
        from behavior_pipeline.core import virtual_cameras as _vc  # type: ignore

        return _vc.extract_preview_frame_jpeg(
            video_path=video_path,
            frame_index=clamped_idx,
            crop=clamped_crop,
            flip_horizontal=bool(flip_horizontal),
            flip_vertical=bool(flip_vertical),
        )
    except ImportError:
        pass

    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot decode video file: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_idx = max(0, int(frame_index))
        if total > 0 and target_idx >= total:
            target_idx = total - 1
        if target_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Failed to read frame {frame_index} from {video_path}")

        h, w = frame.shape[:2]
        if crop is not None:
            x1, y1, x2, y2 = [int(v) for v in crop]
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(x1 + 1, min(x2, w))
            y2 = max(y1 + 1, min(y2, h))
            frame = frame[y1:y2, x1:x2]

        if flip_horizontal and flip_vertical:
            frame = cv2.flip(frame, -1)
        elif flip_horizontal:
            frame = cv2.flip(frame, 1)
        elif flip_vertical:
            frame = cv2.flip(frame, 0)

        encoded_ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not encoded_ok:
            raise RuntimeError("OpenCV failed to encode preview frame as JPEG.")
        return bytes(buf.tobytes())
    finally:
        cap.release()


# ==============================================================================
# 2. Ingest Adapters + Flexible Trial Discovery Fallback
# ==============================================================================


def get_sync_spec_dict(cfg: dict) -> Dict[str, Any]:
    """Extract normalized synchronization adapter settings from `cfg`."""
    try:
        from behavior_pipeline.pipeline import ingest_adapters as _ia  # type: ignore

        spec = _ia.SyncSpec.from_cfg(cfg or {})
        if dataclasses.is_dataclass(spec):
            return dataclasses.asdict(spec)
    except (ImportError, AttributeError):
        pass

    sync_cfg = (cfg or {}).get("sync") or {}
    return {
        "mode": str(sync_cfg.get("mode", "bonsai_tsv")),
        "pattern": sync_cfg.get("pattern"),
        "delimiter": sync_cfg.get("delimiter"),
        "timestamp_col": sync_cfg.get("timestamp_col", 2),
        "frame_col": sync_cfg.get("frame_col", 0),
        "time_unit": str(sync_cfg.get("time_unit", "s")),
        "tolerance_ms": float(sync_cfg.get("tolerance_ms", 2.0)),
    }


def discover_source_trials(
    source_roots: Sequence[Path],
    video_extensions: Tuple[str, ...] = (".avi", ".mp4", ".mkv", ".mov"),
    require_date_hierarchy: bool = False,
    camera_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Discover raw or converted trial folders across arbitrary folder depth."""
    roots = [Path(r).resolve() for r in source_roots if Path(r).exists()]
    if not roots:
        return []

    try:
        from behavior_pipeline.pipeline import ingest_adapters as _ia  # type: ignore

        discovered = _ia.discover_flexible_trials(
            source_roots=roots,
            video_extensions=video_extensions,
            require_date_hierarchy=require_date_hierarchy,
            camera_names=camera_names,
        )
        normalized: List[Dict[str, Any]] = []
        for item in discovered:
            if isinstance(item, dict):
                tdir = Path(item.get("trial_dir") or item.get("path") or "")
                raw_vids = item.get("videos") if item.get("videos") is not None else (item.get("video_files") or [])
                vids = [str(v) for v in raw_vids]
                raw_rel = item.get("relative_path") if item.get("relative_path") is not None else item.get("rel_path")
                if isinstance(raw_rel, Path):
                    rel_str = raw_rel.as_posix()
                else:
                    rel_str = str(raw_rel or tdir.name)
                normalized.append(
                    {
                        "trial_dir": str(tdir),
                        "name": tdir.name,
                        "relative_path": rel_str,
                        "videos": vids,
                    }
                )
        return normalized
    except ImportError:
        pass

    ext_set = {e.lower() for e in video_extensions}
    date_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    records: List[Dict[str, Any]] = []
    for root in roots:
        for cur_root, dirs, files in os.walk(root):
            dirs[:] = [d for d in sorted(dirs) if d not in RESERVED_DIRECTORIES and not d.startswith(".")]
            cur_path = Path(cur_root)
            matched_vids = sorted(
                cur_path / f
                for f in files
                if Path(f).suffix.lower() in ext_set
                and (
                    not camera_names
                    or any(cam.lower() in Path(f).stem.lower() for cam in camera_names)
                )
            )
            if not matched_vids:
                continue
            try:
                rel = cur_path.relative_to(root)
            except ValueError:
                rel = Path(cur_path.name)
            if require_date_hierarchy and (not rel.parts or not date_re.match(rel.parts[0])):
                continue
            records.append(
                {
                    "trial_dir": str(cur_path),
                    "name": cur_path.name,
                    "relative_path": rel.as_posix(),
                    "videos": [str(v) for v in matched_vids],
                }
            )
    return records


# ==============================================================================
# 3. Native Multi-Camera Frame Extractor Fallback
# ==============================================================================


def _fallback_select_frame_indices(
    video_path: Path,
    count: int,
    mode: str = "uniform",
    exclude_indices: Optional[set[int]] = None,
) -> List[int]:
    import cv2

    norm_mode = (mode or "uniform").strip().lower()
    if norm_mode == "kmeans":
        norm_mode = "kmean"
    if norm_mode not in {"uniform", "kmean", "mixed"}:
        raise ValueError(f"Unsupported frame selection mode: {mode!r}")
    if norm_mode == "kmean" and count < 2:
        raise ValueError("K-Means clustering requires at least 2 frames per video.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video for frame extraction: {video_path}")
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            # Count manually for streams lacking container frame headers
            total_frames = 0
            while cap.grab():
                total_frames += 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        excluded = set(exclude_indices or set())
        candidates = [i for i in range(total_frames) if i not in excluded]
        if not candidates:
            return []
        target = min(int(count), len(candidates))
        if target <= 0:
            return []

        def _pick_uniform(pool: List[int], k: int) -> List[int]:
            if k <= 0 or not pool:
                return []
            if k >= len(pool):
                return list(pool)
            positions = np.linspace(0, len(pool) - 1, num=k, dtype=int)
            chosen: List[int] = []
            seen: set[int] = set()
            for pos in positions:
                val = pool[int(pos)]
                if val not in seen:
                    chosen.append(val)
                    seen.add(val)
            for val in pool:
                if len(chosen) >= k:
                    break
                if val not in seen:
                    chosen.append(val)
                    seen.add(val)
            return sorted(chosen)

        def _pick_kmean(pool: List[int], k: int) -> List[int]:
            if k <= 0 or not pool:
                return []
            if k == 1 or len(pool) <= k:
                return _pick_uniform(pool, k)
            from sklearn.cluster import KMeans

            max_samples = min(len(pool), max(k * 6, 60))
            sample_indices = _pick_uniform(pool, max_samples)
            vectors: List[np.ndarray] = []
            valid_indices: List[int] = []
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
                vectors.append(resized.astype(np.float32).reshape(-1) / 255.0)
                valid_indices.append(idx)

            if len(valid_indices) <= k:
                return sorted(valid_indices[:k])

            mat = np.stack(vectors, axis=0)
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(mat)
            selected: List[int] = []
            used_positions: set[int] = set()
            for center in km.cluster_centers_:
                dists = np.linalg.norm(mat - center, axis=1)
                for best_pos in np.argsort(dists):
                    pos_int = int(best_pos)
                    if pos_int not in used_positions:
                        used_positions.add(pos_int)
                        selected.append(valid_indices[pos_int])
                        break
            return sorted(selected)

        if norm_mode == "uniform":
            return _pick_uniform(candidates, target)
        if norm_mode == "kmean":
            return _pick_kmean(candidates, target)

        # mixed: half uniform + half kmeans on remaining pool
        n_uni = target // 2
        n_km = target - n_uni
        uni_sel = _pick_uniform(candidates, n_uni)
        rem_pool = [i for i in candidates if i not in set(uni_sel)]
        km_sel = _pick_kmean(rem_pool, n_km) if n_km >= 2 else _pick_uniform(rem_pool, n_km)
        return sorted(set(uni_sel) | set(km_sel))
    finally:
        cap.release()


def _extract_png_frames(video_path: Path, frame_indices: Sequence[int], out_dir: Path, force: bool = False) -> int:
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    needed = [int(i) for i in sorted(set(frame_indices)) if force or not (out_dir / f"img{int(i):05d}.png").exists()]
    if not needed:
        return 0
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video for PNG frame write: {video_path}")
    written = 0
    try:
        for idx in needed:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            dst = out_dir / f"img{idx:05d}.png"
            if cv2.imwrite(str(dst), frame):
                written += 1
    finally:
        cap.release()
    return written


def _ensure_dlc_project_scaffold(
    projects_root: Path,
    cam: str,
    scorer: str,
    bodyparts: List[str],
    skeleton: List[List[str]],
    video_paths: List[Path],
    num_frames_per_video: int,
) -> Path:
    projects_root = Path(projects_root)
    projects_root.mkdir(parents=True, exist_ok=True)
    existing = next(projects_root.glob(f"{cam}*/config.yaml"), None)
    today = datetime.date.today().strftime("%Y-%m-%d")
    project_dir = existing.parent if existing else (projects_root / f"{cam}_DLC-{scorer}-{today}")
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "labeled-data").mkdir(parents=True, exist_ok=True)

    video_sets: Dict[str, Dict[str, str]] = {}
    for vp in video_paths:
        info = {"crop": "0, 1280, 0, 1024"}
        try:
            meta = probe_video_info(vp)
            if meta["width"] > 0 and meta["height"] > 0:
                info["crop"] = f"0, {meta['width']}, 0, {meta['height']}"
        except Exception:
            pass
        video_sets[str(vp.resolve())] = info

    cfg_path = project_dir / "config.yaml"
    dlc_cfg: Dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as fh:
            dlc_cfg = yaml.safe_load(fh) or {}

    dlc_cfg.update(
        {
            "Task": f"{cam}_DLC",
            "scorer": dlc_cfg.get("scorer") or scorer,
            "date": dlc_cfg.get("date") or today,
            "multianimalproject": False,
            "project_path": str(project_dir.resolve()),
            "video_sets": video_sets,
            "bodyparts": list(bodyparts),
            "skeleton": skeleton,
            "numframes2pick": int(num_frames_per_video),
            "dotsize": 8,
        }
    )
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
    return project_dir


def extract_synchronized_all_cameras(
    analysis_root: Path,
    projects_root: Path,
    cfg: dict,
    frame_selection: str = "mixed",
    num_frames: Optional[int] = None,
    add_frames: int = 0,
    force: bool = False,
) -> Dict[str, Any]:
    """Scaffold DLC-compatible project directories and extract synchronized PNG frames across all cameras."""
    try:
        from behavior_pipeline.pipeline import native_extractor as _ne  # type: ignore

        return _ne.extract_synchronized_all_cameras(
            analysis_root=Path(analysis_root),
            projects_root=Path(projects_root),
            cfg=cfg,
            frame_selection=frame_selection,
            num_frames=num_frames,
            add_frames=add_frames,
            force=force,
        )
    except ImportError:
        pass

    analysis_root = Path(analysis_root).resolve()
    projects_root = Path(projects_root).resolve()
    cameras = list(cfg.get("cameras") or [])
    if not cameras:
        raise ValueError("config.yml must define at least one camera in 'cameras'.")
    ref_cam = cfg.get("reference_camera") or cameras[0]
    if ref_cam not in cameras:
        ref_cam = cameras[0]

    bodyparts = list(cfg.get("bodyparts") or cfg.get("annotation", {}).get("bodyparts") or [])
    if not bodyparts:
        raise ValueError("config.yml must define canonical 'bodyparts' before frame extraction.")
    raw_skel = cfg.get("skeleton")
    if isinstance(raw_skel, list):
        skeleton = [[str(pair[0]), str(pair[1])] for pair in raw_skel if isinstance(pair, (list, tuple)) and len(pair) == 2]
    else:
        skeleton = [[bodyparts[i], bodyparts[i + 1]] for i in range(len(bodyparts) - 1)] if len(bodyparts) >= 2 else []

    ann_cfg = cfg.get("annotation") or {}
    scorer = str(ann_cfg.get("scorer") or "scorer")
    total_requested = int(num_frames if num_frames is not None else ann_cfg.get("num_frames", 50))

    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
    if not trial_dirs:
        trial_dirs = get_trial_dirs(analysis_root)
    if not trial_dirs:
        raise FileNotFoundError(f"No trial directories containing video files found under {analysis_root}")

    dlc_source_videos = projects_root / "dlc_source_videos"
    dlc_source_videos.mkdir(parents=True, exist_ok=True)

    ref_trials: List[Tuple[Path, Path]] = []
    for tdir in trial_dirs:
        vpath = resolve_camera_video(tdir, ref_cam, cfg)
        if vpath is not None:
            link_target = dlc_source_videos / f"{tdir.name}_{ref_cam}{vpath.suffix.lower()}"
            try:
                if link_target.exists() or link_target.is_symlink():
                    link_target.unlink()
                link_target.symlink_to(vpath.resolve())
                ref_trials.append((tdir, link_target))
            except OSError:
                ref_trials.append((tdir, vpath.resolve()))

    if not ref_trials:
        raise FileNotFoundError(f"No videos found for reference camera '{ref_cam}' across {len(trial_dirs)} trial(s).")

    per_trial = max(1, total_requested // len(ref_trials))
    count_to_pick = int(add_frames) if int(add_frames) > 0 else per_trial

    ref_proj_dir = _ensure_dlc_project_scaffold(
        projects_root=projects_root,
        cam=ref_cam,
        scorer=scorer,
        bodyparts=bodyparts,
        skeleton=skeleton,
        video_paths=[vp for _, vp in ref_trials],
        num_frames_per_video=per_trial,
    )

    indices_by_trial: Dict[str, List[int]] = {}
    extracted_counts: Dict[str, int] = {cam: 0 for cam in cameras}
    img_re = re.compile(r"^img(\d+)\.png$", re.IGNORECASE)

    for tdir, ref_vid in ref_trials:
        ref_frame_dir = ref_proj_dir / "labeled-data" / f"{tdir.name}_{ref_cam}"
        ref_frame_dir.mkdir(parents=True, exist_ok=True)
        existing_indices = {
            int(m.group(1))
            for p in ref_frame_dir.glob("img*.png")
            if (m := img_re.match(p.name))
        }
        if force and int(add_frames) <= 0:
            selected = _fallback_select_frame_indices(ref_vid, count_to_pick, mode=frame_selection)
        elif int(add_frames) > 0 or not existing_indices:
            selected = _fallback_select_frame_indices(
                ref_vid,
                count_to_pick,
                mode=frame_selection,
                exclude_indices=existing_indices if int(add_frames) > 0 else None,
            )
        else:
            selected = sorted(existing_indices)

        all_indices = sorted(existing_indices | set(selected))
        indices_by_trial[tdir.name] = all_indices
        extracted_counts[ref_cam] += _extract_png_frames(ref_vid, all_indices, ref_frame_dir, force=force)

    # Extract identical frame indices for every secondary camera concurrently
    secondary_cams = [c for c in cameras if c != ref_cam]
    tasks: List[Tuple[str, Path, List[int], Path]] = []
    for cam in secondary_cams:
        cam_vids: List[Path] = []
        for tdir, _ in ref_trials:
            vpath = resolve_camera_video(tdir, cam, cfg)
            if vpath is not None:
                cam_vids.append(vpath)
                sec_proj_dir = _ensure_dlc_project_scaffold(
                    projects_root=projects_root,
                    cam=cam,
                    scorer=scorer,
                    bodyparts=bodyparts,
                    skeleton=skeleton,
                    video_paths=cam_vids,
                    num_frames_per_video=per_trial,
                )
                sec_frame_dir = sec_proj_dir / "labeled-data" / f"{tdir.name}_{cam}"
                tasks.append((cam, vpath, indices_by_trial.get(tdir.name, []), sec_frame_dir))

    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(tasks), 4)) as pool:
            futs = {
                pool.submit(_extract_png_frames, vpath, idxs, fdir, force): cam
                for cam, vpath, idxs, fdir in tasks
            }
            for fut in concurrent.futures.as_completed(futs):
                cam = futs[fut]
                extracted_counts[cam] = extracted_counts.get(cam, 0) + int(fut.result())

    return {
        "reference_camera": ref_cam,
        "cameras": cameras,
        "trials": [t.name for t, _ in ref_trials],
        "frame_selection": frame_selection,
        "extracted_counts": extracted_counts,
        "indices_by_trial": {k: len(v) for k, v in indices_by_trial.items()},
    }


# ==============================================================================
# 4. Multi-Camera Synchronized Annotation Store Fallback
# ==============================================================================


def _strip_camera_suffix(folder_name: str, cameras: Sequence[str]) -> str:
    for cam in sorted(cameras, key=len, reverse=True):
        for suffix in (f"_{cam}", f"-{cam}"):
            if folder_name.endswith(suffix) and len(folder_name) > len(suffix):
                return folder_name[: -len(suffix)]
    return folder_name


def _find_camera_dlc_dir(projects_root: Path, cam: str) -> Optional[Path]:
    cfg_path = next(Path(projects_root).glob(f"{cam}_DLC*/config.yaml"), None)
    if cfg_path is None:
        cfg_path = next(Path(projects_root).glob(f"{cam}*/config.yaml"), None)
    return cfg_path.parent if cfg_path else None


def _resolve_session_folder(dlc_dir: Path, session_id: str, cam: str, cameras: Sequence[str]) -> Path:
    labeled_root = dlc_dir / "labeled-data"
    if not labeled_root.exists():
        return labeled_root / f"{session_id}_{cam}"
    for candidate in (
        labeled_root / f"{session_id}_{cam}",
        labeled_root / session_id,
    ):
        if candidate.is_dir():
            return candidate
    for sub in sorted(labeled_root.iterdir()):
        if sub.is_dir() and _strip_camera_suffix(sub.name, cameras) == session_id:
            return sub
    return labeled_root / f"{session_id}_{cam}"


def _read_existing_dlc_annotations(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=[0, 1, 2])
    return df


def list_annotation_sessions(projects_root: Path, cfg: dict) -> List[Dict[str, Any]]:
    """Discover trial and outlier frame sessions across all configured cameras."""
    try:
        from behavior_pipeline.pipeline import annotation_store as _as  # type: ignore

        return _as.list_annotation_sessions(Path(projects_root), cfg)
    except ImportError:
        pass

    projects_root = Path(projects_root)
    cameras = list(cfg.get("cameras") or [])
    if not projects_root.exists():
        return []

    sessions_map: Dict[str, Dict[str, Any]] = {}
    for cam in cameras:
        dlc_dir = _find_camera_dlc_dir(projects_root, cam)
        if dlc_dir is None:
            continue
        labeled_root = dlc_dir / "labeled-data"
        if not labeled_root.exists():
            continue
        for folder in sorted(labeled_root.iterdir()):
            if not folder.is_dir():
                continue
            pngs = sorted(p.name for p in folder.glob("*.png"))
            if not pngs:
                continue
            session_id = _strip_camera_suffix(folder.name, cameras)
            entry = sessions_map.setdefault(
                session_id,
                {
                    "session_id": session_id,
                    "trial_name": session_id,
                    "is_outlier": session_id.startswith("outliers_") or "outlier" in folder.name.lower(),
                    "cameras_present": [],
                    "frames_set": set(),
                    "labeled_frames_by_camera": {},
                },
            )
            if cam not in entry["cameras_present"]:
                entry["cameras_present"].append(cam)
            entry["frames_set"].update(pngs)

            labeled_count = 0
            csv_candidates = sorted(folder.glob("CollectedData_*.csv"))
            if csv_candidates:
                try:
                    df = _read_existing_dlc_annotations(csv_candidates[0])
                    numeric = df.apply(pd.to_numeric, errors="coerce")
                    labeled_count = int(numeric.notna().any(axis=1).sum())
                except Exception:
                    labeled_count = 0
            entry["labeled_frames_by_camera"][cam] = labeled_count

    results: List[Dict[str, Any]] = []
    for session_id in sorted(sessions_map):
        item = sessions_map[session_id]
        frames = sorted(item.pop("frames_set"))
        item["frames"] = frames
        item["total_frames"] = len(frames)
        results.append(item)
    return results


def get_multicam_frame_annotations(
    projects_root: Path,
    cfg: dict,
    session_id: str,
    frame_name: str,
) -> Dict[str, Any]:
    """Load synchronized frame metadata and keypoint coordinates across all cameras."""
    try:
        from behavior_pipeline.pipeline import annotation_store as _as  # type: ignore

        return _as.get_multicam_frame_annotations(
            Path(projects_root), cfg, session_id, frame_name
        )
    except ImportError:
        pass

    import cv2

    projects_root = Path(projects_root)
    cameras = list(cfg.get("cameras") or [])
    bodyparts = list(cfg.get("bodyparts") or cfg.get("annotation", {}).get("bodyparts") or [])
    raw_skel = cfg.get("skeleton")
    if isinstance(raw_skel, list):
        skeleton = [[str(p[0]), str(p[1])] for p in raw_skel if isinstance(p, (list, tuple)) and len(p) == 2]
    else:
        skeleton = [[bodyparts[i], bodyparts[i + 1]] for i in range(len(bodyparts) - 1)] if len(bodyparts) >= 2 else []
    scorer = str((cfg.get("annotation") or {}).get("scorer") or "scorer")

    cam_payload: Dict[str, Any] = {}
    for cam in cameras:
        dlc_dir = _find_camera_dlc_dir(projects_root, cam)
        if dlc_dir is None:
            continue
        dlc_cfg_file = dlc_dir / "config.yaml"
        if dlc_cfg_file.exists():
            try:
                with dlc_cfg_file.open("r", encoding="utf-8") as fh:
                    dcfg = yaml.safe_load(fh) or {}
                if dcfg.get("scorer"):
                    scorer = str(dcfg["scorer"])
                if not bodyparts and dcfg.get("bodyparts"):
                    bodyparts = list(dcfg["bodyparts"])
            except Exception:
                pass

        folder = _resolve_session_folder(dlc_dir, session_id, cam, cameras)
        img_path = folder / frame_name
        width, height = 0, 0
        if img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                height, width = int(img.shape[0]), int(img.shape[1])

        keypoints: Dict[str, Dict[str, Optional[float]]] = {
            bp: {"x": None, "y": None} for bp in bodyparts
        }
        csv_candidates = sorted(folder.glob("CollectedData_*.csv"))
        if csv_candidates:
            try:
                df = _read_existing_dlc_annotations(csv_candidates[0])
                matching_rows = [
                    idx for idx in df.index if str(idx[-1]) == frame_name
                ]
                if matching_rows:
                    row = df.loc[matching_rows[0]]
                    for bp in bodyparts:
                        x_val: Optional[float] = None
                        y_val: Optional[float] = None
                        for col in df.columns:
                            if str(col[1]) == bp and str(col[2]).lower() == "x":
                                raw_x = pd.to_numeric(row[col], errors="coerce")
                                if pd.notna(raw_x) and np.isfinite(float(raw_x)):
                                    x_val = float(raw_x)
                            elif str(col[1]) == bp and str(col[2]).lower() == "y":
                                raw_y = pd.to_numeric(row[col], errors="coerce")
                                if pd.notna(raw_y) and np.isfinite(float(raw_y)):
                                    y_val = float(raw_y)
                        keypoints[bp] = {"x": x_val, "y": y_val}
            except Exception as exc:
                logger.warning("Could not parse annotations in %s: %s", csv_candidates[0], exc)

        cam_payload[cam] = {
            "image_path": str(img_path.resolve()) if img_path.exists() else "",
            "exists": img_path.exists(),
            "width": width,
            "height": height,
            "keypoints": keypoints,
        }

    return {
        "session_id": session_id,
        "frame_name": frame_name,
        "bodyparts": bodyparts,
        "skeleton": skeleton,
        "scorer": scorer,
        "cameras": cam_payload,
    }


def save_multicam_frame_annotations(
    projects_root: Path,
    cfg: dict,
    session_id: str,
    frame_name: str,
    annotations_by_camera: Dict[str, Dict[str, Dict[str, Optional[float]]]],
) -> Dict[str, Any]:
    """Atomically write 3-level MultiIndex `CollectedData_<scorer>.csv` files across cameras."""
    try:
        from behavior_pipeline.pipeline import annotation_store as _as  # type: ignore

        return _as.save_multicam_frame_annotations(
            Path(projects_root),
            cfg,
            session_id,
            frame_name,
            annotations_by_camera,
        )
    except ImportError:
        pass

    projects_root = Path(projects_root)
    cameras = list(cfg.get("cameras") or list(annotations_by_camera.keys()))
    bodyparts = list(cfg.get("bodyparts") or cfg.get("annotation", {}).get("bodyparts") or [])
    if not bodyparts:
        raise ValueError("Cannot save annotations without configured 'bodyparts'.")

    default_scorer = str((cfg.get("annotation") or {}).get("scorer") or "scorer")
    written_files: Dict[str, str] = {}

    for cam, bp_dict in (annotations_by_camera or {}).items():
        dlc_dir = _find_camera_dlc_dir(projects_root, cam)
        if dlc_dir is None:
            today = datetime.date.today().strftime("%Y-%m-%d")
            dlc_dir = _ensure_dlc_project_scaffold(
                projects_root=projects_root,
                cam=cam,
                scorer=default_scorer,
                bodyparts=bodyparts,
                skeleton=[],
                video_paths=[],
                num_frames_per_video=1,
            )

        scorer = default_scorer
        dlc_cfg_file = dlc_dir / "config.yaml"
        if dlc_cfg_file.exists():
            try:
                with dlc_cfg_file.open("r", encoding="utf-8") as fh:
                    dcfg = yaml.safe_load(fh) or {}
                if dcfg.get("scorer"):
                    scorer = str(dcfg["scorer"])
            except Exception:
                pass

        folder = _resolve_session_folder(dlc_dir, session_id, cam, cameras)
        folder.mkdir(parents=True, exist_ok=True)
        csv_path = folder / f"CollectedData_{scorer}.csv"

        columns = pd.MultiIndex.from_tuples(
            [(scorer, bp, coord) for bp in bodyparts for coord in ("x", "y")],
            names=["scorer", "bodyparts", "coords"],
        )

        lock_ctx = (
            fasteners.InterProcessLock(f"{csv_path}.lock")
            if fasteners is not None
            else nullcontext()
        )
        with lock_ctx:
            rows_by_frame: Dict[str, List[float]] = {}
            if csv_path.exists():
                try:
                    existing_df = _read_existing_dlc_annotations(csv_path)
                    for idx in existing_df.index:
                        fname = str(idx[-1])
                        vals: List[float] = []
                        for bp in bodyparts:
                            for coord in ("x", "y"):
                                match_cols = [
                                    c
                                    for c in existing_df.columns
                                    if str(c[1]) == bp and str(c[2]).lower() == coord
                                ]
                                if match_cols:
                                    v = pd.to_numeric(existing_df.loc[idx, match_cols[0]], errors="coerce")
                                    vals.append(float(v) if pd.notna(v) and np.isfinite(float(v)) else np.nan)
                                else:
                                    vals.append(np.nan)
                        rows_by_frame[fname] = vals
                except Exception as exc:
                    logger.warning("Rebuilding unreadable CSV %s (%s)", csv_path, exc)

            new_vals: List[float] = []
            for bp in bodyparts:
                pt = (bp_dict or {}).get(bp) or {}
                raw_x = pt.get("x")
                raw_y = pt.get("y")
                if raw_x is None or raw_y is None:
                    new_vals.extend([np.nan, np.nan])
                else:
                    new_vals.extend([float(raw_x), float(raw_y)])
            rows_by_frame[frame_name] = new_vals

            sorted_fnames = sorted(rows_by_frame.keys())
            index = pd.MultiIndex.from_tuples(
                [("labeled-data", folder.name, fn) for fn in sorted_fnames],
                names=[None, None, None],
            )
            out_df = pd.DataFrame(
                [rows_by_frame[fn] for fn in sorted_fnames],
                index=index,
                columns=columns,
                dtype=np.float64,
            )

            fd, tmp_name = tempfile.mkstemp(dir=str(folder), prefix=".dlc_tmp_", suffix=".csv")
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                    out_df.to_csv(fh)
                Path(tmp_name).replace(csv_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

        written_files[cam] = str(csv_path.resolve())

    return {
        "session_id": session_id,
        "frame_name": frame_name,
        "written_files": written_files,
    }


# ==============================================================================
# 5. Compute Profiles, Slurm/SSH Coordinator & Environments Fallback
# ==============================================================================


@dataclass
class FallbackComputeProfile:
    id: str = "local"
    name: str = "Local Workstation"
    kind: str = "local"  # "local" | "ssh" | "hpc"
    description: str = "Execute pipeline steps on the local machine."
    host: str = ""
    port: int = 22
    user: str = ""
    ssh_key_path: str = ""
    use_control_master: bool = True
    session_mode: str = "auto"
    remote_data_root: str = ""
    remote_pipeline_root: str = ""
    env_activate: str = ""
    scheduler: str = "slurm"  # "slurm" | "sge" | "pbs" | "custom"
    partition: str = ""
    account: str = ""
    qos: str = ""
    gpus: int = 1
    gpu_type: str = ""
    cpus_per_task: int = 8
    mem_gb: int = 32
    walltime: str = "24:00:00"
    module_loads: List[str] = field(default_factory=list)
    extra_directives: List[str] = field(default_factory=list)
    custom_submit_cmd: str = ""
    custom_status_cmd: str = ""
    custom_cancel_cmd: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FallbackComputeProfile":
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in (data or {}).items() if k in valid_fields and v is not None}
        if "port" in filtered:
            filtered["port"] = int(filtered["port"])
        if "gpus" in filtered:
            filtered["gpus"] = int(filtered["gpus"])
        if "cpus_per_task" in filtered:
            filtered["cpus_per_task"] = int(filtered["cpus_per_task"])
        if "mem_gb" in filtered:
            filtered["mem_gb"] = int(filtered["mem_gb"])
        if isinstance(filtered.get("module_loads"), str):
            filtered["module_loads"] = [s.strip() for s in filtered["module_loads"].splitlines() if s.strip()]
        if isinstance(filtered.get("extra_directives"), str):
            filtered["extra_directives"] = [s.strip() for s in filtered["extra_directives"].splitlines() if s.strip()]
        return cls(**filtered)


def _serialize_profile_obj(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return dict(obj.to_dict())
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    return dict(vars(obj))


def _coerce_peer_profile(profile_dict: Dict[str, Any]) -> Any:
    try:
        from behavior_pipeline.compute import profiles as _cp  # type: ignore

        cls = getattr(_cp, "ComputeProfile", None)
        if cls is not None:
            if hasattr(cls, "from_dict") and callable(cls.from_dict):
                return cls.from_dict(profile_dict)
            if dataclasses.is_dataclass(cls):
                valid = {f.name for f in dataclasses.fields(cls)}
                return cls(**{k: v for k, v in profile_dict.items() if k in valid and v is not None})
    except ImportError:
        pass
    return FallbackComputeProfile.from_dict(profile_dict)


def _global_profiles_path() -> Path:
    env_p = os.environ.get("BEHAVIOR_COMPUTE_PROFILES") or os.environ.get("BEHAVIOR_PIPELINE_PROFILES_PATH")
    if env_p:
        return Path(env_p)
    return Path.home() / ".behavior_pipeline" / "compute_profiles.json"


def load_compute_profiles(config_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    try:
        import inspect
        import behavior_pipeline.compute as _compute  # type: ignore

        sig = inspect.signature(_compute.load_compute_profiles)
        kwargs: Dict[str, Any] = {"config_path": config_path}
        if "user_store_path" in sig.parameters:
            kwargs["user_store_path"] = _global_profiles_path()
        raw_list = _compute.load_compute_profiles(**kwargs)
        return [_serialize_profile_obj(p) for p in raw_list]
    except (ImportError, AttributeError):
        pass

    by_id: Dict[str, Dict[str, Any]] = {
        "local": FallbackComputeProfile().to_dict()
    }
    gp = _global_profiles_path()
    if gp.exists():
        try:
            items = json.loads(gp.read_text(encoding="utf-8"))
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and it.get("id"):
                        by_id[str(it["id"])] = FallbackComputeProfile.from_dict(it).to_dict()
        except Exception:
            pass

    if config_path and Path(config_path).exists():
        try:
            with Path(config_path).open("r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
            cfg_profiles = (cfg.get("compute") or {}).get("profiles") or []
            if isinstance(cfg_profiles, list):
                for it in cfg_profiles:
                    if isinstance(it, dict) and it.get("id"):
                        by_id[str(it["id"])] = FallbackComputeProfile.from_dict(it).to_dict()
        except Exception:
            pass

    return list(by_id.values())


def save_compute_profiles(profiles: List[Dict[str, Any]], config_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    normalized = [FallbackComputeProfile.from_dict(p).to_dict() for p in profiles]
    if not any(p["id"] == "local" for p in normalized):
        normalized.insert(0, FallbackComputeProfile().to_dict())

    try:
        import inspect
        import behavior_pipeline.compute as _compute  # type: ignore

        peer_objs = [_coerce_peer_profile(p) for p in normalized]
        sig = inspect.signature(_compute.save_compute_profiles)
        kwargs: Dict[str, Any] = {"config_path": config_path}
        if "user_store_path" in sig.parameters:
            kwargs["user_store_path"] = _global_profiles_path()
        _compute.save_compute_profiles(peer_objs, **kwargs)
        return load_compute_profiles(config_path=config_path)
    except (ImportError, AttributeError):
        pass

    gp = _global_profiles_path()
    gp.parent.mkdir(parents=True, exist_ok=True)
    gp.write_text(json.dumps(normalized, indent=2), encoding="utf-8")

    if config_path and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        cfg.setdefault("compute", {})["profiles"] = normalized
        with Path(config_path).open("w", encoding="utf-8") as fh:
            yaml.dump(cfg, fh, default_flow_style=False, sort_keys=False)

    return normalized


def render_scheduler_script(
    profile_dict: Dict[str, Any],
    steps: List[str],
    remote_config_path: str,
    job_name: str = "bp_job",
    extra_cli_args: Optional[List[str]] = None,
) -> str:
    try:
        import behavior_pipeline.compute as _compute  # type: ignore

        peer_prof = _coerce_peer_profile(profile_dict)
        return _compute.render_scheduler_script(
            profile=peer_prof,
            steps=steps,
            remote_config_path=remote_config_path,
            job_name=job_name,
            extra_cli_args=extra_cli_args,
        )
    except (ImportError, AttributeError):
        pass

    p = FallbackComputeProfile.from_dict(profile_dict)
    sched = (p.scheduler or "slurm").lower()
    lines: List[str] = ["#!/usr/bin/env bash"]

    if sched == "slurm":
        lines.append(f"#SBATCH --job-name={job_name}")
        if p.partition:
            lines.append(f"#SBATCH --partition={p.partition}")
        if p.account:
            lines.append(f"#SBATCH --account={p.account}")
        if p.qos:
            lines.append(f"#SBATCH --qos={p.qos}")
        if p.gpus > 0:
            gres = f"gpu:{p.gpu_type}:{p.gpus}" if p.gpu_type else f"gpu:{p.gpus}"
            lines.append(f"#SBATCH --gres={gres}")
        lines.append(f"#SBATCH --cpus-per-task={p.cpus_per_task}")
        lines.append(f"#SBATCH --mem={p.mem_gb}G")
        lines.append(f"#SBATCH --time={p.walltime}")
        lines.append(f"#SBATCH --output={job_name}_%j.log")
    elif sched == "sge":
        lines.append(f"#$ -N {job_name}")
        lines.append("#$ -cwd")
        lines.append("#$ -j y")
        if p.gpus > 0:
            lines.append(f"#$ -l gpu={p.gpus}")
        lines.append(f"#$ -pe smp {p.cpus_per_task}")
        lines.append(f"#$ -l h_vmem={p.mem_gb}G")
        lines.append(f"#$ -l h_rt={p.walltime}")
    elif sched == "pbs":
        lines.append(f"#PBS -N {job_name}")
        lines.append("#PBS -j oe")
        gpu_clause = f":ngpus={p.gpus}" if p.gpus > 0 else ""
        lines.append(f"#PBS -l select=1:ncpus={p.cpus_per_task}:mem={p.mem_gb}gb{gpu_clause}")
        lines.append(f"#PBS -l walltime={p.walltime}")

    for directive in p.extra_directives:
        if directive.strip():
            lines.append(directive.strip())

    lines.append("")
    lines.append("set -euo pipefail")
    for mod in p.module_loads:
        if mod.strip():
            lines.append(f"module load {mod.strip()}")
    if p.env_activate.strip():
        lines.append(p.env_activate.strip())
    if p.remote_pipeline_root.strip():
        lines.append(f'cd "{p.remote_pipeline_root.strip()}"')
    lines.append("")

    extra_str = (" " + " ".join(str(a) for a in extra_cli_args)) if extra_cli_args else ""
    for step in steps:
        lines.append(f'behavior-pipeline step {step} --config "{remote_config_path}"{extra_str}')

    return "\n".join(lines) + "\n"


def test_compute_profile(profile_dict: Dict[str, Any]) -> Dict[str, Any]:
    try:
        import behavior_pipeline.compute as _compute  # type: ignore

        raw_res = _compute.test_compute_profile(_coerce_peer_profile(profile_dict))
        if isinstance(raw_res, dict) and not raw_res.get("message"):
            details: List[str] = []
            if "ssh_reachable" in raw_res:
                details.append(f"SSH={'OK' if raw_res['ssh_reachable'] else 'UNREACHABLE'}")
            if raw_res.get("free_gb") is not None:
                details.append(f"Free disk={raw_res['free_gb']} GiB")
            if isinstance(raw_res.get("gpus"), list):
                details.append(f"GPUs={len(raw_res['gpus'])}")
            if "scheduler_available" in raw_res:
                details.append(f"Scheduler={'OK' if raw_res['scheduler_available'] else 'MISSING'}")
            if "pipeline_available" in raw_res:
                details.append(f"Pipeline CLI={'OK' if raw_res['pipeline_available'] else 'MISSING'}")
            errs = raw_res.get("errors") or []
            if errs:
                details.append("Errors: " + "; ".join(str(e) for e in errs))
            raw_res = {
                **raw_res,
                "message": " | ".join(details) if details else ("Profile diagnostic passed." if raw_res.get("ok") else "Profile diagnostic failed."),
            }
        return raw_res
    except (ImportError, AttributeError):
        pass

    p = FallbackComputeProfile.from_dict(profile_dict)
    if p.kind == "local":
        return {
            "ok": True,
            "kind": "local",
            "python": sys.executable,
            "ffmpeg": bool(shutil.which("ffmpeg")),
            "gpus": query_local_gpus().get("gpus", []),
            "message": "Local execution profile verified.",
        }

    if not p.host:
        return {"ok": False, "kind": p.kind, "message": "SSH host is not configured."}

    target = f"{p.user}@{p.host}" if p.user else p.host
    ssh_cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-p", str(p.port)]
    if p.ssh_key_path:
        ssh_cmd.extend(["-i", p.ssh_key_path])
    probe_script = (
        "echo READY; "
        "df -Pk . | tail -n 1; "
        "command -v sbatch || command -v qsub || echo NO_SCHEDULER; "
        "command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo NO_GPU"
    )
    ssh_cmd.extend([target, probe_script])
    try:
        res = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=15)
        return {
            "ok": res.returncode == 0,
            "kind": p.kind,
            "host": p.host,
            "return_code": res.returncode,
            "stdout": res.stdout.strip(),
            "stderr": res.stderr.strip(),
            "message": "SSH diagnostic probe succeeded." if res.returncode == 0 else (res.stderr.strip() or "SSH probe failed."),
        }
    except Exception as exc:
        return {"ok": False, "kind": p.kind, "host": p.host, "message": str(exc)}


def select_untracked_trials(
    local_data_root: Path,
    model_tag: str,
    budget_gb: Optional[float] = None,
    per_group: Optional[int] = None,
    cfg: Optional[dict] = None,
) -> Dict[str, Any]:
    if budget_gb is not None and per_group is not None:
        raise ValueError("budget_gb and per_group are mutually exclusive.")

    try:
        import inspect
        import behavior_pipeline.compute as _compute  # type: ignore

        sig = inspect.signature(_compute.select_untracked_trials)
        kwargs: Dict[str, Any] = {
            "local_data_root": Path(local_data_root),
            "model_tag": model_tag,
            "budget_gb": budget_gb,
            "per_group": per_group,
        }
        if "cfg" in sig.parameters:
            kwargs["cfg"] = cfg
        res = _compute.select_untracked_trials(**kwargs)
        return {
            "selected": [str(p) for p in res.get("selected", [])],
            "total_untracked": int(res.get("total_untracked", 0)),
            "selected_bytes": int(res.get("selected_bytes", 0)),
            "remaining": int(res.get("remaining", 0)),
        }
    except (ImportError, AttributeError):
        pass

    root = Path(local_data_root).resolve()
    if cfg is not None:
        all_trials = get_configured_trial_dirs(root, cfg, strict=False)
    else:
        all_trials = [t for t in get_trial_dirs(root) if not (t / ".preflight_failed").exists()]
    untracked: List[Tuple[Path, int]] = []
    for tdir in all_trials:
        pose3d_dir = trial_pose3d_dir(tdir, model_tag)
        has_valid_3d = any(
            c.is_file() and c.stat().st_size > 0 for c in pose3d_dir.glob("*.csv")
        ) if pose3d_dir.exists() else False
        if not has_valid_3d:
            vid_bytes = sum(
                f.stat().st_size
                for f in tdir.iterdir()
                if f.is_file() and f.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}
            )
            untracked.append((tdir, vid_bytes))

    selected: List[Path] = []
    selected_bytes = 0
    if budget_gb is not None:
        cap_bytes = int(float(budget_gb) * (1024 ** 3))
        for tdir, sz in untracked:
            if selected and selected_bytes + sz > cap_bytes:
                continue
            if sz <= cap_bytes or not selected:
                selected.append(tdir)
                selected_bytes += sz
    elif per_group is not None:
        limit_n = max(1, int(per_group))
        counts_by_parent: Dict[str, int] = {}
        for tdir, sz in untracked:
            grp = str(tdir.parent)
            if counts_by_parent.get(grp, 0) < limit_n:
                counts_by_parent[grp] = counts_by_parent.get(grp, 0) + 1
                selected.append(tdir)
                selected_bytes += sz
    else:
        for tdir, sz in untracked:
            selected.append(tdir)
            selected_bytes += sz

    return {
        "selected": [str(p) for p in selected],
        "total_untracked": len(untracked),
        "selected_bytes": selected_bytes,
        "remaining": max(0, len(untracked) - len(selected)),
    }


def cleanup_remote_tracked_videos(
    profile_dict: Dict[str, Any],
    model_tag: str,
    confirm_delete: bool = False,
    on_log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    try:
        from behavior_pipeline.compute import ssh_sync as _ss  # type: ignore

        try:
            res = _ss.cleanup_remote_tracked_videos(
                profile=_coerce_peer_profile(profile_dict),
                model_tag=model_tag,
                confirm_delete=bool(confirm_delete),
                on_log=on_log,
            )
            if isinstance(res, dict):
                would_free = int(res.get("would_free_bytes", res.get("freed_bytes", 0)) or 0)
                freed_now = int(res.get("freed_bytes", 0) or 0)
                return {
                    **res,
                    "would_free_bytes": would_free,
                    "freed_bytes": freed_now,
                }
            return res
        except ValueError as exc:
            return {
                "ok": False,
                "dry_run": not confirm_delete,
                "files": [],
                "would_free_bytes": 0,
                "freed_bytes": 0,
                "message": str(exc),
                "error": str(exc),
            }
    except (ImportError, AttributeError):
        pass

    p = FallbackComputeProfile.from_dict(profile_dict)
    if p.kind == "local" or not p.host or not p.remote_data_root:
        msg = "Select an SSH or HPC profile with remote_data_root configured."
        return {
            "ok": False,
            "dry_run": not confirm_delete,
            "files": [],
            "would_free_bytes": 0,
            "freed_bytes": 0,
            "message": msg,
            "error": msg,
        }

    target = f"{p.user}@{p.host}" if p.user else p.host
    ssh_cmd = ["ssh", "-o", "BatchMode=yes", "-p", str(p.port)]
    if p.ssh_key_path:
        ssh_cmd.extend(["-i", p.ssh_key_path])

    action_cmd = 'rm -f "$vid"' if confirm_delete else "true"
    remote_sh = (
        f'ROOT="{p.remote_data_root}"; TAG="{model_tag}"; '
        'find "$ROOT" -type d -name "$TAG" | while read -r tagdir; do '
        '  case "$tagdir" in */pose-3d/*) '
        '    tdir="$(dirname "$(dirname "$tagdir")")"; '
        '    has_csv=$(find "$tagdir" -maxdepth 1 -name "*.csv" -size +0c | head -n 1); '
        '    if [ -n "$has_csv" ]; then '
        '      find "$tdir" -maxdepth 1 -type f \\( -iname "*.mp4" -o -iname "*.avi" -o -iname "*.mkv" -o -iname "*.mov" \\) | while read -r vid; do '
        '        sz=$(stat -c %s "$vid" 2>/dev/null || echo 0); '
        f'       echo "$sz|$vid"; {action_cmd}; '
        "      done; "
        "    fi ;; "
        "  esac; "
        "done"
    )
    res = subprocess.run([*ssh_cmd, target, remote_sh], capture_output=True, text=True, timeout=60)
    files: List[str] = []
    freed = 0
    for line in res.stdout.splitlines():
        if "|" in line:
            sz_s, path_s = line.split("|", 1)
            files.append(path_s.strip())
            try:
                freed += int(sz_s.strip())
            except ValueError:
                pass
    if on_log:
        mode_lbl = "Deleted" if confirm_delete else "Dry-run identified"
        on_log(f"{mode_lbl} {len(files)} remote video(s) ({freed} bytes).")
    return {
        "ok": res.returncode == 0,
        "dry_run": not confirm_delete,
        "files": files,
        "would_free_bytes": freed,
        "freed_bytes": freed if confirm_delete else 0,
        "stderr": res.stderr.strip(),
    }


def query_local_gpus() -> Dict[str, Any]:
    """Query `nvidia-smi` for local GPU utilization and memory telemetry."""
    if not shutil.which("nvidia-smi"):
        return {"available": False, "gpus": []}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=6,
            stderr=subprocess.DEVNULL,
        )
        gpus: List[Dict[str, Any]] = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            gpus.append(
                {
                    "index": parts[0],
                    "name": parts[1],
                    "utilization_pct": int(parts[2]) if parts[2].isdigit() else 0,
                    "memory_used_mib": int(parts[3]) if parts[3].isdigit() else 0,
                    "memory_free_mib": int(parts[4]) if parts[4].isdigit() else 0,
                    "memory_total_mib": int(parts[5]) if parts[5].isdigit() else 0,
                    "temperature_c": int(parts[6]) if len(parts) > 6 and parts[6].isdigit() else None,
                }
            )
        return {"available": bool(gpus), "gpus": gpus}
    except Exception:
        return {"available": False, "gpus": []}


# -- Conda Environments & WSL2 DALI Patch -------------------------------------


def _default_env_registry_path(registry_path: Optional[Path] = None) -> Path:
    if registry_path is not None:
        return Path(registry_path)
    env_override = os.environ.get("BEHAVIOR_ENV_REGISTRY")
    if env_override:
        return Path(env_override)
    return Path.home() / ".behavior_pipeline_envs.json"


def _normalize_peer_env_inspection(raw: Dict[str, Any], reg: Path) -> Dict[str, Any]:
    discovered: List[Dict[str, str]] = []
    if isinstance(raw.get("discovered_envs"), list):
        discovered = list(raw["discovered_envs"])
    elif isinstance(raw.get("conda_envs"), list):
        for item in raw["conda_envs"]:
            if isinstance(item, dict):
                prefix = str(item.get("prefix") or item.get("path") or "")
                name = str(item.get("name") or (Path(prefix).name if prefix else ""))
                py = str(
                    item.get("python_path")
                    or item.get("python")
                    or (Path(prefix) / ("python.exe" if os.name == "nt" else "bin/python") if prefix else "")
                )
                discovered.append({"name": name, "prefix": prefix, "python_path": py})
            elif isinstance(item, (str, Path)):
                p_obj = Path(item)
                py = str(p_obj / ("python.exe" if os.name == "nt" else "bin/python"))
                discovered.append({"name": p_obj.name, "prefix": str(p_obj), "python_path": py})

    default_role_specs = (
        ("lightning-pose", "Lightning Pose + EKS (bp_lightning-pose-eks)", True),
        ("anipose", "Anipose 3D Calibration & Triangulation (bp_anipose)", True),
        ("DEEPLABCUT", "DeepLabCut Legacy GUI (Optional)", False),
    )
    roles: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw.get("roles"), dict):
        roles = dict(raw["roles"])
    else:
        raw_mappings = raw.get("mappings") if isinstance(raw.get("mappings"), dict) else {}
        for role_key, default_label, default_req in default_role_specs:
            m = raw_mappings.get(role_key) or {}
            py_path = str(m.get("python_path") or m.get("path") or "")
            exists = bool(m["valid"]) if "valid" in m else bool(py_path and Path(py_path).exists())
            roles[role_key] = {
                "role": role_key,
                "label": str(m.get("label") or m.get("display_name") or default_label),
                "required": bool(m.get("required", default_req)),
                "name": str(m.get("name") or ""),
                "python_path": py_path,
                "exists": exists,
            }

    ff_obj = raw.get("ffmpeg")
    ffmpeg_ok = bool(ff_obj.get("available")) if isinstance(ff_obj, dict) else bool(raw.get("ffmpeg_available", shutil.which("ffmpeg")))
    fp_obj = raw.get("ffprobe")
    ffprobe_ok = bool(fp_obj.get("available")) if isinstance(fp_obj, dict) else bool(raw.get("ffprobe_available", shutil.which("ffprobe")))
    conda_ok = bool(raw.get("conda_available", bool(discovered) or bool(shutil.which("conda"))))

    live_gpus_by_idx = {str(g.get("index")): g for g in query_local_gpus().get("gpus", [])}
    normalized_gpus: List[Dict[str, Any]] = []
    raw_gpus = raw.get("gpus") if isinstance(raw.get("gpus"), list) else list(live_gpus_by_idx.values())
    for idx_pos, g in enumerate(raw_gpus):
        if not isinstance(g, dict):
            continue
        g_idx = str(g.get("index", idx_pos))
        live = live_gpus_by_idx.get(g_idx, {})
        total_mib = int(g.get("memory_total_mib") if g.get("memory_total_mib") is not None else (g.get("memory_total_mb") or live.get("memory_total_mib") or 0))
        free_mib = int(g.get("memory_free_mib") if g.get("memory_free_mib") is not None else (g.get("memory_free_mb") or live.get("memory_free_mib") or 0))
        used_mib = int(g.get("memory_used_mib") if g.get("memory_used_mib") is not None else live.get("memory_used_mib", max(0, total_mib - free_mib)))
        util_pct = int(g.get("utilization_pct") if g.get("utilization_pct") is not None else live.get("utilization_pct", 0))
        temp_c = g.get("temperature_c") if g.get("temperature_c") is not None else live.get("temperature_c")
        normalized_gpus.append(
            {
                "index": g_idx,
                "name": str(g.get("name") or live.get("name") or "GPU"),
                "utilization_pct": util_pct,
                "memory_used_mib": used_mib,
                "memory_free_mib": free_mib,
                "memory_total_mib": total_mib,
                "temperature_c": temp_c,
            }
        )

    is_wsl2 = bool(raw.get("is_wsl2", False))
    host_platform = str(raw.get("host_platform") or ("wsl2" if is_wsl2 else sys.platform))

    return {
        "registry_path": str(raw.get("registry_path") or reg),
        "conda_available": conda_ok,
        "ffmpeg_available": ffmpeg_ok,
        "ffprobe_available": ffprobe_ok,
        "is_wsl2": is_wsl2,
        "host_platform": host_platform,
        "discovered_envs": discovered,
        "roles": roles,
        "gpus": normalized_gpus,
    }


def inspect_environments(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    reg = _default_env_registry_path(registry_path)
    try:
        from behavior_pipeline.compute import env_manager as _em  # type: ignore

        raw = _em.inspect_environments(registry_path=reg)
        if isinstance(raw, dict):
            return _normalize_peer_env_inspection(raw, reg)
    except (ImportError, AttributeError):
        pass

    discovered: List[Dict[str, str]] = []
    if shutil.which("conda"):
        try:
            res = subprocess.run(
                ["conda", "env", "list", "--json"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode == 0:
                for p in json.loads(res.stdout).get("envs", []):
                    p_obj = Path(p)
                    py = p_obj / ("python.exe" if os.name == "nt" else "bin/python")
                    discovered.append(
                        {
                            "name": p_obj.name,
                            "prefix": str(p_obj),
                            "python_path": str(py),
                        }
                    )
        except Exception:
            pass

    mappings: Dict[str, Any] = {}
    if reg.exists():
        try:
            mappings = json.loads(reg.read_text(encoding="utf-8"))
        except Exception:
            mappings = {}

    roles = {}
    for role_key, label, required in (
        ("lightning-pose", "Lightning Pose + EKS (bp_lightning-pose-eks)", True),
        ("anipose", "Anipose 3D Calibration & Triangulation (bp_anipose)", True),
        ("DEEPLABCUT", "DeepLabCut Legacy GUI (Optional)", False),
    ):
        mapped = mappings.get(role_key) or {}
        py_path = mapped.get("path", "")
        roles[role_key] = {
            "role": role_key,
            "label": label,
            "required": required,
            "name": mapped.get("name", ""),
            "python_path": py_path,
            "exists": bool(py_path and Path(py_path).exists()),
        }

    is_wsl2_fb = bool(os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"))
    return {
        "registry_path": str(reg),
        "conda_available": bool(shutil.which("conda")),
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "ffprobe_available": bool(shutil.which("ffprobe")),
        "is_wsl2": is_wsl2_fb,
        "host_platform": "wsl2" if is_wsl2_fb else sys.platform,
        "discovered_envs": discovered,
        "roles": roles,
        "gpus": query_local_gpus().get("gpus", []),
    }


def map_environment(
    role_key: str,
    python_path: str,
    env_name: Optional[str] = None,
    registry_path: Optional[Path] = None,
) -> Dict[str, Any]:
    reg = _default_env_registry_path(registry_path)
    try:
        from behavior_pipeline.compute import env_manager as _em  # type: ignore

        return _em.map_environment(
            role_key=role_key,
            python_path=python_path,
            env_name=env_name,
            registry_path=reg,
        )
    except (ImportError, AttributeError):
        pass

    valid_roles = {"lightning-pose", "anipose", "DEEPLABCUT"}
    if role_key not in valid_roles:
        raise ValueError(f"Unsupported environment role {role_key!r}. Expected one of {sorted(valid_roles)}.")

    data: Dict[str, Any] = {}
    if reg.exists():
        try:
            data = json.loads(reg.read_text(encoding="utf-8"))
        except Exception:
            data = {}

    inferred_name = env_name or Path(python_path).parent.parent.name or role_key
    data[role_key] = {"name": inferred_name, "path": str(python_path)}
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"ok": True, "role": role_key, "mapping": data[role_key], "registry_path": str(reg)}


def provision_environment(
    role_key: str,
    on_log: Optional[Callable[[str], None]] = None,
    registry_path: Optional[Path] = None,
) -> Dict[str, Any]:
    reg = _default_env_registry_path(registry_path)
    try:
        from behavior_pipeline.compute import env_manager as _em  # type: ignore

        res = _em.provision_environment(role_key=role_key, on_log=on_log, registry_path=reg)
        if isinstance(res, dict) and res.get("ok") is False:
            raise RuntimeError(str(res.get("error") or res.get("stderr") or f"Failed to provision environment '{role_key}'."))
        return res
    except (ImportError, AttributeError):
        pass

    spec_map = {
        "lightning-pose": ("bp_lightning-pose-eks", ["lightning-pose", "ensemble-kalman-smoother", "numpy<2.0.0"]),
        "anipose": ("bp_anipose", ["anipose", "tables", "numpy<2.0.0"]),
        "DEEPLABCUT": ("bp_deeplabcut", ["deeplabcut[gui]", "tensorflow", "numpy<2.0.0"]),
    }
    if role_key not in spec_map:
        raise ValueError(f"Unknown environment role: {role_key!r}")
    if not shutil.which("conda"):
        raise RuntimeError("Conda executable was not found on PATH.")

    env_name, pkgs = spec_map[role_key]
    if on_log:
        on_log(f"Creating Conda environment '{env_name}' (Python 3.10)...")
    subprocess.run(["conda", "create", "-n", env_name, "python=3.10", "-y"], check=True)
    if on_log:
        on_log(f"Installing packages into '{env_name}': {', '.join(pkgs)}")
    subprocess.run(["conda", "run", "-n", env_name, "pip", "install", *pkgs], check=True)

    info = inspect_environments(registry_path=reg)
    py_path = f"conda run -n {env_name} python"
    for item in info.get("discovered_envs", []):
        if item.get("name") == env_name:
            py_path = item["python_path"]
            break
    return map_environment(role_key=role_key, python_path=py_path, env_name=env_name, registry_path=reg)


def _locate_dali_py(registry_path: Optional[Path] = None) -> Optional[Path]:
    reg = _default_env_registry_path(registry_path)
    if reg.exists():
        try:
            mappings = json.loads(reg.read_text(encoding="utf-8"))
            lp_py = (mappings.get("lightning-pose") or {}).get("path")
            if lp_py and Path(lp_py).exists():
                env_root = Path(lp_py).resolve().parent.parent
                candidates = list(env_root.glob("lib/python*/site-packages/lightning_pose/data/dali.py")) + list(
                    env_root.glob("Lib/site-packages/lightning_pose/data/dali.py")
                )
                if candidates:
                    return candidates[0]
        except Exception:
            pass
    return None


def _normalize_dali_status_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    dali_p = raw.get("dali_path") or raw.get("dali_py_path")
    state_val = str(raw.get("state") or ("patched" if raw.get("patched") else "unknown"))
    patched = bool(raw.get("patched") or state_val in ("patched", "correct"))
    available = bool(raw.get("available")) if "available" in raw else bool(dali_p and state_val not in ("not_found", "unmapped"))
    msg = str(
        raw.get("message")
        or raw.get("error")
        or ("WSL2 CPU video reader patch active." if patched else f"DALI reader state: {state_val}.")
    )
    return {
        **raw,
        "available": available,
        "patched": patched,
        "state": state_val,
        "dali_path": dali_p,
        "message": msg,
    }


def get_wsl2_dali_status(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    reg = _default_env_registry_path(registry_path)
    try:
        from behavior_pipeline.compute import env_manager as _em  # type: ignore

        raw = _em.get_wsl2_dali_status(registry_path=reg)
        if isinstance(raw, dict):
            return _normalize_dali_status_dict(raw)
        return raw
    except (ImportError, AttributeError):
        pass

    dali_path = _locate_dali_py(reg)
    if dali_path is None or not dali_path.exists():
        return {
            "available": False,
            "patched": False,
            "state": "not_found",
            "dali_path": None,
            "message": "Lightning Pose dali.py was not located in the mapped environment.",
        }
    text = dali_path.read_text(encoding="utf-8")
    patched = "fn.experimental.readers.video(" in text and 'device="cpu"' in text
    state = "patched" if patched else ("original" if "fn.readers.video(" in text else "unknown")
    return {
        "available": True,
        "patched": patched,
        "state": state,
        "dali_path": str(dali_path),
        "message": "WSL2 CPU video reader patch active." if patched else "Using standard DALI GPU NVDEC video reader.",
    }


def set_wsl2_dali_patch(enable: bool, registry_path: Optional[Path] = None) -> Dict[str, Any]:
    reg = _default_env_registry_path(registry_path)
    try:
        from behavior_pipeline.compute import env_manager as _em  # type: ignore

        res = _em.set_wsl2_dali_patch(enable=bool(enable), registry_path=reg)
        if isinstance(res, dict):
            if res.get("ok") is False:
                raise RuntimeError(str(res.get("error") or res.get("message") or "Failed to update WSL2 DALI patch."))
            return _normalize_dali_status_dict(res)
        return res
    except (ImportError, AttributeError):
        pass

    dali_path = _locate_dali_py(reg)
    if dali_path is None or not dali_path.exists():
        raise FileNotFoundError("Cannot locate lightning_pose/data/dali.py in mapped environment.")

    # Reuse the canonical patch script logic from scripts/patch_dali_wsl2.py when present
    repo_script = Path(__file__).resolve().parents[3] / "scripts" / "patch_dali_wsl2.py"
    if repo_script.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location("_bp_dali_patch", repo_script)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            if enable:
                mod.apply_patch(dali_path)
            else:
                mod.revert_patch(dali_path)
            return get_wsl2_dali_status(registry_path=reg)

    raise RuntimeError("DALI patch helper script was not found.")


# -- Remote HPC Environments, SSH ControlMaster & Detached Sessions -----------


def inspect_remote_environments(profile_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Inspect Conda environments, pipeline role mappings, GPUs, and tmux on a remote host."""
    pid = str((profile_dict or {}).get("id") or "")
    host = str((profile_dict or {}).get("host") or "")
    try:
        from behavior_pipeline.compute import ssh_sync as _ss  # type: ignore

        prof = _coerce_peer_profile(profile_dict)
        res = _ss.discover_remote_conda_envs(prof)
        return {
            "ok": bool(res.get("ok", False)),
            "profile_id": str(res.get("profile_id") or pid),
            "host": str(res.get("host") or host),
            "conda_available": bool(res.get("conda_available", False)),
            "tmux_available": bool(res.get("tmux_available", False)),
            "discovered_envs": list(res.get("discovered_envs") or []),
            "roles": dict(res.get("roles") or {}),
            "gpus": list(res.get("gpus") or []),
            "error": res.get("error"),
        }
    except Exception as exc:
        return {
            "ok": False,
            "profile_id": pid,
            "host": host,
            "conda_available": False,
            "tmux_available": False,
            "discovered_envs": [],
            "roles": {},
            "gpus": [],
            "error": str(exc),
        }


def save_remote_environment_mapping(
    profile_dict: Dict[str, Any],
    role: str,
    python_path: str,
) -> Dict[str, Any]:
    """Persist a pipeline role mapping to ``~/.behavior_pipeline_envs.json`` on the remote host."""
    from behavior_pipeline.compute import ssh_sync as _ss  # type: ignore

    prof = _coerce_peer_profile(profile_dict)
    return _ss.save_remote_conda_role(prof, role=role, python_path=python_path)


def check_profile_session_status(profile_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Check multiplexed SSH session health, tmux availability, and scheduler availability."""
    pid = str((profile_dict or {}).get("id") or "local")
    kind = str((profile_dict or {}).get("kind") or "local")
    try:
        from behavior_pipeline.compute import ssh_sync as _ss  # type: ignore

        prof = _coerce_peer_profile(profile_dict)
        res = _ss.check_master_connection(prof)
        return {
            "ok": bool(res.get("ok", True)),
            "profile_id": str(res.get("profile_id") or pid),
            "kind": str(res.get("kind") or kind),
            "connected": bool(res.get("connected", False)),
            "multiplex_active": bool(res.get("multiplex_active", False)),
            "socket_path": str(res.get("socket_path") or ""),
            "interactive_login_cmd": str(res.get("interactive_login_cmd") or ""),
            "tmux_available": bool(res.get("tmux_available", False)),
            "scheduler_available": bool(res.get("scheduler_available", False)),
            "message": str(res.get("message") or ""),
        }
    except Exception as exc:
        return {
            "ok": False,
            "profile_id": pid,
            "kind": kind,
            "connected": False,
            "multiplex_active": False,
            "socket_path": "",
            "interactive_login_cmd": "",
            "tmux_available": False,
            "scheduler_available": False,
            "message": str(exc),
        }


def connect_profile_session(profile_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Attempt non-interactive SSH ControlMaster connection or return the 2FA login command."""
    try:
        from behavior_pipeline.compute import ssh_sync as _ss  # type: ignore

        prof = _coerce_peer_profile(profile_dict)
        if prof.kind == "local":
            return {
                "ok": True,
                "connected": True,
                "multiplex_active": False,
                "auth_required": False,
                "socket_path": "",
                "interactive_login_cmd": "",
                "message": "Local execution profile does not require an SSH session.",
            }
        if not prof.host:
            return {
                "ok": False,
                "connected": False,
                "multiplex_active": False,
                "auth_required": False,
                "socket_path": "",
                "interactive_login_cmd": "",
                "message": "SSH host is not configured.",
            }

        sock = _ss.control_socket_path(prof)
        login_cmd = _ss.interactive_login_command(prof, socket_path=sock)

        status = _ss.check_master_connection(prof, socket_path=sock)
        if status.get("connected") and status.get("multiplex_active"):
            return {
                "ok": True,
                "connected": True,
                "multiplex_active": True,
                "auth_required": False,
                "socket_path": sock,
                "interactive_login_cmd": login_cmd,
                "message": "Multiplexed SSH session is already active.",
            }

        opened = _ss.open_master_connection(prof, socket_path=sock)
        if opened.get("ok"):
            return {
                "ok": True,
                "connected": True,
                "multiplex_active": True,
                "auth_required": False,
                "socket_path": sock,
                "interactive_login_cmd": login_cmd,
                "message": "Multiplexed SSH session established (12h persistence).",
            }

        stderr_raw = str(opened.get("stderr") or "").strip()
        stderr_lower = stderr_raw.lower()
        net_errors = (
            "could not resolve",
            "name or service not known",
            "connection refused",
            "no route to host",
            "network is unreachable",
            "operation timed out",
            "connection timed out",
        )
        auth_keywords = (
            "permission denied",
            "publickey",
            "password",
            "keyboard-interactive",
            "verification",
            "passphrase",
            "authentication",
            "duo",
        )
        is_net_err = any(token in stderr_lower for token in net_errors)
        auth_required = any(token in stderr_lower for token in auth_keywords) or not is_net_err
        msg = (
            "Interactive authentication (password or 2FA) is required. "
            "Authenticate once in your terminal; this Web UI reuses the multiplexed SSH socket for 12 hours."
            if auth_required
            else (stderr_raw or "Failed to connect to remote SSH host.")
        )
        return {
            "ok": False,
            "connected": False,
            "multiplex_active": False,
            "auth_required": auth_required,
            "socket_path": sock,
            "interactive_login_cmd": login_cmd,
            "message": msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "connected": False,
            "multiplex_active": False,
            "auth_required": False,
            "socket_path": "",
            "interactive_login_cmd": "",
            "message": str(exc),
        }


def disconnect_profile_session(profile_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Close an active OpenSSH ControlMaster socket for a remote profile."""
    try:
        from behavior_pipeline.compute import ssh_sync as _ss  # type: ignore

        prof = _coerce_peer_profile(profile_dict)
        if prof.kind == "local" or not prof.host:
            return {
                "ok": True,
                "socket_path": "",
                "message": "No active SSH session.",
            }
        closed = _ss.close_master_connection(prof)
        sock = str(closed.get("socket_path") or "")
        stderr_str = str(closed.get("stderr") or "").strip()
        already_closed = any(
            phrase in stderr_str.lower()
            for phrase in ("no such file", "not running", "control socket connect")
        )
        ok_flag = bool(closed.get("ok")) or already_closed
        msg = (
            "Multiplexed SSH session disconnected."
            if closed.get("ok")
            else ("No active multiplexed SSH session was open." if already_closed else (stderr_str or "Failed to close SSH session."))
        )
        return {
            "ok": ok_flag,
            "socket_path": sock,
            "message": msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "socket_path": "",
            "message": str(exc),
        }


def launch_detached_remote_session(
    profile_dict: Dict[str, Any],
    *,
    steps: List[str],
    local_analysis_root: Optional[Path] = None,
    config_dict: Optional[Dict[str, Any]] = None,
    extra_cli_args: Optional[List[str]] = None,
    job_name: str = "bp_run",
    sync_before_submit: bool = True,
    trial_rel_paths: Optional[List[str]] = None,
    session_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Optionally synchronize workspace inputs and launch a disconnect-safe Slurm or detached tmux session.
    """
    pid = str((profile_dict or {}).get("id") or "")
    cleaned_steps = [str(s).strip() for s in (steps or []) if str(s).strip()]
    if not cleaned_steps:
        return {
            "ok": False,
            "session_id": "",
            "profile_id": pid,
            "mode": str(session_mode or (profile_dict or {}).get("session_mode") or "auto"),
            "remote_job_id": None,
            "tmux_session": None,
            "tmux_attach_cmd": None,
            "remote_script_path": "",
            "remote_log_path": "",
            "status": "FAILED",
            "error": "At least one pipeline step is required.",
        }

    try:
        from behavior_pipeline.compute import backlog_runner as _br  # type: ignore
        from behavior_pipeline.compute import ssh_sync as _ss  # type: ignore

        prof = _coerce_peer_profile(profile_dict)
        if prof.kind not in {"ssh", "hpc"} or not prof.host:
            return {
                "ok": False,
                "session_id": "",
                "profile_id": prof.id,
                "mode": prof.session_mode,
                "remote_job_id": None,
                "tmux_session": None,
                "tmux_attach_cmd": None,
                "remote_script_path": "",
                "remote_log_path": "",
                "status": "FAILED",
                "error": "Select an SSH or HPC compute profile with a configured host.",
            }

        remote_root = prof.remote_data_root.rstrip("/") if prof.remote_data_root else ""
        remote_config_path = f"{remote_root}/config.yml" if remote_root else "config.yml"

        if (
            sync_before_submit
            and local_analysis_root is not None
            and Path(local_analysis_root).exists()
            and remote_root
        ):
            local_root = Path(local_analysis_root).resolve()
            trial_dirs: List[Path] = []
            if trial_rel_paths:
                for rel in trial_rel_paths:
                    cand = (local_root / rel).resolve()
                    if cand.is_dir():
                        trial_dirs.append(cand)
            elif any(
                s in {"predict", "eks", "eks2anipose", "triangulate", "label-videos", "visualize-3d"}
                for s in cleaned_steps
            ):
                trial_dirs = get_configured_trial_dirs(local_root, config_dict or {}, strict=False)

            sync_res = _ss.sync_trials_to_remote(
                prof,
                local_root,
                trial_dirs,
                include_projects=True,
                include_calibration=True,
                dry_run=False,
            )
            if not sync_res.get("ok"):
                err_msg = "; ".join(sync_res.get("errors") or []) or "Failed to synchronize data to remote host."
                return {
                    "ok": False,
                    "session_id": "",
                    "profile_id": prof.id,
                    "mode": str(session_mode or prof.session_mode),
                    "remote_job_id": None,
                    "tmux_session": None,
                    "tmux_attach_cmd": None,
                    "remote_script_path": "",
                    "remote_log_path": "",
                    "status": "FAILED",
                    "error": err_msg,
                }

        raw_job_name = str(job_name or "bp_run").strip() or "bp_run"
        effective_job_name = raw_job_name if raw_job_name.startswith("bp_") else f"bp_{raw_job_name}"
        effective_mode = session_mode or prof.session_mode

        sub_res = _br.submit_remote_job(
            prof,
            steps=cleaned_steps,
            remote_config_path=remote_config_path,
            extra_cli_args=extra_cli_args,
            job_name=effective_job_name,
            session_mode=effective_mode,
        )
        if not sub_res.get("ok") or not sub_res.get("job_id"):
            return {
                "ok": False,
                "session_id": "",
                "profile_id": prof.id,
                "mode": str(sub_res.get("mode") or sub_res.get("scheduler") or effective_mode),
                "remote_job_id": None,
                "tmux_session": sub_res.get("tmux_session"),
                "tmux_attach_cmd": sub_res.get("tmux_attach_cmd"),
                "remote_script_path": str(sub_res.get("remote_script_path") or ""),
                "remote_log_path": str(sub_res.get("remote_log_path") or ""),
                "status": "FAILED",
                "error": str(sub_res.get("stderr") or sub_res.get("error") or "Remote job submission failed."),
            }

        remote_job_id = str(sub_res["job_id"])
        resolved_mode = str(sub_res.get("mode") or sub_res.get("scheduler") or "slurm")
        session_id = f"{prof.id}:{remote_job_id}"
        return {
            "ok": True,
            "session_id": session_id,
            "profile_id": prof.id,
            "mode": resolved_mode,
            "remote_job_id": remote_job_id,
            "tmux_session": sub_res.get("tmux_session"),
            "tmux_attach_cmd": sub_res.get("tmux_attach_cmd"),
            "remote_script_path": str(sub_res.get("remote_script_path") or ""),
            "remote_log_path": str(sub_res.get("remote_log_path") or ""),
            "status": "RUNNING",
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "session_id": "",
            "profile_id": pid,
            "mode": str(session_mode or (profile_dict or {}).get("session_mode") or "auto"),
            "remote_job_id": None,
            "tmux_session": None,
            "tmux_attach_cmd": None,
            "remote_script_path": "",
            "remote_log_path": "",
            "status": "FAILED",
            "error": str(exc),
        }


def poll_and_discover_remote_sessions(
    profile_dict: Dict[str, Any],
    tracked_sessions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Poll tracked remote sessions for status updates and discover untracked ``bp_*`` tmux/Slurm sessions.
    """
    tracked = list(tracked_sessions or [])
    try:
        from behavior_pipeline.compute import backlog_runner as _br  # type: ignore

        prof = _coerce_peer_profile(profile_dict)
        if prof.kind not in {"ssh", "hpc"} or not prof.host:
            return {
                "ok": False,
                "updated_sessions": tracked,
                "discovered_untracked": [],
                "error": "Remote SSH/HPC profile with host is required.",
            }

        updated_sessions: List[Dict[str, Any]] = []
        tracked_job_ids: set[str] = set()
        single_poll = len(tracked) == 1

        for sess in tracked:
            rjid = str(sess.get("remote_job_id") or "")
            if rjid:
                tracked_job_ids.add(rjid)
            cur_status = str(sess.get("status") or "RUNNING").upper()
            if not rjid or (cur_status in _br.TERMINAL_JOB_STATES and not single_poll):
                updated_sessions.append(dict(sess))
                continue

            poll_res = _br.poll_remote_job(
                prof,
                rjid,
                mode=sess.get("mode"),
                remote_log_path=sess.get("remote_log_path"),
            )
            if poll_res.get("ok"):
                polled_state = str(poll_res.get("state") or "UNKNOWN")
                next_status = polled_state if polled_state != "UNKNOWN" else cur_status
                next_exit = (
                    str(poll_res["exit_code"])
                    if poll_res.get("exit_code") is not None
                    else sess.get("exit_code")
                )
                updated_sessions.append(
                    {
                        **sess,
                        "status": next_status,
                        "exit_code": next_exit,
                    }
                )
            else:
                updated_sessions.append(dict(sess))

        live_res = _br.discover_live_remote_sessions(prof)
        discovered_untracked: List[Dict[str, Any]] = []
        if live_res.get("ok"):
            jobs_dir = _br._remote_jobs_dir(prof)
            for item in live_res.get("sessions") or []:
                rjid = str(item.get("remote_job_id") or "")
                if not rjid or rjid in tracked_job_ids:
                    continue
                tracked_job_ids.add(rjid)
                mode_val = str(item.get("mode") or "slurm")
                name_val = str(item.get("name") or rjid)
                inferred_log = (
                    f"{jobs_dir}/{rjid}.out"
                    if mode_val == "tmux"
                    else f"{jobs_dir}/{name_val}_{rjid}.out"
                )
                discovered_untracked.append(
                    {
                        "session_id": f"{prof.id}:{rjid}",
                        "profile_id": prof.id,
                        "remote_job_id": rjid,
                        "name": name_val,
                        "mode": mode_val,
                        "tmux_session": rjid if mode_val == "tmux" else None,
                        "tmux_attach_cmd": item.get("tmux_attach_cmd"),
                        "remote_script_path": None,
                        "remote_log_path": inferred_log,
                        "steps": [],
                        "status": str(item.get("state") or "RUNNING"),
                        "exit_code": None,
                        "elapsed": item.get("elapsed"),
                        "summary": {
                            "discovered": True,
                            "name": name_val,
                            "elapsed": item.get("elapsed"),
                            "tmux_attach_cmd": item.get("tmux_attach_cmd"),
                        },
                    }
                )

        return {
            "ok": True,
            "updated_sessions": updated_sessions,
            "discovered_untracked": discovered_untracked,
            "error": live_res.get("error") if not live_res.get("ok") else None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "updated_sessions": tracked,
            "discovered_untracked": [],
            "error": str(exc),
        }


def read_remote_session_logs(
    profile_dict: Dict[str, Any],
    session_dict: Dict[str, Any],
    tail_lines: int = 160,
) -> Dict[str, Any]:
    """Read tailed log output (or tmux pane capture) for a tracked remote session."""
    try:
        from behavior_pipeline.compute import backlog_runner as _br  # type: ignore

        prof = _coerce_peer_profile(profile_dict)
        rjid = str(
            (session_dict or {}).get("remote_job_id")
            or (session_dict or {}).get("tmux_session")
            or ""
        )
        mode_val = str((session_dict or {}).get("mode") or "slurm")
        log_path = (session_dict or {}).get("remote_log_path")
        res = _br.fetch_remote_job_logs(
            prof,
            job_id=rjid,
            mode=mode_val,
            remote_log_path=log_path,
            tail_lines=int(tail_lines),
        )
        return {
            "ok": bool(res.get("ok", False)),
            "lines": str(res.get("lines") or ""),
            "remote_log_path": str(res.get("remote_log_path") or log_path or ""),
            "tmux_attach_cmd": res.get("tmux_attach_cmd"),
            "error": res.get("error"),
        }
    except Exception as exc:
        return {
            "ok": False,
            "lines": "",
            "remote_log_path": str((session_dict or {}).get("remote_log_path") or ""),
            "tmux_attach_cmd": None,
            "error": str(exc),
        }


def pull_remote_session_results(
    profile_dict: Dict[str, Any],
    local_analysis_root: Path,
) -> Dict[str, Any]:
    """Download trained models, predictions, pose-3d CSVs, and state from the remote host."""
    log_lines: List[str] = []
    try:
        from behavior_pipeline.compute import ssh_sync as _ss  # type: ignore

        prof = _coerce_peer_profile(profile_dict)
        res = _ss.sync_results_from_remote(
            prof,
            local_data_root=Path(local_analysis_root),
            pull_models=True,
            dry_run=False,
            on_log=log_lines.append,
        )
        errs = [str(e) for e in (res.get("errors") or []) if str(e).strip()]
        err_text = "; ".join(errs) if errs else None
        return {
            "ok": bool(res.get("ok", False)),
            "stdout": "\n".join(log_lines),
            "stderr": err_text or "",
            "error": None if res.get("ok") else (err_text or "Failed to pull remote results."),
        }
    except Exception as exc:
        return {
            "ok": False,
            "stdout": "\n".join(log_lines),
            "stderr": str(exc),
            "error": str(exc),
        }


def cancel_detached_remote_session(
    profile_dict: Dict[str, Any],
    session_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Cancel a running Slurm or detached tmux session on the remote host."""
    cur_status = str((session_dict or {}).get("status") or "RUNNING")
    try:
        from behavior_pipeline.compute import backlog_runner as _br  # type: ignore

        prof = _coerce_peer_profile(profile_dict)
        rjid = str(
            (session_dict or {}).get("remote_job_id")
            or (session_dict or {}).get("tmux_session")
            or ""
        )
        mode_val = (session_dict or {}).get("mode")
        res = _br.cancel_remote_job(prof, rjid, mode=mode_val)
        if res.get("ok"):
            return {
                "ok": True,
                "status": "CANCELLED",
                "message": f"Cancelled remote session {rjid}.",
            }
        err_msg = str(res.get("stderr") or res.get("stdout") or "Failed to cancel remote session.")
        return {
            "ok": False,
            "status": cur_status,
            "message": err_msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": cur_status,
            "message": str(exc),
        }
