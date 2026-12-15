"""
virtual_cameras.py
==================
Declarative N-view virtual and split-mirror camera geometry, video fallback
resolution, coordinate transformations, preview frame extraction, and
calibration video splitting.

Supports arbitrary multi-mirror optical configurations (zero, one, or multiple
virtual views derived from one or more physical source cameras, plus optional
direct-view crop regions) while maintaining backward compatibility with legacy
``preprocess`` configurations for ``SideCam`` and ``MirrorSideCam``.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VirtualViewSpec:
    """Declarative geometry specification for a virtual or cropped camera view.

    Parameters
    ----------
    name:
        Logical camera identifier listed in ``config.yml`` ``cameras``.
    source_camera:
        Physical camera identifier whose raw video stream contains this view.
        When ``source_camera == name``, the specification defines a direct crop
        or flip on the physical camera itself rather than a derived view.
    crop:
        Optional pixel bounding box ``(x1, y1, x2, y2)`` in the uncropped
        ``source_camera`` frame.
    flip_horizontal:
        Whether the cropped region is reflected across the vertical axis
        (left-right mirror reversal).
    flip_vertical:
        Whether the cropped region is reflected across the horizontal axis
        (top-bottom mirror reversal).
    """

    name: str
    source_camera: str
    crop: tuple[int, int, int, int] | None = None
    flip_horizontal: bool = False
    flip_vertical: bool = False

    def __post_init__(self) -> None:
        clean_name = str(self.name).strip()
        clean_source = str(self.source_camera).strip()
        if not clean_name:
            raise ValueError("VirtualViewSpec.name must be a non-empty string.")
        if not clean_source:
            raise ValueError("VirtualViewSpec.source_camera must be a non-empty string.")
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "source_camera", clean_source)
        object.__setattr__(self, "flip_horizontal", bool(self.flip_horizontal))
        object.__setattr__(self, "flip_vertical", bool(self.flip_vertical))

        if self.crop is not None:
            if not isinstance(self.crop, Sequence) or isinstance(self.crop, (str, bytes)) or len(self.crop) != 4:
                raise ValueError(
                    f"VirtualViewSpec.crop for '{clean_name}' must contain exactly 4 integers "
                    f"(x1, y1, x2, y2); got {self.crop!r}."
                )
            coords = (
                int(self.crop[0]),
                int(self.crop[1]),
                int(self.crop[2]),
                int(self.crop[3]),
            )
            x1, y1, x2, y2 = coords
            if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
                raise ValueError(
                    f"Invalid crop rectangle {coords} for camera '{clean_name}': "
                    "expected non-negative coordinates with x2 > x1 and y2 > y1."
                )
            object.__setattr__(self, "crop", coords)

    @property
    def is_derived(self) -> bool:
        """Return True when this view derives from a distinct physical camera."""
        return self.source_camera != self.name

    @property
    def width(self) -> int | None:
        """Return crop width in pixels, or None when uncropped."""
        return (self.crop[2] - self.crop[0]) if self.crop is not None else None

    @property
    def height(self) -> int | None:
        """Return crop height in pixels, or None when uncropped."""
        return (self.crop[3] - self.crop[1]) if self.crop is not None else None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this specification to a YAML/JSON-compatible dictionary."""
        return {
            "name": self.name,
            "source_camera": self.source_camera,
            "crop": list(self.crop) if self.crop is not None else None,
            "flip_horizontal": self.flip_horizontal,
            "flip_vertical": self.flip_vertical,
        }


def _parse_spec_entry(name_hint: str | None, entry: Any) -> VirtualViewSpec:
    if isinstance(entry, VirtualViewSpec):
        return entry
    if not isinstance(entry, dict):
        raise ValueError(
            f"Expected dictionary or VirtualViewSpec for virtual camera entry, got {type(entry).__name__}."
        )
    view_name = str(entry.get("name") or name_hint or "").strip()
    if not view_name:
        raise ValueError("Virtual camera specification is missing a view 'name'.")
    source_cam = str(entry.get("source_camera") or view_name).strip()
    crop_raw = entry.get("crop")
    crop_tuple: tuple[int, int, int, int] | None = None
    if crop_raw is not None:
        if not isinstance(crop_raw, Sequence) or isinstance(crop_raw, (str, bytes)) or len(crop_raw) != 4:
            raise ValueError(
                f"Crop for virtual camera '{view_name}' must be a 4-element sequence [x1, y1, x2, y2]; "
                f"got {crop_raw!r}."
            )
        crop_tuple = (int(crop_raw[0]), int(crop_raw[1]), int(crop_raw[2]), int(crop_raw[3]))
    return VirtualViewSpec(
        name=view_name,
        source_camera=source_cam,
        crop=crop_tuple,
        flip_horizontal=bool(entry.get("flip_horizontal", False)),
        flip_vertical=bool(entry.get("flip_vertical", False)),
    )


def get_virtual_cameras(cfg: dict | None) -> dict[str, VirtualViewSpec]:
    """Parse declarative virtual and cropped camera views from *cfg*.

    Supports two configuration schemas:

    1. Explicit ``virtual_cameras`` mapping or list of mappings::

           virtual_cameras:
             SideCam:
               source_camera: SideCam
               crop: [0, 0, 720, 1080]
             MirrorSideCam:
               source_camera: SideCam
               crop: [720, 0, 1440, 1080]
               flip_horizontal: true

    2. Legacy ``preprocess`` fallback when ``virtual_cameras`` is absent from
       *cfg*: if ``"MirrorSideCam"`` appears in ``cfg.get("cameras", [])`` or
       ``cfg.get("preprocess")`` is present, ``MirrorSideCam`` (from
       ``SideCam``) and ``SideCam`` direct crop are synthesized automatically.
    """
    if not cfg or not isinstance(cfg, dict):
        return {}

    if "virtual_cameras" in cfg and cfg.get("virtual_cameras") is not None:
        raw_vc = cfg["virtual_cameras"]
        specs: dict[str, VirtualViewSpec] = {}
        if isinstance(raw_vc, dict):
            for view_name, entry in raw_vc.items():
                spec = _parse_spec_entry(str(view_name), entry)
                specs[spec.name] = spec
            return specs
        if isinstance(raw_vc, list):
            for entry in raw_vc:
                spec = _parse_spec_entry(None, entry)
                specs[spec.name] = spec
            return specs
        raise ValueError(
            f"cfg['virtual_cameras'] must be a dict or list of dicts; got {type(raw_vc).__name__}."
        )

    cameras = list(cfg.get("cameras") or [])
    has_explicit_cameras = len(cameras) > 0
    pre = cfg.get("preprocess")
    has_preprocess = isinstance(pre, dict) and len(pre) > 0
    has_mirror_side = "MirrorSideCam" in cameras
    has_side_cam = "SideCam" in cameras

    if not has_mirror_side and not has_preprocess:
        return {}

    pre_dict = pre if isinstance(pre, dict) else {}
    synthesized: dict[str, VirtualViewSpec] = {}

    direct_raw = pre_dict.get("direct_crop")
    mirror_raw = pre_dict.get("mirror_crop")
    allow_direct_side = (not has_explicit_cameras) or (
        has_side_cam and (has_mirror_side or mirror_raw is None)
    )
    allow_mirror_side = (not has_explicit_cameras) or has_mirror_side

    if direct_raw is not None and allow_direct_side:
        if not isinstance(direct_raw, (list, tuple)) or len(direct_raw) < 4:
            raise ValueError("preprocess.direct_crop must contain 4 integers [x1, y1, x2, y2].")
        direct_crop = tuple(int(v) for v in direct_raw[:4])
        synthesized["SideCam"] = VirtualViewSpec(
            name="SideCam",
            source_camera="SideCam",
            crop=(direct_crop[0], direct_crop[1], direct_crop[2], direct_crop[3]),
            flip_horizontal=False,
            flip_vertical=False,
        )

    if allow_mirror_side and (has_mirror_side or mirror_raw is not None):
        mirror_crop: tuple[int, int, int, int] | None = None
        if mirror_raw is not None:
            if not isinstance(mirror_raw, (list, tuple)) or len(mirror_raw) < 4:
                raise ValueError("preprocess.mirror_crop must contain 4 integers [x1, y1, x2, y2].")
            mc = tuple(int(v) for v in mirror_raw[:4])
            mirror_crop = (mc[0], mc[1], mc[2], mc[3])
        flip_h = bool(pre_dict.get("mirror_flip", True)) if (has_preprocess or mirror_crop is not None) else False
        flip_v = bool(pre_dict.get("mirror_flip_vertical", False))
        synthesized["MirrorSideCam"] = VirtualViewSpec(
            name="MirrorSideCam",
            source_camera="SideCam",
            crop=mirror_crop,
            flip_horizontal=flip_h,
            flip_vertical=flip_v,
        )

    return synthesized


def is_derived_virtual_camera(cam: str, cfg: dict | None) -> bool:
    """Return True when *cam* is a virtual view whose ``source_camera != cam``."""
    specs = get_virtual_cameras(cfg)
    spec = specs.get(cam)
    return bool(spec is not None and spec.source_camera != cam)


def resolve_physical_camera_mp4(trial_dir: Path, camera: str, cameras: list[str] | None = None) -> Path | None:
    """Resolve an exact or unambiguous camera token in a published MP4 name."""
    from behavior_pipeline.pipeline.ingest_adapters import match_camera_from_stem

    exact = trial_dir / f"{camera}.mp4"
    if exact.is_file():
        return exact
    names = list(dict.fromkeys([*(cameras or []), camera]))
    matches = [path for path in trial_dir.iterdir()
               if not path.name.startswith(".") and path.suffix.lower() == ".mp4" and path.is_file()
               and match_camera_from_stem(path.stem, names) == camera] if trial_dir.is_dir() else []
    if len(matches) > 1:
        raise ValueError(f"Multiple MP4s match camera {camera!r} in {trial_dir}: "
                         + ", ".join(sorted(path.name for path in matches)))
    return matches[0] if matches else None


def resolve_camera_video(trial_dir: Path, cam: str, cfg: dict | None = None) -> Path | None:
    trial_path = Path(trial_dir)
    cameras = (cfg or {}).get("cameras")
    direct = resolve_physical_camera_mp4(trial_path, cam, cameras)
    if direct is not None:
        return direct
    spec = get_virtual_cameras(cfg).get(cam)
    if spec is not None and spec.source_camera != cam:
        return resolve_physical_camera_mp4(trial_path, spec.source_camera, cameras)
    return None


def transform_virtual_2d_coords(
    x: Any,
    y: Any,
    spec: VirtualViewSpec,
    frame_shape: tuple[int, int] | None = None,
) -> tuple[Any, Any]:
    """Transform 2D coordinates from uncropped source-camera space into *spec* space.

    Applies crop origin subtraction ``(x - x1, y - y1)`` followed by optional
    horizontal reflection ``width - 1 - x_shifted`` and vertical reflection
    ``height - 1 - y_shifted``. Accepts scalar numbers, NumPy arrays, or pandas
    Series/DataFrame objects without mutating inputs in place.

    Parameters
    ----------
    x, y:
        Horizontal and vertical pixel coordinates in the source camera frame.
    spec:
        Target ``VirtualViewSpec`` defining crop bounds and reflection flags.
    frame_shape:
        Optional ``(height, width)`` of the source frame, required only when a
        reflection flag is active without a ``crop`` bounding box.
    """
    is_scalar = isinstance(x, (int, float, np.number)) and isinstance(y, (int, float, np.number))
    if is_scalar:
        x_out: Any = float(x)
        y_out: Any = float(y)
    elif hasattr(x, "copy") and hasattr(y, "copy"):
        x_out = x.copy()
        y_out = y.copy()
    else:
        x_out = np.asarray(x, dtype=float).copy()
        y_out = np.asarray(y, dtype=float).copy()

    width: int | None = None
    height: int | None = None

    if spec.crop is not None:
        x1, y1, x2, y2 = spec.crop
        width = x2 - x1
        height = y2 - y1
        x_out = x_out - x1
        y_out = y_out - y1
    elif frame_shape is not None:
        height, width = int(frame_shape[0]), int(frame_shape[1])

    if spec.flip_horizontal:
        if width is None:
            raise ValueError(
                f"Cannot apply horizontal flip for virtual camera '{spec.name}' "
                "without crop bounds or frame_shape."
            )
        x_out = width - 1 - x_out

    if spec.flip_vertical:
        if height is None:
            raise ValueError(
                f"Cannot apply vertical flip for virtual camera '{spec.name}' "
                "without crop bounds or frame_shape."
            )
        y_out = height - 1 - y_out

    if is_scalar:
        return float(x_out), float(y_out)
    return x_out, y_out


def extract_preview_frame_jpeg(
    video_path: Path,
    frame_index: int = 0,
    crop: tuple[int, int, int, int] | None = None,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> bytes:
    """Decode a single video frame, apply optional crop/flips, and return JPEG bytes.

    Designed for interactive rectangular crop selection and mirror verification
    in the browser interface without transcoding full recordings.
    """
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "opencv-python is required for preview frame extraction."
        ) from exc

    resolved_video = Path(video_path).resolve()
    if not resolved_video.exists():
        raise FileNotFoundError(f"Video file not found: {resolved_video}")
    if frame_index < 0:
        raise ValueError(f"frame_index must be non-negative; got {frame_index}.")

    cap = cv2.VideoCapture(str(resolved_video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {resolved_video}")

    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok_read, frame = cap.read()
    finally:
        cap.release()

    if not ok_read or frame is None:
        raise RuntimeError(
            f"Could not decode frame {frame_index} from video '{resolved_video.name}'."
        )

    frame_h, frame_w = frame.shape[:2]
    if crop is not None:
        if len(crop) != 4:
            raise ValueError(f"crop must contain 4 integers (x1, y1, x2, y2); got {crop!r}.")
        x1, y1, x2, y2 = int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3])
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1 or x2 > frame_w or y2 > frame_h:
            raise ValueError(
                f"Crop region {(x1, y1, x2, y2)} is invalid or exceeds frame bounds "
                f"{frame_w}x{frame_h}."
            )
        frame = frame[y1:y2, x1:x2]

    if flip_horizontal and flip_vertical:
        frame = cv2.flip(frame, -1)
    elif flip_horizontal:
        frame = cv2.flip(frame, 1)
    elif flip_vertical:
        frame = cv2.flip(frame, 0)

    ok_enc, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok_enc:
        raise RuntimeError("OpenCV failed to encode preview frame as JPEG.")
    return encoded.tobytes()


def _reencode_or_move_mp4(tmp_mp4v: Path, dst_mp4: Path, width: int, height: int) -> None:
    """Re-encode *tmp_mp4v* to H.264 MP4 when ffmpeg is available, else move directly."""
    from behavior_pipeline.utils.file_io import publish_copy

    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        pix_fmt = "yuv420p" if (width % 2 == 0 and height % 2 == 0) else "yuv444p"
        fd, tmp_h264_str = tempfile.mkstemp(suffix="_h264.mp4", prefix="bp_vcam_")
        os.close(fd)
        tmp_h264 = Path(tmp_h264_str)
        try:
            res = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-i",
                    str(tmp_mp4v),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    pix_fmt,
                    "-crf",
                    "18",
                    "-preset",
                    "fast",
                    "-an",
                    "-movflags",
                    "+faststart",
                    str(tmp_h264),
                ],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                check=False,
            )
            if res.returncode == 0 and tmp_h264.exists() and tmp_h264.stat().st_size > 0:
                try:
                    tmp_h264.replace(dst_mp4)
                except OSError:
                    publish_copy(tmp_h264, dst_mp4)
                    tmp_h264.unlink(missing_ok=True)
                tmp_mp4v.unlink(missing_ok=True)
                return
            logger.warning(
                "FFmpeg H.264 re-encode returned code %d for '%s'; retaining OpenCV MP4 stream.",
                res.returncode,
                dst_mp4.name,
            )
        finally:
            tmp_h264.unlink(missing_ok=True)

    try:
        tmp_mp4v.replace(dst_mp4)
    except OSError:
        publish_copy(tmp_mp4v, dst_mp4)
        tmp_mp4v.unlink(missing_ok=True)


def split_virtual_calibration_videos(
    calib_root: Path, cfg: dict, *, force: bool = False, refresh_combined: bool = False,
) -> list[Path]:
    """Split combined calibration videos for all configured virtual and direct-crop views.

    Scans *calib_root* at the top level and one subdirectory level deep (matching
    ``<calib_root>/<SourceCam>.mp4`` and ``<calib_root>/calibration/<SourceCam>.mp4``
    while avoiding recursive traversal into trial directories).

    For each physical ``source_camera`` with one or more cropped virtual views
    (or a direct crop specification):
      - Preserves the uncropped original recording as ``<SourceCam>_combined.mp4``
        prior to replacing ``<SourceCam>.mp4`` with its direct-cropped stream.
      - Writes each derived virtual view to ``<VirtualCam>.mp4`` with its
        configured crop and horizontal/vertical reflections applied.

    Returns
    -------
    list[Path]
        Paths to all newly generated or updated calibration video files.
    """
    from behavior_pipeline.utils.file_io import file_digest, publish_copy

    calib_path = Path(calib_root).resolve()
    if not calib_path.exists() or not calib_path.is_dir():
        return []

    candidate_dirs: List[Path] = [calib_path]
    calib_subdir = calib_path / "calibration"
    if calib_subdir.is_dir():
        candidate_dirs.append(calib_subdir)

    written_outputs: List[Path] = []

    specs = get_virtual_cameras(cfg)
    by_source: Dict[str, List[VirtualViewSpec]] = {}
    for spec in specs.values():
        if spec.crop is not None or spec.flip_horizontal or spec.flip_vertical:
            by_source.setdefault(spec.source_camera, []).append(spec)

    def _video_wh(video_file: Path) -> Tuple[int, int]:
        try:
            import cv2  # type: ignore
        except ImportError:
            return (0, 0)
        cap_probe = cv2.VideoCapture(str(video_file))
        if not cap_probe.isOpened():
            return (0, 0)
        w = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap_probe.release()
        return (w, h)

    if refresh_combined or force:
        for vid_dir in candidate_dirs:
            for combined_backup in sorted(vid_dir.glob("*_combined.mp4")):
                source_cam = combined_backup.stem[: -len("_combined")]
                group_specs = by_source.get(source_cam, [])
                if not any(s.name == source_cam for s in group_specs):
                    source_vid = vid_dir / f"{source_cam}.mp4"
                    min_req_w = max((s.crop[2] for s in group_specs if s.crop is not None), default=0)
                    min_req_h = max((s.crop[3] for s in group_specs if s.crop is not None), default=0)
                    comb_w, comb_h = _video_wh(combined_backup)
                    if source_vid.exists():
                        src_w, src_h = _video_wh(source_vid)
                        is_new_full_frame = (
                            (src_w, src_h) != (0, 0)
                            and src_w >= max(min_req_w, comb_w)
                            and src_h >= max(min_req_h, comb_h)
                            and file_digest(source_vid) != file_digest(combined_backup)
                        )
                        if is_new_full_frame:
                            publish_copy(source_vid, combined_backup)
                            written_outputs.append(combined_backup)
                            continue
                    if not source_vid.exists() or file_digest(source_vid) != file_digest(combined_backup):
                        publish_copy(combined_backup, source_vid)
                        written_outputs.append(source_vid)

    if not by_source:
        return written_outputs

    for source_cam, group_specs in sorted(by_source.items()):
        direct_spec = next((s for s in group_specs if s.name == source_cam), None)
        derived_specs = [s for s in group_specs if s.name != source_cam]
        expected_direct_wh: Optional[Tuple[int, int]] = None
        if direct_spec is not None and direct_spec.crop is not None:
            expected_direct_wh = (
                direct_spec.crop[2] - direct_spec.crop[0],
                direct_spec.crop[3] - direct_spec.crop[1],
            )
        min_full_w = max((s.crop[2] for s in group_specs if s.crop is not None), default=0)
        min_full_h = max((s.crop[3] for s in group_specs if s.crop is not None), default=0)

        for vid_dir in candidate_dirs:
            source_vid = vid_dir / f"{source_cam}.mp4"
            combined_backup = vid_dir / f"{source_cam}_combined.mp4"
            if not source_vid.exists() and not combined_backup.exists():
                continue

            # Detect when the operator placed a fresh full-frame <SourceCam>.mp4 on disk while an
            # older <SourceCam>_combined.mp4 backup still existed from a prior calibration session.
            source_replaced = False
            source_is_uncropped = False
            if source_vid.exists():
                src_w, src_h = _video_wh(source_vid)
                comb_w, comb_h = _video_wh(combined_backup) if combined_backup.exists() else (0, 0)
                if (
                    expected_direct_wh is not None
                    and (src_w, src_h) != (0, 0)
                    and (src_w, src_h) != expected_direct_wh
                    and src_w >= max(min_full_w, comb_w)
                    and src_h >= max(min_full_h, comb_h)
                ):
                    source_is_uncropped = True
                if combined_backup.exists():
                    if source_is_uncropped:
                        if file_digest(source_vid) != file_digest(combined_backup):
                            publish_copy(source_vid, combined_backup)
                            written_outputs.append(combined_backup)
                            source_replaced = True
                    elif (
                        direct_spec is None
                        and (src_w, src_h) != (0, 0)
                        and src_w >= max(min_full_w, comb_w)
                        and src_h >= max(min_full_h, comb_h)
                    ):
                        if file_digest(source_vid) != file_digest(combined_backup):
                            publish_copy(source_vid, combined_backup)
                            written_outputs.append(combined_backup)
                            source_replaced = True

            rebuild = force or refresh_combined or source_replaced
            missing_derived = [
                s for s in derived_specs if rebuild or not (vid_dir / f"{s.name}.mp4").exists()
            ]
            needs_direct = direct_spec is not None and (
                rebuild
                or not combined_backup.exists()
                or not source_vid.exists()
                or source_is_uncropped
            )

            if not missing_derived and not needs_direct:
                continue

            specs_to_write: List[Tuple[VirtualViewSpec, Path]] = []
            direct_staged_out = vid_dir / f"{source_cam}_cropped.mp4"
            if needs_direct and direct_spec is not None:
                specs_to_write.append((direct_spec, direct_staged_out))
            for d_spec in missing_derived:
                specs_to_write.append((d_spec, vid_dir / f"{d_spec.name}.mp4"))

            if not specs_to_write:
                continue

            try:
                import cv2  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "opencv-python is required to split virtual calibration videos."
                ) from exc

            input_vid = combined_backup if combined_backup.exists() else source_vid
            logger.info(
                "Splitting calibration video '%s' into %d view(s): %s",
                input_vid,
                len(specs_to_write),
                ", ".join(s.name for s, _ in specs_to_write),
            )

            cap = cv2.VideoCapture(str(input_vid))
            if not cap.isOpened():
                raise RuntimeError(f"OpenCV could not open calibration video: {input_vid}")

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            writers: List[Tuple[VirtualViewSpec, Path, Path, Any, Tuple[int, int, int, int]]] = []
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            try:
                for spec, final_dst in specs_to_write:
                    if spec.crop is not None:
                        x1, y1, x2, y2 = spec.crop
                        if x1 < 0 or y1 < 0 or x2 > frame_w or y2 > frame_h:
                            raise RuntimeError(
                                f"Calibration crop {(x1, y1, x2, y2)} for view '{spec.name}' "
                                f"exceeds source video dimensions {frame_w}x{frame_h}."
                            )
                    else:
                        x1, y1, x2, y2 = 0, 0, frame_w, frame_h

                    fd, tmp_str = tempfile.mkstemp(
                        suffix=f"_{spec.name}_tmp.mp4", prefix="bp_calib_"
                    )
                    os.close(fd)
                    tmp_path = Path(tmp_str)
                    writer = cv2.VideoWriter(
                        str(tmp_path), fourcc, fps, (x2 - x1, y2 - y1)
                    )
                    if not writer.isOpened():
                        tmp_path.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"OpenCV VideoWriter failed to initialize for view '{spec.name}'."
                        )
                    writers.append((spec, tmp_path, final_dst, writer, (x1, y1, x2, y2)))

                while True:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    for spec, _tmp, _dst, writer, (x1, y1, x2, y2) in writers:
                        sub = frame[y1:y2, x1:x2]
                        if spec.flip_horizontal and spec.flip_vertical:
                            sub = cv2.flip(sub, -1)
                        elif spec.flip_horizontal:
                            sub = cv2.flip(sub, 1)
                        elif spec.flip_vertical:
                            sub = cv2.flip(sub, 0)
                        writer.write(sub)
            except Exception:
                for _spec, tmp_path, _dst, writer, _box in writers:
                    writer.release()
                    tmp_path.unlink(missing_ok=True)
                raise
            finally:
                cap.release()
                for _spec, _tmp_path, _dst, writer, _box in writers:
                    writer.release()

            for spec, tmp_path, final_dst, _writer, (x1, y1, x2, y2) in writers:
                _reencode_or_move_mp4(tmp_path, final_dst, x2 - x1, y2 - y1)

            if needs_direct and direct_staged_out.exists():
                if not combined_backup.exists() and source_vid.exists():
                    publish_copy(source_vid, combined_backup)
                    logger.info("Preserved uncropped calibration source as %s", combined_backup.name)
                direct_staged_out.replace(source_vid)
                written_outputs.append(source_vid)
            elif not combined_backup.exists() and source_vid.exists():
                publish_copy(source_vid, combined_backup)
                logger.info("Preserved calibration source backup as %s", combined_backup.name)

            for d_spec in missing_derived:
                out_p = vid_dir / f"{d_spec.name}.mp4"
                if out_p.exists():
                    written_outputs.append(out_p)

    return written_outputs
