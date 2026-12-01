"""
preprocess.py
=============
Video preprocessing utilities for the multicam tracking pipeline.

Provides functions to:
  - Standardize video resolution and codec (H.264 / mp4).
  - Concatenate multiple video files temporally.
  - Split a single video containing a direct view and a mirror reflection
    into two separate video streams.

Dependencies
------------
  pip install opencv-python ffmpeg-python

External tools
--------------
  ffmpeg  must be available on PATH (conda install -c conda-forge ffmpeg).
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

# cv2 and ffmpeg are imported lazily inside the functions that need them so
# that this module (and therefore run_pipeline.py) can be imported in any
# conda environment without requiring those heavy packages at import time.

# ---------------------------------------------------------------------------
# CROP COORDINATE DEFAULTS
# ---------------------------------------------------------------------------
# These are intentionally None — crop geometry is rig-specific and must be
# read from config.yml (under ``preprocess.direct_crop`` /
# ``preprocess.mirror_crop`` / ``preprocess.mirror_flip``) via
# ``load_crop_config(cfg)`` before calling ``crop_mirror``.
# Hard-coding pixel values here caused incorrect crops on the 1440×1080 rig.
DIRECT_CROP_COORDS: Optional[Tuple[int, int, int, int]] = None
MIRROR_CROP_COORDS: Optional[Tuple[int, int, int, int]] = None
MIRROR_FLIP_HORIZONTAL: bool = True

# ---------------------------------------------------------------------------


def load_crop_config(
    cfg: dict,
) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], bool]:
    """Read legacy two-view crop geometry from ``preprocess`` or ``virtual_cameras`` in *cfg*.

    Returns
    -------
    Tuple
        ``(direct_coords, mirror_coords, mirror_flip)`` where each coord
        tuple is ``(x1, y1, x2, y2)``.

    Raises
    ------
    KeyError
        If neither ``preprocess`` nor ``virtual_cameras`` provides crop bounds
        for ``SideCam`` and ``MirrorSideCam``.
    """
    pre = cfg.get("preprocess", {}) if isinstance(cfg, dict) else {}
    if isinstance(pre, dict) and "direct_crop" in pre and "mirror_crop" in pre:
        d = tuple(int(v) for v in pre["direct_crop"])[:4]
        m = tuple(int(v) for v in pre["mirror_crop"])[:4]
        flip = bool(pre.get("mirror_flip", True))
        return (d[0], d[1], d[2], d[3]), (m[0], m[1], m[2], m[3]), flip

    from behavior_pipeline.core.virtual_cameras import get_virtual_cameras

    specs = get_virtual_cameras(cfg)
    side_spec = specs.get("SideCam")
    mirror_spec = specs.get("MirrorSideCam")
    if side_spec and side_spec.crop is not None and mirror_spec and mirror_spec.crop is not None:
        return side_spec.crop, mirror_spec.crop, mirror_spec.flip_horizontal

    raise KeyError(
        "config.yml is missing 'preprocess.direct_crop' and/or "
        "'preprocess.mirror_crop' (or equivalent 'virtual_cameras' entries). "
        "Add them before using crop_mirror().\n"
        "Example:\n"
        "  preprocess:\n"
        "    direct_crop: [0, 0, 720, 1080]\n"
        "    mirror_crop: [720, 0, 1440, 1080]\n"
        "    mirror_flip: true"
    )


def get_camera_crop_specs(cfg: dict):
    """Return mapping of configured virtual and direct-cropped camera specifications."""
    from behavior_pipeline.core.virtual_cameras import get_virtual_cameras

    return get_virtual_cameras(cfg)

# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


def _ensure_parent(path: Path) -> None:
    """Create parent directories for *path* if they do not already exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def standardize_video(
    input_path: str | Path,
    output_path: str | Path,
    target_res: Tuple[int, int] = (720, 540),
) -> Path:
    """Resize a video and re-encode it as H.264 MP4.

    Uses ffmpeg to rescale the video to *target_res* (width × height) and
    encode with the libx264 codec, yuv420p pixel format.  The output is
    always an ``.mp4`` container.

    Parameters
    ----------
    input_path:
        Path to the source video file (any format accepted by ffmpeg).
    output_path:
        Destination path.  The ``.mp4`` extension is enforced programmatically.
    target_res:
        ``(width, height)`` tuple giving the desired output resolution.
        Defaults to ``(720, 540)``.

    Returns
    -------
    Path
        Absolute path to the written output file.

    Raises
    ------
    FileNotFoundError
        If *input_path* does not exist.
    RuntimeError
        If ffmpeg exits with a non-zero return code.
    """
    try:
        import ffmpeg  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "ffmpeg-python is not installed.  Run: pip install ffmpeg-python"
        ) from exc

    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve().with_suffix(".mp4")

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    _ensure_parent(output_path)
    width, height = target_res
    logger.info("Standardising %s → %s  (%dx%d)", input_path.name, output_path.name, width, height)

    try:
        (
            ffmpeg
            .input(str(input_path))
            .output(
                str(output_path),
                vf=f"scale={width}:{height}",
                vcodec="libx264",
                pix_fmt="yuv420p",
                acodec="copy",
                loglevel="error",
            )
            .overwrite_output()
            .run(capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        stderr = exc.stderr.decode(errors="replace") if exc.stderr else ""
        raise RuntimeError(f"ffmpeg failed during standardize_video:\n{stderr}") from exc

    logger.info("Written: %s", output_path)
    return output_path


def concatenate_videos(
    video_list: List[str | Path],
    output_path: str | Path,
) -> Path:
    """Temporally concatenate a list of video files into a single MP4.

    Writes a temporary ffmpeg concat-demuxer file, then merges all videos
    in *video_list* order without re-encoding (stream copy) when possible.
    Falls back to re-encoding with libx264 if the streams are heterogeneous.

    Parameters
    ----------
    video_list:
        Ordered list of paths to video files that should be merged.
    output_path:
        Destination path for the concatenated video (``.mp4`` enforced).

    Returns
    -------
    Path
        Absolute path to the written output file.

    Raises
    ------
    ValueError
        If *video_list* is empty or contains fewer than two entries.
    FileNotFoundError
        If any path in *video_list* does not exist.
    RuntimeError
        If ffmpeg exits with a non-zero return code.
    """
    if not video_list:
        raise ValueError("video_list must contain at least one video path.")
    if len(video_list) < 2:
        raise ValueError("video_list must contain at least two paths to concatenate.")

    resolved: List[Path] = []
    for p in video_list:
        rp = Path(p).resolve()
        if not rp.exists():
            raise FileNotFoundError(f"Video file not found: {rp}")
        resolved.append(rp)

    output_path = Path(output_path).resolve().with_suffix(".mp4")
    _ensure_parent(output_path)
    logger.info("Concatenating %d videos → %s", len(resolved), output_path.name)

    # Build a concat-demuxer list file in a temp location.
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as tmp:
        for rp in resolved:
            tmp.write(f"file '{rp}'\n")
        list_file = tmp.name

    try:
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", list_file,
            "-c", "copy",
            str(output_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            logger.warning(
                "Stream-copy concat failed (likely mixed codecs); retrying with re-encode.\n%s",
                result.stderr,
            )
            # Retry with libx264 re-encode.
            cmd_reencode = [
                "ffmpeg", "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", list_file,
                "-vcodec", "libx264",
                "-pix_fmt", "yuv420p",
                "-acodec", "aac",
                str(output_path),
            ]
            result2 = subprocess.run(cmd_reencode, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if result2.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg concat (re-encode fallback) failed:\n{result2.stderr}"
                )
    finally:
        os.unlink(list_file)

    logger.info("Written: %s", output_path)
    return output_path


def crop_mirror(
    input_path: str | Path,
    output_direct: str | Path,
    output_mirror: str | Path,
    direct_coords: Optional[Tuple[int, int, int, int]] = None,
    mirror_coords: Optional[Tuple[int, int, int, int]] = None,
    flip_mirror: Optional[bool] = None,
) -> Tuple[Path, Path]:
    """Split a combined (direct + mirror) video into two separate videos.

    The pixel coordinates for each crop region default to the module-level
    globals ``DIRECT_CROP_COORDS`` and ``MIRROR_CROP_COORDS`` so that the
    user only needs to edit one place (the top of this file) to configure
    their rig geometry.  Per-call overrides are supported via keyword args.

    Processing is done with OpenCV frame-by-frame to allow arbitrary crop
    regions and optional horizontal flipping of the mirror stream.

    Parameters
    ----------
    input_path:
        Path to the raw combined video.
    output_direct:
        Destination path for the direct-view stream (``.mp4`` enforced).
    output_mirror:
        Destination path for the mirror-view stream (``.mp4`` enforced).
    direct_coords:
        ``(x1, y1, x2, y2)`` override for the direct-view crop box.
        Falls back to ``DIRECT_CROP_COORDS`` if *None*.
    mirror_coords:
        ``(x1, y1, x2, y2)`` override for the mirror-view crop box.
        Falls back to ``MIRROR_CROP_COORDS`` if *None*.
    flip_mirror:
        Override for horizontal flip on the mirror stream.
        Falls back to ``MIRROR_FLIP_HORIZONTAL`` if *None*.

    Returns
    -------
    Tuple[Path, Path]
        ``(output_direct_path, output_mirror_path)`` — absolute paths to the
        two written output files.

    Raises
    ------
    FileNotFoundError
        If *input_path* does not exist.
    RuntimeError
        If the video cannot be opened or the crop region is out of frame bounds.
    """
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "opencv-python is not installed.  Run: pip install opencv-python"
        ) from exc

    input_path = Path(input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    output_direct = Path(output_direct).resolve().with_suffix(".mp4")
    output_mirror = Path(output_mirror).resolve().with_suffix(".mp4")
    _ensure_parent(output_direct)
    _ensure_parent(output_mirror)

    if direct_coords is not None:
        dx1, dy1, dx2, dy2 = direct_coords
    elif DIRECT_CROP_COORDS is not None:
        dx1, dy1, dx2, dy2 = DIRECT_CROP_COORDS
    else:
        raise ValueError(
            "direct_coords not provided and DIRECT_CROP_COORDS is None. "
            "Pass direct_coords explicitly or call load_crop_config(cfg) "
            "to read crop geometry from config.yml."
        )
    if mirror_coords is not None:
        mx1, my1, mx2, my2 = mirror_coords
    elif MIRROR_CROP_COORDS is not None:
        mx1, my1, mx2, my2 = MIRROR_CROP_COORDS
    else:
        raise ValueError(
            "mirror_coords not provided and MIRROR_CROP_COORDS is None. "
            "Pass mirror_coords explicitly or call load_crop_config(cfg) "
            "to read crop geometry from config.yml."
        )
    do_flip: bool = flip_mirror if flip_mirror is not None else MIRROR_FLIP_HORIZONTAL

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {input_path}")

    fps: float = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Validate crop coordinates against actual frame dimensions.
    for label, (x1, y1, x2, y2) in [("direct", (dx1, dy1, dx2, dy2)), ("mirror", (mx1, my1, mx2, my2))]:
        if x1 < 0 or y1 < 0 or x2 > frame_w or y2 > frame_h:
            raise RuntimeError(
                f"{label} crop {(x1, y1, x2, y2)} exceeds frame size {frame_w}×{frame_h}."
            )

    # Write frames to temp mp4v files first (OpenCV VideoWriter does not
    # support libx264 on all platforms).  After all frames are written, a
    # single ffmpeg pass re-encodes each temp file to H.264 / yuv420p.
    tmp_direct = Path(tempfile.mktemp(suffix="_direct_tmp.mp4"))
    tmp_mirror = Path(tempfile.mktemp(suffix="_mirror_tmp.mp4"))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_direct = cv2.VideoWriter(
        str(tmp_direct), fourcc, fps,
        (dx2 - dx1, dy2 - dy1),
    )
    writer_mirror = cv2.VideoWriter(
        str(tmp_mirror), fourcc, fps,
        (mx2 - mx1, my2 - my1),
    )

    if not writer_direct.isOpened() or not writer_mirror.isOpened():
        cap.release()
        raise RuntimeError("OpenCV VideoWriter could not be opened.  Check codec support.")

    logger.info(
        "Cropping '%s'  →  direct %s, mirror %s  (flip=%s)",
        input_path.name, output_direct.name, output_mirror.name, do_flip,
    )

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            direct_frame = frame[dy1:dy2, dx1:dx2]
            mirror_frame = frame[my1:my2, mx1:mx2]

            if do_flip:
                mirror_frame = cv2.flip(mirror_frame, 1)

            writer_direct.write(direct_frame)
            writer_mirror.write(mirror_frame)
            frame_count += 1
    finally:
        cap.release()
        writer_direct.release()
        writer_mirror.release()

    logger.info("Wrote %d frames to each stream; re-encoding to H.264 …", frame_count)

    def _to_h264(src: Path, dst: Path) -> None:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "18", "-preset", "fast",
                "-movflags", "+faststart",
                str(dst),
            ],
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL
        )
        src.unlink()

    _to_h264(tmp_direct, output_direct)
    _to_h264(tmp_mirror, output_mirror)

    logger.info("Direct : %s", output_direct)
    logger.info("Mirror : %s", output_mirror)
    return output_direct, output_mirror


# ---------------------------------------------------------------------------
# Step 2 — Strict software frame synchronization across camera views
# ---------------------------------------------------------------------------

def extract_synchronized_frames(
    reference_dir: str | Path,
    target_dirs: List[str | Path],
    output_dirs: List[str | Path],
) -> Tuple[int, int]:
    """Copy only frames that exist in every camera view simultaneously.

    At 200-230 FPS, hardware frame drops are common.  This function enforces
    *strict software synchronization*: a frame is included in the training
    batch only if the exact same filename (e.g. ``img0188.png``) is present
    in **every** directory listed in *target_dirs*.  Dropped frames are logged
    as warnings and silently skipped — they are never copied to the outputs.

    Parameters
    ----------
    reference_dir:
        Directory for the reference camera (View 0).  Frame filenames are
        taken from this directory and used as the synchronization key.
    target_dirs:
        List of directories for all other camera views.  Every frame that
        exists in *reference_dir* must also exist here to be kept.
    output_dirs:
        Output directories, one per camera view.  The ordering must match:
        ``output_dirs[0]`` → ``reference_dir``,
        ``output_dirs[1]`` → ``target_dirs[0]``, etc.

    Returns
    -------
    Tuple[int, int]
        ``(n_kept, n_dropped)`` — how many frames were kept vs. discarded.

    Raises
    ------
    ValueError
        If *target_dirs* and *output_dirs* lengths are inconsistent.
    FileNotFoundError
        If *reference_dir* or any *target_dir* does not exist.
    """
    import re
    import shutil

    reference_dir = Path(reference_dir).resolve()
    target_dirs   = [Path(d).resolve() for d in target_dirs]
    output_dirs   = [Path(d).resolve() for d in output_dirs]

    # Validate inputs.
    # output_dirs must have one slot for reference + one per target.
    if len(output_dirs) != len(target_dirs) + 1:
        raise ValueError(
            f"output_dirs must have len(target_dirs)+1 entries.  "
            f"Got {len(output_dirs)} output dirs for {len(target_dirs)} target dirs."
        )

    if not reference_dir.exists():
        raise FileNotFoundError(f"Reference directory not found: {reference_dir}")
    for td in target_dirs:
        if not td.exists():
            raise FileNotFoundError(f"Target directory not found: {td}")

    # Create output directories.
    for od in output_dirs:
        od.mkdir(parents=True, exist_ok=True)

    # Collect all source directories in order: [reference, *targets]
    all_src_dirs = [reference_dir] + target_dirs

    # Parse frame filenames from the reference directory.
    # Accept any file whose name matches the pattern: img<digits>.<ext>
    # e.g. img0000.png, img0188.png, img00999.jpg
    frame_pattern = re.compile(r"^img\d+\..+$", re.IGNORECASE)
    candidate_filenames: List[str] = sorted(
        f.name for f in reference_dir.iterdir()
        if f.is_file() and frame_pattern.match(f.name)
    )

    if not candidate_filenames:
        logger.warning(
            "No frame files matching 'img<digits>.<ext>' found in reference "
            "directory '%s'.  Nothing to synchronize.",
            reference_dir,
        )
        return (0, 0)

    logger.info(
        "Frame synchronization: %d candidate frames from reference dir '%s'",
        len(candidate_filenames), reference_dir.name,
    )

    n_kept = 0
    n_dropped = 0

    for filename in candidate_filenames:
        # Assertion check: frame must exist in EVERY target directory.
        missing_in: List[str] = []
        for td in target_dirs:
            if not (td / filename).exists():
                missing_in.append(str(td))

        if missing_in:
            # Frame is absent from at least one view — discard completely.
            n_dropped += 1
            logger.warning(
                "DROPPED frame '%s': not found in %d view(s): %s",
                filename, len(missing_in), missing_in,
            )
            continue

        # Frame exists in all views — copy to the corresponding output dir.
        for src_dir, out_dir in zip(all_src_dirs, output_dirs):
            src_file = src_dir / filename
            dst_file = out_dir / filename
            shutil.copyfile(src_file, dst_file)

        n_kept += 1

    logger.info(
        "Frame synchronization complete: %d kept, %d dropped (%.1f%% drop rate).",
        n_kept, n_dropped,
        100.0 * n_dropped / max(1, n_kept + n_dropped),
    )
    if n_dropped > 0:
        logger.warning(
            "%d frame(s) were discarded due to hardware frame drops. "
            "Check camera hardware if drop rate exceeds 1%%.",
            n_dropped,
        )

    return (n_kept, n_dropped)
