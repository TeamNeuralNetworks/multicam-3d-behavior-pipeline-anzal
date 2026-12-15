"""
postprocess.py
==============
Postprocessing and visualization utilities for the multicam tracking pipeline.

Provides:
  - ``plot_eks_smoothing``      : Compare raw model coordinates vs. EKS-smoothed
    coordinates in a matplotlib figure saved to disk.
  - ``overlay_labels``          : Render body-part dot overlays onto a video,
    respecting a likelihood threshold.  Uses a strict frame-by-frame
    OpenCV loop — no full-clip memory loading — to stay safe at 200+ FPS.
  - ``process_trial_overlays``  : Trial-based batch helper that processes all
    ``.mp4`` / ``.csv`` pairs in a Trial directory and writes annotated
    videos into a ``videos-labeled/`` subdirectory.

Dependencies
------------
  pip install matplotlib pandas opencv-python

Note: moviepy is intentionally NOT used here because it loads the entire
clip into memory, which is prohibitive for high-FPS experimental recordings.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Heavy dependencies (cv2, matplotlib, numpy, pandas) are imported lazily
# inside the functions that need them so this module can be imported in any
# conda environment without requiring those packages at import time.

from behavior_pipeline.utils.log_utils import run_summary

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Colour palette for body-part plots / overlays
# ---------------------------------------------------------------------------
# A hand-picked qualitative palette that remains distinguishable even with
# many body parts.  Extends automatically if more colours are needed.
_BASE_PALETTE: Optional[List[str]] = None


def _get_palette() -> List[str]:
    """Return the matplotlib TABLEAU_COLORS palette (lazy import)."""
    global _BASE_PALETTE
    if _BASE_PALETTE is None:
        import matplotlib.colors as mcolors  # type: ignore
        _BASE_PALETTE = list(mcolors.TABLEAU_COLORS.values())
    return _BASE_PALETTE


def _get_colour(idx: int) -> Tuple[int, int, int]:
    """Return a BGR colour tuple (for OpenCV) cycling through the palette."""
    import matplotlib.colors as mcolors  # type: ignore
    palette = _get_palette()
    hex_col = palette[idx % len(palette)]
    r, g, b = mcolors.to_rgb(hex_col)
    return (int(b * 255), int(g * 255), int(r * 255))


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# FFmpeg stdin-pipe helpers
# ---------------------------------------------------------------------------

def _open_ffmpeg_pipe(
    output_path: Path,
    frame_w: int,
    frame_h: int,
    fps: float,
    crf: int = 18,
    preset: str = "fast",
    gop: Optional[int] = None,
) -> subprocess.Popen:
    """Start an FFmpeg subprocess that reads raw BGR24 frames from stdin.

    H.264/yuv420p requires even dimensions — raises RuntimeError if either
    dimension is odd so the caller gets a clear message rather than a
    cryptic FFmpeg exit code.
    """
    from behavior_pipeline.pipeline.batch_convert import resolve_fftool

    if frame_w % 2 != 0 or frame_h % 2 != 0:
        raise RuntimeError(
            f"H.264 (yuv420p) requires even width and height; "
            f"got {frame_w}×{frame_h}. "
            "Contact the pipeline maintainer if this is unexpected."
        )
    safe_fps = float(fps) if fps and 0.0 < float(fps) <= 1000.0 else 30.0
    cmd = [
        resolve_fftool("ffmpeg"), "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{frame_w}x{frame_h}",
        "-r", str(safe_fps),
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
    ]
    if gop is not None:
        cmd.extend(["-g", str(int(gop))])
    cmd.extend([
        "-preset", preset,
        "-movflags", "+faststart",
        str(output_path),
    ])
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)


def _finish_ffmpeg_pipe(
    proc: subprocess.Popen,
    output_path: Path,
    *,
    success: bool,
) -> None:
    """Close stdin, wait for FFmpeg to exit, and clean up on any failure.

    Must be called in a ``finally`` block after the frame-write loop so that
    the pipe is always flushed and the subprocess is always reaped.

    Parameters
    ----------
    success:
        Pass ``True`` only when the frame loop completed without exception.
        ``False`` causes the partial output file to be deleted even if FFmpeg
        itself exited cleanly (we don't want a silently truncated video).
    """
    try:
        proc.stdin.close()  # signal end-of-stream; MUST precede wait()
    except OSError:
        pass  # already closed (e.g. after BrokenPipeError was caught)
    proc.wait()
    if not success:
        output_path.unlink(missing_ok=True)
        return
    if proc.returncode != 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg exited with code {proc.returncode} while encoding "
            f"'{output_path.name}'. "
            "Re-run with FFMPEG_LOGLEVEL=verbose for details."
        )


def _load_pose_csv_flat(path: Path):
    """Return a flat-column pose DataFrame for flat or DLC/Paninski CSV headers."""
    import pandas as pd  # type: ignore

    try:
        peek = pd.read_csv(path, header=None, nrows=3, index_col=0)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Input CSV is completely empty: {path}") from exc

    if len(peek) < 3:
        is_multiindex = False
    else:
        row2_vals = {str(v).strip().lower() for v in peek.iloc[2].values}
        is_multiindex = bool(row2_vals & {"x", "y", "likelihood"})

    if is_multiindex:
        logger.debug("Detected DLC/LP/Paninski MultiIndex header in '%s' - flattening.", path.name)
        df_mi = pd.read_csv(path, header=[0, 1, 2], index_col=0)
        df_mi.columns = [
            f"{str(bp).strip()}_{str(coord).strip().lower()}"
            for _scorer, bp, coord in df_mi.columns
        ]
        df_mi.index = range(len(df_mi))
        return df_mi

    return pd.read_csv(path, index_col=0)


# ---------------------------------------------------------------------------
# EKS smoothing diagnostic plot
# ---------------------------------------------------------------------------

def plot_eks_smoothing(
    eks_csv_path: str | Path,
    output_plot_path: str | Path,
    raw_csv_path: Optional[str | Path] = None,
    bodyparts: Optional[List[str]] = None,
    coords: Optional[List[str]] = None,
    max_cols: int = 3,
    fig_width: float = 5.0,
    fig_height_per_row: float = 3.0,
) -> Path:
    """Generate a diagnostic figure comparing raw vs. EKS-smoothed coordinates.

    Each body-part × coordinate combination gets its own subplot showing:
      - A thin, semi-transparent line for the raw model output (if supplied).
      - A solid line for the EKS-smoothed trajectory.

    Parameters
    ----------
    eks_csv_path:
        Path to the EKS output CSV.  Expected flat column names of the form
        ``<bodypart>_<coord>`` (e.g. ``nose_x``, ``nose_y``).
    output_plot_path:
        Destination for the saved figure (PNG / PDF / SVG — inferred from
        extension; defaults to ``.png`` if unrecognised).
    raw_csv_path:
        Optional path to the raw (unsmoothed) predictions CSV in the same
        flat column format.  If supplied, raw traces are plotted underneath
        the smoothed ones for visual comparison.
    bodyparts:
        Subset of body-part names to plot.  If *None*, all detected body
        parts are included.
    coords:
        Subset of coordinate labels to include, e.g. ``["x", "y"]``.  If
        *None*, all coordinates are included.
    max_cols:
        Maximum number of subplots per row.  Defaults to ``3``.
    fig_width:
        Width (in inches) of each subplot column.  Defaults to ``5.0``.
    fig_height_per_row:
        Height (in inches) per subplot row.  Defaults to ``3.0``.

    Returns
    -------
    Path
        Absolute path to the written figure file.

    Raises
    ------
    FileNotFoundError
        If *eks_csv_path* (or *raw_csv_path* when supplied) does not exist.
    ValueError
        If no plottable columns are found after applying the *bodyparts* /
        *coords* filters.
    """
    import matplotlib  # type: ignore
    matplotlib.use("Agg")  # Non-interactive backend — safe for headless envs
    import matplotlib.pyplot as plt  # type: ignore
    import matplotlib.colors as mcolors  # type: ignore
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore

    eks_csv_path = Path(eks_csv_path).resolve()
    output_plot_path = Path(output_plot_path).resolve()

    if not eks_csv_path.exists():
        raise FileNotFoundError(f"EKS CSV not found: {eks_csv_path}")
    if output_plot_path.suffix.lower() not in {".png", ".pdf", ".svg", ".jpg", ".jpeg"}:
        output_plot_path = output_plot_path.with_suffix(".png")
    _ensure_parent(output_plot_path)

    eks_df = _load_pose_csv_flat(eks_csv_path)

    raw_df: Optional[pd.DataFrame] = None
    if raw_csv_path is not None:
        raw_csv_path = Path(raw_csv_path).resolve()
        if not raw_csv_path.exists():
            raise FileNotFoundError(f"Raw CSV not found: {raw_csv_path}")
        raw_df = _load_pose_csv_flat(raw_csv_path)


    # Parse column names into (bodypart, coord) pairs.
    VALID_COORDS = {"x", "y", "z", "zscore", "likelihood", "error", "nll"}
    parsed: List[Tuple[str, str, str]] = []  # (col_name, bodypart, coord)
    for col in eks_df.columns:
        parts = col.rsplit("_", 1)
        if len(parts) == 2 and parts[1].lower() in VALID_COORDS:
            parsed.append((col, parts[0], parts[1].lower()))
        else:
            parsed.append((col, col, "value"))

    # Apply filters.
    if bodyparts:
        parsed = [(c, bp, co) for c, bp, co in parsed if bp in bodyparts]
    if coords:
        parsed = [(c, bp, co) for c, bp, co in parsed if co in coords]

    if not parsed:
        raise ValueError(
            "No columns to plot after applying bodypart/coord filters. "
            f"Available columns: {list(eks_df.columns)}"
        )

    # Layout grid.
    n_plots = len(parsed)
    n_cols = min(n_plots, max_cols)
    n_rows = (n_plots + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(fig_width * n_cols, fig_height_per_row * n_rows),
        squeeze=False,
    )
    fig.suptitle("EKS Smoothing Diagnostic", fontsize=14, fontweight="bold")

    unique_bp = list(dict.fromkeys(bp for _, bp, _ in parsed))
    palette = _get_palette()
    colour_map: Dict[str, Tuple[float, float, float]] = {
        bp: mcolors.to_rgb(palette[i % len(palette)])
        for i, bp in enumerate(unique_bp)
    }

    frames = np.arange(len(eks_df))
    for plot_idx, (col, bp, coord) in enumerate(parsed):
        row_idx = plot_idx // n_cols
        col_idx = plot_idx % n_cols
        ax = axes[row_idx][col_idx]

        colour = colour_map[bp]

        if raw_df is not None and col in raw_df.columns:
            ax.plot(
                frames, raw_df[col].values,
                color=colour, alpha=0.3, linewidth=0.8,
                label="raw",
            )

        ax.plot(
            frames, eks_df[col].values,
            color=colour, alpha=0.9, linewidth=1.4,
            label="EKS",
        )

        ax.set_title(f"{bp}  ·  {coord}", fontsize=9)
        ax.set_xlabel("Frame", fontsize=8)
        ax.set_ylabel(coord, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, linewidth=0.4, alpha=0.5)

    # Hide any unused subplot panels.
    for hidden_idx in range(n_plots, n_rows * n_cols):
        axes[hidden_idx // n_cols][hidden_idx % n_cols].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(output_plot_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("EKS smoothing plot saved to %s", output_plot_path)
    return output_plot_path


# ---------------------------------------------------------------------------
# Video label overlay
# ---------------------------------------------------------------------------

def overlay_labels(
    video_path: str | Path,
    csv_path: str | Path,
    output_path: str | Path,
    likelihood_threshold: float = 0.6,
    dot_radius: int = 5,
    show_labels: bool = True,
    fps_override: Optional[float] = None,
    crf: int = 18,
    gop: Optional[int] = None,
) -> Path:
    """Render body-part coordinate dots onto a video file.

    Reads per-frame (x, y, likelihood) data from a flat-column CSV and
    draws coloured dots on each frame.  Points whose likelihood falls below
    *likelihood_threshold* are rendered as hollow grey circles to indicate
    low confidence.

    Processing uses OpenCV for I/O and drawing; the output is written as an
    H.264 MP4.

    Parameters
    ----------
    video_path:
        Path to the source ``.mp4`` (or other format supported by OpenCV).
    csv_path:
        Path to the flat-column CSV containing ``<bodypart>_x``,
        ``<bodypart>_y``, and optionally ``<bodypart>_likelihood`` columns.
        Row index is the frame index.
    output_path:
        Destination path for the annotated video (``.mp4`` enforced).
    likelihood_threshold:
        Minimum likelihood value ``[0, 1]`` for a point to be rendered as a
        solid dot.  Below this threshold the point is drawn hollow (grey).
        Defaults to ``0.6``.
    dot_radius:
        Radius in pixels of the rendered circles.  Defaults to ``5``.
    show_labels:
        If ``True``, draw the body-part name text next to each dot.
    fps_override:
        Use a custom frame rate for the output video.  If *None*, the source
        FPS is used.

    Returns
    -------
    Path
        Absolute path to the written annotated video.

    Raises
    ------
    FileNotFoundError
        If *video_path* or *csv_path* do not exist.
    RuntimeError
        If the video cannot be opened or written.
    ValueError
        If no flat or MultiIndex pose ``x`` / ``y`` column pairs are found in
        the CSV.
    """
    import numpy as np  # type: ignore

    video_path = Path(video_path).resolve()
    csv_path = Path(csv_path).resolve()
    output_path = Path(output_path).resolve().with_suffix(".mp4")

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    _ensure_parent(output_path)

    df = _load_pose_csv_flat(csv_path)

    # Discover body parts that have both _x and _y columns.
    body_parts: List[str] = []
    for col in df.columns:
        if col.endswith("_x"):
            bp = col[:-2]
            if f"{bp}_y" in df.columns:
                body_parts.append(bp)

    if not body_parts:
        raise ValueError(
            f"No pose x/y column pairs found in '{csv_path}'. Expected flat "
            "<bodypart>_x / <bodypart>_y columns or a DLC/Paninski MultiIndex "
            "CSV with coord levels named x and y. "
            f"Available columns: {list(df.columns)}"
        )

    logger.info(
        "Overlaying %d body parts onto '%s'  (threshold=%.2f)",
        len(body_parts), video_path.name, likelihood_threshold,
    )

    # ------------------------------------------------------------------
    # Open source video — strict cv2 only; no moviepy, no full RAM load.
    # ------------------------------------------------------------------
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "opencv-python is not installed.  Run: pip install opencv-python"
        ) from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    raw_src_fps: float = float(fps_override or (cap.get(cv2.CAP_PROP_FPS) or 30.0))
    src_fps: float = raw_src_fps if np.isfinite(raw_src_fps) and 0.0 < raw_src_fps <= 1000.0 else 30.0
    frame_w: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(
        "Video: %d×%d @ %.2f FPS  (%d frames total)",
        frame_w, frame_h, src_fps, total_frames,
    )

    bp_colours: Dict[str, Tuple[int, int, int]] = {
        bp: _get_colour(i) for i, bp in enumerate(body_parts)
    }

    # Load sidecar metadata if available
    metadata_text = ""
    sidecar_path = csv_path.with_name(f"{csv_path.stem}.metadata.json")
    if sidecar_path.exists():
        import json
        try:
            with open(sidecar_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            tag = meta.get("model_tag", "unknown")
            mode = meta.get("mode", "unknown")
            slots = meta.get("ensemble_slots", [])
            metadata_text = f"Model: {tag} ({mode})"
            if slots:
                metadata_text += f" | Slots: {','.join(slots)}"
        except Exception as e:
            logger.warning("Failed to parse sidecar %s: %s", sidecar_path, e)

    # ------------------------------------------------------------------
    # Frame-by-frame processing loop — pipe raw BGR24 frames directly into
    # a single FFmpeg process (no intermediate temp file).
    # ------------------------------------------------------------------
    ffmpeg_proc = _open_ffmpeg_pipe(output_path, frame_w, frame_h, src_fps, crf=crf, gop=gop)
    frame_idx = 0
    success = False
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx < len(df):
                row = df.iloc[frame_idx]
                for bp in body_parts:
                    x_val = row.get(f"{bp}_x", np.nan)
                    y_val = row.get(f"{bp}_y", np.nan)
                    lk_val = row.get(f"{bp}_likelihood", 1.0)

                    if not (np.isfinite(x_val) and np.isfinite(y_val)):
                        continue
                    if abs(float(x_val)) > 1e6 or abs(float(y_val)) > 1e6:
                        continue

                    cx, cy = int(round(float(x_val))), int(round(float(y_val)))
                    colour = bp_colours[bp]
                    lk_clean = float(lk_val) if np.isfinite(lk_val) else 0.0

                    if lk_clean >= likelihood_threshold:
                        cv2.circle(frame, (cx, cy), dot_radius, colour, thickness=-1)
                        cv2.circle(frame, (cx, cy), dot_radius + 1, (255, 255, 255), thickness=1)
                    else:
                        cv2.circle(frame, (cx, cy), dot_radius, (180, 180, 180), thickness=1)

                    if show_labels:
                        cv2.putText(
                            frame, bp,
                            (cx + dot_radius + 2, cy - dot_radius),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=0.4,
                            color=colour,
                            thickness=1,
                            lineType=cv2.LINE_AA,
                        )

            if metadata_text:
                cv2.putText(
                    frame,
                    metadata_text,
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.6,
                    color=(200, 200, 200),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )

            try:
                ffmpeg_proc.stdin.write(frame.tobytes())
            except BrokenPipeError:
                raise RuntimeError(
                    f"FFmpeg pipe closed unexpectedly at frame {frame_idx} of "
                    f"'{video_path.name}'. FFmpeg likely ran out of memory or hit a "
                    "codec error. Check available disk space and system RAM."
                )
            frame_idx += 1

            if frame_idx % 500 == 0:
                logger.info("  … processed %d / %d frames", frame_idx, total_frames)

        success = True
    finally:
        cap.release()
        _finish_ffmpeg_pipe(ffmpeg_proc, output_path, success=success)

    logger.info("Annotated video written to %s  (%d frames)", output_path, frame_idx)
    return output_path


def overlay_label_layers(
    video_path: str | Path,
    layers: List[Dict[str, object]],
    output_path: str | Path,
    likelihood_threshold: float = 0.6,
    dot_radius: int = 5,
    show_labels: bool = True,
    fps_override: Optional[float] = None,
) -> Path:
    """Render several pose CSV layers onto one diagnostic video.

    Each layer dict must include ``csv_path`` and may include ``label`` and
    ``kind``.  ``kind="eks"`` is drawn with larger green markers; raw model
    layers are drawn smaller with palette colors so model disagreement remains
    visible.
    """
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "opencv-python is not installed.  Run: pip install opencv-python"
        ) from exc
    import numpy as np  # type: ignore

    video_path = Path(video_path).resolve()
    output_path = Path(output_path).resolve().with_suffix(".mp4")

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not layers:
        raise ValueError("At least one pose layer is required.")

    loaded_layers: List[Dict[str, object]] = []
    for idx, layer in enumerate(layers):
        csv_path = Path(layer["csv_path"]).resolve()
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        df = _load_pose_csv_flat(csv_path)
        body_parts: List[str] = []
        for col in df.columns:
            if col.endswith("_x"):
                bp = col[:-2]
                if f"{bp}_y" in df.columns:
                    body_parts.append(bp)

        if not body_parts:
            raise ValueError(
                f"No pose x/y column pairs found in '{csv_path}'. Expected flat "
                "<bodypart>_x / <bodypart>_y columns or a DLC/Paninski MultiIndex "
                "CSV with coord levels named x and y. "
                f"Available columns: {list(df.columns)}"
            )

        kind = str(layer.get("kind", "raw")).lower()
        color = (30, 220, 30) if kind == "eks" else _get_colour(idx)
        loaded_layers.append(
            {
                "csv_path": csv_path,
                "df": df,
                "body_parts": body_parts,
                "label": str(layer.get("label", csv_path.stem)),
                "kind": kind,
                "color": color,
            }
        )

    _ensure_parent(output_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    raw_src_fps: float = float(fps_override or (cap.get(cv2.CAP_PROP_FPS) or 30.0))
    src_fps: float = raw_src_fps if np.isfinite(raw_src_fps) and 0.0 < raw_src_fps <= 1000.0 else 30.0
    frame_w: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(
        "Overlaying %d pose layer(s) onto '%s'  (threshold=%.2f)",
        len(loaded_layers), video_path.name, likelihood_threshold,
    )

    # ------------------------------------------------------------------
    # Frame-by-frame processing loop — pipe raw BGR24 frames directly into
    # a single FFmpeg process (no intermediate temp file).
    # ------------------------------------------------------------------
    ffmpeg_proc = _open_ffmpeg_pipe(output_path, frame_w, frame_h, src_fps, crf=crf, gop=gop)
    frame_idx = 0
    success = False
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            for layer in loaded_layers:
                df = layer["df"]
                if frame_idx >= len(df):  # type: ignore[arg-type]
                    continue

                row = df.iloc[frame_idx]  # type: ignore[attr-defined]
                kind = layer["kind"]
                label = layer["label"]
                color = layer["color"]
                is_eks = kind == "eks"
                layer_radius = dot_radius + 2 if is_eks else max(2, dot_radius - 2)

                for bp in layer["body_parts"]:  # type: ignore[union-attr]
                    x_val = row.get(f"{bp}_x", np.nan)
                    y_val = row.get(f"{bp}_y", np.nan)
                    lk_val = row.get(f"{bp}_likelihood", 1.0)

                    if not (np.isfinite(x_val) and np.isfinite(y_val)):
                        continue
                    if abs(float(x_val)) > 1e6 or abs(float(y_val)) > 1e6:
                        continue

                    cx, cy = int(round(float(x_val))), int(round(float(y_val)))
                    lk_clean = float(lk_val) if np.isfinite(lk_val) else 0.0

                    if lk_clean >= likelihood_threshold:
                        if is_eks:
                            cv2.circle(frame, (cx, cy), layer_radius, color, thickness=-1)
                            cv2.circle(frame, (cx, cy), layer_radius + 2, (255, 255, 255), thickness=2)
                        else:
                            cv2.circle(frame, (cx, cy), layer_radius, color, thickness=2)
                    else:
                        cv2.circle(frame, (cx, cy), layer_radius, (180, 180, 180), thickness=1)

                    if show_labels:
                        cv2.putText(
                            frame,
                            f"{label}:{bp}",
                            (cx + layer_radius + 2, cy - layer_radius),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=0.35,
                            color=color,
                            thickness=1,
                            lineType=cv2.LINE_AA,
                        )

            try:
                ffmpeg_proc.stdin.write(frame.tobytes())
            except BrokenPipeError:
                raise RuntimeError(
                    f"FFmpeg pipe closed unexpectedly at frame {frame_idx} of "
                    f"'{video_path.name}'. FFmpeg likely ran out of memory or hit a "
                    "codec error. Check available disk space and system RAM."
                )
            frame_idx += 1

            if frame_idx % 500 == 0:
                logger.info("  … processed %d / %d frames", frame_idx, total_frames)

        success = True
    finally:
        cap.release()
        _finish_ffmpeg_pipe(ffmpeg_proc, output_path, success=success)

    logger.info("Layered annotated video written to %s  (%d frames)", output_path, frame_idx)
    return output_path


# ---------------------------------------------------------------------------
# Trial-based batch helper
# ---------------------------------------------------------------------------

def process_trial_overlays(
    trial_dir: Path,
    threshold: float = 0.6,
    dot_radius: int = 5,
    show_labels: bool = True,
) -> List[Path]:
    """Render label overlays for all video/CSV pairs in a Trial directory.

    This function implements the trial-based workflow for the overlay
    visualization step:

    1. Discovers all ``.mp4`` files directly inside *trial_dir*.
    2. For each video, searches for a matching ``.csv`` coordinate file
       (same stem) in the same directory.
    3. Creates a ``videos-labeled/`` subdirectory inside *trial_dir*.
    4. Calls :func:`overlay_labels` on each matched video+CSV pair, writing
       the annotated output to ``videos-labeled/<stem>_labeled.mp4``.

    Parameters
    ----------
    trial_dir:
        Absolute path to a single Trial directory (the leaf of the
        ``YYYY-MM-DD / Experiment_Name / Trial_Name`` hierarchy).
        Must already exist.
    threshold:
        Minimum likelihood value for a point to be drawn as a solid dot.
        Passed directly to :func:`overlay_labels`.  Defaults to ``0.6``.
    dot_radius:
        Radius in pixels of the rendered circles.  Defaults to ``5``.
    show_labels:
        If ``True``, draw body-part name text next to each dot.

    Returns
    -------
    List[Path]
        Absolute paths to the written annotated video files.

    Raises
    ------
    FileNotFoundError
        If *trial_dir* does not exist.

    Notes
    -----
    Videos without a matching ``.csv`` file are logged as warnings and
    skipped rather than raising an exception, so a partially complete
    trial directory still produces as many outputs as possible.
    """
    trial_dir = trial_dir.resolve()

    if not trial_dir.exists():
        raise FileNotFoundError(f"Trial directory not found: {trial_dir}")

    mp4_files: List[Path] = sorted(trial_dir.glob("*.mp4"))

    if not mp4_files:
        logger.warning("No .mp4 files found in trial directory: %s", trial_dir)
        return []

    logger.info(
        "[TRIAL overlay] %s  (%d .mp4 file(s))",
        trial_dir, len(mp4_files),
    )

    # Create labeled output subdirectory
    labeled_dir = trial_dir / "videos-labeled"
    labeled_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", labeled_dir)

    output_paths: List[Path] = []

    for mp4_path in mp4_files:
        # Look for a CSV with the same stem in the trial directory
        csv_path = trial_dir / mp4_path.with_suffix(".csv").name

        if not csv_path.exists():
            logger.warning(
                "No matching CSV for '%s' — expected '%s'. Skipping.",
                mp4_path.name, csv_path.name,
            )
            continue

        out_path = labeled_dir / f"{mp4_path.stem}_labeled.mp4"

        try:
            result = overlay_labels(
                video_path=mp4_path,
                csv_path=csv_path,
                output_path=out_path,
                likelihood_threshold=threshold,
                dot_radius=dot_radius,
                show_labels=show_labels,
            )
            output_paths.append(result)
            logger.info(
                "  Overlaid: %s + %s  →  %s",
                mp4_path.name, csv_path.name, result.name,
            )
        except Exception as exc:
            logger.error(
                "  Failed to overlay '%s': %s", mp4_path.name, exc
            )
            run_summary.add_corrupted_file(mp4_path.name, f"Overlay failed: {exc}", trial_dir.name)

    logger.info(
        "[TRIAL overlay] Complete.  %d / %d video(s) annotated.",
        len(output_paths), len(mp4_files),
    )
    return output_paths


# ─────────────────────────────────────────────────────────────────────────────
#  CONVERSION QUALITY CONTROL PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_conversion_analysis(ledger_path: Path, output_png: Path) -> Path:
    """Generate a two-panel Before & After slope chart from the batch-ingest ledger CSV.

    Reads *ledger_path* (the ``conversion_ledger.csv`` written by
    :func:`~pipeline.batch_convert.run_batch_ingestion`) and produces a
    ``1 × 2`` categorical slope-chart figure:

    * **Panel 1 — File Size Reduction:**
      One slope line per file, running from the AVI size (left anchor) to the
      MP4 size (right anchor).  Downward slopes indicate compression savings.

    * **Panel 2 — SSIM Degradation:**
      One slope line per file, running from ``1.0`` (left anchor — the AVI is
      the ground-truth reference) to the measured SSIM value (right anchor).
      A red dashed line at ``0.98`` marks the quality target.

    Both panels colour-code lines by ``Camera_Name``.  The legend shows exactly
    one entry per camera.

    Parameters
    ----------
    ledger_path:
        Absolute path to the ``conversion_ledger.csv`` produced by the
        batch-ingest step.  Must exist.
    output_png:
        Destination path for the saved PNG figure.  The parent directory is
        created automatically if it does not exist.  The ``.png`` extension is
        enforced regardless of the supplied suffix.

    Returns
    -------
    Path
        Resolved absolute path to the written PNG file.

    Raises
    ------
    FileNotFoundError
        If *ledger_path* does not exist.
    ValueError
        If the ledger contains no rows with valid numeric data after filtering
        out ``ERROR`` entries.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    ledger_path = Path(ledger_path).resolve()
    output_png  = Path(output_png).resolve()

    if not ledger_path.exists():
        raise FileNotFoundError(f"Ledger not found: {ledger_path}")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    if output_png.suffix.lower() != ".png":
        output_png = output_png.with_suffix(".png")

    df = pd.read_csv(ledger_path)

    # Drop rows that contain ERROR strings in the columns we need
    for col in ("AVI_Size_MB", "MP4_Size_MB", "SSIM"):
        if col in df.columns:
            df = df[df[col].astype(str) != "ERROR"]

    for col in ("AVI_Size_MB", "MP4_Size_MB", "SSIM"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["AVI_Size_MB", "MP4_Size_MB", "SSIM"])

    if df.empty:
        raise ValueError(
            f"No valid rows remain in '{ledger_path.name}' after filtering ERROR entries."
        )

    df = df.reset_index(drop=True)

    # ── Camera-name palette ───────────────────────────────────────────────────
    _PALETTE = ["#4878CF", "#D65F5F", "#6ACC65", "#B47CC7", "#C4AD66", "#77BEDB"]
    cameras   = df["Camera_Name"].unique().tolist() if "Camera_Name" in df.columns else ["all"]
    cam_color = {cam: _PALETTE[i % len(_PALETTE)] for i, cam in enumerate(cameras)}

    # ── Figure layout ─────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ── Panel 1: File Size Reduction slope chart ──────────────────────────────
    _legend_done_1: set = set()
    for _, row in df.iterrows():
        cam   = row["Camera_Name"] if "Camera_Name" in df.columns else "all"
        color = cam_color[cam]
        label = cam if cam not in _legend_done_1 else "_nolegend_"
        _legend_done_1.add(cam)
        ax1.plot(
            ["AVI", "MP4"],
            [row["AVI_Size_MB"], row["MP4_Size_MB"]],
            marker="o", color=color, alpha=0.6, linewidth=1.5,
            markersize=5, label=label,
        )

    ax1.set_ylabel("Size (MB)", fontsize=11)
    ax1.set_title("File Size Reduction", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=8, framealpha=0.7)
    ax1.grid(True, axis="y", linewidth=0.4, alpha=0.4)

    # ── Panel 2: SSIM Degradation slope chart ────────────────────────────────
    _legend_done_2: set = set()
    for _, row in df.iterrows():
        cam   = row["Camera_Name"] if "Camera_Name" in df.columns else "all"
        color = cam_color[cam]
        label = cam if cam not in _legend_done_2 else "_nolegend_"
        _legend_done_2.add(cam)
        ax2.plot(
            ["AVI", "MP4"],
            [1.0, row["SSIM"]],
            marker="o", color=color, alpha=0.6, linewidth=1.5,
            markersize=5, label=label,
        )

    ax2.axhline(y=0.98, color="red", linestyle="--", linewidth=1.2, label="Target ≥ 0.98")
    ax2.set_ylim(0.95, 1.005)
    ax2.set_ylabel("SSIM Score", fontsize=11)
    ax2.set_title("SSIM Degradation", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=8, framealpha=0.7)
    ax2.grid(True, axis="y", linewidth=0.4, alpha=0.4)

    # ── Shared title + export ─────────────────────────────────────────────────
    n_below = int((df["SSIM"] < 0.98).sum())
    fig.suptitle(
        f"Conversion Quality Control  |  {len(df)} files  |  "
        f"{len(cameras)} camera(s)  |  {n_below} file(s) below SSIM target",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(output_png), dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("QC plot saved: %s  (%d files)", output_png, len(df))
    return output_png
