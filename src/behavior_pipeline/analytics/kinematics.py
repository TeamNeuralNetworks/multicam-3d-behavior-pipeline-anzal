#!/usr/bin/env python3
"""
behavior_pipeline.analytics.kinematics
========================================
Unified 3D trajectory visualisation, consolidating:

    archive/legacy_analytics/plot_3d_trajectory.py
    archive/legacy_analytics/plot_3d_trajectory_parallel.py

And extending with an optional Anipose-native visualization path.

Public API
----------
def plot_3d_trajectory(
    input_csv       : Path,
    out_dir         : Path = Path("outputs/3d_triangulation"),
    bodyparts       : list | None = None,
    trail_len       : int  = 230,
    parallel        : bool = False,
    n_workers       : int | None = None,
    anipose_viz     : bool = False,
    anipose_project_dir: Path | None = None,
) -> None

Execution paths
~~~~~~~~~~~~~~~
parallel=False, anipose_viz=False (default)
    Serial matplotlib.animation.FuncAnimation render.
    Output: outputs/3d_triangulation/3d_trajectory.mp4
            outputs/3d_triangulation/3d_trajectory_static.png

parallel=True,  anipose_viz=False
    Multiprocessing frame-chunk render + ffmpeg stitch.
    Uses (cpu_count - 2) workers by default, configurable via n_workers.
    trail_len is reduced to 50 in this mode for memory efficiency.
    Output: outputs/3d_triangulation/3d_trajectory.mp4

parallel=False, anipose_viz=True
    Delegates to `anipose run-viz` (subprocess) which calls
    label-2d → label-3d → label-combined using the Anipose project's
    calibrated camera context.  Fastest for multi-view overlays.
    Requires anipose_project_dir to be set.
    Output: determined by Anipose project structure.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

logger = logging.getLogger(__name__)

#: Default body-part set for the 3D rig
DEFAULT_BODYPARTS: List[str] = ["head_bar", "left_paw", "right_paw"]

#: Body-part colours for animation
_COLORS: Dict[str, str] = {
    "head_bar":  "red",
    "left_paw":  "blue",
    "right_paw": "green",
}

#: Colormap family by side (left=Blues, right=Greens, head=Reds)
# Viridis value per anatomical level: toe=darkest → shoulder=lightest.
# Same value for both left and right — darkness encodes anatomy, not side.
# Head/bar = black.
_ANAT_VIRIDIS: Dict[str, float] = {
    "toe":      0.05,
    "paw":      0.28,
    "wrist":    0.28,
    "ankle":    0.28,
    "elbow":    0.55,
    "knee":     0.55,
    "shoulder": 0.82,
    "hip":      0.82,
}

def _bp_color(bp: str):
    """Return RGBA: viridis by anatomical level (toe dark → shoulder light), headbar black."""
    b = bp.lower()
    if any(k in b for k in ("head", "bar", "nose", "snout")):
        return (0.0, 0.0, 0.0, 1.0)  # black
    for kw, v in _ANAT_VIRIDIS.items():
        if kw in b:
            return plt.get_cmap("viridis")(v)
    return plt.get_cmap("viridis")(0.5)

# Keep for video-render paths that still use _CMAPS
_CMAPS: Dict[str, str] = {
    "head_bar":  "Greys",
    "left_paw":  "Blues",
    "right_paw": "Greens",
}

#: Standard H.264 output encoding args (CRF 15, GOP 1 = all-keyframe)
_FFMPEG_ENCODE_ARGS: List[str] = [
    "-vcodec", "libx264",
    "-pix_fmt", "yuv420p",
    "-crf",     "15",
    "-g",       "1",
]

# Real-data view selected from anthime_data:
# Plotly camera eye ~= (0, 0, 2.814), i.e. a top-down Z view of raw axes.
_REAL_DATA_VIEW_ELEV = 90
_REAL_DATA_VIEW_AZIM = 0

_TRAJECTORY_VIEWS: List[Tuple[str, int, int]] = [
    ("Top-down XY (real-data view)", _REAL_DATA_VIEW_ELEV, _REAL_DATA_VIEW_AZIM),
    ("Front XZ", 0, 0),
    ("Side YZ", 0, 90),
]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _available_bodyparts(df: pd.DataFrame) -> List[str]:
    """Infer bodyparts with x/y/z columns from a flat Anipose pose-3d CSV."""
    bodyparts: List[str] = []
    columns = set(str(col) for col in df.columns)
    for column in df.columns:
        name = str(column)
        if not name.endswith("_x"):
            continue
        bp = name[:-2]
        if {f"{bp}_x", f"{bp}_y", f"{bp}_z"}.issubset(columns):
            bodyparts.append(bp)
    return bodyparts


def _load_coords(input_csv: Path, bodyparts: List[str]) -> Tuple[Dict[str, np.ndarray], int]:
    """Load complete 3D points while preserving missing observations."""
    try:
        df = pd.read_csv(input_csv)
    except pd.errors.EmptyDataError:
        raise ValueError(f"Input CSV is empty: {input_csv}")
    num_frames = len(df)
    coords: Dict[str, np.ndarray] = {}
    available = _available_bodyparts(df)
    missing = [bp for bp in bodyparts if bp not in available]
    if missing:
        raise ValueError(
            f"Bodypart(s) missing from pose-3d CSV {input_csv.name}: {missing}. "
            f"Available bodyparts: {available or 'none'}"
        )
    for bp in bodyparts:
        x = pd.to_numeric(df[f"{bp}_x"], errors="coerce").values
        y = pd.to_numeric(df[f"{bp}_y"], errors="coerce").values
        z = pd.to_numeric(df[f"{bp}_z"], errors="coerce").values
        points = np.column_stack([x, y, z]).astype(float, copy=False)
        points[~np.isfinite(points).all(axis=1)] = np.nan
        coords[bp] = points
    return coords, num_frames


def _finite_3d_counts(coords: Dict[str, np.ndarray], bodyparts: List[str]) -> Dict[str, int]:
    """Count rows where each bodypart has finite x/y/z coordinates."""
    return {
        bp: int(np.isfinite(coords[bp]).all(axis=1).sum())
        for bp in bodyparts
    }


def _select_finite_bodyparts(
    coords: Dict[str, np.ndarray],
    bodyparts: List[str],
) -> Tuple[List[str], Dict[str, int]]:
    """Keep bodyparts that have at least one complete finite 3D point."""
    counts = _finite_3d_counts(coords, bodyparts)
    usable = [bp for bp in bodyparts if counts[bp] > 0]
    return usable, counts


def _infer_bodyparts(input_csv: Path) -> List[str]:
    """Read a pose-3d header and return bodyparts available for plotting."""
    try:
        df = pd.read_csv(input_csv, nrows=0)
    except pd.errors.EmptyDataError:
        raise ValueError(f"Input CSV is empty: {input_csv}")
    bodyparts = _available_bodyparts(df)
    if not bodyparts:
        raise ValueError(
            f"No bodypart x/y/z triplets found in pose-3d CSV: {input_csv}"
        )
    preferred = [bp for bp in DEFAULT_BODYPARTS if bp in bodyparts]
    extras = [bp for bp in bodyparts if bp not in preferred]
    return preferred + extras


def _compute_axis_limits(
    coords: Dict[str, np.ndarray], bodyparts: List[str]
) -> Dict[str, Tuple[float, float]]:
    """Return {axis: (min, max)} across all body-parts, NaN-safe."""
    if not bodyparts:
        raise ValueError("No bodyparts with finite complete 3D coordinates were selected.")
    all_x = np.concatenate([coords[bp][:, 0] for bp in bodyparts])
    all_y = np.concatenate([coords[bp][:, 1] for bp in bodyparts])
    all_z = np.concatenate([coords[bp][:, 2] for bp in bodyparts])
    if not (np.isfinite(all_x).any() and np.isfinite(all_y).any() and np.isfinite(all_z).any()):
        raise ValueError("No finite 3D coordinates found in selected bodyparts.")
    return {
        "x": (float(np.nanmin(all_x)), float(np.nanmax(all_x))),
        "y": (float(np.nanmin(all_y)), float(np.nanmax(all_y))),
        "z": (float(np.nanmin(all_z)), float(np.nanmax(all_z))),
    }


def _skeleton_edges(bodyparts: List[str]) -> List[Tuple[str, str]]:
    """Return simple skeleton edges that are present in the selected bodyparts."""
    preferred = [
        ("head_bar", "left_paw"),
        ("head_bar", "right_paw"),
    ]
    present = set(bodyparts)
    edges = [edge for edge in preferred if edge[0] in present and edge[1] in present]
    if edges:
        return edges
    return [
        (bodyparts[i], bodyparts[i + 1])
        for i in range(max(0, len(bodyparts) - 1))
    ]


def _trail_bodyparts(bodyparts: List[str]) -> List[str]:
    """Return bodyparts to render motion trails for."""
    preferred = [bp for bp in ("left_paw", "right_paw") if bp in bodyparts]
    return preferred or bodyparts[: min(2, len(bodyparts))]


def _median_point(coords: Dict[str, np.ndarray], bodypart: str) -> Optional[np.ndarray]:
    pts = coords.get(bodypart)
    if pts is None:
        return None
    finite = pts[np.isfinite(pts).all(axis=1)]
    if len(finite) == 0:
        return None
    return np.nanmedian(finite, axis=0)


def _first_named_bodypart(bodyparts: List[str], required: tuple[str, ...], preferred: tuple[str, ...]) -> Optional[str]:
    matches = [
        bp for bp in bodyparts
        if all(term in bp.lower() for term in required)
    ]
    for term in preferred:
        preferred_matches = [bp for bp in matches if term in bp.lower()]
        if preferred_matches:
            return preferred_matches[0]
    if not required:
        return None
    return matches[0] if matches else None


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        return np.eye(3)
    x, y, z = axis / norm
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    C = 1.0 - c
    return np.array([
        [c + x * x * C,     x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C,     y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def _apply_rotation(coords: Dict[str, np.ndarray], rotation: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        bp: np.asarray(pts, dtype=float) @ rotation.T
        for bp, pts in coords.items()
    }


def _orient_coords_for_display(
    coords: Dict[str, np.ndarray],
    bodyparts: List[str],
) -> Dict[str, np.ndarray]:
    """Return a display-space copy with a consistent anatomical orientation.

    This is intentionally visualization-only. It does not rewrite Anipose CSVs;
    it just makes plots easier to interpret when calibration axes are swapped,
    flipped, or tilted.
    """
    oriented = {bp: np.array(pts, dtype=float, copy=True) for bp, pts in coords.items()}
    head_bp = _first_named_bodypart(
        bodyparts,
        required=(),
        preferred=("head_bar", "head", "bar", "nose", "snout"),
    )
    left_toe_bp = _first_named_bodypart(
        bodyparts,
        required=("left",),
        preferred=("toe", "paw", "wrist", "ankle"),
    )
    right_toe_bp = _first_named_bodypart(
        bodyparts,
        required=("right",),
        preferred=("toe", "paw", "wrist", "ankle"),
    )
    low_bps = [
        bp for bp in bodyparts
        if any(term in bp.lower() for term in ("toe", "paw", "wrist", "ankle"))
    ]

    def point(bp: Optional[str]) -> Optional[np.ndarray]:
        return _median_point(oriented, bp) if bp else None

    head = point(head_bp)
    low_points = [p for bp in low_bps if (p := point(bp)) is not None]
    toe_points = [p for p in (point(left_toe_bp), point(right_toe_bp)) if p is not None]
    toe_mid = np.nanmean(np.vstack(toe_points or low_points), axis=0) if (toe_points or low_points) else None

    # Headbar should be above toes/paws in display Z.
    if head is not None and toe_mid is not None and head[2] < toe_mid[2]:
        for pts in oriented.values():
            pts[:, 2] *= -1.0

    # The left/right toe line should lie flat in the XY plane.
    left = point(left_toe_bp)
    right = point(right_toe_bp)
    if left is not None and right is not None:
        toe_axis = right - left
        target = np.array([toe_axis[0], toe_axis[1], 0.0], dtype=float)
        if np.linalg.norm(toe_axis) > 1e-9 and np.linalg.norm(target) > 1e-9:
            target *= np.linalg.norm(toe_axis) / np.linalg.norm(target)
            axis = np.cross(toe_axis, target)
            denom = np.linalg.norm(toe_axis) * np.linalg.norm(target)
            angle = float(np.arccos(np.clip(np.dot(toe_axis, target) / denom, -1.0, 1.0)))
            oriented = _apply_rotation(oriented, _rotation_matrix(axis, angle))

    # Toes/paws should point to the right side of the plot (+X) from the headbar.
    head = point(head_bp)
    low_points = [p for bp in low_bps if (p := point(bp)) is not None]
    toe_points = [p for p in (point(left_toe_bp), point(right_toe_bp)) if p is not None]
    toe_mid = np.nanmean(np.vstack(toe_points or low_points), axis=0) if (toe_points or low_points) else None
    if head is not None and toe_mid is not None:
        forward_xy = toe_mid[:2] - head[:2]
        if np.linalg.norm(forward_xy) > 1e-9:
            angle = -float(np.arctan2(forward_xy[1], forward_xy[0]))
            oriented = _apply_rotation(oriented, _rotation_matrix(np.array([0.0, 0.0, 1.0]), angle))

    # Put the animal's anatomical right side toward the viewer (+Y).
    left = point(left_toe_bp)
    right = point(right_toe_bp)
    if left is not None and right is not None and right[1] < left[1]:
        for pts in oriented.values():
            pts[:, 1] *= -1.0

    # Final guard after rotations/flips.
    head = point(head_bp)
    low_points = [p for bp in low_bps if (p := point(bp)) is not None]
    if head is not None and low_points:
        low_mid = np.nanmean(np.vstack(low_points), axis=0)
        if head[2] < low_mid[2]:
            for pts in oriented.values():
                pts[:, 2] *= -1.0

    return oriented


def _use_real_data_topdown_view(ax) -> None:
    """Apply the real-data view selected in the orientation inspector."""
    ax.view_init(elev=_REAL_DATA_VIEW_ELEV, azim=_REAL_DATA_VIEW_AZIM)


def _set_axis_limits_and_labels(ax, limits: Dict[str, Tuple[float, float]], margin: float) -> None:
    ax.set_xlim(limits["x"][0] - margin, limits["x"][1] + margin)
    ax.set_ylim(limits["y"][0] - margin, limits["y"][1] + margin)
    ax.set_zlim(limits["z"][0] - margin, limits["z"][1] + margin)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")


def _init_trajectory_view_artists(
    fig,
    limits: Dict[str, Tuple[float, float]],
    bodyparts: List[str],
    *,
    include_legend: bool = False,
) -> List[dict]:
    """Create synchronized artists for the three trajectory video views."""
    panels: List[dict] = []
    skeleton_edges = _skeleton_edges(bodyparts)
    trail_bps = _trail_bodyparts(bodyparts)
    for idx, (label, elev, azim) in enumerate(_TRAJECTORY_VIEWS, 1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        _set_axis_limits_and_labels(ax, limits, margin=10)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(label)
        scatters = {
            bp: ax.plot([], [], [], "o", color=_COLORS.get(bp, "gray"), label=bp)[0]
            for bp in bodyparts
        }
        lines = {
            edge: ax.plot([], [], [], "-", color="gray", alpha=0.8)[0]
            for edge in skeleton_edges
        }
        trails = {
            bp: ax.plot([], [], [], "-", color=_COLORS.get(bp, "gray"), alpha=0.4, linewidth=2)[0]
            for bp in trail_bps
        }
        if include_legend and idx == 1:
            ax.legend(fontsize=7)
        panels.append({"ax": ax, "scatters": scatters, "lines": lines, "trails": trails})
    return panels


def _update_trajectory_view_artists(
    panels: List[dict],
    coords: Dict[str, np.ndarray],
    bodyparts: List[str],
    frame_idx: int,
    trail_len: int,
    metadata: Optional[dict] = None,
) -> List[object]:
    artists: List[object] = []
    title = f"Frame {frame_idx}"
    if metadata and "model_tag" in metadata:
        title += f" | Model: {metadata['model_tag']}"
    skeleton_edges = _skeleton_edges(bodyparts)
    for panel in panels:
        panel["ax"].set_title(f"{panel['ax'].get_title().split(' | ')[0]} | {title}")
        for bp in bodyparts:
            pt = coords[bp][frame_idx]
            scatter = panel["scatters"][bp]
            scatter.set_data(np.array([pt[0]]), np.array([pt[1]]))
            scatter.set_3d_properties(np.array([pt[2]]))
            artists.append(scatter)
        for edge in skeleton_edges:
            a = coords[edge[0]][frame_idx]
            b = coords[edge[1]][frame_idx]
            line = panel["lines"][edge]
            line.set_data(np.array([a[0], b[0]]), np.array([a[1], b[1]]))
            line.set_3d_properties(np.array([a[2], b[2]]))
            artists.append(line)
        start_idx = max(0, frame_idx - trail_len)
        for bp, trail in panel["trails"].items():
            trail_pts = coords[bp][start_idx : frame_idx + 1]
            trail.set_data(trail_pts[:, 0], trail_pts[:, 1])
            trail.set_3d_properties(trail_pts[:, 2])
            artists.append(trail)
    return artists


# ─────────────────────────────────────────────────────────────────────────────
# Serial path  (plot_3d_trajectory.py)
# ─────────────────────────────────────────────────────────────────────────────

def _render_static_plot(
    coords: Dict[str, np.ndarray],
    num_frames: int,
    out_dir: Path,
    bodyparts: List[str],
    metadata: Optional[dict] = None,
    input_csv: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> None:
    """Static 3D plot with top, front, and side views."""
    # ── Trial label ────────────────────────────────────────────────────────────
    trial_label = ""
    if input_csv is not None:
        parts = input_csv.parts
        try:
            pose3d_idx = next(i for i, p in enumerate(parts) if p == "pose-3d")
            trial_label = parts[pose3d_idx - 1]
        except StopIteration:
            trial_label = input_csv.stem

    suptitle = f"Trial: {trial_label}  |  {num_frames} frames"
    if metadata and "model_tag" in metadata:
        suptitle += f"  |  Model: {metadata['model_tag']}"

    limits = _compute_axis_limits(coords, bodyparts)
    fig = plt.figure(figsize=(18, 6))
    fig.suptitle(suptitle, fontsize=11)

    from matplotlib.ticker import FuncFormatter
    for idx, (label, elev, azim) in enumerate(_TRAJECTORY_VIEWS, 1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        _set_axis_limits_and_labels(ax, limits, margin=10)
        for bp in bodyparts:
            pts = coords[bp]
            color = _bp_color(bp)
            ax.scatter(
                pts[:, 0], pts[:, 1], pts[:, 2],
                color=color, alpha=0.35, s=2, edgecolors="none",
            )
            ax.plot([], [], [], "o", color=color, label=bp)
        ax.zaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}"))
        ax.set_title(label, fontsize=9)
        ax.view_init(elev=elev, azim=azim)
        if idx == 1:
            ax.legend(fontsize=7, markerscale=3)

    static_out = Path(output_path) if output_path is not None else out_dir / "3d_trajectory_static.png"
    static_out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(static_out, dpi=300)
    plt.close(fig)
    logger.info(f"Static plot saved to {static_out}")


def _render_serial(
    coords: Dict[str, np.ndarray],
    num_frames: int,
    out_dir: Path,
    bodyparts: List[str],
    trail_len: int,
    metadata: Optional[dict] = None,
    output_path: Optional[Path] = None,
    *,
    fps: float,
) -> None:
    """Serial FuncAnimation render — mirrors plot_3d_trajectory.py exactly."""
    limits = _compute_axis_limits(coords, bodyparts)

    from behavior_pipeline.pipeline.batch_convert import resolve_fftool

    matplotlib.rcParams["animation.ffmpeg_path"] = resolve_fftool("ffmpeg")
    fig = plt.figure(figsize=(18, 6))
    try:
        panels = _init_trajectory_view_artists(fig, limits, bodyparts, include_legend=True)

        def _update(frame_idx: int):
            if frame_idx % 1000 == 0:
                logger.info(f"Rendering frame {frame_idx}/{num_frames}")
            return _update_trajectory_view_artists(
                panels, coords, bodyparts, frame_idx, trail_len, metadata=metadata
            )

        ani = animation.FuncAnimation(fig, _update, frames=num_frames, blit=False)
        out_vid = Path(output_path) if output_path is not None else out_dir / "3d_trajectory.mp4"
        out_vid.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving video to {out_vid}…")
        ani.save(str(out_vid), writer="ffmpeg", fps=fps,
                 extra_args=_FFMPEG_ENCODE_ARGS)
        logger.info("Serial render done.")
    finally:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Parallel path  (plot_3d_trajectory_parallel.py)
# ─────────────────────────────────────────────────────────────────────────────

def _render_chunk(args: tuple) -> int:
    """Worker: render a contiguous block of frames and save PNGs."""
    start_frame, end_frame, coords, bps, trail_len, limits, out_dir, metadata = args

    fig = plt.figure(figsize=(18, 6))
    panels = _init_trajectory_view_artists(fig, limits, bps, include_legend=True)

    for frame_idx in range(start_frame, end_frame):
        _update_trajectory_view_artists(
            panels, coords, bps, frame_idx, trail_len, metadata=metadata
        )
        out_file = Path(out_dir) / f"frame_{frame_idx:05d}.png"
        fig.tight_layout()
        fig.savefig(out_file, dpi=100)

    plt.close(fig)
    return end_frame - start_frame


def _render_parallel(
    coords: Dict[str, np.ndarray],
    num_frames: int,
    out_dir: Path,
    bodyparts: List[str],
    trail_len: int,
    n_workers: Optional[int],
    metadata: Optional[dict] = None,
    output_path: Optional[Path] = None,
    *,
    fps: float,
) -> None:
    """Parallel frame-chunk render + ffmpeg stitch — mirrors plot_3d_trajectory_parallel.py."""
    frames_dir = out_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    limits     = _compute_axis_limits(coords, bodyparts)
    _n_workers = n_workers or max(1, mp.cpu_count() - 2)
    chunk_size = int(np.ceil(num_frames / _n_workers))

    args_list = [
        (
            i,
            min(i + chunk_size, num_frames),
            coords,
            bodyparts,
            trail_len,
            limits,
            str(frames_dir),
            metadata,
        )
        for i in range(0, num_frames, chunk_size)
    ]

    logger.info(f"Rendering {num_frames} frames using {_n_workers} cores "
                f"({len(args_list)} chunks of ~{chunk_size} frames)…")

    with mp.Pool(processes=_n_workers) as pool:
        completed = 0
        for chunk_frames in pool.imap_unordered(_render_chunk, args_list):
            completed += chunk_frames
            logger.info(f"Rendered {completed}/{num_frames} frames")

    logger.info("Stitching frames with ffmpeg…")
    out_vid = Path(output_path) if output_path is not None else out_dir / "3d_trajectory.mp4"
    out_vid.parent.mkdir(parents=True, exist_ok=True)
    if out_vid.exists():
        out_vid.unlink()

    from behavior_pipeline.pipeline.batch_convert import resolve_fftool

    cmd = [
        resolve_fftool("ffmpeg"), "-y",
        "-framerate", str(fps),
        "-i",         str(frames_dir / "frame_%05d.png"),
        *_FFMPEG_ENCODE_ARGS,
        str(out_vid),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    logger.info("Done! Cleaning up frames…")
    shutil.rmtree(frames_dir)
    logger.info(f"Parallel render saved to {out_vid}")


# ─────────────────────────────────────────────────────────────────────────────
# Anipose-native path
# ─────────────────────────────────────────────────────────────────────────────

def _render_anipose(anipose_project_dir: Path) -> None:
    """
    Delegate to `anipose run-viz` for native label-2d / label-3d / label-combined.

    Anipose's run-viz is faster than the custom matplotlib path for multi-view
    overlays because it reads calibration context directly from calibration.toml.

    Parameters
    ----------
    anipose_project_dir : Path
        Root of the Anipose project (must contain config.toml / config.yaml).
    """
    project_dir = Path(anipose_project_dir).resolve()
    if not project_dir.is_dir():
        raise FileNotFoundError(f"Anipose project directory not found: {project_dir}")

    config_candidates = list(project_dir.glob("config.toml")) + \
                        list(project_dir.glob("config.yaml"))
    if not config_candidates:
        raise FileNotFoundError(
            f"No config.toml or config.yaml found in {project_dir}. "
            "Ensure this is a valid Anipose project directory."
        )

    print(f"[anipose-viz] Running `anipose run-viz` in {project_dir} …")
    print("[anipose-viz] This executes: label-2d → label-3d → label-combined")
    result = subprocess.run(
        ["anipose", "run-viz"],
        cwd=str(project_dir),
        capture_output=False,   # stream stdout/stderr live so user can monitor progress
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"`anipose run-viz` exited with code {result.returncode}. "
            "Check Anipose output above for details."
        )
    print("[anipose-viz] Done ✓")


# ─────────────────────────────────────────────────────────────────────────────
# Unified public entry point
# ─────────────────────────────────────────────────────────────────────────────

def plot_3d_trajectory(
    input_csv: Path,
    out_dir: Path = Path("outputs/3d_triangulation"),
    bodyparts: Optional[List[str]] = None,
    trail_len: int = 230,
    parallel: bool = False,
    n_workers: Optional[int] = None,
    anipose_viz: bool = False,
    anipose_project_dir: Optional[Path] = None,
    static_only: bool = False,
    static_output_path: Optional[Path] = None,
    video_output_path: Optional[Path] = None,
    fps: Optional[float] = None,
) -> None:
    """
    Generate 3D trajectory visualisation from an Anipose pose-3d CSV.

    Parameters
    ----------
    input_csv : Path
        Anipose 3D output CSV (e.g. pose-3d/trial_.csv).
    out_dir : Path
        Output directory.  Default "outputs/3d_triangulation".
    bodyparts : list of str, optional
        Body-part names to plot.  Default: ["head_bar", "left_paw", "right_paw"].
    trail_len : int
        Trail length in frames for paw trajectories.  Default 230 (≈ 1 s at 230 fps).
        In parallel mode, automatically reduced to 50 to keep per-chunk memory low.
    parallel : bool
        If True, use multiprocessing frame-chunk rendering + ffmpeg stitch.
        Faster for long recordings.  Default False.
    n_workers : int, optional
        Number of parallel worker processes.  Default: cpu_count - 2.
    anipose_viz : bool
        If True, delegate to `anipose run-viz` instead of matplotlib rendering.
        Requires anipose_project_dir.
    anipose_project_dir : Path, optional
        Anipose project directory (must contain config.toml / config.yaml).
        Required when anipose_viz=True.
    """
    logging.basicConfig(level=logging.INFO)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Anipose-native path ───────────────────────────────────────────────────
    if anipose_viz:
        if anipose_project_dir is None:
            raise ValueError(
                "--anipose-dir / anipose_project_dir is required when anipose_viz=True."
            )
        _render_anipose(anipose_project_dir)
        return

    # ── Load CSV data ─────────────────────────────────────────────────────────
    input_csv = Path(input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    _bps = bodyparts or _infer_bodyparts(input_csv)
    logger.info("Plotting 3D bodyparts: %s", _bps)
    coords, num_frames = _load_coords(input_csv, _bps)
    logger.info(f"Loaded {num_frames} frames from {input_csv}")
    finite_bps, finite_counts = _select_finite_bodyparts(coords, _bps)
    dropped_bps = [bp for bp in _bps if bp not in finite_bps]
    if dropped_bps:
        logger.warning(
            "Dropping bodyparts with zero complete finite 3D rows in %s: %s. "
            "Finite row counts: %s",
            input_csv.name,
            dropped_bps,
            finite_counts,
        )
    if not finite_bps:
        raise ValueError(
            "No finite complete 3D coordinates found in selected bodyparts. "
            f"Finite row counts: {finite_counts}. "
            "Triangulation produced no usable x/y/z rows for this pose-3d CSV."
        )
    _bps = finite_bps

    # ── Load Metadata Sidecar ──────────────────────────────────────────────────
    import json
    metadata = None
    sidecar_path = input_csv.with_name(f"{input_csv.stem}.metadata.json")
    if sidecar_path.exists():
        try:
            with open(sidecar_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            logger.info("Loaded metadata sidecar: %s", sidecar_path.name)
        except Exception as e:
            logger.warning("Failed to load metadata sidecar: %s", e)

    _render_static_plot(
        coords,
        num_frames,
        out_dir,
        _bps,
        metadata=metadata,
        input_csv=input_csv,
        output_path=static_output_path,
    )

    if static_only:
        logger.info("[visualize-3d] --static-only: skipping video render.")
        return

    # ── Dispatch to serial or parallel render ─────────────────────────────────
    if fps is None:
        fps = (metadata or {}).get("fps")
    if (fps is None or not np.isfinite(fps) or fps <= 0) and input_csv.is_file():
        try:
            ts_df = pd.read_csv(input_csv, usecols=["frame_time_s"])
            ts = pd.to_numeric(ts_df["frame_time_s"], errors="coerce").dropna().to_numpy(dtype=float)
            if len(ts) >= 2:
                dt = float(np.median(np.diff(ts)))
                if np.isfinite(dt) and dt > 0:
                    fps = round(1.0 / dt, 3)
        except Exception:
            pass
    if fps is None or not np.isfinite(fps) or fps <= 0:
        raise ValueError("A positive acquisition frame rate is required. Set --fps or use a pose CSV with FPS metadata.")

    if parallel:
        _parallel_trail_len = min(trail_len, 50)   # memory-efficient for chunk mode
        logger.info(f"Parallel mode: {n_workers or 'auto'} workers, "
                    f"trail_len={_parallel_trail_len}")
        _render_parallel(
            coords,
            num_frames,
            out_dir,
            _bps,
            _parallel_trail_len,
            n_workers,
            metadata=metadata,
            output_path=video_output_path,
            fps=fps,
        )
    else:
        logger.info(f"Serial mode: trail_len={trail_len}")
        _render_serial(
            coords,
            num_frames,
            out_dir,
            _bps,
            trail_len,
            metadata=metadata,
            output_path=video_output_path,
            fps=fps,
        )
