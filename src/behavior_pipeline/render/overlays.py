#!/usr/bin/env python3
"""
behavior_pipeline.render.overlays
==================================
Unified overlay renderer consolidating six legacy render scripts:

    archive/legacy_render/render_completed.py
    archive/legacy_render/render_eks_completed.py
    archive/legacy_render/render_raw_completed.py
    archive/legacy_render/render_multiview.py
    archive/legacy_render/render_multiview_overlays.py
    archive/legacy_render/overlay_quality_markers.py

Class: OverlayRenderer
----------------------
Constructor
~~~~~~~~~~~
    OverlayRenderer(
        projects_root       : Path,
        quality_set         : str | None = None,   # auto-discovers if None
        likelihood_threshold: float      = 0.6,
        smooth_param        : float      = 1.0,
        output_fps          : int        = 30,
        crf                 : int        = 15,      # project-wide CRF default
        gop                 : int        = 1,       # project-wide GOP default
    )

    quality_set=None behaviour
    --------------------------
    The constructor calls _discover_quality_sets() which scans projects_root
    for all LP_{cam}_{quality} directories.  If only one quality is found,
    it is used silently.  If multiple are found and quality_set is None, all
    are processed.  If a specific quality_set is supplied, it is validated
    and used exclusively.

Methods
~~~~~~~
    render_single_view(mode="both")
        mode: "raw" | "eks" | "both"
        Scans for all completed LP_{cam}_{quality} projects and renders
        labeled overlay videos.  Replaces render_raw_completed.py,
        render_eks_completed.py, and render_completed.py.

    render_multiview(mode="both")
        mode: "raw" | "eks" | "both"
        Scans for all completed LP_Multiview_{quality} projects and renders
        per-view overlay videos.  Replaces render_multiview.py and
        render_multiview_overlays.py.

    render_quality_markers(...)
        Full multi-quality overlaid marker rendering using the OpenCV →
        ffmpeg rawvideo pipe with per-quality alpha compositing.
        Replaces overlay_quality_markers.py exactly.

Output Encoding Standard (project-wide default)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    -vcodec libx264  -crf 15  -g 1  -pix_fmt yuv420p
    -profile:v high  -level:v 4.1  -preset fast  -movflags +faststart

Users may override crf / gop via constructor args or CLI flags.
"""

from __future__ import annotations

import json
import multiprocessing
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Heavy rendering deps (cv2, numpy, pandas, yaml) are imported lazily inside
# functions / methods so that this module is importable in Python environments
# that do not have OpenCV installed (e.g. the base conda env used for ingestion).
# All render methods require the `lp` conda environment.


# ─────────────────────────────────────────────────────────────────────────────
# Module-level constants  (mirror overlay_quality_markers.py)
# ─────────────────────────────────────────────────────────────────────────────

#: BGR colours per named body-part.  Unknown parts get auto-colours.
BODYPART_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "left_paw":  (56, 144, 255),    # orange-red
    "right_paw": (48, 255, 145),    # spring-green
    "head_bar":  (255, 100, 80),    # sky-blue
}

#: Canonical quality label mapping  quality_key → short_label
QUALITY_LABEL_MAP: Dict[str, str] = {
    "test_raw":      "raw",
    "cfr_15_4exp":   "15g1",
    "cfr_15_GOP_30": "15g30",
    "cfr_17_GOP_30": "17g1",
}

#: Preferred draw order for quality-marker overlays.
QUALITY_DRAW_ORDER: List[str] = [
    "test_raw", "cfr_15_4exp", "cfr_15_GOP_30", "cfr_17_GOP_30"
]

ALPHA_START = 1.0
ALPHA_STEP  = 0.20
ALPHA_MIN   = 0.20

#: Marker drawing settings
MARKER_RADIUS    = 10
MARKER_THICKNESS = -1
LABEL_FONT       = 0   # cv2.FONT_HERSHEY_SIMPLEX = 0 (integer constant, avoids module-level cv2 import)
LABEL_FONT_SCALE = 0.55
LABEL_THICKNESS  = 1
LABEL_OFFSET     = (13, 5)

_AUTO_COLORS: List[Tuple[int, int, int]] = [
    (200, 80, 200), (200, 200, 50), (50, 200, 200),
    (255, 150, 0),  (0, 150, 255), (150, 0, 255),
]

#: Multiview internal view-name → real camera-name mapping
VIEW_TO_CAM: Dict[str, str] = {
    "default_Face":   "FaceCam",
    "default_Front":  "FrontCam",
    "default_Mirror": "MirrorSideCam",
    "default_Side":   "SideCam",
}


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers (shared across render paths)
# ─────────────────────────────────────────────────────────────────────────────

def _is_training_completed(status_file: Path) -> bool:
    """Return True iff the LP training status file reports COMPLETED."""
    if not status_file.exists():
        return False
    try:
        with open(status_file, "r") as fh:
            data = json.load(fh)
        if data.get("status") != "COMPLETED":
            return False
        progress = data.get("progress", {})
        completed = progress.get("completed", 0)
        total = progress.get("total", -1)
        return total > 0 and completed >= total
    except Exception:
        return False


def _write_metadata_sidecar(target_filepath: Path, metadata: dict) -> None:
    """Write a JSON metadata sidecar next to the target file."""
    sidecar_path = target_filepath.with_name(f"{target_filepath.stem}.metadata.json")
    try:
        import json
        with sidecar_path.open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=4)
    except Exception as e:
        print(f"    [warn] Failed to write metadata sidecar {sidecar_path}: {e}")


def _smooth_pose_csv(input_csv: Path, output_csv: Path, smooth_param: float = 1.0) -> None:
    """Delegate to the project's existing EKS smoother utility."""
    # Import lazily to avoid circular imports / missing deps at module load time
    try:
        from behavior_pipeline.pipeline.eks_smoother import smooth_pose_csv  # type: ignore
        smooth_pose_csv(input_csv=input_csv, output_csv=output_csv, smooth_param=smooth_param)
    except ImportError:
        raise ImportError(
            "Could not import behavior_pipeline.pipeline.eks_smoother. "
            "Ensure you are running inside the `lp` conda environment."
        )


def _overlay_labels(
    video_path: Path,
    csv_path: Path,
    output_path: Path,
    likelihood_threshold: float,
    dot_radius: int,
    show_labels: bool,
    crf: int = 15,
    gop: int = 1,
    output_fps: int = 30,
) -> None:
    """Delegate to the project's postprocess overlay utility."""
    try:
        from behavior_pipeline.pipeline.postprocess import overlay_labels  # type: ignore
        overlay_labels(
            video_path=video_path,
            csv_path=csv_path,
            output_path=output_path,
            likelihood_threshold=likelihood_threshold,
            dot_radius=dot_radius,
            show_labels=show_labels,
            fps_override=float(output_fps) if output_fps else None,
            crf=crf,
            gop=gop,
        )
    except ImportError:
        raise ImportError(
            "Could not import behavior_pipeline.pipeline.postprocess. "
            "Ensure you are running inside the `lp` conda environment."
        )


def _build_ffmpeg_cmd(
    width: int,
    height: int,
    src_fps: float,
    out_fps: int,
    pix_fmt: str,
    crf: int,
    gop: int,
    out_path: Path,
) -> List[str]:
    """Return the standard ffmpeg rawvideo-pipe command for overlay rendering.

    Project-wide default encoding: CRF 15, GOP 1 (all-keyframe), yuv420p.
    """
    from behavior_pipeline.pipeline.batch_convert import resolve_fftool

    return [
        resolve_fftool("ffmpeg"), "-y",
        "-f",        "rawvideo",
        "-vcodec",   "rawvideo",
        "-pix_fmt",  "bgr24",
        "-s",        f"{width}x{height}",
        "-r",        str(src_fps),
        "-i",        "pipe:0",
        "-vcodec",   "libx264",
        "-crf",      str(crf),
        "-g",        str(gop),
        "-r",        str(out_fps),
        "-pix_fmt",  pix_fmt,
        "-profile:v", "high",
        "-level:v",  "4.1",
        "-preset",   "fast",
        "-movflags", "+faststart",
        str(out_path),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Quality-marker low-level rendering  (mirrors overlay_quality_markers.py)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_lp_csv(csv_path: Path) -> Optional[object]:
    import pandas as pd
    if not csv_path.exists():
        return None
    try:
        return pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    except Exception as exc:
        print(f"    [warn] Could not parse {csv_path}: {exc}")
        return None


def _get_bodypart_xy(
    df, bodypart: str
) -> Tuple:
    import numpy as np
    cols  = [c for c in df.columns if c[1] == bodypart]
    x_col = next((c for c in cols if c[2] == "x"), None)
    y_col = next((c for c in cols if c[2] == "y"), None)
    l_col = next((c for c in cols if c[2] == "likelihood"), None)
    if x_col is None or y_col is None:
        raise ValueError(f"Missing x/y columns for body-part '{bodypart}'")
    x  = df[x_col].values.astype(float)
    y  = df[y_col].values.astype(float)
    lk = df[l_col].values.astype(float) if l_col is not None else np.ones(len(df))
    return x, y, lk


def _blend_circle(frame, cx: int, cy: int,
                  color: tuple, alpha: float) -> None:
    import cv2
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), MARKER_RADIUS, color, MARKER_THICKNESS)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _blend_label(frame, cx: int, cy: int,
                 text: str, color: tuple, alpha: float) -> None:
    import cv2
    overlay = frame.copy()
    tx, ty = cx + LABEL_OFFSET[0], cy + LABEL_OFFSET[1]
    cv2.putText(overlay, text, (tx, ty), LABEL_FONT, LABEL_FONT_SCALE,
                color, LABEL_THICKNESS, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _assign_colors(bodyparts: List[str]) -> Dict[str, tuple]:
    colors, auto_idx = {}, 0
    for bp in bodyparts:
        if bp in BODYPART_COLORS_BGR:
            colors[bp] = BODYPART_COLORS_BGR[bp]
        else:
            colors[bp] = _AUTO_COLORS[auto_idx % len(_AUTO_COLORS)]
            auto_idx += 1
    return colors


def _compute_alphas(n_qualities: int) -> List[float]:
    return [max(ALPHA_MIN, ALPHA_START - i * ALPHA_STEP) for i in range(n_qualities)]


def _render_quality_marker_video(
    video_path: Path,
    quality_data: dict,
    quality_alphas: List[float],
    bodypart_colors: Dict[str, tuple],
    out_path: Path,
    likelihood_thresh: float,
    output_fps: int,
    crf: int,
    gop: int,
    pix_fmt: str = "yuv420p",
) -> bool:
    """Core OpenCV → ffmpeg rawvideo-pipe render (mirrors overlay_quality_markers.py)."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"    [error] Cannot open: {video_path}")
        return False

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_cmd = _build_ffmpeg_cmd(width, height, fps, output_fps, pix_fmt, crf, gop, out_path)
    ffmpeg_proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    frame_idx = 0
    print(f"    [{out_path.name}] Rendering {total} frames "
          f"(src_fps={fps:.0f} → out_fps={output_fps}, crf={crf}, gop={gop})")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            for qi, (qlabel, bp_dict) in enumerate(quality_data.items()):
                alpha = quality_alphas[qi]
                for bp, (x_arr, y_arr, lk_arr) in bp_dict.items():
                    if frame_idx >= len(x_arr):
                        continue
                    if lk_arr[frame_idx] < likelihood_thresh:
                        continue
                    xf, yf = x_arr[frame_idx], y_arr[frame_idx]
                    if not (np.isfinite(xf) and np.isfinite(yf)):
                        continue
                    if abs(float(xf)) > 1e6 or abs(float(yf)) > 1e6:
                        continue
                    cx = int(round(xf))
                    cy = int(round(yf))
                    cx = max(MARKER_RADIUS, min(width  - MARKER_RADIUS - 1, cx))
                    cy = max(MARKER_RADIUS, min(height - MARKER_RADIUS - 1, cy))
                    color = bodypart_colors.get(bp, (180, 180, 180))
                    _blend_circle(frame, cx, cy, color, alpha)
                    _blend_label(frame, cx, cy, qlabel, color, alpha)

            ffmpeg_proc.stdin.write(frame.tobytes())
            frame_idx += 1

            if frame_idx % 2000 == 0:
                print(f"      [{out_path.name}] {frame_idx}/{total} "
                      f"({100 * frame_idx / max(total, 1):.1f}%)", flush=True)
    finally:
        cap.release()
        ffmpeg_proc.stdin.close()
        ffmpeg_proc.wait()

    if ffmpeg_proc.returncode != 0:
        print(f"    [{out_path.name}] error: ffmpeg exited with code {ffmpeg_proc.returncode}")
        return False

    print(f"    [{out_path.name}] Done ✓")
    return True


def _render_quality_marker_wrapper(kwargs: dict) -> bool:
    return _render_quality_marker_video(**kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# OverlayRenderer
# ─────────────────────────────────────────────────────────────────────────────

class OverlayRenderer:
    """
    Unified overlay renderer for the Behavior Pipeline Multicam project.

    Consolidates:
        - render_completed.py          → render_single_view(mode="both")
        - render_raw_completed.py      → render_single_view(mode="raw")
        - render_eks_completed.py      → render_single_view(mode="eks")
        - render_multiview.py          → render_multiview(mode="both")
        - render_multiview_overlays.py → render_multiview(mode="raw"|"eks")
        - overlay_quality_markers.py   → render_quality_markers(...)

    Parameters
    ----------
    projects_root : Path
        Root directory containing LP_{cam}_{quality} project directories.
    quality_set : str, optional
        Specific quality set name (e.g. "cfr_15_GOP_30").
        If None (default), auto-discovers all available quality sets.
        If only one set is found, it is used silently.
    likelihood_threshold : float
        Minimum prediction likelihood to draw a keypoint marker. Default 0.6.
    smooth_param : float
        Smoothing bandwidth for the Extended Kalman Smoother. Default 1.0.
    output_fps : int
        Frame rate of rendered output videos. Default 30.
    crf : int
        H.264 Constant Rate Factor for output encoding. Default 15 (near-lossless).
    gop : int
        Group-of-Pictures size for output encoding. Default 1 (all-keyframe).
    """

    #: Canonical quality sets in the dataset, in preferred overlay draw order.
    DEFAULT_QUALITY_SETS: List[str] = [
        "test_raw", "cfr_15_4exp", "cfr_15_GOP_30", "cfr_17_GOP_30"
    ]

    #: Cameras in a standard 4-camera rig.
    CAMERAS: List[str] = ["FaceCam", "FrontCam", "MirrorSideCam", "SideCam"]

    def __init__(
        self,
        projects_root: Path,
        analysis_root: Path,
        cfg: Optional[dict] = None,
        quality_set: Optional[str] = None,
        likelihood_threshold: float = 0.6,
        smooth_param: float = 1.0,
        output_fps: int = 30,
        crf: int = 15,
        gop: int = 1,
    ) -> None:
        self.projects_root       = Path(projects_root)
        self.analysis_root       = Path(analysis_root)
        self.cfg                 = cfg or {}
        self.likelihood_threshold = likelihood_threshold
        self.smooth_param        = smooth_param
        self.output_fps          = output_fps
        self.crf                 = crf
        self.gop                 = gop

        # Resolve quality sets ─────────────────────────────────────────────
        discovered = self._discover_quality_sets()

        if quality_set is not None:
            # Validate the user-supplied quality set
            if quality_set not in discovered:
                # Accept it anyway (user may be pointing to a future/custom set)
                print(f"[warn] Quality set '{quality_set}' not found under "
                      f"{self.projects_root}. Proceeding with supplied value.")
            self.quality_sets: List[str] = [quality_set]
        else:
            self.quality_sets = discovered

        if len(self.quality_sets) == 1:
            print(f"[render] Using quality set: {self.quality_sets[0]}")
        else:
            print(f"[render] Auto-discovered {len(self.quality_sets)} quality sets: "
                  f"{self.quality_sets}")

    # ── Discovery helpers ────────────────────────────────────────────────────

    def _discover_quality_sets(self) -> List[str]:
        """
        Scan analysis_root's trial_dir/predictions for available tags.
        Unions results across all trial dirs so a tag present in any trial is discovered.
        """
        from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
        found: set = set()
        if not self.analysis_root.is_dir():
            return []
        trial_dirs = get_configured_trial_dirs(self.analysis_root, self.cfg)
        if not trial_dirs:
            return []

        for trial_dir in trial_dirs:
            preds_dir = trial_dir / "predictions"
            if preds_dir.exists():
                for d in preds_dir.iterdir():
                    if d.is_dir():
                        found.add(d.name)

        def _sort_key(q: str) -> Tuple[int, str]:
            try:
                return (0, str(QUALITY_DRAW_ORDER.index(q)))
            except ValueError:
                return (1, q)

        return sorted(found, key=_sort_key)

    def _trial_output_prefix(self, trial_dir: Path, total_trials: int) -> str:
        if total_trials <= 1:
            return ""
        from behavior_pipeline.core.utils import _relative_path_slug

        return f"{_relative_path_slug(trial_dir, self.analysis_root)}_"

    def _iter_completed_single_view(self, quality: str):
        """
        Yield (proj_dir, trial_dir, trial_prefix, cam, quality, raw_csv, video_src)
        for every completed camera in the configured trials.
        """
        from behavior_pipeline.core.virtual_cameras import resolve_camera_video
        from behavior_pipeline.utils.path_utils import get_configured_trial_dirs

        trial_dirs = get_configured_trial_dirs(self.analysis_root, self.cfg)
        cameras = self.cfg.get("cameras", self.CAMERAS)

        for trial_dir in trial_dirs:
            t_prefix = self._trial_output_prefix(trial_dir, len(trial_dirs))
            pred_dir = trial_dir / "predictions" / quality
            for cam in cameras:
                proj_name = f"LP_{cam}_{quality}"
                proj_dir = self.projects_root / proj_name

                raw_csv = pred_dir / f"{cam}.csv"
                if not raw_csv.exists():
                    slot0_csv = pred_dir / "model_0" / f"{cam}.csv"
                    if slot0_csv.exists():
                        raw_csv = slot0_csv
                video_src = resolve_camera_video(trial_dir, cam, self.cfg) or (trial_dir / f"{cam}.mp4")

                if not raw_csv.exists():
                    continue
                if not video_src.exists():
                    continue

                yield proj_dir, trial_dir, t_prefix, cam, quality, raw_csv, video_src

    def _iter_completed_multiview(self, quality: str):
        """
        Yield (mv_proj_dir, trial_dir, trial_prefix, csv_stem, real_cam, quality, raw_csv, video_src)
        for every completed multiview prediction across configured trials (with legacy fallback).
        """
        from behavior_pipeline.core.virtual_cameras import resolve_camera_video
        from behavior_pipeline.utils.path_utils import get_configured_trial_dirs

        mv_proj_name = f"LP_Multiview_{quality}"
        mv_proj_dir = self.projects_root / "multiview" / mv_proj_name
        cameras = self.cfg.get("cameras", self.CAMERAS)
        trial_dirs = get_configured_trial_dirs(self.analysis_root, self.cfg) if self.analysis_root.is_dir() else []

        yielded_any = False
        for trial_dir in trial_dirs:
            t_prefix = self._trial_output_prefix(trial_dir, len(trial_dirs))
            pred_dir = trial_dir / "predictions" / quality
            if not pred_dir.is_dir():
                continue
            for real_cam in cameras:
                raw_csv = pred_dir / f"{real_cam}.csv"
                if not raw_csv.exists():
                    slot0_csv = pred_dir / "model_0" / f"{real_cam}.csv"
                    if slot0_csv.exists():
                        raw_csv = slot0_csv
                if not raw_csv.exists():
                    continue
                video_src = resolve_camera_video(trial_dir, real_cam, self.cfg) or (trial_dir / f"{real_cam}.mp4")
                if not video_src.exists():
                    continue
                yielded_any = True
                yield mv_proj_dir, trial_dir, t_prefix, real_cam, real_cam, quality, raw_csv, video_src

        if yielded_any:
            return

        status_file = mv_proj_dir / "outputs" / "train_status.json"
        if not _is_training_completed(status_file):
            return

        preds_dir = mv_proj_dir / "outputs" / "video_preds"
        if not preds_dir.exists():
            return

        for view_csv_name, real_cam in VIEW_TO_CAM.items():
            raw_csv = preds_dir / f"{view_csv_name}.csv"
            video_src = self.projects_root / f"LP_{real_cam}_{quality}" / "videos" / f"{real_cam}.mp4"

            if not raw_csv.exists():
                print(f"  [skip] {mv_proj_name}/{real_cam}: no raw CSV")
                continue
            if not video_src.exists():
                print(f"  [skip] {mv_proj_name}/{real_cam}: source video not found at {video_src}")
                continue

            yield mv_proj_dir, mv_proj_dir, "", view_csv_name, real_cam, quality, raw_csv, video_src

    # ── Single-view rendering ─────────────────────────────────────────────────

    def render_single_view(self, mode: str = "both") -> None:
        """
        Render labeled overlay videos for completed single-view LP projects.
        """
        mode = mode.lower()
        if mode not in {"raw", "eks", "both"}:
            raise ValueError(f"mode must be 'raw', 'eks', or 'both', got '{mode}'")

        for quality in self.quality_sets:
            print(f"\n=== [single-view] quality={quality} ===")
            for proj_dir, _trial_dir, t_prefix, cam, q, raw_csv, video_src in self._iter_completed_single_view(quality):
                proj_name = proj_dir.name
                out_dir = proj_dir / "labeled_videos_custom"
                out_dir.mkdir(parents=True, exist_ok=True)

                existing_eks = raw_csv.parent / f"{cam}_eks.csv"
                eks_csv = existing_eks if existing_eks.exists() else (out_dir / f"{t_prefix}{cam}_eks_adhoc.csv")
                out_path_raw = out_dir / f"{t_prefix}{cam}_raw_labeled.mp4"
                out_path_eks = out_dir / f"{t_prefix}{cam}_eks_labeled.mp4"

                needs_raw = (mode in {"raw", "both"}) and not out_path_raw.exists()
                needs_eks = (mode in {"eks", "both"}) and not out_path_eks.exists()

                if not needs_raw and not needs_eks:
                    print(f"  [skip] {proj_name}/{t_prefix}{cam}: outputs already exist")
                    continue

                print(f"\n  [single-view] {proj_name} ({t_prefix}{cam})")
                if needs_eks and not existing_eks.exists():
                    print(f"    Smoothing {cam} (smooth_param={self.smooth_param})...")
                    _smooth_pose_csv(raw_csv, eks_csv, self.smooth_param)

                if needs_raw:
                    print("    Rendering RAW overlay...")
                    _overlay_labels(
                        video_path=video_src, csv_path=raw_csv,
                        output_path=out_path_raw,
                        likelihood_threshold=self.likelihood_threshold,
                        dot_radius=6, show_labels=True,
                        crf=self.crf, gop=self.gop, output_fps=self.output_fps,
                    )
                    import datetime
                    _write_metadata_sidecar(
                        target_filepath=out_path_raw,
                        metadata={
                            "model_tag": quality,
                            "mode": "singleview",
                            "pipeline_step": "label-videos (raw)",
                            "timestamp": datetime.datetime.now().isoformat() + "Z"
                        }
                    )

                if needs_eks:
                    print("    Rendering EKS overlay...")
                    _overlay_labels(
                        video_path=video_src, csv_path=eks_csv,
                        output_path=out_path_eks,
                        likelihood_threshold=self.likelihood_threshold,
                        dot_radius=6, show_labels=True,
                        crf=self.crf, gop=self.gop, output_fps=self.output_fps,
                    )
                    import datetime
                    _write_metadata_sidecar(
                        target_filepath=out_path_eks,
                        metadata={
                            "model_tag": quality,
                            "mode": "singleview",
                            "pipeline_step": "label-videos (eks)",
                            "timestamp": datetime.datetime.now().isoformat() + "Z"
                        }
                    )

    # ── Multi-view rendering ──────────────────────────────────────────────────

    def render_multiview(self, mode: str = "both") -> None:
        """
        Render labeled overlay videos for completed multiview LP projects.
        """
        mode = mode.lower()
        if mode not in {"raw", "eks", "both"}:
            raise ValueError(f"mode must be 'raw', 'eks', or 'both', got '{mode}'")

        for quality in self.quality_sets:
            print(f"\n=== [multiview] quality={quality} ===")
            mv_proj_name = f"LP_Multiview_{quality}"

            for mv_proj_dir, _trial_dir, t_prefix, view_csv_name, real_cam, q, raw_csv, video_src in \
                    self._iter_completed_multiview(quality):

                out_dir = mv_proj_dir / "labeled_videos_custom"
                out_dir.mkdir(parents=True, exist_ok=True)

                existing_eks = raw_csv.parent / f"{view_csv_name}_eks.csv"
                eks_csv = existing_eks if existing_eks.exists() else (out_dir / f"{t_prefix}{real_cam}_eks_adhoc.csv")
                out_path_raw = out_dir / f"{t_prefix}{real_cam}_raw_labeled.mp4"
                out_path_eks = out_dir / f"{t_prefix}{real_cam}_eks_labeled.mp4"

                needs_raw = (mode in {"raw", "both"}) and not out_path_raw.exists()
                needs_eks = (mode in {"eks", "both"}) and not out_path_eks.exists()

                if not needs_raw and not needs_eks:
                    print(f"  [skip] {mv_proj_name}/{t_prefix}{real_cam}: outputs already exist")
                    continue

                print(f"\n  [multiview] {mv_proj_name} -- {t_prefix}{real_cam}")
                if needs_eks and not existing_eks.exists():
                    print(f"    Smoothing (smooth_param={self.smooth_param})...")
                    _smooth_pose_csv(raw_csv, eks_csv, self.smooth_param)

                if needs_raw:
                    print(f"    Rendering RAW overlay…")
                    _overlay_labels(
                        video_path=video_src, csv_path=raw_csv,
                        output_path=out_path_raw,
                        likelihood_threshold=self.likelihood_threshold,
                        dot_radius=6, show_labels=True,
                        crf=self.crf, gop=self.gop, output_fps=self.output_fps,
                    )
                    import datetime
                    _write_metadata_sidecar(
                        target_filepath=out_path_raw,
                        metadata={
                            "model_tag": quality,
                            "mode": "multiview",
                            "pipeline_step": "label-videos (raw)",
                            "timestamp": datetime.datetime.now().isoformat() + "Z"
                        }
                    )

                if needs_eks:
                    print(f"    Rendering EKS overlay…")
                    _overlay_labels(
                        video_path=video_src, csv_path=eks_csv,
                        output_path=out_path_eks,
                        likelihood_threshold=self.likelihood_threshold,
                        dot_radius=6, show_labels=True,
                        crf=self.crf, gop=self.gop, output_fps=self.output_fps,
                    )
                    import datetime
                    _write_metadata_sidecar(
                        target_filepath=out_path_eks,
                        metadata={
                            "model_tag": quality,
                            "mode": "multiview",
                            "pipeline_step": "label-videos (eks)",
                            "timestamp": datetime.datetime.now().isoformat() + "Z"
                        }
                    )

    # ── Quality-marker rendering ──────────────────────────────────────────────

    def render_quality_markers(
        self,
        config_path: Path,
        mode: str = "singleview",
        out_root: Optional[Path] = None,
        bodyparts: Optional[List[str]] = None,
        experiment: Optional[str] = None,
        trial: Optional[str] = None,
        limit_one: bool = False,
        dry_run: bool = False,
        n_workers: Optional[int] = None,
    ) -> None:
        """
        Overlay markers from ALL available quality sets onto background videos,
        with per-quality alpha compositing.

        Directly replaces overlay_quality_markers.py.  All discovery logic,
        OpenCV rendering, and ffmpeg rawvideo-pipe encoding are preserved.

        Parameters
        ----------
        config_path : Path
            Path to project config.yml.
        mode : {"singleview", "multiview"}
            Model type used for predictions.
        out_root : Path, optional
            Output root directory.  Defaults to <repo_root>/outputs/evaluation.
        bodyparts : list of str, optional
            Body-part names to overlay.  If None, read from config.
        experiment : str, optional
            Filter by specific experiment string.
        trial : str, optional
            Filter by specific trial string.
        limit_one : bool
            Only render the first video per camera (quick test).
        dry_run : bool
            Discover and print jobs without rendering.
        n_workers : int, optional
            Number of parallel worker processes.  Defaults to cpu_count.
        """
        cfg_path = Path(config_path).resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")

        with open(cfg_path) as fh:
            import yaml
            cfg = yaml.safe_load(fh)

        repo_root = cfg_path.parent
        proj_root = Path(
            cfg.get("paths", {}).get("projects_root", str(repo_root / "projects"))
        )
        _bodyparts = bodyparts or cfg.get("annotation", {}).get("bodyparts", [])
        _out_root  = out_root or (repo_root / "outputs" / "evaluation")

        background_folders = {
            "cfr_17_GOP_30": {"label": "cfr17g30", "pix_fmt": "yuv420p"},
            "cfr_15_4exp_converted": {"label": "cfr15g1", "pix_fmt": "yuv420p"},
        }

        print("=" * 65)
        print("OverlayRenderer.render_quality_markers — dynamic discovery")
        print("=" * 65)
        print(f"  projects : {proj_root}")
        print(f"  mode     : {mode}")
        print(f"  output   : {_out_root}")
        print(f"  lk_thresh: {self.likelihood_threshold}")
        print(f"  dry_run  : {dry_run}")

        # Discover cameras
        cameras = self._discover_cameras(proj_root)
        if not cameras:
            raise RuntimeError("No LP_{cam}_{quality} directories found.")
        print(f"\nCameras found: {cameras}")

        bp_colors = _assign_colors(_bodyparts)

        jobs = []

        for bg_folder_name, bg_enc in background_folders.items():
            bg_label  = bg_enc["label"]
            bg_pixfmt = bg_enc["pix_fmt"]
            bg_root   = repo_root / bg_folder_name

            if not bg_root.is_dir():
                print(f"\n[skip] Background folder not found: {bg_root}")
                continue

            print(f"\n{'─' * 65}")
            print(f"Background : {bg_label}  (crf={self.crf}, gop={self.gop}, {bg_pixfmt})")
            print(f"{'─' * 65}")

            for cam in cameras:
                videos    = self._discover_bg_videos(bg_root, cam)
                qualities = self._discover_qualities_for_camera(proj_root, cam)

                if not videos:
                    print(f"  [{cam}] No {cam}.mp4 files under {bg_root}")
                    continue
                if not qualities:
                    print(f"  [{cam}] No quality CSVs — skipping")
                    continue

                alphas = _compute_alphas(len(qualities))
                print(f"\n  Camera: {cam}")
                print(f"  Qualities: " +
                      ", ".join(f"{lbl}(α={a:.2f})"
                                for (_, lbl), a in zip(qualities, alphas)))

                quality_data: Dict[str, dict] = {}
                for (qkey, qlabel) in qualities:
                    if mode == "multiview":
                        mv_cam = VIEW_TO_CAM.get(cam, cam)
                        csv_path = (proj_root / "multiview"
                                    / f"LP_Multiview_{qkey}"
                                    / "outputs" / "video_preds"
                                    / f"{mv_cam}.csv")
                    else:
                        csv_path = (proj_root / f"LP_{cam}_{qkey}"
                                    / "outputs" / "video_preds"
                                    / f"{cam}.csv")
                    df = _parse_lp_csv(csv_path)
                    if df is None:
                        quality_data[qlabel] = {}
                        continue
                    bp_dict = {}
                    for bp in _bodyparts:
                        try:
                            bp_dict[bp] = _get_bodypart_xy(df, bp)
                        except ValueError as exc:
                            print(f"    [warn] {exc}")
                    quality_data[qlabel] = bp_dict

                filtered = [
                    v for v in videos
                    if (experiment is None or experiment in v[2])
                    and (trial is None or trial in v[3])
                ]
                if limit_one and filtered:
                    filtered = [filtered[0]]

                for (vid_path, date, exp, trial_name) in filtered:
                    filename = f"{mode}_{cam}_{exp}_{trial_name}_multi_tracker_overlay.mp4"
                    out_path = _out_root / bg_label / filename
                    jobs.append({
                        "video_path":        vid_path,
                        "quality_data":      quality_data,
                        "quality_alphas":    alphas,
                        "bodypart_colors":   bp_colors,
                        "out_path":          out_path,
                        "likelihood_thresh": self.likelihood_threshold,
                        "output_fps":        self.output_fps,
                        "crf":               self.crf,
                        "gop":               self.gop,
                        "pix_fmt":           bg_pixfmt,
                    })

        print(f"\n{'=' * 65}")
        if dry_run:
            for job in jobs:
                print(f"  [dry-run]  {job['video_path'].name}  →  {job['out_path']}")
            print(f"[dry-run] {len(jobs)} job(s) would be rendered.")
            return

        if not jobs:
            print("[done] 0 jobs matched the criteria.")
            return

        _n_workers = n_workers or min(multiprocessing.cpu_count(), len(jobs))
        print(f"Executing {len(jobs)} jobs on {_n_workers} cores…")

        with multiprocessing.Pool(processes=_n_workers) as pool:
            results = pool.map(_render_quality_marker_wrapper, jobs)

        rendered = sum(1 for r in results if r)
        print(f"\n[done]  rendered={rendered}  failed={len(jobs) - rendered}  total={len(jobs)}")

    # ── Internal discovery helpers (quality-marker path) ─────────────────────

    def _discover_cameras(self, proj_root: Path) -> List[str]:
        cameras: set = set()
        for d in proj_root.iterdir():
            if d.is_dir() and d.name.startswith("LP_"):
                parts = d.name.split("_", 2)
                if len(parts) >= 3:
                    cameras.add(parts[1])
        return sorted(cameras)

    def _discover_qualities_for_camera(
        self, proj_root: Path, cam: str
    ) -> List[Tuple[str, str]]:
        found = []
        prefix = f"LP_{cam}_"
        for d in proj_root.iterdir():
            if not (d.is_dir() and d.name.startswith(prefix)):
                continue
            qkey = d.name[len(prefix):]
            csv  = d / "outputs" / "video_preds" / f"{cam}.csv"
            if csv.exists():
                found.append((qkey, QUALITY_LABEL_MAP.get(qkey, qkey)))

        def _sort_key(item: Tuple[str, str]) -> Tuple[int, str]:
            try:
                return (0, str(QUALITY_DRAW_ORDER.index(item[0])))
            except ValueError:
                return (1, item[0])

        return sorted(found, key=_sort_key)

    @staticmethod
    def _discover_bg_videos(
        bg_root: Path, cam: str
    ) -> List[Tuple[Path, str, str, str]]:
        """Walk bg_root/<date>/<exp>/<trial>/{cam}.mp4 and return matching paths."""
        videos = []
        if not bg_root.is_dir():
            return videos
        for date_dir in sorted(d for d in bg_root.iterdir() if d.is_dir()):
            for exp_dir in sorted(d for d in date_dir.iterdir() if d.is_dir()):
                for trial_dir in sorted(d for d in exp_dir.iterdir() if d.is_dir()):
                    mp4 = trial_dir / f"{cam}.mp4"
                    if not mp4.exists() and cam == "MirrorSideCam":
                        mp4 = trial_dir / "SideCam.mp4"
                        
                    if mp4.exists() and not mp4.name.endswith(".tmp.mp4"):
                        videos.append((mp4, date_dir.name, exp_dir.name, trial_dir.name))
        return videos
