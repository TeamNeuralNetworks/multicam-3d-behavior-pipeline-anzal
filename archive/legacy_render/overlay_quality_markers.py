#!/usr/bin/env python3
"""
overlay_quality_markers.py
──────────────────────────
Overlays pose-estimation markers from ALL available quality sets onto two
reference video collections (cfr17 GOP-30 and cfr15 GOP-1) for every camera.

Everything is discovered dynamically from the folder structure — no hardcoded
experiment numbers, trial timestamps, dates, or quality names.

Discovery logic
  Cameras     → any LP_{cam}_{quality} project directory present under projects_root
  Qualities   → any LP_{cam}_{quality} (or multiview equivalent) dir whose
                video_preds/{cam}.csv exists
  Quality label → derived from QUALITY_LABEL_MAP (or raw folder name)
  Background  → all .mp4 files under cfr_17_GOP_30/ and cfr_15_4exp_converted/
                matched to cameras by filename stem

Overlay style
  • Same hue per body-part across all qualities
  • Opacity drops by 20 pp per quality level (1st=100 %, 2nd=80 %, …)
    Quality ordering: raw > 15g1 > 15g30 > 17g1 (most info → least info)
  • Quality label text is drawn next to each marker on every frame
  • No label name attached to the dot itself — just colour + opacity

Outputs  (flat naming, one file per camera/experiment/trial)
  outputs/evaluation/
    cfr17g30/
      {mode}_{cam}_{experiment}_{trial}_multi_tracker_overlay.mp4
    cfr15g1/
      {mode}_{cam}_{experiment}_{trial}_multi_tracker_overlay.mp4

  where {mode} is  singleview  or  multiview
  (sits alongside existing eval plots in the same folder)

Usage
  # run from repo root
  conda run -n lp python scripts/overlay_quality_markers.py
  conda run -n lp python scripts/overlay_quality_markers.py --mode multiview
  conda run -n lp python scripts/overlay_quality_markers.py --likelihood-thresh 0.5
  conda run -n lp python scripts/overlay_quality_markers.py --dry-run

Pure Python + OpenCV — no LightningPose / ffmpeg / fancy tools required.
"""

import argparse
import multiprocessing
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

# BGR colours per body-part (same colour regardless of quality level;
# opacity is varied instead).  Unknown body-parts get auto-assigned colours.
BODYPART_COLORS_BGR = {
    "left_paw":   ( 56, 144, 255),   # orange-red
    "right_paw":  ( 48, 255, 145),   # spring-green
    "head_bar":   (255, 100,  80),   # sky-blue
}

# Canonical quality label mapping  quality_key → short_label
# (used for overlay text and output naming)
QUALITY_LABEL_MAP = {
    "test_raw":       "raw",
    "cfr_15_4exp":    "15g1",
    "cfr_15_GOP_30":  "15g30",
    "cfr_17_GOP_30":  "17g1",
}

# Preferred draw order: most opaque first so later qualities sit on top.
# Any quality not listed here is appended alphabetically at the end.
QUALITY_DRAW_ORDER = ["test_raw", "cfr_15_4exp", "cfr_15_GOP_30", "cfr_17_GOP_30"]

# Base opacity drop per quality step (first = 1.0, each next −0.20)
ALPHA_START = 1.0
ALPHA_STEP  = 0.20
ALPHA_MIN   = 0.20          # floor so the last quality is still visible

# Background video folder names → encoding params to match source quality.
# crf  : constant-rate-factor (lower = better quality, matches source compression)
# gop  : keyframe interval in frames (GOP size)
# pix_fmt : pixel format of source
BACKGROUND_FOLDERS = {
    "cfr_17_GOP_30": {
        "label":   "cfr17g30",
        "crf":     17,
        "gop":     30,
        "pix_fmt": "yuv420p",
    },
    "cfr_15_4exp_converted": {
        "label":   "cfr15g1",
        "crf":     15,
        "gop":     1,
        "pix_fmt": "yuv420p",
    },
}

# Marker drawing settings
MARKER_RADIUS    = 10
MARKER_THICKNESS = -1               # filled circle
LABEL_FONT       = cv2.FONT_HERSHEY_SIMPLEX
LABEL_FONT_SCALE = 0.55
LABEL_THICKNESS  = 1
LABEL_OFFSET     = (13, 5)          # (dx, dy) from marker centre to label

# Auto-colour palette for unknown body-parts (BGR)
_AUTO_COLORS = [
    (200,  80, 200), (200, 200,  50), ( 50, 200, 200),
    (255, 150,   0), (  0, 150, 255), (150,   0, 255),
]


# ──────────────────────────────────────────────────────────────────────────────
# Discovery helpers
# ──────────────────────────────────────────────────────────────────────────────

def _sorted_subdirs(parent: Path) -> list:
    """Return sorted list of immediate child directories."""
    if not parent.is_dir():
        return []
    return sorted(p for p in parent.iterdir() if p.is_dir())


def discover_cameras(proj_root: Path) -> list:
    """
    Return all camera names that have at least one LP_{cam}_{quality}
    project directory under proj_root.
    """
    cameras = set()
    for d in proj_root.iterdir():
        if d.is_dir() and d.name.startswith("LP_"):
            parts = d.name.split("_", 2)   # ["LP", "{cam}", "{quality…}"]
            if len(parts) >= 3:
                cameras.add(parts[1])
    return sorted(cameras)


def discover_qualities_for_camera(proj_root: Path, cam: str) -> list:
    """
    Return all quality keys that have a complete video_preds/{cam}.csv for
    the given camera, sorted by QUALITY_DRAW_ORDER (then alphabetically).

    Returns list of (quality_key, short_label) tuples.
    """
    found = []
    prefix = f"LP_{cam}_"
    for d in proj_root.iterdir():
        if not (d.is_dir() and d.name.startswith(prefix)):
            continue
        qkey = d.name[len(prefix):]
        csv  = d / "outputs" / "video_preds" / f"{cam}.csv"
        if csv.exists():
            label = QUALITY_LABEL_MAP.get(qkey, qkey)
            found.append((qkey, label))

    # Sort: preferred order first, then alphabetical remainder
    def sort_key(item):
        qkey = item[0]
        try:
            return (0, QUALITY_DRAW_ORDER.index(qkey))
        except ValueError:
            return (1, qkey)

    return sorted(found, key=sort_key)


def discover_videos(bg_root: Path, cam: str) -> list:
    """
    Walk bg_root/{date}/{experiment}/{trial}/{cam}.mp4 and return all matching
    video paths as a list of (video_path, date, experiment, trial) tuples.

    Structure assumed:
        bg_root / <date> / <experiment> / <trial> / {cam}.mp4
    """
    videos = []
    for date_dir in _sorted_subdirs(bg_root):
        for exp_dir in _sorted_subdirs(date_dir):
            for trial_dir in _sorted_subdirs(exp_dir):
                mp4 = trial_dir / f"{cam}.mp4"
                if mp4.exists() and not mp4.name.endswith(".tmp.mp4"):
                    videos.append((mp4, date_dir.name, exp_dir.name, trial_dir.name))
    return videos


# ──────────────────────────────────────────────────────────────────────────────
# CSV helpers
# ──────────────────────────────────────────────────────────────────────────────

def parse_lp_csv(csv_path: Path):
    """
    Read a LightningPose / DLC style multi-index CSV.
    Returns DataFrame or None on failure.
    """
    if not csv_path.exists():
        return None
    try:
        return pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    except Exception as e:
        print(f"    [warn] Could not parse {csv_path}: {e}")
        return None


def get_bodypart_xy(df: pd.DataFrame, bodypart: str):
    """
    Extract (x_arr, y_arr, lk_arr) numpy arrays for *bodypart*.
    Raises ValueError if columns are missing.
    """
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


# ──────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────────────

def blend_circle(frame: np.ndarray, cx: int, cy: int,
                 color: tuple, alpha: float) -> None:
    """Draw a filled circle blended at *alpha* opacity, in-place."""
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), MARKER_RADIUS, color, MARKER_THICKNESS)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def blend_label(frame: np.ndarray, cx: int, cy: int,
                text: str, color: tuple, alpha: float) -> None:
    """Draw quality text next to marker, blended at *alpha* opacity, in-place."""
    overlay = frame.copy()
    tx = cx + LABEL_OFFSET[0]
    ty = cy + LABEL_OFFSET[1]
    cv2.putText(overlay, text, (tx, ty), LABEL_FONT, LABEL_FONT_SCALE,
                color, LABEL_THICKNESS, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def assign_colors(bodyparts: list) -> dict:
    """
    Return {bp: (B,G,R)} for every body-part.
    Known body-parts use the curated palette; unknown ones get auto-colours.
    """
    colors = {}
    auto_idx = 0
    for bp in bodyparts:
        if bp in BODYPART_COLORS_BGR:
            colors[bp] = BODYPART_COLORS_BGR[bp]
        else:
            colors[bp] = _AUTO_COLORS[auto_idx % len(_AUTO_COLORS)]
            auto_idx += 1
    return colors


def compute_alphas(n_qualities: int) -> list:
    """
    Return a list of alpha values, one per quality, starting at ALPHA_START
    and decreasing by ALPHA_STEP, floored at ALPHA_MIN.
    """
    return [max(ALPHA_MIN, ALPHA_START - i * ALPHA_STEP)
            for i in range(n_qualities)]


# ──────────────────────────────────────────────────────────────────────────────
# Core rendering
# ──────────────────────────────────────────────────────────────────────────────

def render_overlay_wrapper(kwargs):
    """Wrapper to unwrap dictionary arguments for multiprocessing pool."""
    return render_overlay(**kwargs)

def render_overlay(
    video_path:        Path,
    quality_data:      dict,   # OrderedDict {label: {bp: (x, y, lk)}} draw order
    quality_alphas:    list,   # alpha per quality, aligned with quality_data
    bodypart_colors:   dict,   # {bp: (B,G,R)}
    out_path:          Path,
    crf:               int   = 17,
    gop:               int   = 30,
    pix_fmt:           str   = "yuv420p",
    likelihood_thresh: float = 0.0,
    output_fps:        int   = 30,
) -> bool:
    """
    Read frames from *video_path*, overlay all quality markers, and write the
    output using ffmpeg (via a rawvideo pipe).

    The OUTPUT is always encoded for local playback compatibility:
      - fps     : output_fps (default 30) — down-sampled from source fps
      - crf     : 23 (reasonable quality, much smaller than source CRF)
      - gop     : 30 (standard GOP for smooth seeking; avoids all-keyframe bloat)
      - profile : H.264 High / Level 4.1 — broad player compatibility
    The source crf/gop params are accepted but only used for logging.
    Returns True on success.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"    [error] Cannot open: {video_path}")
        return False

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Open ffmpeg pipe for encoding ────────────────────────────────────────
    # Input:  raw BGR frames piped in at the SOURCE fps (so every source frame
    #         is rendered exactly once with its correct markers).
    # Output: re-encoded at output_fps (default 30) with playback-friendly
    #         settings so the file opens smoothly on any local player.
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        # --- input: raw BGR frames at source fps ---
        "-f",          "rawvideo",
        "-vcodec",     "rawvideo",
        "-pix_fmt",    "bgr24",
        "-s",          f"{width}x{height}",
        "-r",          str(fps),          # input rate = source fps (e.g. 230)
        "-i",          "pipe:0",
        # --- output: playback-compatible encoding ---
        "-vcodec",     "libx264",
        "-crf",        "15",              # high quality output
        "-g",          "30",              # keyframe every 30 frames → smooth seeking
        "-r",          str(output_fps),   # output fps (default 30) for local playback
        "-pix_fmt",    pix_fmt,
        "-profile:v",  "high",
        "-level:v",    "4.1",             # widely supported by media players
        "-preset",     "fast",
        "-movflags",   "+faststart",
        str(out_path),
    ]
    ffmpeg_proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    frame_idx = 0
    print(f"    [{out_path.name}] Rendering {total} frames  "
          f"(src_fps={fps:.0f} → out_fps={output_fps}, crf=15, gop=30)")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            for qi, (qlabel, bp_dict) in enumerate(quality_data.items()):
                alpha = quality_alphas[qi]

                for bp, (x_arr, y_arr, lk_arr) in bp_dict.items():
                    if frame_idx >= len(x_arr):
                        continue                         # CSV shorter than video

                    if lk_arr[frame_idx] < likelihood_thresh:
                        continue

                    xf, yf = x_arr[frame_idx], y_arr[frame_idx]
                    if np.isnan(xf) or np.isnan(yf):
                        continue

                    cx = int(round(xf))
                    cy = int(round(yf))
                    cx = max(MARKER_RADIUS, min(width  - MARKER_RADIUS - 1, cx))
                    cy = max(MARKER_RADIUS, min(height - MARKER_RADIUS - 1, cy))

                    color = bodypart_colors.get(bp, (180, 180, 180))
                    blend_circle(frame, cx, cy, color, alpha)
                    blend_label (frame, cx, cy, qlabel, color, alpha)

            # Send raw BGR frame bytes to ffmpeg stdin
            ffmpeg_proc.stdin.write(frame.tobytes())
            frame_idx += 1

            if frame_idx % 2000 == 0:
                print(f"      [{out_path.name}] {frame_idx}/{total}  ({100*frame_idx/max(total,1):.1f}%)",
                      flush=True)

    finally:
        cap.release()
        ffmpeg_proc.stdin.close()
        ffmpeg_proc.wait()

    if ffmpeg_proc.returncode != 0:
        print(f"    [{out_path.name}] error: ffmpeg exited with code {ffmpeg_proc.returncode}")
        return False

    print(f"    [{out_path.name}] Done ✓")
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Overlay all available quality tracking markers onto cfr17g30 and "
            "cfr15g1 videos for every camera found in the project.\n"
            "Everything is auto-discovered from the folder structure."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default="config.yml",
                        help="Path to project config.yml (default: config.yml)")
    parser.add_argument("--mode", default="singleview",
                        choices=["singleview", "multiview"],
                        help="Model type used for predictions (default: singleview)")
    parser.add_argument("--outdir", default="outputs/evaluation",
                        help="Output root (relative to repo root, or absolute)")
    parser.add_argument("--likelihood-thresh", type=float, default=0.0,
                        help="Min likelihood to draw a marker (default: 0=draw all)")
    parser.add_argument("--output-fps", type=int, default=30,
                        help="Output video frame rate for local playback (default: 30)")
    parser.add_argument("--experiment", type=str, default=None,
                        help="Specific experiment number to render (e.g. '1'). Default: all")
    parser.add_argument("--trial", type=str, default=None,
                        help="Specific trial timestamp to render (e.g. '09-35-24'). Default: all")
    parser.add_argument("--limit-one", action="store_true",
                        help="Only render one video/trial per camera (useful for quick testing)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Discover and print jobs without rendering any video")
    args = parser.parse_args()

    # ── Load config ──────────────────────────────────────────────────────────
    cfg_path = Path(args.config).resolve()
    if not cfg_path.exists():
        print(f"[error] Config not found: {cfg_path}")
        sys.exit(1)

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    repo_root  = cfg_path.parent
    proj_root  = Path(cfg.get("paths", {}).get("projects_root",
                                                str(repo_root / "projects")))
    bodyparts  = cfg.get("annotation", {}).get("bodyparts", [])
    out_root   = (Path(args.outdir) if Path(args.outdir).is_absolute()
                  else repo_root / args.outdir)
    mode       = args.mode

    print("=" * 65)
    print("overlay_quality_markers  —  dynamic discovery mode")
    print("=" * 65)
    print(f"  repo root  : {repo_root}")
    print(f"  projects   : {proj_root}")
    print(f"  mode       : {mode}")
    print(f"  body-parts : {bodyparts}")
    print(f"  output     : {out_root}")
    print(f"  lk thresh  : {args.likelihood_thresh}")
    print(f"  dry-run    : {args.dry_run}")

    # ── Discover cameras ─────────────────────────────────────────────────────
    cameras = discover_cameras(proj_root)
    if not cameras:
        print("\n[error] No LP_{{cam}}_{{quality}} project directories found.")
        sys.exit(1)
    print(f"\nCameras found: {cameras}")

    # ── Assign body-part colours ─────────────────────────────────────────────
    bp_colors = assign_colors(bodyparts)
    print(f"Colours assigned:")
    for bp, c in bp_colors.items():
        print(f"  {bp:20s}  BGR{c}")

    jobs = []

    # ── Iterate background video types ───────────────────────────────────────
    for bg_folder_name, bg_enc in BACKGROUND_FOLDERS.items():
        bg_label  = bg_enc["label"]
        bg_crf    = bg_enc["crf"]
        bg_gop    = bg_enc["gop"]
        bg_pixfmt = bg_enc["pix_fmt"]

        bg_root = repo_root / bg_folder_name
        if not bg_root.is_dir():
            print(f"\n[skip] Background folder not found: {bg_root}")
            continue

        print(f"\n{'─'*65}")
        print(f"Background : {bg_label}  (crf={bg_crf}, gop={bg_gop}, {bg_pixfmt})")
        print(f"{'─'*65}")

        for cam in cameras:
            # ── Discover videos for this camera ──────────────────────────────
            videos = discover_videos(bg_root, cam)
            if not videos:
                print(f"  [{cam}] No {cam}.mp4 files found under {bg_root}")
                continue

            # ── Discover quality CSVs for this camera ─────────────────────────
            qualities = discover_qualities_for_camera(proj_root, cam)
            if not qualities:
                print(f"  [{cam}] No quality prediction CSVs found — skipping")
                continue

            alphas = compute_alphas(len(qualities))

            print(f"\n  Camera: {cam}")
            print(f"  Qualities: " +
                  ", ".join(f"{lbl}(α={a:.2f})" for (_, lbl), a
                            in zip(qualities, alphas)))
            print(f"  Videos found: {len(videos)}")

            # ── Load all prediction arrays once per camera ───────────────────
            quality_data = {}    # {short_label: {bp: (x, y, lk)}}
            for (qkey, qlabel) in qualities:
                csv_path = (proj_root / f"LP_{cam}_{qkey}"
                            / "outputs" / "video_preds" / f"{cam}.csv")
                df = parse_lp_csv(csv_path)
                if df is None:
                    print(f"    [warn] CSV not found for {qlabel}: {csv_path}")
                    quality_data[qlabel] = {}
                    continue
                bp_dict = {}
                for bp in bodyparts:
                    try:
                        x, y, lk = get_bodypart_xy(df, bp)
                        bp_dict[bp] = (x, y, lk)
                    except ValueError as e:
                        print(f"    [warn] {e}")
                quality_data[qlabel] = bp_dict
                print(f"    Loaded {qlabel:6s}  {csv_path.name}  ({len(df)} rows)")

            # ── Filter videos by experiment/trial ────────────────────────────
            filtered_videos = []
            for v in videos:
                vid_path, date, exp, trial = v
                if args.experiment and args.experiment not in exp:
                    continue
                if args.trial and args.trial not in trial:
                    continue
                filtered_videos.append(v)
            
            if args.limit_one and filtered_videos:
                filtered_videos = [filtered_videos[0]]

            # ── Prepare jobs per video ────────────────────────────────────────
            for (vid_path, date, exp, trial) in filtered_videos:
                # Flat filename: {mode}_{cam}_{exp}_{trial}_multi_tracker_overlay.mp4
                # Stored under: outputs/evaluation/{bg_label}/
                filename = f"{mode}_{cam}_{exp}_{trial}_multi_tracker_overlay.mp4"
                out_path = out_root / bg_label / filename

                jobs.append({
                    "video_path": vid_path,
                    "quality_data": quality_data,
                    "quality_alphas": alphas,
                    "bodypart_colors": bp_colors,
                    "out_path": out_path,
                    "crf": bg_crf,
                    "gop": bg_gop,
                    "pix_fmt": bg_pixfmt,
                    "likelihood_thresh": args.likelihood_thresh,
                    "output_fps": args.output_fps,
                })

    print(f"\n{'='*65}")
    if args.dry_run:
        for job in jobs:
            print(f"    [dry-run] crf={job['crf']} gop={job['gop']}  "
                  f"{job['video_path'].name}  →  {job['out_path']}")
        print(f"=================================================================")
        print(f"[dry-run] {len(jobs)} job(s) would be rendered.")
        print(f"Output root: {out_root}")
        return

    if not jobs:
        print("[done] 0 jobs matched the criteria.")
        return

    num_cores = min(multiprocessing.cpu_count(), len(jobs))
    print(f"Executing {len(jobs)} jobs across {num_cores} parallel CPU cores...")
    
    # ── Execute jobs in parallel ─────────────────────────────────────────────
    with multiprocessing.Pool(processes=num_cores) as pool:
        results = pool.map(render_overlay_wrapper, jobs)

    rendered = sum(1 for r in results if r)
    skipped  = len(jobs) - rendered
    
    print(f"\n[done]  rendered={rendered}  skipped/failed={skipped}  total={len(jobs)}")
    print(f"Output root: {out_root}")


if __name__ == "__main__":
    main()
