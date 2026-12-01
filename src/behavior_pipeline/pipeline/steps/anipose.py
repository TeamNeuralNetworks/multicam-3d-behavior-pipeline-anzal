from behavior_pipeline.pipeline import orchestrator
import logging
import re
from pathlib import Path
from typing import Optional, List, Dict
import shutil
import subprocess
import numpy as np
import pandas as pd
from behavior_pipeline.core.env import _require_env
from behavior_pipeline.core.utils import _write_metadata_sidecar, _prediction_dir_name_from_cfg
from behavior_pipeline.utils.log_utils import run_summary
from behavior_pipeline.utils.path_utils import (
    trial_pose2d_dir,
    trial_pose3d_dir,
)

logger = logging.getLogger(__name__)


def _pose2d_likelihood_summary(pose2d_inputs: List[Path], threshold: float) -> str:
    """Summarize how many pose-2d rows can survive Anipose score filtering."""
    lines: List[str] = []
    for pose_file in sorted(pose2d_inputs):
        try:
            df = pd.read_hdf(pose_file)
        except Exception as exc:
            lines.append(f"  - {pose_file}: could not read H5 ({exc})")
            continue
        if not isinstance(df.columns, pd.MultiIndex) or "likelihood" not in set(map(str, df.columns.get_level_values(-1))):
            lines.append(f"  - {pose_file}: no MultiIndex likelihood columns found")
            continue
        for bp in sorted(set(map(str, df.columns.get_level_values(-2)))):
            col = next(
                (
                    c for c in df.columns
                    if str(c[-2]) == bp and str(c[-1]).lower() == "likelihood"
                ),
                None,
            )
            if col is None:
                continue
            likelihood = pd.to_numeric(df[col], errors="coerce")
            finite = likelihood[np.isfinite(likelihood)]
            if finite.empty:
                lines.append(f"  - {pose_file.name}:{bp}: no finite likelihoods")
                continue
            lines.append(
                "  - "
                f"{pose_file.parent.parent.name}/{pose_file.name}:{bp}: "
                f"mean={finite.mean():.4g}, max={finite.max():.4g}, "
                f"rows>={threshold:g}={int((finite >= threshold).sum())}/{len(likelihood)}"
            )
    return "\n".join(lines)


def _pose3d_finite_summary(pose3d_outputs: List[Path]) -> tuple[int, str]:
    """Return total complete finite 3D rows across bodypart triplets and a report."""
    total_complete = 0
    lines: List[str] = []
    for csv_file in sorted(pose3d_outputs):
        try:
            df = pd.read_csv(csv_file)
        except Exception as exc:
            lines.append(f"  - {csv_file}: could not read CSV ({exc})")
            continue
        bodyparts = sorted(
            col[:-2]
            for col in map(str, df.columns)
            if col.endswith("_x")
            and f"{col[:-2]}_y" in df.columns
            and f"{col[:-2]}_z" in df.columns
        )
        if not bodyparts:
            lines.append(f"  - {csv_file}: no bodypart x/y/z triplets found")
            continue
        for bp in bodyparts:
            cols = [f"{bp}_{axis}" for axis in "xyz"]
            arr = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            complete = int(np.isfinite(arr).all(axis=1).sum())
            total_complete += complete
            lines.append(
                f"  - {csv_file.parent.parent.name}/{csv_file.name}:{bp}: "
                f"complete finite xyz rows={complete}/{len(df)}"
            )
    return total_complete, "\n".join(lines)


def _configured_triangulation_overrides(cfg: dict) -> dict:
    """Return pipeline-owned Anipose triangulation config overrides."""
    overrides: dict = {}
    legacy = cfg.get("triangulation")
    if isinstance(legacy, dict):
        overrides.update(legacy)
    anipose_cfg = cfg.get("anipose")
    if isinstance(anipose_cfg, dict):
        triangulation = anipose_cfg.get("triangulation")
        if isinstance(triangulation, dict):
            overrides.update(triangulation)
    return overrides


def _coerce_score_threshold(value) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Anipose triangulation score_threshold: {value!r}") from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Invalid Anipose triangulation score_threshold {threshold}. "
            "Expected a value between 0 and 1."
        )
    return threshold

def _eks2anipose_one_job(args: tuple) -> dict:
    """Convert one trial's EKS CSVs to Anipose H5 files. Top-level for pickling."""
    trial_dir_str, cfg = args
    from behavior_pipeline.pipeline import format_utils as _fmt
    trial_dir = Path(trial_dir_str)
    result = {"ok": False, "trial": trial_dir.name, "h5_files": [], "error": None}
    try:
        h5_files = _fmt.process_trial_eks2anipose(trial_dir=trial_dir, scorer="RAW", cfg=cfg)
        result["ok"] = True
        result["h5_files"] = [str(p) for p in h5_files]
    except Exception as exc:
        result["error"] = str(exc)
    return result


def run_eks2anipose(cfg, analysis_root):
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, get_trial_dirs
    from behavior_pipeline.utils.log_utils import run_summary
    import concurrent.futures, datetime, os

    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
    if not trial_dirs:
        trial_dirs = get_trial_dirs(analysis_root)
        if trial_dirs:
            logger.warning(
                "[eks2anipose] Configured trial selectors did not match any trial under %s "
                "— falling back to all %d discovered trial(s). "
                "Set annotation.labeling_trials in config.yml to pin specific trials.",
                analysis_root, len(trial_dirs),
            )
    trial_dirs = sorted(trial_dirs)
    total_trials = len(trial_dirs)
    if total_trials == 0:
        logger.warning("[eks2anipose] No trial dirs found — nothing was converted.")
        return True

    tag = _prediction_dir_name_from_cfg(cfg)
    n_workers = min(total_trials, os.cpu_count() or 4)
    logger.info("[eks2anipose] Converting %d trial(s) across %d worker(s).", total_trials, n_workers)

    jobs = [(str(trial_dir), cfg) for trial_dir in trial_dirs]
    h5_written = 0
    trials_converted = 0
    trials_no_output = []
    done_count = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        future_to_trial = {pool.submit(_eks2anipose_one_job, job): job for job in jobs}
        for future in concurrent.futures.as_completed(future_to_trial):
            done_count += 1
            res = None
            try:
                res = future.result()
            except Exception as exc:
                trial_name = Path(future_to_trial[future][0]).name
                logger.error("[eks2anipose] Worker crash for %s: %s", trial_name, exc)
                trials_no_output.append(trial_name)
                continue

            if not res["ok"]:
                logger.error("[eks2anipose] Failed %s: %s", res["trial"], res["error"])
                trials_no_output.append(res["trial"])
            elif not res["h5_files"]:
                trials_no_output.append(res["trial"])
                logger.warning(
                    "[eks2anipose] Trial '%s' produced 0 HDF5 files — no EKS CSVs found. "
                    "Run `behavior-pipeline step eks` for this trial first.",
                    res["trial"],
                )
            else:
                trials_converted += 1
                now_ts = datetime.datetime.now().isoformat() + "Z"
                for h5_str in res["h5_files"]:
                    h5_written += 1
                    _write_metadata_sidecar(
                        target_filepath=Path(h5_str),
                        metadata={
                            "model_tag": tag,
                            "pipeline_step": "eks2anipose",
                            "timestamp": now_ts,
                        },
                    )
                logger.info(
                    "[eks2anipose] %d/%d  %s → %d H5 file(s)",
                    done_count, total_trials, res["trial"], len(res["h5_files"]),
                )

    run_summary.add_custom_metric("Trials converted", f"{trials_converted}/{total_trials}")
    run_summary.add_custom_metric("HDF5 files written", str(h5_written))
    if trials_no_output:
        run_summary.add_custom_metric(
            "Trials with no EKS CSVs",
            f"{len(trials_no_output)}: {', '.join(trials_no_output)}",
        )
    if h5_written == 0:
        raise RuntimeError(
            "eks2anipose produced 0 HDF5 files across all trials. "
            "Run `behavior-pipeline step eks` first so EKS CSVs exist under "
            "trial/predictions/<tag>/."
        )
    return True

def _probe_video_format(path: Path) -> dict:
    """Return {codec, pix_fmt, width, height, fps} from ffprobe, or {} on failure."""
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate",
             "-of", "csv=p=0", str(path)],
            text=True, timeout=15, stderr=subprocess.DEVNULL,
        )
        parts = [p.strip() for p in out.strip().split(",")]
        return {
            "codec":   parts[0] if len(parts) > 0 else "unknown",
            "pix_fmt": parts[1] if len(parts) > 1 else "unknown",
            "width":   parts[2] if len(parts) > 2 else "?",
            "height":  parts[3] if len(parts) > 3 else "?",
            "fps":     parts[4] if len(parts) > 4 else "?",
        }
    except Exception:
        return {}


def _calibration_preflight(cfg: dict, calib_root: Path, analysis_root: Path) -> None:
    """Validate calibration directory structure and video files.

    Raises FileNotFoundError with a fully actionable message — including the
    expected directory tree built from the project's camera list — so the user
    knows exactly what to create and where.
    """
    cameras: list = cfg.get("cameras", [])
    # MirrorSideCam is auto-split from SideCam; never required as a source video.
    required_cams = [c for c in cameras if c != "MirrorSideCam"]

    # ── Build the expected-structure string from actual camera names ──────────
    default_calib = analysis_root / "calibration"
    vid_lines = "\n".join(
        f"    {'└' if i == len(required_cams) - 1 else '├'}── {c}.mp4"
        + (" ← combined side+mirror OK, pipeline auto-splits it" if c == "SideCam" else "")
        for i, c in enumerate(required_cams)
    )
    expected = (
        f"\n  Expected structure:\n\n"
        f"    {calib_root}/\n"
        f"    ├── config.toml          ← anipose project config (checkerboard params)\n"
        f"    └── calibration/         ← one MP4 per camera showing the checkerboard\n"
        f"{vid_lines}\n\n"
        f"  Quickest setup:\n"
        f"    mkdir -p {default_calib}/calibration\n"
        f"    # copy your checkerboard videos there, then:\n"
        f"    behavior-pipeline step calibrate --calibration-dir {default_calib}\n\n"
        f"  Or set calibration_root in config.yml:\n"
        f"    paths:\n"
        f"      calibration_root: {default_calib}\n"
    )

    # ── Check 1: calib_root exists ────────────────────────────────────────────
    if not calib_root.exists():
        raise FileNotFoundError(
            f"Calibration directory not found: {calib_root}\n\n"
            f"  This path came from config.yml → paths.calibration_root.\n"
            f"  Either create the directory or pass --calibration-dir to override.\n"
            + expected
        )

    # ── Check 2: config.toml (anipose project marker) ────────────────────────
    if not (calib_root / "config.toml").exists():
        # Could be the CWD fallback — give a more specific message
        is_cwd_fallback = calib_root.resolve() == Path(".").resolve()
        if is_cwd_fallback:
            raise FileNotFoundError(
                "Calibration directory is not configured.\n\n"
                "  No 'calibration_root' is set in config.yml, and the auto-detect\n"
                f"  path {default_calib} does not exist, so the step fell back to\n"
                "  the current working directory — which is not a valid anipose project.\n"
                + expected
            )
        raise FileNotFoundError(
            f"No config.toml found in {calib_root}.\n\n"
            f"  This directory does not look like an anipose project.\n"
            f"  config.toml must declare the checkerboard size and camera names.\n"
            + expected
        )

    # ── Check 3: calibration/ subfolder ──────────────────────────────────────
    calib_vid_dir = calib_root / "calibration"
    if not calib_vid_dir.exists():
        raise FileNotFoundError(
            f"No 'calibration/' subfolder found in {calib_root}.\n\n"
            f"  Anipose expects videos inside a 'calibration/' subdirectory.\n"
            + expected
        )

    # ── Check 4: per-camera videos ────────────────────────────────────────────
    missing = []
    bad_format = []
    readable = []
    for cam in required_cams:
        # Accept video at calibration/ (preferred) or directly in calib_root
        vid = calib_vid_dir / f"{cam}.mp4"
        if not vid.exists():
            alt = calib_root / f"{cam}.mp4"
            if alt.exists():
                vid = alt
            else:
                missing.append(cam)
                continue
        info = _probe_video_format(vid)
        if not info:
            bad_format.append((cam, vid, "unreadable — ffprobe failed"))
        elif info.get("codec") not in ("h264", "hevc", "h265", "mjpeg", "rawvideo", "mpeg4", "vp9", "av1"):
            bad_format.append((
                cam, vid,
                f"codec={info['codec']} pix_fmt={info['pix_fmt']} "
                f"{info['width']}×{info['height']} @ {info['fps']} fps",
            ))
        else:
            readable.append(
                f"    {cam}: {info['codec']} {info['pix_fmt']} "
                f"{info['width']}×{info['height']} @ {info['fps']} fps  ✓"
            )

    if missing:
        cam_list = "\n".join(f"    {c}.mp4" for c in missing)
        raise FileNotFoundError(
            f"Missing calibration video(s) for {len(missing)} camera(s):\n\n"
            f"{cam_list}\n\n"
            f"  Place them in: {calib_vid_dir}/\n"
            f"  Videos must be named exactly after the cameras in config.yml.\n\n"
            f"  If your files are AVI, MKV, or another format, convert first:\n"
            f"    ffmpeg -i input.avi -c:v libx264 -pix_fmt yuv420p FaceCam.mp4\n"
            + expected
        )

    if bad_format:
        lines = "\n".join(
            f"    {cam}: {vid.name}  ← {reason}" for cam, vid, reason in bad_format
        )
        logger.warning(
            "[calibrate] %d video(s) may not be readable by anipose:\n%s\n\n"
            "  Anipose uses OpenCV, which supports H.264 MP4, MJPEG AVI, and most\n"
            "  common codecs. If calibration fails with 'no frames detected', convert:\n"
            "    ffmpeg -i input.avi -c:v libx264 -pix_fmt yuv420p {CamName}.mp4",
            len(bad_format), lines,
        )
    elif readable:
        logger.info("[calibrate] Videos OK:\n%s", "\n".join(readable))


def run_ingest_calibration(
    source_path: Path,
    analysis_root: Path,
    cameras: list,
    force: bool = False,
) -> Path:
    """Convert calibration source videos to H.264 MP4 and scaffold the anipose project.

    Places converted videos at:
      {analysis_root}/calibration/calibration/{CamName}.mp4

    Generates a config.toml template at:
      {analysis_root}/calibration/config.toml

    Returns the calibration_root path ({analysis_root}/calibration).
    """
    calib_root = analysis_root / "calibration"
    calib_vid_dir = calib_root / "calibration"
    calib_vid_dir.mkdir(parents=True, exist_ok=True)

    # MirrorSideCam is auto-split from SideCam during the calibrate step
    required_cams = [c for c in cameras if c != "MirrorSideCam"]
    video_exts = {".mp4", ".avi", ".mkv", ".mov", ".mts", ".m2ts", ".ts"}

    # Scan source for camera-named files (case-insensitive stem match)
    if source_path.is_dir():
        candidates = [f for f in sorted(source_path.iterdir()) if f.is_file() and f.suffix.lower() in video_exts]
    elif source_path.suffix.lower() in video_exts and source_path.is_file():
        candidates = [source_path]
    else:
        candidates = []

    source_files: Dict[str, Path] = {}
    for f in candidates:
        stem_lower = f.stem.lower()
        for cam in required_cams:
            if stem_lower == cam.lower() and cam not in source_files:
                source_files[cam] = f
                break

    missing = [c for c in required_cams if c not in source_files]
    if missing:
        found_names = "\n".join(f"  {f.name}" for f in candidates) or "  (none)"
        expected_names = "\n".join(f"  {c}.{{avi,mp4,mkv,mov}}" for c in required_cams)
        raise FileNotFoundError(
            f"Calibration videos not found for {len(missing)} camera(s): {', '.join(missing)}\n\n"
            f"Files found in {source_path}:\n{found_names}\n\n"
            f"Name your calibration videos to match the camera names in config.yml\n"
            f"(case-insensitive, any of: .mp4 .avi .mkv .mov .mts):\n{expected_names}"
        )

    converted: List[str] = []
    skipped: List[str] = []
    for cam, src in source_files.items():
        dst = calib_vid_dir / f"{cam}.mp4"
        if dst.exists() and not force:
            logger.info("[calib-ingest] %s already exists — skip (use --force to re-encode)", dst.name)
            skipped.append(cam)
            continue
        logger.info("[calib-ingest] Converting %s -> %s", src.name, dst.name)
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", str(src),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "15",
             "-an",  # strip audio — calibration videos don't need it
             str(dst)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed converting {src.name} -> {dst.name}:\n"
                + result.stderr[-2000:]
            )
        converted.append(cam)
        info = _probe_video_format(dst)
        if info:
            logger.info(
                "[calib-ingest]   ✓ %s: %s %s %s×%s @ %s fps",
                cam, info.get("codec"), info.get("pix_fmt"), info.get("width"), info.get("height"), info.get("fps"),
            )

    # Generate config.toml template (only if not already present, unless --force)
    config_toml = calib_root / "config.toml"
    if not config_toml.exists() or force:
        cam_list_toml = ", ".join(f'"{c}"' for c in cameras)
        config_toml.write_text(
            "# ─────────────────────────────────────────────────────────────────────\n"
            "# EDIT REQUIRED: fill in board_size and board_square_side_length below\n"
            "# before running: behavior-pipeline step calibrate\n"
            "# ─────────────────────────────────────────────────────────────────────\n\n"
            "nesting = 0\n\n"
            "[calibration]\n"
            'board_type = "checkerboard"\n'
            "\n"
            "# board_size: [inner_rows, inner_cols] — count INNER corners, not squares\n"
            "# Example: a 9-column × 7-row checkerboard has [6, 8] inner corners\n"
            "board_size = [6, 9]  # <-- REPLACE with your checkerboard inner corner count\n"
            "\n"
            "# Physical size of one square in millimetres\n"
            "board_square_side_length = 20  # <-- REPLACE with actual square size in mm\n\n"
            "[cameras]\n"
            f"names = [{cam_list_toml}]\n",
            encoding="utf-8",
        )
        logger.warning(
            "[calib-ingest] Generated config.toml template at:\n  %s\n\n"
            "  *** ACTION REQUIRED before running 'calibrate' ***\n\n"
            "  Edit these two fields to match YOUR checkerboard:\n\n"
            "    board_size = [inner_rows, inner_cols]\n"
            "        Count the INNER corners (intersections), not the squares.\n"
            "        A 9×7 checker = 8×6 inner corners → board_size = [6, 8]\n\n"
            "    board_square_side_length = <mm>\n"
            "        Physical size of one square in millimetres.\n\n"
            "  Then run:\n"
            "    behavior-pipeline step calibrate",
            config_toml,
        )
    else:
        logger.info("[calib-ingest] config.toml already exists — not overwriting: %s", config_toml)

    logger.info(
        "[calib-ingest] Done. %d video(s) converted, %d skipped.\n"
        "  Calibration videos: %s\n"
        "  Config template:    %s",
        len(converted), len(skipped), calib_vid_dir, config_toml,
    )
    return calib_root


def run_calibrate(cfg, calib_root, analysis_root=None, force=False):
    _require_env("anipose", "calibrate", "anipose")
    if (calib_root / "calibration.toml").exists() and not force:
        logger.info("calibration.toml already exists – skipping.")
        return True

    _analysis_root = analysis_root if analysis_root is not None else calib_root.parent
    _calibration_preflight(cfg, calib_root, _analysis_root)

    # Auto-crop calibration videos if needed.
    # Search only at the top level and one level deep (e.g. calibration_root/calibration/SideCam.mp4).
    # rglob is intentionally avoided so we don't accidentally touch trial-directory SideCam.mp4 files
    # if the user misconfigures calibration_root to point at analysis_root.
    from behavior_pipeline.pipeline import preprocess
    _sidecam_candidates = list(calib_root.glob("SideCam.mp4")) + list(calib_root.glob("*/SideCam.mp4"))
    for sidecam_vid in _sidecam_candidates:
        mirror_vid = sidecam_vid.with_name("MirrorSideCam.mp4")
        if not mirror_vid.exists():
            logger.info("Auto-splitting %s for calibration", sidecam_vid)
            try:
                d, m, f = preprocess.load_crop_config(cfg)
                preprocess.crop_mirror(
                    input_path=sidecam_vid,
                    output_direct=sidecam_vid.with_name("SideCam_cropped.mp4"),
                    output_mirror=mirror_vid,
                    direct_coords=d,
                    mirror_coords=m,
                    flip_mirror=f
                )
                # Preserve the original combined video instead of overwriting it.
                # Rename SideCam.mp4 → SideCam_combined.mp4 (idempotent on re-run),
                # then rename the cropped output to SideCam.mp4.
                combined_backup = sidecam_vid.with_name("SideCam_combined.mp4")
                if not combined_backup.exists():
                    sidecam_vid.rename(combined_backup)
                    logger.info("Preserved original combined video as %s", combined_backup.name)
                sidecam_vid.with_name("SideCam_cropped.mp4").rename(sidecam_vid)
            except Exception as e:
                logger.warning("Failed to auto-split calibration video: %s", e)

    anipose_bin = shutil.which("anipose") or shutil.which("anipose.exe")
    if not anipose_bin:
        raise RuntimeError(
            "The 'anipose' binary was not found on PATH. "
            "Activate the anipose conda environment before running calibrate."
        )
    subprocess.run([anipose_bin, "calibrate"], cwd=str(calib_root), check=True)
    calib_toml = calib_root / "calibration.toml"
    if not calib_toml.exists():
        raise RuntimeError(
            "Anipose calibrate exited successfully but did not produce calibration.toml. "
            "This usually means too few checkerboard corners were detected across cameras. "
            f"Check calibration videos in {calib_root} and ensure the checkerboard pattern "
            "is clearly visible and consistently detected from all camera views."
        )
    run_summary.add_custom_metric("Calibration root", str(calib_root))
    run_summary.add_custom_metric("Calibration file", str(calib_toml))
    return True


def run_triangulate(cfg, analysis_root, calib_root, force=False):
    _require_env("anipose", "triangulate", "anipose")
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, get_trial_dirs

    # Auto-resolve calibration paths whether user points to AniposeProject or AniposeProject/calibration
    if (calib_root / "calibration.toml").exists():
        calib_toml = calib_root / "calibration.toml"
        # calib_root may be the project root itself (config.toml here) or a calibration/
        # subfolder (config.toml one level up — legacy anipose layout)
        if (calib_root / "config.toml").exists():
            anipose_config = calib_root / "config.toml"
        else:
            anipose_config = calib_root.parent / "config.toml"
    elif (calib_root / "calibration" / "calibration.toml").exists():
        calib_toml = calib_root / "calibration" / "calibration.toml"
        anipose_config = calib_root / "config.toml"
    else:
        raise FileNotFoundError(
            f"calibration.toml not found in {calib_root} or {calib_root / 'calibration'}. "
            "Run the 'calibrate' step first."
        )
        
    if not anipose_config.exists():
        raise FileNotFoundError(
            f"Anipose config.toml not found at {anipose_config}. "
            "Ensure your calibration-dir points to a valid Anipose project or its calibration subfolder."
        )

    for t_file in [anipose_config, calib_toml]:
        if t_file.exists():
            try:
                _load_toml_file(t_file)
            except Exception as e:
                raise ValueError(f"Syntax error in TOML file {t_file}: {e}")

    pred_dir_name = _prediction_dir_name_from_cfg(cfg)

    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
    if not trial_dirs:
        trial_dirs = get_trial_dirs(analysis_root)
        if trial_dirs:
            logger.warning(
                "[triangulate] Configured trial selectors did not match any trial under %s "
                "— falling back to all %d discovered trial(s). "
                "Set annotation.labeling_trials in config.yml to pin specific trials.",
                analysis_root, len(trial_dirs),
            )
    trial_dirs = sorted(trial_dirs)
    pose2d_dirs = [trial_pose2d_dir(trial_dir, pred_dir_name) for trial_dir in trial_dirs]
    pose2d_inputs = [
        pose_file
        for pose_dir in pose2d_dirs
        for pose_file in pose_dir.glob("*.h5")
    ]
    if not pose2d_inputs:
        expected = "\n".join(f"  - {pose_dir}" for pose_dir in pose2d_dirs) or f"  - {analysis_root}/<trial>/pose-2d/{pred_dir_name}"
        raise RuntimeError(
            f"No per-trial Anipose pose-2d HDF5 files were found for model tag '{pred_dir_name}'. "
            "Run `behavior-pipeline step eks2anipose` before `triangulate`.\n"
            f"Expected pose-2d folders:\n{expected}"
        )
    pose3d_before = {
        csv_file.resolve(): csv_file.stat().st_mtime_ns
        for trial_dir in trial_dirs
        for csv_file in trial_pose3d_dir(trial_dir, pred_dir_name).glob("*.csv")
    }
    if force:
        removed = 0
        for trial_dir in trial_dirs:
            pose3d_dir = trial_pose3d_dir(trial_dir, pred_dir_name)
            for csv_file in pose3d_dir.glob("*.csv"):
                csv_file.unlink()
                removed += 1
                sidecar = csv_file.with_name(f"{csv_file.stem}.metadata.json")
                if sidecar.exists():
                    sidecar.unlink()
        if removed:
            logger.info(
                "Force enabled: removed %d existing pose-3d CSV file(s) before rerunning Anipose.",
                removed,
            )
        pose3d_before = {}

    # Synchronize Anipose project skeleton into the active analysis root
    target_config = analysis_root / "config.toml"
    target_calib_dir = analysis_root / "calibration"
    target_calib_toml = target_calib_dir / "calibration.toml"

    anipose_config_data = _load_toml_file(anipose_config)
    # Compute nesting depth dynamically from how deep trial dirs are relative to analysis_root.
    # e.g. run_XXXXXX/YYYY-MM-DD/experiment_N/HH-MM-SS → depth 4
    nesting = len(trial_dirs[0].relative_to(analysis_root).parts) if trial_dirs else 1
    anipose_config_data["nesting"] = nesting
    logger.info("[triangulate] Setting anipose nesting=%d (trial depth from analysis_root).", nesting)
    pipeline_cfg = anipose_config_data.setdefault("pipeline", {})
    pipeline_cfg["pose_2d"] = f"pose-2d/{pred_dir_name}"
    pipeline_cfg["pose_3d"] = f"pose-3d/{pred_dir_name}"
    pipeline_cfg["calibration_results"] = "calibration"
    pipeline_cfg["videos_raw"] = "."
    triangulation_cfg = anipose_config_data.setdefault("triangulation", {})
    tri_overrides = _configured_triangulation_overrides(cfg)
    if "score_threshold" in tri_overrides:
        triangulation_cfg["score_threshold"] = _coerce_score_threshold(
            tri_overrides["score_threshold"]
        )
        logger.info(
            "Using Anipose triangulation score_threshold from config.yml: %s",
            triangulation_cfg["score_threshold"],
        )
    _write_toml_file(anipose_config_data, target_config)
        
    target_calib_dir.mkdir(exist_ok=True)
    if target_calib_toml.resolve() != calib_toml.resolve():
        shutil.copyfile(calib_toml, target_calib_toml)

    # Validate target TOMLs just in case user edited them manually and broke them
    for t_file in [target_config, target_calib_toml]:
        if t_file.exists():
            try:
                _load_toml_file(t_file)
            except Exception as e:
                raise ValueError(f"Syntax error in target TOML file {t_file}: {e}")

    anipose_bin = shutil.which("anipose") or shutil.which("anipose.exe")
    if not anipose_bin:
        raise RuntimeError(
            "The 'anipose' binary was not found on PATH. "
            "Activate the anipose conda environment before running triangulate."
        )
    subprocess.run([anipose_bin, "triangulate"], cwd=str(analysis_root), check=True)
    pose3d_outputs = [
        csv_file
        for trial_dir in trial_dirs
        for csv_file in trial_pose3d_dir(trial_dir, pred_dir_name).glob("*.csv")
    ]
    if not pose3d_outputs:
        expected = "\n".join(f"  - {trial_pose3d_dir(trial_dir, pred_dir_name)}" for trial_dir in trial_dirs)
        raise RuntimeError(
            f"Anipose triangulate exited successfully but produced no per-trial "
            f"pose-3d CSV files for model tag '{pred_dir_name}'. Check the active "
            "Anipose config.toml and camera names, then rerun "
            "`behavior-pipeline step triangulate --force`.\n"
            f"Expected pose-3d folders:\n{expected}"
        )
    total_complete_3d, pose3d_report = _pose3d_finite_summary(pose3d_outputs)
    if total_complete_3d == 0:
        score_threshold = triangulation_cfg.get("score_threshold", "Anipose default")
        threshold_for_audit = _coerce_score_threshold(score_threshold) if isinstance(score_threshold, (int, float, str)) and score_threshold != "Anipose default" else 0.5
        pose2d_report = _pose2d_likelihood_summary(pose2d_inputs, threshold_for_audit)
        raise RuntimeError(
            "Anipose triangulate produced pose-3d CSV files, but none contain "
            "complete finite bodypart x/y/z coordinates. This usually means the "
            "pose-2d likelihoods are below Anipose's score_threshold, so all 2D "
            "points were rejected before triangulation.\n"
            f"score_threshold: {score_threshold}\n"
            "Pose-3d finite-row audit:\n"
            f"{pose3d_report or '  - no pose-3d bodypart rows found'}\n"
            "Pose-2d likelihood audit:\n"
            f"{pose2d_report or '  - no pose-2d likelihood rows found'}\n"
            "Fix the upstream prediction quality or lower the Anipose "
            "triangulation score_threshold deliberately, then rerun "
            "`behavior-pipeline step triangulate --force`."
        )
    changed_outputs = [
        csv_file
        for csv_file in pose3d_outputs
        if pose3d_before.get(csv_file.resolve()) != csv_file.stat().st_mtime_ns
    ]
    logger.info(
        "Triangulation found %d pose-3d CSV file(s); %d new or updated in this run.",
        len(pose3d_outputs),
        len(changed_outputs),
    )
    import datetime
    for csv_file in changed_outputs:
        _write_metadata_sidecar(
            target_filepath=csv_file,
            metadata={
                "model_tag": pred_dir_name,
                "pipeline_step": "triangulate",
                "timestamp": datetime.datetime.now().isoformat() + "Z"
            }
        )
    run_summary.add_custom_metric("Trials triangulated", str(len(trial_dirs)))
    run_summary.add_custom_metric("Pose-3d CSVs new/updated", str(len(changed_outputs)))
    run_summary.add_custom_metric("Complete finite 3D rows", str(total_complete_3d))
    return True


def _safe_filename_token(value: object, fallback: str = "unknown") -> str:
    text = str(value or fallback).strip() or fallback
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", text)
    return text.strip("-._") or fallback


def _trajectory_output_stem(csv_path: Path, analysis_root: Path, pred_dir_name: str) -> str:
    """Build a rich, stable filename stem for 3D trajectory outputs."""
    csv_path = Path(csv_path)
    analysis_root = Path(analysis_root)
    date = "unknown-date"
    experiment = "unknown-experiment"
    trial = csv_path.stem

    try:
        rel_parts = csv_path.resolve().relative_to(analysis_root.resolve()).parts
    except ValueError:
        rel_parts = csv_path.parts

    if "pose-3d" in rel_parts:
        pose_idx = rel_parts.index("pose-3d")
        if pose_idx >= 1:
            trial = rel_parts[pose_idx - 1]
        if pose_idx >= 2:
            experiment = rel_parts[pose_idx - 2]
        if pose_idx >= 3:
            date = rel_parts[pose_idx - 3]

    tokens = {
        "date": date,
        "experiment": experiment,
        "trial": trial,
        "camera": "3D",
        "tag": pred_dir_name,
        "filter": "eks",
        "source": csv_path.stem,
    }
    return "__".join(
        f"{key}-{_safe_filename_token(value)}"
        for key, value in tokens.items()
    )


def _visualize_3d_one_job(args: tuple) -> dict:
    """Render static/animated 3D plot for one pose-3d CSV. Top-level for pickling."""
    (
        csv_path_str,
        static_out_str,
        video_out_str,
        parallel,
        n_workers,
        trail_len,
        static_only,
        pred_dir_name,
    ) = args
    from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
    import datetime
    import tempfile
    csv_path = Path(csv_path_str)
    static_out = Path(static_out_str)
    video_out = Path(video_out_str)
    result = {"ok": False, "csv": csv_path.name, "error": None}
    try:
        static_out.parent.mkdir(parents=True, exist_ok=True)
        video_out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="bp_3d_render_") as tmp_work:
            plot_3d_trajectory(
                input_csv=csv_path,
                out_dir=Path(tmp_work),
                parallel=parallel,
                n_workers=n_workers,
                trail_len=trail_len,
                static_only=static_only,
                static_output_path=static_out,
                video_output_path=video_out,
            )
        from behavior_pipeline.core.utils import _write_metadata_sidecar
        _write_metadata_sidecar(
            target_filepath=static_out,
            metadata={
                "model_tag": pred_dir_name,
                "pipeline_step": "visualize-3d",
                "input_csv": str(csv_path.resolve()),
                "static_plot": str(static_out.resolve()),
                "video": None if static_only else str(video_out.resolve()),
                "timestamp": datetime.datetime.now().isoformat() + "Z",
            },
        )
        result["ok"] = True
    except Exception as exc:
        result["error"] = str(exc)
    return result


def run_visualize_3d(cfg, analysis_root, visualize_3d_options):
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, get_trial_dirs
    import concurrent.futures, os

    pred_dir_name = _prediction_dir_name_from_cfg(cfg)
    trajectory_root = analysis_root / "outputs" / "3D_trajectory"
    static_dir = trajectory_root / "static_plots"
    video_dir = trajectory_root / "videos"

    root_pose3d_dir = analysis_root / "pose-3d"
    csv_jobs = [
        csv_path
        for csv_path in sorted(root_pose3d_dir.glob("*.csv"))
    ]
    _vis_trials = get_configured_trial_dirs(analysis_root, cfg, strict=False) or get_trial_dirs(analysis_root)
    for trial_dir in sorted(_vis_trials):
        csv_jobs.extend(
            csv_path
            for csv_path in sorted(trial_pose3d_dir(trial_dir, pred_dir_name).glob("*.csv"))
        )

    if not csv_jobs:
        raise FileNotFoundError(
            f"No pose-3d CSVs found under {analysis_root} or its trial folders. "
            "Run the 'triangulate' step first."
        )

    viz_opts = visualize_3d_options or {}
    # In static-only mode each job is a lightweight matplotlib render — use all cores.
    # In video mode each job already spawns its own parallel renderer, so cap at 4
    # to avoid oversubscribing CPU with nested parallelism.
    static_only = viz_opts.get("static_only", False)
    parallel = viz_opts.get("parallel") if not static_only else False
    if parallel is None:
        parallel = True
    n_workers = viz_opts.get("n_workers")
    trail_len = viz_opts.get("trail_len", 230)

    outer_workers = min(len(csv_jobs), os.cpu_count() or 4) if static_only else min(len(csv_jobs), 4)
    logger.info(
        "[visualize-3d] %d pose-3d CSV(s) → %d outer worker(s) (static_only=%s). Outputs: %s",
        len(csv_jobs), outer_workers, static_only, trajectory_root,
    )

    worker_args = [
        (
            str(csv_path),
            str(static_dir / f"{_trajectory_output_stem(csv_path, analysis_root, pred_dir_name)}__static.png"),
            str(video_dir / f"{_trajectory_output_stem(csv_path, analysis_root, pred_dir_name)}__trajectory.mp4"),
            parallel,
            n_workers,
            trail_len,
            static_only,
            pred_dir_name,
        )
        for csv_path in csv_jobs
    ]

    success_count = 0
    failure_count = 0
    done_count = 0

    if outer_workers <= 1:
        for arg in worker_args:
            done_count += 1
            try:
                res = _visualize_3d_one_job(arg)
            except Exception as exc:
                csv_name = Path(arg[0]).name
                logger.error("[visualize-3d] Worker crash for '%s': %s", csv_name, exc)
                failure_count += 1
                continue
            if res["ok"]:
                success_count += 1
                logger.info("[visualize-3d] %d/%d  %s", done_count, len(csv_jobs), res["csv"])
            else:
                failure_count += 1
                logger.error("[visualize-3d] Failed '%s': %s", res["csv"], res["error"])
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=outer_workers) as pool:
            future_to_csv = {pool.submit(_visualize_3d_one_job, arg): arg for arg in worker_args}
            for future in concurrent.futures.as_completed(future_to_csv):
                done_count += 1
                try:
                    res = future.result()
                except Exception as exc:
                    csv_name = Path(future_to_csv[future][0]).name
                    logger.error("[visualize-3d] Worker crash for '%s': %s", csv_name, exc)
                    failure_count += 1
                    continue
                if res["ok"]:
                    success_count += 1
                    logger.info("[visualize-3d] %d/%d  %s", done_count, len(csv_jobs), res["csv"])
                else:
                    failure_count += 1
                    logger.error("[visualize-3d] Failed '%s': %s", res["csv"], res["error"])

    if success_count == 0:
        raise RuntimeError(f"visualize-3d failed for all {failure_count} pose-3d CSV file(s).")
    if failure_count:
        logger.warning(
            "[visualize-3d] Completed with %d success(es) and %d failure(s).",
            success_count, failure_count,
        )
    run_summary.add_custom_metric("CSVs visualized", str(success_count))
    if failure_count:
        run_summary.add_custom_metric("Failures", str(failure_count))
    return True

def _load_toml_file(path: Path) -> dict:
    """Load TOML with either stdlib/tomli readers or the legacy toml package."""
    try:
        import tomllib  # type: ignore
        with Path(path).open("rb") as fh:
            return tomllib.load(fh)
    except ModuleNotFoundError:
        try:
            import tomli  # type: ignore
            with Path(path).open("rb") as fh:
                return tomli.load(fh)
        except ModuleNotFoundError:
            import toml  # type: ignore
            return toml.load(path)

def _format_toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    if value is None:
        return '""'
    return _format_toml_value(str(value))

def _write_toml_file(data: dict, path: Path) -> None:
    """Write simple Anipose config TOML without requiring a specific TOML writer."""
    try:
        import toml  # type: ignore
    except ModuleNotFoundError:
        toml = None

    with Path(path).open("w", encoding="utf-8") as fh:
        if toml is not None:
            toml.dump(data, fh)
            return

        scalar_items = [(key, value) for key, value in data.items() if not isinstance(value, dict)]
        section_items = [(key, value) for key, value in data.items() if isinstance(value, dict)]

        for key, value in scalar_items:
            fh.write(f"{key} = {_format_toml_value(value)}\n")
        if scalar_items and section_items:
            fh.write("\n")

        def write_section(prefix: tuple[str, ...], section: dict) -> None:
            fh.write(f"[{'.'.join(prefix)}]\n")
            nested = []
            for key, value in section.items():
                if isinstance(value, dict):
                    nested.append((key, value))
                else:
                    fh.write(f"{key} = {_format_toml_value(value)}\n")
            fh.write("\n")
            for key, value in nested:
                write_section(prefix + (key,), value)

        for key, value in section_items:
            write_section((key,), value)
