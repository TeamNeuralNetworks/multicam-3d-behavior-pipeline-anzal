from behavior_pipeline.pipeline import orchestrator
import datetime
import json
import logging
import re
from pathlib import Path
from typing import Optional, List, Dict
import shutil
import subprocess
import tempfile
import numpy as np
import pandas as pd
from behavior_pipeline.core.env import _require_env
from behavior_pipeline.core.provenance import input_identity
from behavior_pipeline.core.utils import _write_metadata_sidecar, _prediction_dir_name_from_cfg
from behavior_pipeline.utils.log_utils import run_summary
from behavior_pipeline.utils.file_io import file_digest, publish_files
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
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
    from behavior_pipeline.utils.log_utils import run_summary
    import concurrent.futures, datetime, os

    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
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
    from behavior_pipeline.core.virtual_cameras import (
        get_virtual_cameras,
        is_derived_virtual_camera,
    )

    cameras: list = cfg.get("cameras", [])
    virtual_specs = get_virtual_cameras(cfg)
    derived_source_cams = {
        spec.source_camera
        for spec in virtual_specs.values()
        if spec.source_camera != spec.name
    }
    required_cams = [c for c in cameras if not is_derived_virtual_camera(c, cfg)]
    for src_cam in sorted(derived_source_cams):
        if src_cam not in required_cams:
            required_cams.append(src_cam)

    # ── Build the expected-structure string from actual camera names ──────────
    default_calib = analysis_root / "calibration"
    vid_lines = "\n".join(
        f"    {'+--' if i == len(required_cams) - 1 else '|--'} {c}.mp4"
        + ("  (combined view OK; pipeline auto-splits virtual views)" if c in derived_source_cams else "")
        for i, c in enumerate(required_cams)
    )
    expected = (
        f"\n  Expected structure:\n\n"
        f"    {calib_root}/\n"
        f"    |-- config.toml          (anipose project config: checkerboard params)\n"
        f"    +-- calibration/         (one MP4 per physical camera showing the board)\n"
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
                f"{info['width']}x{info['height']} @ {info['fps']} fps  [OK]"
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


def _anipose_camera_pattern(cameras) -> str:
    names = sorted((str(camera) for camera in cameras), key=len, reverse=True)
    return r"(?<![A-Za-z0-9])(" + "|".join(re.escape(name) for name in names) + r")(?![A-Za-z0-9])"


def run_ingest_calibration(
    source_path: Path,
    analysis_root: Path,
    cameras: list,
    force: bool = False,
    cfg: Optional[dict] = None,
    destination: Optional[Path] = None,
    reset_board_config: bool = False,
) -> Path:
    """Convert calibration source videos to H.264 MP4 and scaffold the anipose project.

    Places converted videos at:
      {analysis_root}/calibration/calibration/{CamName}.mp4

    Generates a config.toml template at:
      {analysis_root}/calibration/config.toml

    Returns the calibration_root path ({analysis_root}/calibration).
    """
    from behavior_pipeline.core.virtual_cameras import (
        get_virtual_cameras,
        is_derived_virtual_camera,
    )

    calib_root = (destination or (analysis_root / "calibration")).resolve()
    calib_vid_dir = calib_root / "calibration"
    calib_vid_dir.mkdir(parents=True, exist_ok=True)

    effective_cfg: dict = dict(cfg) if isinstance(cfg, dict) else {}
    if not effective_cfg:
        cfg_file = analysis_root / "config.yml"
        if cfg_file.exists():
            try:
                import yaml

                with cfg_file.open("r", encoding="utf-8") as fh:
                    effective_cfg = yaml.safe_load(fh) or {}
            except Exception:
                effective_cfg = {}
    effective_cfg.setdefault("cameras", list(cameras))

    virtual_specs = get_virtual_cameras(effective_cfg)
    derived_source_cams = {
        spec.source_camera
        for spec in virtual_specs.values()
        if spec.source_camera != spec.name
    }
    required_cams = [c for c in cameras if not is_derived_virtual_camera(c, effective_cfg)]
    for src_cam in sorted(derived_source_cams):
        if src_cam not in required_cams:
            required_cams.append(src_cam)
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

    from behavior_pipeline.core.virtual_cameras import split_virtual_calibration_videos

    config_toml = calib_root / "config.toml"
    with tempfile.TemporaryDirectory(prefix="bp-calibration-import-") as workdir:
        staged_root = Path(workdir)
        staged_videos = staged_root / "calibration"
        staged_videos.mkdir()
        for cam, src in source_files.items():
            combined = calib_vid_dir / f"{cam}_combined.mp4"
            dst = combined if combined.exists() else calib_vid_dir / f"{cam}.mp4"
            if dst.exists() and not force:
                continue
            encoded = staged_videos / dst.name
            logger.info("[calib-ingest] Converting %s to %s", src.name, dst.name)
            result = subprocess.run(
                ["ffmpeg", "-y", "-nostdin", "-i", str(src), "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "15", "-an", str(encoded)],
                capture_output=True, text=True,
            )
            if result.returncode != 0 or not encoded.is_file() or not encoded.stat().st_size:
                raise RuntimeError(f"ffmpeg failed converting {src.name} to {dst.name}: " + result.stderr[-2000:])

        if any(staged_videos.iterdir()):
            split_virtual_calibration_videos(staged_root, effective_cfg, force=force)
        files = {video: calib_vid_dir / video.name for video in sorted(staged_videos.glob("*.mp4"))}
        if not config_toml.exists() or reset_board_config:
            staged_config = staged_root / "config.toml"
            names = ", ".join(json.dumps(camera) for camera in cameras)
            staged_config.write_text(
                "# Set the physical board dimensions before running calibration.\n"
                "nesting = 0\n\n"
                "[calibration]\n"
                'board_type = "checkerboard"\n'
                "board_size = [6, 9] # Inner corner counts\n"
                "board_square_side_length = 20 # Millimetres\n\n"
                f"[cameras]\nnames = [{names}]\n",
                encoding="utf-8",
            )
            files[staged_config] = config_toml
        if files:
            publish_files(files, calib_root)
    logger.info("[calib-ingest] Calibration project available at %s", calib_root)
    return calib_root


def run_calibrate(cfg, calib_root, analysis_root=None, force=False):
    _require_env("anipose", "calibrate", "anipose")
    calib_toml = calib_root / "calibration.toml"
    if calib_toml.exists() and not force:
        logger.info("Calibration already exists at %s.", calib_toml)
        return True
    _calibration_preflight(cfg, calib_root, analysis_root if analysis_root is not None else calib_root.parent)

    from behavior_pipeline.core.virtual_cameras import split_virtual_calibration_videos

    anipose_bin = shutil.which("anipose") or shutil.which("anipose.exe")
    if not anipose_bin:
        raise RuntimeError("The Anipose executable was not found on PATH.")
    board_config = calib_root / "config.toml"
    source_videos = {video.name: video for video in sorted(calib_root.glob("*.mp4"))}
    source_videos.update({video.name: video for video in sorted((calib_root / "calibration").glob("*.mp4"))})
    with tempfile.TemporaryDirectory(prefix="bp-calibration-solve-") as workdir:
        workspace = Path(workdir)
        videos = workspace / "calibration"
        videos.mkdir()
        for name, source in source_videos.items():
            staging = videos / name
            try:
                staging.symlink_to(source.resolve())
            except OSError:
                shutil.copyfile(source, staging)

        generated = set(split_virtual_calibration_videos(workspace, cfg, force=force))
        generated.update(video for video in videos.glob("*_combined.mp4") if video.name not in source_videos)
        for combined in videos.glob("*_combined.mp4"):
            # Retain combined recordings as inputs for future crop changes. The solver needs one video per view.
            combined.rename(workspace / combined.name)
        generated = {workspace / path.name if path.name.endswith("_combined.mp4") else path for path in generated}

        settings = _load_toml_file(board_config)
        settings.update(nesting=0, path=str(workspace), video_extension="mp4")
        pipeline = settings.setdefault("pipeline", {})
        pipeline.update(calibration_videos="calibration", calibration_results=".")
        triangulation = settings.setdefault("triangulation", {})
        names = cfg.get("cameras") or settings.get("cameras", {}).get("names") or [path.stem for path in videos.glob("*.mp4")]
        triangulation.setdefault("cam_regex", _anipose_camera_pattern(names))
        for video in videos.glob("*.mp4"):
            if not re.search(triangulation["cam_regex"], video.stem):
                video.unlink()
        initial = settings.get("calibration", {}).get("calibration_init")
        if initial and not Path(initial).is_absolute():
            settings["calibration"]["calibration_init"] = str((calib_root / initial).resolve())
        _write_toml_file(settings, workspace / "config.toml")
        subprocess.run([anipose_bin, "calibrate"], cwd=str(workspace), check=True)
        solved = workspace / "calibration.toml"
        if not solved.is_file() or not _load_toml_file(solved):
            raise RuntimeError("Anipose produced no calibration solution. Check board visibility in the input videos.")

        files = {path: calib_root / "calibration" / path.name for path in sorted(generated)}
        used_inputs = [input_identity(board_config)]
        recorded_videos = [*sorted(videos.glob("*.mp4")), *sorted(workspace.glob("*_combined.mp4"))]
        used_inputs.extend(input_identity(files.get(path, source_videos.get(path.name, path)), snapshot=path)
                           for path in recorded_videos)
        sidecar = solved.with_suffix(".metadata.json")
        sidecar.write_text(json.dumps({
            "pipeline_step": "calibrate", "environment_role": "anipose",
            "inputs": used_inputs, "output_sha256": file_digest(solved),
            "config_inputs": {"virtual_cameras": cfg.get("virtual_cameras"), "preprocess": cfg.get("preprocess")},
        }, indent=2), encoding="utf-8")
        files[sidecar] = calib_toml.with_suffix(".metadata.json")
        files[solved] = calib_toml
        publish_files(files, calib_root)
    run_summary.add_custom_metric("Calibration root", str(calib_root))
    run_summary.add_custom_metric("Calibration file", str(calib_toml))
    return True


def run_triangulate(cfg, analysis_root, calib_root, force=False):
    _require_env("anipose", "triangulate", "anipose")
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs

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

    trial_dirs = sorted(get_configured_trial_dirs(analysis_root, cfg))
    if not trial_dirs:
        raise RuntimeError(f"No eligible trials for triangulation under {analysis_root}.")
    inputs = {
        trial: sorted(trial_pose2d_dir(trial, pred_dir_name).glob("*.h5"))
        for trial in trial_dirs
    }
    missing = [trial for trial, files in inputs.items() if not files]
    if missing:
        expected = ", ".join(str(trial_pose2d_dir(trial, pred_dir_name)) for trial in missing)
        raise RuntimeError(
            "No per-trial Anipose pose-2d HDF5 files were found. "
            f"Run `behavior-pipeline step eks2anipose` first. Expected inputs at {expected}"
        )

    config_data = _load_toml_file(anipose_config)
    pipeline_cfg = config_data.setdefault("pipeline", {})
    pipeline_cfg.update(
        pose_2d=f"pose-2d/{pred_dir_name}", pose_3d=f"pose-3d/{pred_dir_name}",
        calibration_videos="calibration", calibration_results="calibration", videos_raw=".",
    )
    filtered = (config_data.get("filter") or {}).get("enabled", False)
    pose_directory = Path(pipeline_cfg.get("pose_2d_filter", "pose-2d-filtered") if filtered
                          else pipeline_cfg["pose_2d"])
    if pose_directory.is_absolute() or ".." in pose_directory.parts:
        raise ValueError(f"Anipose pose input must be relative to each trial: {pose_directory}")
    if filtered:
        pipeline_cfg["pose_2d_filter"] = pose_directory.as_posix()
        inputs = {trial: sorted((trial / pose_directory).glob("*.h5")) for trial in trial_dirs}
        for trial, files in inputs.items():
            if not files:
                raise RuntimeError(f"Anipose filtering is enabled, but {trial / pose_directory} has no HDF5 inputs.")
    triangulation_cfg = config_data.setdefault("triangulation", {})
    triangulation_cfg.update(_configured_triangulation_overrides(cfg))
    names = cfg.get("cameras") or config_data.get("cameras", {}).get("names")
    if names:
        triangulation_cfg.setdefault("cam_regex", _anipose_camera_pattern(names))
    if "score_threshold" in triangulation_cfg:
        triangulation_cfg["score_threshold"] = _coerce_score_threshold(triangulation_cfg["score_threshold"])

    anipose_bin = shutil.which("anipose") or shutil.which("anipose.exe")
    if not anipose_bin:
        raise RuntimeError("The Anipose executable was not found on PATH.")

    by_depth = {}
    total_complete_3d = 0
    for trial in trial_dirs:
        existing = sorted(trial_pose3d_dir(trial, pred_dir_name).glob("*.csv"))
        if existing and not force:
            count, _ = _pose3d_finite_summary(existing)
            if count:
                total_complete_3d += count
                continue
        by_depth.setdefault(len(trial.relative_to(analysis_root).parts), []).append(trial)

    published = 0
    for depth, selected in by_depth.items():
        with tempfile.TemporaryDirectory(prefix="bp-triangulate-") as workdir:
            workspace = Path(workdir)
            config_data["nesting"] = depth
            config_data["path"] = str(workspace)
            _write_toml_file(config_data, workspace / "config.toml")
            calibration = workspace / "calibration"
            calibration.mkdir()
            staged_calibration = calibration / "calibration.toml"
            shutil.copyfile(calib_toml, staged_calibration)
            calibration_inputs = [
                input_identity(anipose_config),
                input_identity(calib_toml, snapshot=staged_calibration),
            ]
            staged_trials = {}
            provenance = {}
            for trial in selected:
                staged_trial = workspace / trial.relative_to(analysis_root)
                staged_trials[trial] = staged_trial
                pose2d_dir = staged_trial / pose_directory
                pose2d_dir.mkdir(parents=True)
                provenance[trial] = list(calibration_inputs)
                for source in inputs[trial]:
                    staged_input = pose2d_dir / source.name
                    shutil.copyfile(source, staged_input)
                    provenance[trial].append(input_identity(source, snapshot=staged_input))

            subprocess.run([anipose_bin, "triangulate"], cwd=str(workspace), check=True)
            validated = {}
            for trial, staged_trial in staged_trials.items():
                outputs = sorted(trial_pose3d_dir(staged_trial, pred_dir_name).glob("*.csv"))
                if not outputs:
                    raise RuntimeError(f"Anipose produced no per-trial pose-3d CSV files for {trial}.")
                cam_regex = triangulation_cfg.get("cam_regex")
                if cam_regex:
                    expected_groups = {re.sub(cam_regex, "", path.stem).strip() for path in inputs[trial]}
                    if len(outputs) < len(expected_groups):
                        raise RuntimeError(f"Anipose produced {len(outputs)} of {len(expected_groups)} expected results for {trial}.")
                for csv_file in outputs:
                    count, report = _pose3d_finite_summary([csv_file])
                    if not count:
                        threshold = triangulation_cfg.get("score_threshold", 0.5)
                        audit = _pose2d_likelihood_summary(inputs[trial], threshold)
                        raise RuntimeError(
                            "Anipose produced pose-3d files, but none contain complete finite bodypart "
                            f"x/y/z coordinates in {csv_file.name}. score_threshold: {threshold}\n{report}\n{audit}"
                        )
                    total_complete_3d += count
                validated[trial] = outputs

            for trial, outputs in validated.items():
                destination = trial_pose3d_dir(trial, pred_dir_name)
                files = {}
                for csv_file in outputs:
                    sidecar = csv_file.with_suffix(".metadata.json")
                    sidecar.write_text(json.dumps({
                        "model_tag": pred_dir_name,
                        "pipeline_step": "triangulate",
                        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        "environment_role": "anipose",
                        "inputs": provenance[trial],
                        "triangulation": triangulation_cfg,
                        "workspace_inputs": {"calibration_root": str(calib_root.resolve())},
                        "config_inputs": {
                            "triangulation": cfg.get("triangulation"),
                            "anipose.triangulation": (cfg.get("anipose") or {}).get("triangulation"),
                        },
                        "output_sha256": file_digest(csv_file),
                    }, indent=2, default=str), encoding="utf-8")
                    files[sidecar] = destination / sidecar.name
                    files[csv_file] = destination / csv_file.name
                publish_files(files, destination)
                published += len(outputs)

    run_summary.add_custom_metric("Trials triangulated", str(len(trial_dirs)))
    run_summary.add_custom_metric("Pose-3d CSVs new/updated", str(published))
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
    from behavior_pipeline.utils.path_utils import configured_trial_selectors, get_configured_trial_dirs
    import concurrent.futures, os

    pred_dir_name = _prediction_dir_name_from_cfg(cfg)
    trajectory_root = analysis_root / "outputs" / "3D_trajectory"
    static_dir = trajectory_root / "static_plots"
    video_dir = trajectory_root / "videos"

    root_pose3d_dir = analysis_root / "pose-3d"
    csv_jobs = []
    if not configured_trial_selectors(cfg) and cfg.get("paths", {}).get("trial_scope") is None:
        if not (analysis_root / ".preflight_failed").exists():
            csv_jobs.extend(sorted(root_pose3d_dir.glob("*.csv")))
    _vis_trials = get_configured_trial_dirs(analysis_root, cfg, strict=False)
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
