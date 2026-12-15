from behavior_pipeline.pipeline import orchestrator
import json
import logging
from typing import Optional, List, Dict
import re
import os
import sys
import shutil
import tempfile
import textwrap
import time
import subprocess
from pathlib import Path
import yaml

from behavior_pipeline.utils.log_utils import run_summary
from behavior_pipeline.core.env import _require_env
from behavior_pipeline.core.config import camera_label_step_names
from behavior_pipeline.pipeline import dlc_builder as _dlc
from behavior_pipeline.pipeline.annotation_store import (
    _count_labeled_frames_in_map,
    _parse_existing_csv,
    _write_csv_atomic,
    _write_hdf_atomic,
    sync_collected_data_pair,
)
from behavior_pipeline.pipeline.native_extractor import (
    _clean_broken_project_dirs,
    _disambiguated_trial_labels,
    _find_camera_dlc_config,
    _write_trial_record,
    ensure_canonical_dlc_config,
    resolve_camera_video_path,
)

logger = logging.getLogger(__name__)

_DEFAULT_REQUIRE_ENV = _require_env


def _has_gui_display() -> bool:
    """Return True if a graphical display server is available for desktop Qt/Napari windows."""
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _is_deeplabcut_importable() -> bool:
    """Return True if ``deeplabcut`` can be imported in the active Python process."""
    try:
        __import__("deeplabcut")
        return True
    except ImportError:
        return False


def _has_valid_dlc_env(registry_path: Optional[Path] = None) -> bool:
    """Return True if ``~/.behavior_pipeline_envs.json`` registers a valid DEEPLABCUT binary."""
    reg_path = (
        Path(registry_path)
        if registry_path is not None
        else (Path.home() / ".behavior_pipeline_envs.json")
    )
    if not reg_path.is_file():
        return False
    try:
        registry = json.loads(reg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(registry, dict):
        return False
    entry = registry.get("DEEPLABCUT")
    if not isinstance(entry, dict):
        return False
    python_bin = entry.get("path")
    if not python_bin or not isinstance(python_bin, str):
        return False
    bin_path = Path(python_bin)
    if not bin_path.is_file():
        return False
    try:
        if bin_path.resolve() == Path(sys.executable).resolve():
            return False
    except OSError:
        return False
    return True


def _should_use_native_extractor(
    cfg: Optional[dict],
    ann_cfg: Optional[dict] = None,
) -> bool:
    """Determine whether frame extraction should execute via ``native_extractor``."""
    backend = str(
        (ann_cfg or {}).get("backend")
        or ((cfg or {}).get("annotation") or {}).get("backend")
        or ""
    ).strip().lower()
    if backend == "native":
        return True
    if _require_env is not _DEFAULT_REQUIRE_ENV:
        return False
    if not _is_deeplabcut_importable() and not _has_valid_dlc_env():
        return True
    return False


def run_dlc_setup(cfg, paths, ref_cam, projects_root, analysis_root, ann_cfg, frame_selection, add_frames, force=False):
    if _should_use_native_extractor(cfg, ann_cfg):
        from behavior_pipeline.pipeline import native_extractor as _native

        merged_cfg = dict(cfg or {})
        merged_cfg["reference_camera"] = ref_cam
        merged_ann = dict(merged_cfg.get("annotation") or {})
        if ann_cfg:
            merged_ann.update(ann_cfg)
        merged_cfg["annotation"] = merged_ann

        logger.info("[dlc-setup] Executing native DeepLabCut-free reference frame extraction.")
        summary = _native.scaffold_and_extract_reference(
            analysis_root=analysis_root,
            projects_root=projects_root,
            cfg=merged_cfg,
            frame_selection=frame_selection,
            num_frames=merged_ann.get("num_frames"),
            add_frames=add_frames,
            force=force,
        )
        bodyparts = _require_configured_bodyparts(merged_cfg)
        n_videos = summary["trials_processed"]
        frames_per_video = summary["frames_per_video"]
        run_summary.add_custom_metric("Camera", ref_cam)
        run_summary.add_custom_metric(
            "Bodyparts configured",
            f"{len(bodyparts)}  ({', '.join(bodyparts)})",
        )
        run_summary.add_custom_metric("Trials Used", str(n_videos))
        run_summary.add_custom_metric(
            "Frames Target",
            f"{frames_per_video * n_videos} ({frames_per_video} per video)",
        )
        run_summary.add_custom_metric("Backend", "native")
        return True

    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, get_trial_dirs

    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
    if not trial_dirs:
        raise FileNotFoundError(
            f"[dlc-setup] No trials found under analysis_root: {analysis_root}. "
            "Run ingest first, or verify paths.analysis_root / paths.active_analysis_root "
            "in config.yml points to the correct directory."
        )
        
    bodyparts = _require_configured_bodyparts(cfg)
    
    dlc_source_videos = projects_root / "dlc_source_videos"
    dlc_source_videos.mkdir(parents=True, exist_ok=True)
    all_trial_dirs = get_trial_dirs(analysis_root)
    trial_labels = _disambiguated_trial_labels(all_trial_dirs or trial_dirs, analysis_root)
    
    videos = []
    video_stem_to_tdir: Dict[str, Path] = {}
    for tdir in trial_dirs:
        vpath, _ = resolve_camera_video_path(tdir, ref_cam, cfg)
        if vpath is not None and vpath.exists():
            tlabel = trial_labels.get(tdir) or trial_labels.get(tdir.resolve()) or tdir.name
            unique_name = f"{tlabel}_{ref_cam}.mp4"
            symlink_path = dlc_source_videos / unique_name
            if symlink_path.exists() or symlink_path.is_symlink():
                symlink_path.unlink()
            source = vpath.resolve()
            try:
                symlink_path.symlink_to(source)
            except OSError:
                if os.name != "nt":
                    raise
                # Preserve the trial-specific filename when Windows disallows symlinks.
                try:
                    symlink_path.hardlink_to(source)
                except OSError:
                    shutil.copy2(source, symlink_path)
            videos.append(str(symlink_path))
            video_stem_to_tdir[symlink_path.stem] = tdir
            
    if not videos:
        raise FileNotFoundError(f"No videos found for camera {ref_cam} across {len(trial_dirs)} trials.")

    _clean_broken_project_dirs(projects_root, ref_cam)

    num_frames = ann_cfg.get("num_frames", 250)
    n_videos = len(videos)
    frames_per_video = num_frames // n_videos
    remainder = num_frames % n_videos

    if frames_per_video < 1:
        frames_per_video = 1

    selection = _normalize_frame_selection(frame_selection)
    if frames_per_video < 2 and selection == "kmeans":
        raise ValueError(
            f"[dlc-setup] K-Means clustering requires at least 2 frames per video."
        )

    if frames_per_video == 1:
        logger.warning("[dlc-setup] Forcing 1 frame per video because requested frames is less than number of trials.")
    elif remainder != 0:
        actual_total = frames_per_video * n_videos
        logger.warning(
            "[dlc-setup] %d frames across %d trials does not divide evenly; "
            "adjusted to %d frames total (%d per trial).",
            num_frames, n_videos, actual_total, frames_per_video,
        )
    else:
        logger.info("[dlc-setup] Extracting %d frames per video across %d trials.", frames_per_video, n_videos)

    run_summary.add_custom_metric("Camera", ref_cam)
    run_summary.add_custom_metric(
        "Bodyparts configured",
        f"{len(bodyparts)}  ({', '.join(bodyparts)})",
    )
    run_summary.add_custom_metric("Trials Used", str(n_videos))
    run_summary.add_custom_metric("Frames Target", f"{frames_per_video * n_videos} ({frames_per_video} per video)")

    existing = _find_camera_dlc_config(projects_root, ref_cam)
    if existing:
        with open(existing, "r", encoding="utf-8") as fh:
            existing_cfg = yaml.safe_load(fh) or {}
        _validate_dlc_bodyparts(existing_cfg, bodyparts, existing)
        existing_cfg = ensure_canonical_dlc_config(
            existing_cfg,
            task=f"{ref_cam}_DLC",
            scorer=str(existing_cfg.get("scorer") or ann_cfg.get("scorer", "scorer")),
            project_dir=Path(existing).parent,
            bodyparts=bodyparts,
            skeleton=[[bodyparts[i], bodyparts[i + 1]] for i in range(len(bodyparts) - 1)] if len(bodyparts) >= 2 else [],
            numframes2pick=frames_per_video,
        )
        with open(existing, "w", encoding="utf-8") as fh:
            yaml.dump(existing_cfg, fh, default_flow_style=False, sort_keys=False)

        _patch_dlc_video_sets(Path(existing), videos)
        expected_dirs = _dlc_expected_frame_dirs(Path(existing), videos)
        frames_to_pick = add_frames if add_frames > 0 else frames_per_video
        missing_trial_frames = [
            d for d in expected_dirs
            if force or add_frames > 0 or not any(d.glob("img*.png"))
        ]
        if missing_trial_frames:
            action = "Force-refreshing" if force and add_frames <= 0 else "Adding" if add_frames > 0 else "Extracting"
            logger.info("%s %d frame(s) per trial in existing DLC project: %s", action, frames_to_pick, existing)
            run_summary.add_custom_metric("Action", f"{'Added' if add_frames > 0 else 'Extracted'} {frames_to_pick} frames per trial")
            run_summary.add_custom_metric("Project", str(existing.parent.name))
            _require_env("deeplabcut", "dlc-setup", "DEEPLABCUT")
            import deeplabcut
            _extract_dlc_frames_by_video(
                deeplabcut_module=deeplabcut,
                config_path=Path(existing),
                videos=videos,
                num_frames=frames_to_pick,
                frame_selection=frame_selection,
            )
            for exp_dir in expected_dirs:
                if exp_dir.is_dir() and exp_dir.name in video_stem_to_tdir:
                    _write_trial_record(exp_dir, video_stem_to_tdir[exp_dir.name], analysis_root, ref_cam)
        else:
            for exp_dir in expected_dirs:
                if exp_dir.is_dir() and exp_dir.name in video_stem_to_tdir:
                    _write_trial_record(exp_dir, video_stem_to_tdir[exp_dir.name], analysis_root, ref_cam)
            logger.info("DLC project already has trial-scoped frames: %s", existing)
            run_summary.add_custom_metric("Status", "Project already had trial-scoped frames")
        return True

    _require_env("deeplabcut", "dlc-setup", "DEEPLABCUT")
    import deeplabcut

    scorer = ann_cfg.get("scorer", "scorer")
    import pathlib
    original_realpath = os.path.realpath
    original_posix_resolve = pathlib.PosixPath.resolve
    original_windows_resolve = pathlib.WindowsPath.resolve
    
    os.path.realpath = os.path.abspath
    pathlib.PosixPath.resolve = pathlib.PosixPath.absolute
    pathlib.WindowsPath.resolve = pathlib.WindowsPath.absolute
    
    try:
        config_path = deeplabcut.create_new_project(
            project=f"{ref_cam}_DLC",
            experimenter=scorer,
            videos=videos,
            working_directory=str(projects_root),
            copy_videos=False,
        )
    finally:
        os.path.realpath = original_realpath
        pathlib.PosixPath.resolve = original_posix_resolve
        pathlib.WindowsPath.resolve = original_windows_resolve
    
    _patch_dlc_video_sets(Path(config_path), videos)
    with open(config_path, "r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}
    dlc_cfg.update({
        "bodyparts":      bodyparts,
        "skeleton":       [[bodyparts[i], bodyparts[i + 1]] for i in range(len(bodyparts) - 1)] if len(bodyparts) >= 2 else [],
        "numframes2pick": frames_per_video,
        "dotsize":        8,
        "Task":           f"{ref_cam}_DLC",
    })
    with open(config_path, "w", encoding="utf-8") as fh:
        yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
    _extract_dlc_frames_by_video(
        deeplabcut_module=deeplabcut,
        config_path=Path(config_path),
        videos=videos,
        num_frames=frames_per_video,
        frame_selection=frame_selection,
    )
    for exp_dir in _dlc_expected_frame_dirs(Path(config_path), videos):
        if exp_dir.is_dir() and exp_dir.name in video_stem_to_tdir:
            _write_trial_record(exp_dir, video_stem_to_tdir[exp_dir.name], analysis_root, ref_cam)
    return True

def _count_labeled_frames(csv_path: Path) -> int:
    """Return number of frames with at least one finite coordinate in a DLC CollectedData CSV."""
    try:
        _, _, rows_by_frame = _parse_existing_csv(csv_path)
        return _count_labeled_frames_in_map(rows_by_frame)
    except Exception:
        return 0


def _align_collected_data_schema(active_folder: Path, dlc_cfg: dict) -> None:
    """Align existing CollectedData CSV/H5 columns with *dlc_cfg* bodyparts and scorer."""
    import numpy as np
    import pandas as pd

    expected_bps = [str(bp) for bp in (dlc_cfg.get("bodyparts") or []) if str(bp).strip()]
    expected_scorer = str(dlc_cfg.get("scorer") or "scorer")
    if not expected_bps:
        return

    csv_candidates = sync_collected_data_pair(active_folder)
    if not csv_candidates:
        return

    preferred_csv = active_folder / f"CollectedData_{expected_scorer}.csv"
    src_csv = preferred_csv if preferred_csv in csv_candidates else csv_candidates[0]
    try:
        csv_scorer, csv_bodyparts, rows_by_frame = _parse_existing_csv(src_csv)
    except Exception:
        return
    if not rows_by_frame:
        return

    merged_bps = list(expected_bps)
    for bp in csv_bodyparts:
        if bp not in merged_bps:
            merged_bps.append(bp)

    if csv_scorer == expected_scorer and csv_bodyparts == merged_bps and src_csv == preferred_csv:
        return

    ordered_frames = sorted(rows_by_frame.keys())
    columns = pd.MultiIndex.from_tuples(
        [(expected_scorer, bp, coord) for bp in merged_bps for coord in ("x", "y")],
        names=["scorer", "bodyparts", "coords"],
    )
    index = pd.MultiIndex.from_tuples(
        [("labeled-data", active_folder.name, fn) for fn in ordered_frames],
        names=[None, None, None],
    )
    matrix = np.full((len(ordered_frames), len(merged_bps) * 2), np.nan, dtype=np.float64)
    for r_idx, fn in enumerate(ordered_frames):
        f_map = rows_by_frame[fn]
        for b_idx, bp in enumerate(merged_bps):
            xv, yv = f_map.get(bp, (np.nan, np.nan))
            matrix[r_idx, 2 * b_idx] = xv
            matrix[r_idx, 2 * b_idx + 1] = yv

    out_df = pd.DataFrame(matrix, index=index, columns=columns)
    _write_csv_atomic(out_df, preferred_csv)
    _write_hdf_atomic(out_df, preferred_csv.with_suffix(".h5"))


def run_dlc_label(step, cameras, ref_cam, projects_root, cfg):
    if step == "dlc-label":
        cam = ref_cam
        prefix = cam
    else:
        # Dynamically reverse lookup camera from step name
        dynamic_cam_map = {
            alias: c
            for c in cameras
            if c != ref_cam
            for alias in camera_label_step_names(c)
        }
        cam = dynamic_cam_map[step]
        prefix = cam
        
    dlc_cfg_path = _find_camera_dlc_config(projects_root, cam)
    if dlc_cfg_path is None:
        raise FileNotFoundError(
            f"DLC project for {cam} not found under {projects_root}. "
            "Run dlc-setup / build-secondary first."
        )
    with open(dlc_cfg_path, "r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}
    if not dlc_cfg.get("bodyparts"):
        raise ValueError(
            f"DLC project for {cam} has no bodyparts: {dlc_cfg_path}. "
            "This project was likely created from an old config lookup. "
            "Delete/recreate the DLC project by rerunning dlc-setup after "
            "fixing config.yml bodyparts."
        )
    expected_bodyparts = _configured_bodyparts(cfg)
    if expected_bodyparts:
        _validate_dlc_bodyparts(dlc_cfg, expected_bodyparts, dlc_cfg_path)

    # Backfill canonical DLC/napari-deeplabcut keys (pcutoff, colormap, alphavalue, etc.)
    # so natively scaffolded or older project configs work seamlessly in Napari.
    fallback_scorer = str(((cfg or {}).get("annotation") or {}).get("scorer") or (cfg or {}).get("scorer") or "scorer")
    dlc_cfg = ensure_canonical_dlc_config(
        dlc_cfg,
        task=str(dlc_cfg.get("Task") or f"{cam}_DLC"),
        scorer=str(dlc_cfg.get("scorer") or fallback_scorer),
        project_dir=Path(dlc_cfg_path).parent,
        bodyparts=list(dlc_cfg.get("bodyparts") or []),
    )
    with open(dlc_cfg_path, "w", encoding="utf-8") as fh:
        yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)

    if getattr(orchestrator.subprocess.run, "__module__", "") == "subprocess" and not _has_gui_display():
        logger.error(
            "[%s] No graphical display detected ($DISPLAY and $WAYLAND_DISPLAY are unset). "
            "Desktop Napari cannot open on a headless or SSH-only terminal. "
            "Launch the browser labeling studio instead:\n"
            "  behavior-pipeline ui --host 127.0.0.1 --port 8765\n"
            "and open Step 3 (Label) in your web browser.",
            step,
        )
        return False

    logger.info("Opening DLC labeling GUI for %s. Save and CLOSE when done.", cam)
    _require_env("deeplabcut", step, "DEEPLABCUT")

    import copy
    import textwrap
    
    labeled_data_root = Path(dlc_cfg_path).parent / "labeled-data"
    if not labeled_data_root.exists():
        logger.warning("No labeled-data folder found.")
        return True

    png_frames = list(labeled_data_root.rglob("*.png"))
    if not png_frames:
        logger.warning("No extracted PNG frames found. Cannot launch labeling GUI.")
        return True

    original_video_sets = copy.deepcopy(dlc_cfg.get("video_sets", {}))
    
    if not original_video_sets:
        logger.warning("No video_sets found in DLC config. Cannot launch labeling GUI.")
        return True

    # Map labeled-data folder names back to their original video paths in the config.
    # Key by stem to match folder names, but prefer the longest (most specific) path
    # if two videos happen to share the same stem.
    videos = list(original_video_sets.keys())
    folder_to_vid: dict = {}
    for vid in videos:
        stem = Path(vid).stem
        if stem in folder_to_vid:
            logger.warning(
                "Two configured videos share the same stem '%s': %s vs %s. "
                "The second will overwrite the first in the GUI loop.",
                stem, folder_to_vid[stem], vid,
            )
        folder_to_vid[stem] = vid

    # Include orphan labeled-data folders — ones with actual label CSVs but
    # absent from video_sets.  This happens when dlc-setup is re-run with a
    # narrower labeling_trials filter: video_sets is overwritten to the new
    # subset but previously-labeled frames remain on disk.  We only rescue
    # folders that have a CollectedData CSV (real labels), not raw extraction
    # artifacts like stale camera-name folders (labeled-data/SideCam/).
    dlc_source_videos = Path(dlc_cfg_path).parent.parent / "dlc_source_videos"
    default_meta = next(iter(original_video_sets.values()), {"crop": "0, 1, 0, 1"})
    orphan_count = 0
    for frame_dir in labeled_data_root.iterdir():
        if not frame_dir.is_dir() or frame_dir.name.startswith(".hidden_"):
            continue
        sync_collected_data_pair(frame_dir)
        if frame_dir.name in folder_to_vid:
            continue
        is_unlabeled_outlier = (
            frame_dir.name.lower().startswith("outliers")
            and any(frame_dir.glob("img*.png"))
        )
        has_saved_labels = (
            any(frame_dir.glob("CollectedData_*.csv"))
            or any(frame_dir.glob("CollectedData_*.h5"))
        )
        if not has_saved_labels and not is_unlabeled_outlier:
            continue  # no labels saved here and not an active-learning outlier batch — skip stale folder
        placeholder = str(dlc_source_videos / f"{frame_dir.name}.mp4")
        folder_to_vid[frame_dir.name] = placeholder
        original_video_sets[placeholder] = dict(default_meta)
        orphan_count += 1

    if orphan_count:
        logger.warning(
            "[dlc-label] %d labeled-data folder(s) with saved labels not in video_sets — "
            "adding as placeholders so all frames are accessible. "
            "Run dlc-setup to rebuild video_sets from the current trial list.",
            orphan_count,
        )

    all_folders = [
        labeled_data_root / folder_name
        for folder_name in folder_to_vid
        if (labeled_data_root / folder_name).is_dir()
    ]
    if not all_folders:
        logger.warning("No configured trial directories found inside labeled-data.")
        return True

    logger.info("Starting Multi-Session Sandbox loop for %d trials...", len(all_folders))

    total_folders = len(all_folders)
    completed_count = 0
    total_frames_added = 0   # frames added across all trials in THIS session
    failed_count = 0
    total_frames_labeled = 0

    try:
        for active_folder in sorted(all_folders):
            vid_path = folder_to_vid.get(active_folder.name)
            if not vid_path:
                logger.warning("Could not find config video for folder %s", active_folder.name)
                continue

            logger.info("Opening labeling GUI for isolated trial folder: %s", active_folder.name)

            # Rewrite config to ONLY contain this video
            dlc_cfg["video_sets"] = {vid_path: original_video_sets[vid_path]}
            with open(dlc_cfg_path, "w", encoding="utf-8") as fh:
                yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)

            # Synchronize Web UI CSV <-> Napari H5 and align schema before opening Napari
            _align_collected_data_schema(active_folder, dlc_cfg)
            has_existing_h5 = any(active_folder.glob("CollectedData_*.h5"))

            if has_existing_h5:
                script = textwrap.dedent(f"""\
                    from deeplabcut.gui.widgets import launch_napari
                    import napari

                    launch_napari(files=[{str(active_folder)!r}])
                    napari.run()
                """)
            else:
                script = textwrap.dedent(f"""\
                    import deeplabcut
                    import napari

                    cfg_path = r"{dlc_cfg_path}"
                    deeplabcut.label_frames(cfg_path, image_folder={active_folder.name!r})
                    napari.run()
                """)

            gui_env = os.environ.copy()
            gui_env.setdefault("QT_OPENGL", "software")
            gui_env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
            gui_env.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")
            gui_env["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "behavior_pipeline_matplotlib")
            Path(gui_env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

            # Record CollectedData mtime and frame count before opening GUI.
            csv_before = sorted(active_folder.glob("CollectedData_*.csv"))
            mtime_before = csv_before[0].stat().st_mtime if csv_before else None
            count_before = _count_labeled_frames(csv_before[0]) if csv_before else 0

            t_launch = time.monotonic()
            try:
                orchestrator.subprocess.run([sys.executable, "-c", script], check=True, env=gui_env)
                completed_count += 1
            except subprocess.CalledProcessError as e:
                elapsed_s = time.monotonic() - t_launch
                failed_count += 1
                if completed_count == 0 and elapsed_s < 12.0:
                    logger.error(
                        "Napari GUI crashed immediately on startup (exit code %d, %.1fs) for folder %s — "
                        "aborting remaining trials. You can also label in your browser via "
                        "'behavior-pipeline ui' (Step 3: Label).",
                        e.returncode, elapsed_s, active_folder.name,
                    )
                    break
                logger.error(
                    "Napari GUI exited with error code %d for folder %s — continuing with remaining trials.",
                    e.returncode, active_folder.name,
                )
                continue

            # Synchronize Napari H5 -> CSV after GUI closes
            sync_collected_data_pair(active_folder)

            # Warn if no CollectedData CSV was created or modified — labels not saved.
            csv_after = sorted(active_folder.glob("CollectedData_*.csv"))
            if not csv_after:
                logger.warning(
                    "[dlc-label] No CollectedData CSV found in '%s' after labeling — "
                    "did you forget to save before closing the GUI?",
                    active_folder.name,
                )
            elif mtime_before is not None and csv_after[0].stat().st_mtime == mtime_before:
                logger.warning(
                    "[dlc-label] CollectedData CSV in '%s' was not modified — "
                    "labels may not have been saved. Re-run dlc-label to add labels.",
                    active_folder.name,
                )
            count_after = _count_labeled_frames(csv_after[0]) if csv_after else 0
            delta = count_after - count_before
            total_frames_labeled += count_after
            total_frames_added += max(0, delta)
            logger.info(
                "[dlc-label] (%d/%d) %s — %d frame(s) total in CSV, %d added this session",
                completed_count, total_folders, active_folder.name, count_after, delta,
            )
    except KeyboardInterrupt:
        logger.warning("Labeling aborted by user (Ctrl+C).")
    finally:
        # Restore master config
        dlc_cfg["video_sets"] = original_video_sets
        with open(dlc_cfg_path, "w", encoding="utf-8") as fh:
            yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
        if completed_count > 0 or failed_count > 0:
            logger.info("Restored master config.")

    if failed_count > 0 and completed_count == 0:
        logger.error(
            "%d GUI session(s) failed to launch or exited with errors (out of %d queued). "
            "No labeling was completed — check napari/DLC installation.",
            failed_count,
            total_folders,
        )
        return False
    if failed_count > 0:
        logger.warning(
            "%d/%d GUI session(s) exited with errors. "
            "Check labels for affected trials before proceeding.",
            failed_count, total_folders,
        )
    run_summary.add_custom_metric("Camera", cam)
    run_summary.add_custom_metric("Trials labeled", f"{completed_count} / {total_folders}")
    run_summary.add_custom_metric("Frames in CSV (total)", str(total_frames_labeled))
    run_summary.add_custom_metric("Frames added (session)", str(total_frames_added))
    if failed_count:
        run_summary.add_custom_metric("GUI failures", str(failed_count))
    return True


def run_build_secondary(analysis_root, projects_root, paths, ref_cam, cfg=None, force=False):
    if _should_use_native_extractor(cfg):
        from behavior_pipeline.pipeline import native_extractor as _native
        from behavior_pipeline.utils.path_utils import robust_resolve

        merged_cfg = dict(cfg or {})
        if not merged_cfg.get("cameras"):
            raw_cfg_path = (
                (paths or {}).get("config_path")
                or merged_cfg.get("paths", {}).get("config_path")
                or (Path(analysis_root) / "config.yml")
            )
            cfg_file_path = (
                robust_resolve(str(raw_cfg_path))
                if not isinstance(raw_cfg_path, Path)
                else raw_cfg_path
            )
            if cfg_file_path.is_file():
                with cfg_file_path.open("r", encoding="utf-8") as fh:
                    file_cfg = yaml.safe_load(fh) or {}
                for key, val in file_cfg.items():
                    merged_cfg.setdefault(key, val)
        merged_cfg["reference_camera"] = ref_cam

        logger.info("[build-secondary] Executing native DeepLabCut-free secondary frame extraction.")
        _native.scaffold_and_extract_secondary(
            analysis_root=analysis_root,
            projects_root=projects_root,
            cfg=merged_cfg,
            force=force,
        )
        cameras = list(merged_cfg.get("cameras", []))
        secondary_cameras = [c for c in cameras if c != ref_cam]
        built = [c for c in secondary_cameras if _find_camera_dlc_config(projects_root, c) is not None]
        run_summary.add_custom_metric(
            "Secondary cameras built",
            f"{len(built)}  ({', '.join(built)})" if built else "0",
        )
        run_summary.add_custom_metric("Backend", "native")
        return True

    _require_env("deeplabcut", "build-secondary", "DEEPLABCUT")
    from behavior_pipeline.pipeline import dlc_builder as _dlc
    _dlc.auto_build_dlc(
        analysis_root = analysis_root,
        projects_root = projects_root,
        config_path   = paths.get("config_path") or (cfg or {}).get("paths", {}).get("config_path") or analysis_root / "config.yml",
        ref_camera    = ref_cam,
        force         = force,
        cfg           = cfg,
    )
    cameras = list((cfg or {}).get("cameras", []))
    secondary_cameras = [c for c in cameras if c != ref_cam]
    built = [c for c in secondary_cameras if any(projects_root.glob(f"{c}*/config.yaml"))]
    run_summary.add_custom_metric(
        "Secondary cameras built",
        f"{len(built)}  ({', '.join(built)})" if built else "0",
    )
    return True



def _configured_bodyparts(cfg: dict) -> list:
    """Return canonical bodyparts from config, with legacy annotation fallback."""
    bodyparts = cfg.get("bodyparts")
    if bodyparts is None:
        bodyparts = cfg.get("annotation", {}).get("bodyparts", [])
    return list(bodyparts or [])

def _require_configured_bodyparts(cfg: dict) -> list:
    bodyparts = _configured_bodyparts(cfg)
    if not bodyparts:
        raise ValueError(
            "No bodyparts configured. Add the canonical top-level 'bodyparts' "
            "list to config.yml before running dlc-setup."
        )
    return bodyparts

def _validate_dlc_bodyparts(dlc_cfg: dict, expected: list, config_path: Path) -> None:
    """
    Synchronizes the DeepLabCut project's bodyparts with the global config.yml.
    
    If the bodyparts in the DLC project differ from the canonical config, it
    updates the DLC config.yaml directly to ensure they stay in sync, preventing
    downstream data shape errors.
    """
    import yaml
    actual = list(dlc_cfg.get("bodyparts") or [])
    if actual != expected:
        missing = [bp for bp in expected if bp not in actual]
        extra = [bp for bp in actual if bp not in expected]
        logger.info(
            "Syncing DLC bodyparts to match config.yml in %s. "
            "Added: %s, Removed: %s", config_path.name, missing or "none", extra or "none"
        )
        dlc_cfg["bodyparts"] = expected
        with open(config_path, "w", encoding="utf-8") as fh:
            yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)

def _normalize_frame_selection(frame_selection: Optional[str]) -> str:
    selection = (frame_selection or "uniform").strip().lower().replace("-", "_")
    aliases = {
        "uniform": "uniform",
        "kmean": "kmeans",
        "kmeans": "kmeans",
        "mixed": "mixed",
    }
    if selection not in aliases:
        raise ValueError(
            "Invalid frame selection mode "
            f"'{frame_selection}'. Use one of: uniform, kmean, mixed."
        )
    return aliases[selection]

def _set_dlc_numframes(config_path: Path, num_frames: int) -> None:
    with config_path.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}
    dlc_cfg["numframes2pick"] = int(num_frames)
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)

def _dlc_frame_files(config_path: Path) -> List[Path]:
    labeled_root = config_path.parent / "labeled-data"
    if not labeled_root.exists():
        return []
    with config_path.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}
    video_sets = dlc_cfg.get("video_sets", {}) or {}
    if video_sets:
        folder_names = {Path(video).stem for video in video_sets}
        return sorted(
            path
            for folder_name in folder_names
            for path in (labeled_root / folder_name).glob("img*.png")
            if path.is_file()
        )
    return sorted(path for path in labeled_root.glob("*/img*.png") if path.is_file())

def _extract_dlc_frames(
    deeplabcut_module: object,
    config_path: Path,
    num_frames: int,
    frame_selection: Optional[str] = None,
) -> None:
    """Extract reference DLC frames using uniform, kmeans, or a 50/50 mix."""
    selection = _normalize_frame_selection(frame_selection)
    config_path = Path(config_path)

    def _extract(count: int, algo: str) -> None:
        if count <= 0:
            return
        _set_dlc_numframes(config_path, count)
        import pathlib
        original_realpath = os.path.realpath
        original_posix_resolve = pathlib.PosixPath.resolve
        original_windows_resolve = pathlib.WindowsPath.resolve

        os.path.realpath = os.path.abspath
        pathlib.PosixPath.resolve = pathlib.PosixPath.absolute
        pathlib.WindowsPath.resolve = pathlib.WindowsPath.absolute
        try:
            deeplabcut_module.extract_frames(
                str(config_path),
                mode="automatic",
                algo=algo,
                userfeedback=False,
            )
        finally:
            os.path.realpath = original_realpath
            pathlib.PosixPath.resolve = original_posix_resolve
            pathlib.WindowsPath.resolve = original_windows_resolve

    try:
        if selection in {"uniform", "kmeans"}:
            _extract(num_frames, selection)
            return

        uniform_count = num_frames // 2
        kmeans_count = num_frames - uniform_count

        pre_existing_paths = {path.resolve() for path in _dlc_frame_files(config_path)}

        _extract(uniform_count, "uniform")
        after_uniform_paths = {path.resolve() for path in _dlc_frame_files(config_path)}
        uniform_new_paths = after_uniform_paths - pre_existing_paths

        _extract(kmeans_count, "kmeans")

        kept_paths = set(pre_existing_paths) | set(uniform_new_paths)
        target_total = len(pre_existing_paths) + num_frames
        for frame_path in _dlc_frame_files(config_path):
            if len(kept_paths) >= target_total:
                break
            kept_paths.add(frame_path.resolve())

        for frame_path in _dlc_frame_files(config_path):
            if frame_path.resolve() not in kept_paths:
                frame_path.unlink()
    finally:
        _set_dlc_numframes(config_path, num_frames)

def run_repath_dlc(projects_root: Path) -> dict:
    """Fix absolute paths in every DLC project after copying to a new machine.

    For each DLC project found under *projects_root* this function:
      1. Sets ``project_path`` to the actual on-disk location.
      2. Rebuilds ``video_sets`` from what exists in ``labeled-data/`` so the
         labeling GUI can find the extracted frames even without the original
         MP4 files.
      3. If the original MP4 symlinks exist in ``dlc_source_videos/`` and are
         still valid (machine already has the data), those paths are reused
         directly.

    No DLC installation required — this only edits YAML files.
    """
    stats = {"projects_fixed": 0, "projects_skipped": 0, "errors": []}

    dlc_source_videos = projects_root / "dlc_source_videos"

    for config_path in sorted(projects_root.rglob("config.yaml")):
        # Skip LP / multiview configs — they don't have a DLC-style project_path
        try:
            with config_path.open("r", encoding="utf-8") as fh:
                dlc_cfg = yaml.safe_load(fh) or {}
        except Exception as exc:
            stats["errors"].append(f"{config_path}: {exc}")
            continue

        if "project_path" not in dlc_cfg:
            stats["projects_skipped"] += 1
            continue

        project_dir = config_path.parent
        labeled_root = project_dir / "labeled-data"

        # 1. Fix project_path and ensure canonical DLC/Napari config defaults
        dlc_cfg = ensure_canonical_dlc_config(dlc_cfg, project_dir=project_dir)

        # 2. Rebuild video_sets from labeled-data/ subfolders
        frame_dirs = [d for d in labeled_root.iterdir() if d.is_dir()] if labeled_root.exists() else []
        if not frame_dirs:
            logger.warning("[repath-dlc] %s has no labeled-data subfolders — skipping video_sets rebuild.", project_dir.name)
            stats["projects_skipped"] += 1
        else:
            default_meta = {"crop": "0, 1, 0, 1"}
            old_meta = next(iter((dlc_cfg.get("video_sets") or {}).values()), None)
            if isinstance(old_meta, dict):
                default_meta = old_meta

            new_video_sets = {}
            for frame_dir in sorted(frame_dirs):
                stem = frame_dir.name
                # Prefer an existing (valid) symlink in dlc_source_videos/
                candidate_mp4 = dlc_source_videos / f"{stem}.mp4"
                new_video_sets[str(candidate_mp4)] = dict(default_meta)

            dlc_cfg["video_sets"] = new_video_sets
            logger.info(
                "[repath-dlc] %s → project_path fixed, %d video_sets rebuilt.",
                project_dir.name, len(new_video_sets),
            )
            stats["projects_fixed"] += 1

        try:
            with config_path.open("w", encoding="utf-8") as fh:
                yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)
        except Exception as exc:
            stats["errors"].append(f"{config_path}: write failed: {exc}")

    return stats


def _patch_dlc_video_sets(config_path: Path, videos: List[str]) -> None:
    """Force DLC video_sets to use pipeline-unique symlink paths."""
    with config_path.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}

    old_video_sets = dlc_cfg.get("video_sets", {}) or {}
    default_meta = {"crop": "0, 1, 0, 1"}
    if old_video_sets:
        first_meta = next(iter(old_video_sets.values()))
        if isinstance(first_meta, dict):
            default_meta = first_meta

    dlc_cfg["video_sets"] = {
        str(Path(video)): dict(default_meta) for video in videos
    }
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(dlc_cfg, fh, default_flow_style=False, sort_keys=False)

def _dlc_expected_frame_dirs(config_path: Path, videos: List[str]) -> List[Path]:
    labeled_root = config_path.parent / "labeled-data"
    return [labeled_root / Path(video).stem for video in videos]

def _extract_dlc_frames_by_video(
    deeplabcut_module: object,
    config_path: Path,
    videos: List[str],
    num_frames: int,
    frame_selection: Optional[str] = None,
) -> None:
    """Extract reference frames independently for each trial video."""
    with config_path.open("r", encoding="utf-8") as fh:
        full_cfg = yaml.safe_load(fh) or {}

    full_video_sets = full_cfg.get("video_sets", {}) or {}
    try:
        for video in videos:
            video = str(Path(video))
            if video not in full_video_sets:
                raise KeyError(f"Video missing from DLC config video_sets: {video}")

            logger.info(
                "[dlc-setup] Extracting %d frame(s) for trial video %s.",
                num_frames,
                Path(video).stem,
            )
            trial_cfg = dict(full_cfg)
            trial_cfg["video_sets"] = {video: full_video_sets[video]}
            with config_path.open("w", encoding="utf-8") as fh:
                yaml.dump(trial_cfg, fh, default_flow_style=False, sort_keys=False)
            _extract_dlc_frames(
                deeplabcut_module=deeplabcut_module,
                config_path=config_path,
                num_frames=num_frames,
                frame_selection=frame_selection,
            )
    finally:
        full_cfg["video_sets"] = full_video_sets
        with config_path.open("w", encoding="utf-8") as fh:
            yaml.dump(full_cfg, fh, default_flow_style=False, sort_keys=False)
