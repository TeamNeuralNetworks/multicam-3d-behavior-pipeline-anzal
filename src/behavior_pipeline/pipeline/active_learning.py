"""
behavior_pipeline.pipeline.active_learning
==========================================

Implements the multi-stage heuristic engine for extracting diverse failure frames.

The `extract_diverse_outliers` command performs three automated checks:
1. Low Confidence: Flags frames where the model likelihood drops below `--threshold`
2. Kinematic Jumps: Flags high-confidence frames where body parts travel > `--jump-threshold` pixels in a single frame.
3. K-Means Diversity: Passes all flagged frames into a coordinate-space clustering algorithm to extract a maximum of `--max-frames` distinct poses for DeepLabCut relabeling.

This allows robust Transfer Learning workflows without manually scrolling through thousands of predictions.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime

import pandas as pd
import numpy as np
import cv2

logger = logging.getLogger(__name__)

def _prediction_csv_for_camera(trial_dir: Path, pred_dir_name: str, cam: str) -> Path | None:
    pred_dir = trial_dir / "predictions" / pred_dir_name
    top_level = pred_dir / f"{cam}.csv"
    if top_level.exists():
        return top_level

    model_csvs = sorted(
        slot_dir / f"{cam}.csv"
        for slot_dir in pred_dir.glob("model_*")
        if slot_dir.is_dir() and (slot_dir / f"{cam}.csv").exists()
    )
    if model_csvs:
        return model_csvs[0]

    legacy_csv = trial_dir / f"{cam}.csv"
    return legacy_csv if legacy_csv.exists() else None

def _frame_index_to_int(value) -> int | None:
    import re
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = str(value)
    match = re.search(r"img(\d+)", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    try:
        return int(float(text))
    except ValueError:
        return None

def extract_diverse_outliers(
    analysis_root: Path,
    cameras: List[str],
    paths: Dict[str, Path],
    cfg: Dict[str, Any],
) -> bool:
    """
    Extract frames with low likelihood from all cameras and save them to DLC labeled-data folders.
    Uses K-Means clustering to select diverse postures if the number of bad frames exceeds max_frames.
    """
    threshold = cfg.get("outlier_threshold", 0.6)
    max_frames = cfg.get("outlier_max_frames", 50)
    jump_threshold = cfg.get("outlier_jump_threshold", 50.0)
    
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
    trial_dirs = get_configured_trial_dirs(analysis_root, cfg)
    
    from behavior_pipeline.core.utils import _prediction_dir_name_from_cfg, _relative_path_slug
    from behavior_pipeline.core.virtual_cameras import resolve_camera_video

    pred_dir_name = _prediction_dir_name_from_cfg(cfg)
    total_extracted = 0

    for trial_dir in sorted(trial_dirs):
        logger.info("Extracting outliers from %s", trial_dir)
        bad_frames = set()
        
        # Find low likelihood frames and high-confidence kinematic jumps
        for cam in cameras:
            csv_path = _prediction_csv_for_camera(trial_dir, pred_dir_name, cam)
            if csv_path is None:
                continue
            try:
                df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
            except pd.errors.EmptyDataError:
                logger.warning("  Skipping empty CSV: %s", csv_path)
                continue
            if "likelihood" not in df.columns.get_level_values(2):
                continue
                
            likelihoods = df.xs("likelihood", level=2, axis=1)
            X = df.xs("x", level=2, axis=1)
            Y = df.xs("y", level=2, axis=1)
            
            # 1. Low likelihood errors
            low_conf_mask = (likelihoods < threshold).any(axis=1)
            bad_frames.update(df.index[low_conf_mask].tolist())
            
            # 2. High-confidence kinematic jumps
            dx = X.diff()
            dy = Y.diff()
            jumps = np.sqrt(dx**2 + dy**2)
            
            # A jump is an error if it moves too fast but the model is highly confident
            jump_mask = ((jumps > jump_threshold) & (likelihoods >= threshold)).any(axis=1)
            jump_idx = df.index[jump_mask].tolist()
            if jump_idx:
                logger.info("    -> Found %d high-confidence kinematic jumps in %s", len(jump_idx), cam)
            bad_frames.update(jump_idx)
        
        bad_frames = sorted(list(bad_frames))
        if not bad_frames:
            logger.info("  No outliers found (likelihood < %s)", threshold)
            continue
            
        logger.info("  Found %d total bad frames. Sampling %d max.", len(bad_frames), max_frames)
        
        # Diversity sampling using reference camera coordinates
        ref_csv = _prediction_csv_for_camera(
            trial_dir,
            pred_dir_name,
            cfg.get("reference_camera", cameras[0]),
        )
        if ref_csv is not None and ref_csv.exists() and len(bad_frames) > max_frames:
            try:
                df = pd.read_csv(ref_csv, header=[0, 1, 2], index_col=0)
            except pd.errors.EmptyDataError:
                logger.warning("  Reference CSV %s is empty. Falling back to simple truncation.", ref_csv)
                df = pd.DataFrame()
            # Make sure we don't try to access bad_frames that don't exist in the CSV index
            valid_bad_frames = [f for f in bad_frames if f in df.index]
            
            if valid_bad_frames:
                X = df.loc[valid_bad_frames].xs("x", level=2, axis=1).values
                Y = df.loc[valid_bad_frames].xs("y", level=2, axis=1).values
                coords = np.hstack([X, Y])
                coords = np.nan_to_num(coords)
                
                try:
                    from sklearn.cluster import KMeans
                    # n_clusters must be <= n_samples
                    n_clusters = min(max_frames, len(valid_bad_frames))
                    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                    kmeans.fit(coords)
                    selected_frames = []
                    for center in kmeans.cluster_centers_:
                        dists = np.linalg.norm(coords - center, axis=1)
                        idx = np.argmin(dists)
                        selected_frames.append(valid_bad_frames[idx])
                    selected_frames = sorted(list(set(selected_frames)))
                except ImportError:
                    logger.warning("scikit-learn not found. Falling back to uniform temporal sampling.")
                    idx = np.linspace(0, len(valid_bad_frames)-1, max_frames).astype(int)
                    selected_frames = [valid_bad_frames[i] for i in idx]
            else:
                selected_frames = bad_frames[:max_frames]
        else:
            selected_frames = bad_frames[:max_frames]
            
        # Extract these frames from all cameras
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session = f"outliers_{_relative_path_slug(trial_dir, analysis_root)}_{timestamp}"
        for cam in cameras:
            vid_path = resolve_camera_video(trial_dir, cam, cfg)
            if vid_path is None:
                raise RuntimeError(f"No video for {cam} in {trial_dir}.")

            # Locate the actual DLC project directory without camera-prefix collisions.
            from behavior_pipeline.pipeline.native_extractor import _find_camera_dlc_config

            projects_root = paths["projects_root"]
            dlc_cfg_path = _find_camera_dlc_config(projects_root, cam)
            if dlc_cfg_path is None:
                logger.warning(
                    "  No DLC project found for camera '%s' under %s — skipping outlier deposit.",
                    cam, projects_root,
                )
                continue
            out_dir = dlc_cfg_path.parent / "labeled-data" / session
            out_dir.mkdir(parents=True)
            (out_dir / "trial.json").write_text(json.dumps({
                "trial": trial_dir.relative_to(analysis_root).as_posix(),
                "source_trial_dir": str(trial_dir.resolve()),
                "camera": cam,
            }), encoding="utf-8")
            
            cap = cv2.VideoCapture(str(vid_path))
            extracted = 0
            for fidx in selected_frames:
                frame_idx = _frame_index_to_int(fidx)
                if frame_idx is None:
                    logger.warning("  Could not parse frame index from %s; skipping.", fidx)
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret or not cv2.imwrite(str(out_dir / f"img{frame_idx:05d}.png"), frame):
                    cap.release()
                    raise RuntimeError(f"Could not extract frame {frame_idx} from {vid_path}.")
                extracted += 1
            total_extracted += extracted
            cap.release()
            logger.info("  Extracted %d frames for %s into %s", extracted, cam, out_dir.name)
            
    logger.warning("\n==================================================================")
    logger.warning("OUTLIER EXTRACTION COMPLETE!")
    logger.warning("You must now open DeepLabCut GUI and label these new frames.")
    logger.warning("Run: behavior-pipeline step dlc-label (and label-face, etc.)")
    logger.warning("NOTE: Your old labels are perfectly safe! DLC will just add these new folders to the GUI.")
    logger.warning("==================================================================\n")

    from behavior_pipeline.utils.log_utils import run_summary
    run_summary.add_custom_metric("Frames extracted", str(total_extracted))
    run_summary.add_custom_metric("Trials processed", str(len(sorted(trial_dirs))))
    run_summary.add_custom_metric("Cameras", f"{len(cameras)}  ({', '.join(cameras)})")
    return True
