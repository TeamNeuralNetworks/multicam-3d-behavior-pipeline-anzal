import logging
import subprocess
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List

from behavior_pipeline.utils.log_utils import setup_logging

logger = logging.getLogger(__name__)

class ValidationError(Exception):
    """Custom exception for trial validation failures."""
    pass


def get_video_frame_count(video_path: Path) -> int:
    """Use ffprobe to extract the total frame count of a video."""
    cmd = [
        "ffprobe", 
        "-v", "error", 
        "-select_streams", "v:0", 
        "-count_packets", 
        "-show_entries", "stream=nb_read_packets", 
        "-of", "csv=p=0", 
        str(video_path)
    ]
    
    try:
        logger.debug(f"Running ffprobe on {video_path.name}")
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        # Clean up output and convert to int
        output = result.stdout.strip()
        if not output:
            raise ValueError("ffprobe returned empty frame count.")
        return int(output)
    except subprocess.CalledProcessError as e:
        logger.error(f"ffprobe failed for {video_path}: {e.stderr}")
        raise
    except ValueError as e:
        logger.error(f"Could not parse frame count for {video_path}: {e}")
        raise


def get_text_line_count(text_path: Path) -> int:
    """Count non-empty lines in the times.txt file. Assumes no headers."""
    try:
        count = 0
        with text_path.open('r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    count += 1
        return count
    except Exception as e:
        logger.error(f"Failed to read {text_path}: {e}")
        raise


def check_temporal_drift(txt_path: Path) -> bool:
    """
    Parses timestamps inside *-relative times.txt.
    Calculates time difference between consecutive frames.
    If the temporal drift exceeds 2.0 milliseconds at any point, returns False.
    """
    try:
        times = []
        with txt_path.open('r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        times.append(float(parts[1]))
                    except ValueError:
                        continue
        
        if len(times) < 2:
            return True
            
        deltas = [times[i] - times[i-1] for i in range(1, len(times))]
        
        # Calculate median delta
        sorted_deltas = sorted(deltas)
        median_delta = sorted_deltas[len(sorted_deltas) // 2]
        
        for i, delta in enumerate(deltas):
            if abs(delta - median_delta) > 2.0:
                logger.error(f"Temporal drift of {abs(delta - median_delta):.2f}ms detected at frame {i+2} in {txt_path.name}")
                return False
        return True
    except Exception as e:
        logger.error(f"Failed to parse timestamps for drift validation in {txt_path}: {e}")
        return False


def validate_trial_sync(video_path: Path, txt_path: Path) -> bool:
    """
    Fail-Fast Validation: Ensure video frame count matches txt file line count.
    """
    try:
        vid_frames = get_video_frame_count(video_path)
        txt_lines = get_text_line_count(txt_path)
        
        if vid_frames != txt_lines:
            logger.critical(
                f"Validation failed for {video_path.name}: "
                f"Video frames ({vid_frames}) != Text lines ({txt_lines})."
            )
            return False
            
        if not check_temporal_drift(txt_path):
            logger.critical(f"Validation failed for {video_path.name}: Temporal drift exceeded 2.0ms.")
            return False
            
        logger.debug(f"Validation passed for {video_path.name}: {vid_frames} frames.")
        return True
    except Exception as e:
        logger.critical(f"Validation corrupted or failed to execute for {video_path.name}: {e}")
        return False


def discover_and_ingest(dropzone_dir: Path, output_root: Path, template_path: Path):
    """
    Recursively scans the dropzone for videos and text files, groups them by trial,
    validates them, and structures them into YYYY-MM-DD/Exp/Trial using symlinks.
    Also prompts for annotator and triggers dynamic config generation.
    """
    import sys
    from behavior_pipeline.core.config import DynamicConfigManager
    
    logger.info(f"Starting dropzone crawler in: {dropzone_dir}")
    
    # Prompt for annotator
    annotator = "unknown_scorer"
    if sys.stdin.isatty():
        print("\n[Pipeline Setup]")
        annotator_input = input("Enter the annotator's name (e.g., lab member name): ").strip()
        if annotator_input:
            # Normalize string (lowercase, replace spaces with underscores)
            annotator = annotator_input.lower().replace(" ", "_")
    else:
        logger.warning("Non-interactive terminal. Using default annotator 'unknown_scorer'.")
        
    logger.info(f"Using annotator: {annotator}")
    
    # Initialize Config Manager
    config_manager = DynamicConfigManager(template_path)
    if 'annotation' not in config_manager.config:
        config_manager.config['annotation'] = {}
    config_manager.config['annotation']['scorer'] = annotator
    
    # Save the config
    config_out = output_root / "config.yml"
    config_manager.build_config(config_out)
    
    # Regex to identify standard camera names
    camera_pattern = re.compile(r'(FaceCam|FrontCam|SideCam|MirrorSideCam)', re.IGNORECASE)
    
    # 1. Discover all videos
    videos = list(dropzone_dir.rglob("*.avi")) + list(dropzone_dir.rglob("*.mp4"))
    
    # 2. Group by Trial (dropzone structure: .../expt/trial/files.mp4)
    trials: Dict[Path, List[Path]] = {}
    for vid in videos:
        trial_dir = vid.parent
        if trial_dir not in trials:
            trials[trial_dir] = []
        trials[trial_dir].append(vid)
        
    logger.info(f"Discovered {len(trials)} potential trials.")
    
    success_count = 0
    skip_count = 0
    
    for trial_src_dir, trial_videos in trials.items():
        logger.info(f"Processing trial directory: {trial_src_dir.name} in {trial_src_dir.parent.name}")
        trial_valid = True
        
        # 3. Validate each camera within the trial
        camera_assets = []
        for vid in trial_videos:
            match = camera_pattern.search(vid.name)
            if not match:
                logger.warning(f"Skipping unrecognized video naming: {vid.name}")
                continue
                
            camera_name = match.group(1)
            # Find corresponding text file (e.g., FaceCam-relative times.txt)
            txt_matches = list(trial_src_dir.glob(f"*{camera_name}*relative*times.txt"))
            
            if not txt_matches:
                logger.critical(f"Missing times.txt for {vid.name}. Skipping trial.")
                trial_valid = False
                break
                
            txt_path = txt_matches[0]
            
            # Fail-fast validation
            if not validate_trial_sync(vid, txt_path):
                trial_valid = False
                break
                
            camera_assets.append((vid, txt_path))
            
        if not trial_valid or not camera_assets:
            logger.warning(f"Skipping trial {trial_src_dir.name} due to validation failures.")
            skip_count += 1
            continue
            
        # 4. Construct Destination Structure
        try:
            # We assume structure: dropzone/.../Experiment/Trial/video.mp4
            # Attempt to find a YYYY-MM-DD folder in the path, else use today's date
            date_dir = next((p.name for p in trial_src_dir.parents if re.match(r'\d{4}-\d{2}-\d{2}', p.name)), None)
            if not date_dir:
                date_dir = datetime.today().strftime('%Y-%m-%d')
                
            # The experiment directory is the parent of the trial directory
            exp_name = trial_src_dir.parent.name
            trial_name = trial_src_dir.name
            
            dest_dir = output_root / date_dir / exp_name / trial_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            
            # 5. Symlink files to avoid data duplication
            for vid, txt in camera_assets:
                dest_vid = dest_dir / vid.name
                dest_txt = dest_dir / txt.name
                
                if not dest_vid.exists():
                    dest_vid.symlink_to(vid.resolve())
                    logger.debug(f"Symlinked {vid.name} to {dest_dir}")
                
                if not dest_txt.exists():
                    dest_txt.symlink_to(txt.resolve())
                    logger.debug(f"Symlinked {txt.name} to {dest_dir}")
                    
            logger.info(f"Successfully ingested trial into {dest_dir}")
            success_count += 1
            
        except Exception as e:
            logger.critical(f"Failed to construct directory or link files for {trial_src_dir.name}: {e}")
            skip_count += 1
            
    logger.info(f"Ingest complete. Successfully processed: {success_count}. Skipped: {skip_count}.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Dropzone Crawler & Validator")
    parser.add_argument("--dropzone", type=Path, required=True, help="Path to dropzone directory")
    parser.add_argument("--output", type=Path, required=True, help="Path to output root directory")
    parser.add_argument("--template", type=Path, default=Path("config_template.yml"), help="Path to config template")
    args = parser.parse_args()
    
    setup_logging()
    discover_and_ingest(args.dropzone, args.output, args.template)
