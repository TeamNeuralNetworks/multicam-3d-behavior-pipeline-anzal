"""
Path resolution utilities for the behavior pipeline.

Contains robust centralized logic for dynamically discovering trial directories
and filtering out metadata/output folders.
"""
from pathlib import Path
from typing import List
import logging

logger = logging.getLogger(__name__)

# List of known internal pipeline directories that should NEVER be treated as trial dirs
RESERVED_DIRECTORIES = {
    "labeled_videos",
    "pose-2d",
    "pose-3d",
    "predictions",
    "outputs",
    "projects",
    "comparisons",
    "calibration",
    ".snakemake",
}

def get_trial_dirs(analysis_root: Path) -> List[Path]:
    """
    Safely discover all valid trial directories inside the analysis_root.
    
    A trial directory is strictly defined as an immediate child directory of 
    analysis_root that:
      1. Is a directory.
      2. Is NOT in the reserved internal folder list (e.g. labeled_videos).
      3. Contains at least one .mp4 or .avi file (optionally recursive, but usually flat).
      
    Parameters
    ----------
    analysis_root : Path
        The root directory containing multiple trial folders.
        
    Returns
    -------
    List[Path]
        Sorted list of valid trial directory paths.
    """
    trial_dirs = []
    
    if not analysis_root.exists() or not analysis_root.is_dir():
        logger.warning(f"Analysis root not found or not a directory: {analysis_root}")
        return []
        
    for item in analysis_root.iterdir():
        if not item.is_dir():
            continue
            
        if item.name in RESERVED_DIRECTORIES:
            continue
            
        # Verify it contains video files natively
        videos = list(item.glob("*.mp4")) + list(item.glob("*.avi"))
        if not videos:
            continue
            
        trial_dirs.append(item)
        
    return sorted(trial_dirs)

def find_sync_file(trial_dir: Path, cam_name: str) -> Path:
    """
    Locate the relative times TSV for a specific camera in a trial.
    """
    candidates = list(trial_dir.glob(f"{cam_name}*-relative times.txt"))
    if not candidates:
        return None
    return candidates[0]
