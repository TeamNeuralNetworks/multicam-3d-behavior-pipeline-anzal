"""
Path resolution utilities for the behavior pipeline.

Contains robust centralized logic for dynamically discovering trial directories
and filtering out metadata/output folders.
"""
from pathlib import Path
from typing import List
import logging
import os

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
        
    # Walk the directory tree, but prune reserved directories
    for root, dirs, files in os.walk(analysis_root):
        root_path = Path(root)
        
        # Modify dirs in-place to prune reserved directories
        dirs[:] = [d for d in dirs if d not in RESERVED_DIRECTORIES]
        
        # Check if the current directory contains any videos natively
        has_videos = any(f.endswith(".mp4") or f.endswith(".avi") for f in files)
        if has_videos:
            trial_dirs.append(root_path)
            
    return sorted(trial_dirs)

def find_sync_file(trial_dir: Path, cam_name: str) -> Path:
    """
    Locate the relative times TSV for a specific camera in a trial.
    """
    candidates = list(trial_dir.glob(f"{cam_name}*-relative times.txt"))
    if not candidates:
        return None
    return candidates[0]
import os
from pathlib import Path

def robust_resolve(path_str: str, config_dir: Path = None) -> Path:
    """
    Resolves a path robustly, tolerating if the user cd'd up or down.
    
    Order of operations:
    1. Check absolute path or exact relative to cwd
    2. Check relative to config_dir (if provided)
    3. Fuzzy search: if path is a single folder name, check if cwd matches it
    4. Fuzzy search: check if it exists in cwd.parent, cwd.parent.parent
    5. Fallback to standard relative to cwd.
    """
    if not path_str or path_str == ".":
        return config_dir.resolve() if config_dir else Path(".").resolve()
        
    p = Path(path_str)
    if p.is_absolute():
        return p.resolve()
        
    cwd = Path.cwd()
    
    # 1. Check relative to cwd
    candidate_cwd = (cwd / p).resolve()
    if candidate_cwd.exists():
        return candidate_cwd
        
    # 2. Check relative to config_dir
    if config_dir:
        candidate_cfg = (config_dir / p).resolve()
        if candidate_cfg.exists():
            return candidate_cfg
            
    # 3. Fuzzy search: is cwd already inside the target directory?
    # e.g., config says "analysis_root", we are in "analysis_root/trial_1"
    target_name = p.name
    current = cwd
    for _ in range(3): # Check up to 2 levels up
        if current.name == target_name:
            return current
        current = current.parent
        
    # 4. Fuzzy search: is the target in a parent directory?
    # e.g., config says "models", we are in "analysis_root/trial_1", maybe "models" is at repo root
    current = cwd
    for _ in range(3):
        candidate = (current / p).resolve()
        if candidate.exists():
            return candidate
        current = current.parent
        
    # Fallback to standard config_dir relative or cwd relative
    if config_dir:
        return (config_dir / p).resolve()
    return candidate_cwd
