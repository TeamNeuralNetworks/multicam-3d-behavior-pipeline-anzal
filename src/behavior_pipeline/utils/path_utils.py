"""
Path resolution utilities for the behavior pipeline.

Contains robust centralized logic for dynamically discovering trial directories
and filtering out metadata/output folders.
"""
from pathlib import Path
from typing import Iterable, List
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
    "models",
    "dlc_projects",
    "comparisons",
    "calibration",
    ".snakemake",
    ".bp_runs",
    ".bp-rsync-partial",
    "tracking_export",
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
        
        # Modify dirs in-place to prune reserved and hidden dot-directories
        dirs[:] = [d for d in dirs if d not in RESERVED_DIRECTORIES and not d.startswith(".")]
        
        # Check if the current directory contains any non-hidden videos natively
        has_videos = any(
            not f.startswith(".")
            and not f.startswith("bp_conv_")
            and Path(f).suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}
            for f in files
        )
        if has_videos:
            trial_dirs.append(root_path)
            
    return sorted(trial_dirs)

def _as_trial_selector_list(value) -> List[str]:
    if value is None or value == "":
        return []
    if isinstance(value, Path):
        norm = str(value).strip()
        return [norm] if norm else []
    if isinstance(value, str):
        return [
            item.strip()
            for item in value.replace(";", ",").split(",")
            if item.strip()
        ]
    if isinstance(value, Iterable):
        selectors: List[str] = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                selectors.append(text)
        return selectors
    return [str(value)]

def configured_trial_selectors(cfg: dict | None) -> List[str]:
    """Return trial selectors configured by the project, preserving order."""
    if not cfg:
        return []

    selectors: List[str] = []
    ann = cfg.get("annotation", {}) or {}
    paths = cfg.get("paths", {}) or {}
    if "selected_trials" in paths and paths.get("selected_trials") is not None:
        explicit = _as_trial_selector_list(paths.get("selected_trials"))
        return list(dict.fromkeys(explicit))

    # When all three legacy path components are present (labeling_date +
    # labeling_experiment + labeling_trial), labeling_trial is a path segment,
    # not a trial folder name.  Only treat it as a standalone selector when the
    # triplet is incomplete (i.e. the user really did set just a trial name).
    has_legacy_triplet = bool(
        ann.get("labeling_date") and ann.get("labeling_experiment") and ann.get("labeling_trial")
    )
    selectors.extend(_as_trial_selector_list(ann.get("labeling_trials")))
    if has_legacy_triplet:
        selectors.append(Path(str(ann["labeling_date"]), str(ann["labeling_experiment"]),
                              str(ann["labeling_trial"])).as_posix())
    else:
        selectors.extend(_as_trial_selector_list(ann.get("labeling_trial")))

    for key in ("trial_names", "active_trials"):
        selectors.extend(_as_trial_selector_list(paths.get(key)))

    seen = set()
    unique = []
    for selector in selectors:
        if selector not in seen:
            unique.append(selector)
            seen.add(selector)
    return unique

def get_configured_trial_dirs(
    analysis_root: Path,
    cfg: dict | None = None,
    *,
    strict: bool = True,
    include_failed: bool = False,
    candidates: Iterable[Path] | None = None,
) -> List[Path]:
    """
    Return discovered trial directories, restricted by config trial selectors.

    Selectors may be trial folder names, paths relative to ``analysis_root``,
    or absolute paths. With no selectors configured this is equivalent to
    ``get_trial_dirs(analysis_root)``.

    Trials marked with a ``.preflight_failed`` sentinel are excluded unless explicitly requested.
    """
    all_trials = get_trial_dirs(analysis_root) if candidates is None else list(candidates)

    # Exclude any trial that preflight has explicitly marked as failed
    failed_trials = [t for t in all_trials if (t / ".preflight_failed").exists()] if not include_failed else []
    if failed_trials:
        for t in failed_trials:
            logger.warning("[preflight] Excluding trial '%s' — preflight validation failed.", t.name)
        all_trials = [t for t in all_trials if t not in failed_trials]
    runtime_scope = ((cfg or {}).get("paths") or {}).get("trial_scope")
    selectors = _as_trial_selector_list(runtime_scope) if runtime_scope is not None else configured_trial_selectors(cfg)
    annotation = (cfg or {}).get("annotation") or {}
    legacy = [annotation.get(key) for key in ("labeling_date", "labeling_experiment", "labeling_trial")]
    legacy_path = Path(*(str(part) for part in legacy)).as_posix() if all(legacy) else None
    if not selectors:
        return all_trials if runtime_scope is None else []

    root = Path(analysis_root).resolve()

    def _build_lookup(trial_list):
        by_name: dict[str, List[Path]] = {}
        by_relative: dict[str, Path] = {}
        by_absolute: dict[str, Path] = {}
        for trial_dir in trial_list:
            resolved = trial_dir.resolve()
            by_name.setdefault(trial_dir.name, []).append(trial_dir)
            by_absolute[str(resolved)] = trial_dir
            try:
                by_relative[resolved.relative_to(root).as_posix()] = trial_dir
            except ValueError:
                pass
        return by_name, by_relative, by_absolute

    def _lookup(selector, by_name, by_relative, by_absolute):
        cleaned = str(selector).strip()
        # Normalize Windows backslash relative paths when running on Linux/WSL
        normalized_rel = cleaned.replace("\\", "/").strip("/")
        selector_path = Path(cleaned).expanduser()
        if selector_path.is_absolute():
            match = by_absolute.get(str(selector_path.resolve()))
            return [match] if match is not None else []
        if normalized_rel in by_relative:
            return [by_relative[normalized_rel]]
        if normalized_rel in by_name:
            return by_name[normalized_rel]
        if cleaned in by_name:
            return by_name[cleaned]
        if runtime_scope is None and not _as_trial_selector_list(((cfg or {}).get("paths") or {}).get("selected_trials")) and selector == legacy_path:
            # Older projects can use a root already inside the date/experiment tree.
            suffix = Path(legacy_path).parts
            return [trial for path, trial in by_absolute.items()
                    if Path(path).parts[-len(suffix):] == suffix]
        return []

    by_name, by_relative, by_absolute = _build_lookup(all_trials)
    failed_by_name, failed_by_relative, failed_by_absolute = _build_lookup(failed_trials)

    selected: List[Path] = []
    missing: List[str] = []
    preflight_skipped: List[str] = []
    for selector in selectors:
        matches = _lookup(selector, by_name, by_relative, by_absolute)
        if not matches:
            if _lookup(selector, failed_by_name, failed_by_relative, failed_by_absolute):
                preflight_skipped.append(selector)
            else:
                missing.append(selector)
            continue
        for match in matches:
            if match not in selected:
                selected.append(match)

    if preflight_skipped:
        logger.warning(
            "Configured trial selector(s) skipped because preflight validation failed: %s",
            preflight_skipped,
        )

    if missing and strict:
        available_labels = set()
        for trial in all_trials:
            try:
                available_labels.add(trial.resolve().relative_to(root).as_posix())
            except ValueError:
                available_labels.add(trial.name)
        available = ", ".join(sorted(available_labels))
        raise FileNotFoundError(
            "Configured trial selector(s) did not match any discovered trial: "
            f"{missing}. Available trials: {available or 'none'}"
        )

    return selected

def find_sync_file(trial_dir: Path, cam_name: str) -> Path:
    """
    Locate the relative times TSV for a specific camera in a trial.
    """
    candidates = list(trial_dir.glob(f"{cam_name}*-relative times.txt"))
    if not candidates:
        return None
    return candidates[0]


# ── Per-trial canonical path builders ──────────────────────────────────────
#
# Every pipeline step that reads or writes into a trial directory should use
# these functions instead of constructing paths inline.  The tag argument is
# the value returned by `_prediction_dir_name_from_cfg(cfg)` from core.utils.
# Centralising the layout here means a single edit propagates everywhere.

def trial_pred_dir(trial_dir: Path, tag: str) -> Path:
    """Return  trial/predictions/<tag>/"""
    return trial_dir / "predictions" / tag

def trial_slot_pred_dir(trial_dir: Path, tag: str, slot_label: str) -> Path:
    """Return  trial/predictions/<tag>/<slot_label>/  (e.g. model_0)."""
    return trial_pred_dir(trial_dir, tag) / slot_label

def trial_pose2d_dir(trial_dir: Path, tag: str) -> Path:
    """Return  trial/pose-2d/<tag>/"""
    return trial_dir / "pose-2d" / tag

def trial_pose3d_dir(trial_dir: Path, tag: str) -> Path:
    """Return  trial/pose-3d/<tag>/"""
    return trial_dir / "pose-3d" / tag

def trial_output_3d_dir(trial_dir: Path, tag: str, stem: str) -> Path:
    """Return  trial/outputs/3d_triangulation/<tag>/<stem>/"""
    return trial_dir / "outputs" / "3d_triangulation" / tag / stem


import os
from pathlib import Path

def robust_resolve(path_str: str, config_dir: Path = None) -> Path:
    """
    Resolves a path robustly, tolerating if the user cd'd up or down.
    
    Order of operations:
    1. Resolve absolute paths and paths anchored to an explicit config directory.
    2. Otherwise check the working directory.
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
    
    if config_dir is not None:
        return (config_dir / p).resolve()

    candidate_cwd = (cwd / p).resolve()
    if candidate_cwd.exists():
        return candidate_cwd
            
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
        
    return candidate_cwd
