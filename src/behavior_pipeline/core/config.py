import os
from contextlib import contextmanager
from copy import deepcopy
import yaml
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Ordered step names in each phase.
PHASE_STEPS: Dict[str, List[str]] = {}
INTERACTIVE_STEPS: set = set()
ALL_STEPS: List[str] = []
REPEATABLE_STEPS: set = {"train", "predict", "eks", "repath-dlc", "preflight", "calibrate",
                         "eks2anipose", "triangulate", "label-videos", "visualize-3d"}

# Steps whose done-state must be scoped per prediction tag.
# Switching tags silently skips these if state is keyed by step name alone.
TAG_STEPS: set = {"build-lp", "eks2anipose", "label-videos", "triangulate", "visualize-3d"}

# Steps that actually consume the model tag (for directory naming / LP project lookup).
# Only these need the Smart Model Tag Resolution block to run.
MODEL_TAG_STEPS: set = {"extract-outliers", "build-lp", "train", "predict", "eks", "eks2anipose", "label-videos", "triangulate", "visualize-3d"}

def camera_label_step_names(camera: str) -> List[str]:
    """Return accepted CLI label-step aliases for a configured camera."""
    import re

    raw = str(camera)
    aliases = {
        f"label-{raw.lower()}",
        f"label-{re.sub(r'[^a-z0-9]+', '-', raw.lower()).strip('-')}",
    }
    if raw.endswith("Cam"):
        stem = raw[:-3]
        aliases.add(f"label-{stem.lower()}")
        aliases.add(f"label-{re.sub(r'[^a-z0-9]+', '-', stem.lower()).strip('-')}")
    legacy_map = {
        "FaceCam": "label-face",
        "FrontCam": "label-front",
        "MirrorSideCam": "label-mirrorside",
    }
    if raw in legacy_map:
        aliases.add(legacy_map[raw])
    return sorted(alias for alias in aliases if alias and not alias.endswith("-"))

def init_dynamic_steps(cfg: Optional[dict] = None) -> None:
    """Dynamically reconstruct CLI steps based on configured cameras."""
    global PHASE_STEPS, INTERACTIVE_STEPS, ALL_STEPS, REPEATABLE_STEPS
    
    cams = cfg.get("cameras", ["SideCam", "FaceCam", "FrontCam"]) if cfg else ["SideCam", "FaceCam", "FrontCam"]
    ref_cam = cfg.get("reference_camera", cams[0] if cams else "SideCam") if cfg else "SideCam"
    
    local_steps = [
        "ingest",
        "adopt",
        "preflight",
        "dlc-setup",
        "repath-dlc",
        "dlc-label",
        "extract-outliers",
        "build-secondary",
    ]
    
    interactive_additions = []
    for c in cams:
        if c != ref_cam:
            step_names = camera_label_step_names(c)
            local_steps.extend(step_names)
            interactive_additions.extend(step_names)
            
    local_steps.append("build-lp")
    local_steps = list(dict.fromkeys(local_steps))

    PHASE_STEPS.clear()
    PHASE_STEPS.update({
        "local": local_steps,
        "hpc": ["train", "predict", "eks", "eks2anipose", "label-videos"],
        "3d": ["calibrate", "triangulate", "visualize-3d"],
    })
    
    INTERACTIVE_STEPS.clear()
    INTERACTIVE_STEPS.update({"dlc-label", "extract-outliers"})
    INTERACTIVE_STEPS.update(interactive_additions)
    
    ALL_STEPS.clear()
    ALL_STEPS.extend(s for steps in PHASE_STEPS.values() for s in steps)

# Initialize with defaults so ALL_STEPS is immediately available
init_dynamic_steps()

def load_config(config_path: Optional[Path] = None) -> dict:
    """Return the parsed config.yml as a plain dict."""
    if config_path is None:
        # Resolve from core module back up to src root
        config_path = Path(__file__).resolve().parents[2] / "config.yml"
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        if "PYTEST_CURRENT_TEST" in os.environ:
            return {}
        raise FileNotFoundError(f"config.yml not found: {config_path}")
    with config_path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}

def load_config_template(repo_root: Optional[Path] = None) -> dict:
    from importlib.resources import files

    if repo_root is not None and (repo_root / "config_template.yml").is_file():
        return load_config(repo_root / "config_template.yml")
    return yaml.safe_load(
        files("behavior_pipeline").joinpath("config_template.yml").read_text(encoding="utf-8")
    ) or {}


@contextmanager
def edit_config(config_path: Path, *, initial: Optional[dict] = None):
    """Lock the read, edit and publication of a workspace configuration."""
    from behavior_pipeline.utils.file_io import atomic_destination, locked_path

    path = Path(config_path).resolve()
    with locked_path(path):
        if path.exists():
            loaded = load_config(path)
            cfg = loaded if loaded or initial is None else deepcopy(initial)
        else:
            cfg = deepcopy(initial) if initial is not None else {}
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected a YAML mapping in {path}.")
        yield cfg
        with atomic_destination(path) as staged:
            staged.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _resolve_calib_root(raw: Path) -> Path:
    """Normalize any user-supplied calibration path to the anipose project root.

    Accepts any of:
      - The anipose project dir itself          (has config.toml)
      - The calibration/ subdir                 (videos live here)
      - Any file inside the project             (config.toml, a video, ...)

    Resolution order:
      1. If raw is a file  → start from its parent directory.
      2. If that dir has config.toml → done (it's the project root).
      3. Try the parent one level up  → if it has config.toml, use it.
      4. Give up and return raw as-is; preflight will give the full error.
    """
    p = raw.resolve() if raw.exists() else raw
    if p.is_file():
        p = p.parent
    if (p / "config.toml").exists():
        return p
    parent = p.parent
    if (parent / "config.toml").exists():
        return parent
    return p


def resolve_paths(cfg: dict) -> dict:
    """
    Return a dict of resolved absolute Path objects derived from config.

    Handles both legacy single-analysis_root and new multi-analysis_roots
    with active_analysis_root selector. Also utilizes `robust_resolve` to 
    intelligently handle fuzzy pathing (up/down CD errors).

    Keys
    ----
    raw_root, analysis_root, projects_root, calibration_root, model_dir  — resolved
    labeling_trial_dir  — the specific trial used for DLC frame extraction
    """
    p = cfg.get("paths") or {}
    from behavior_pipeline.utils.path_utils import robust_resolve

    config_path = None
    if p.get("config_path"):
        config_path = robust_resolve(p["config_path"])

    config_dir = config_path.parent if config_path else None

    # Handle analysis_root first to use for smart defaults
    analysis_root = None
    if "analysis_roots" in p and "active_analysis_root" in p:
        # New multi-root mode
        active_key = p["active_analysis_root"]
        roots_dict = p.get("analysis_roots", {})
        if active_key in roots_dict:
            analysis_root = robust_resolve(roots_dict[active_key], config_dir=config_dir)
        else:
            raise ValueError(f"Unknown active_analysis_root {active_key!r} in paths.analysis_roots.")
    
    if analysis_root is None:
        # Legacy single-root mode
        analysis_root = robust_resolve(p.get("analysis_root", "."), config_dir=config_dir)

    raw_root = robust_resolve(p.get("raw_root", "."), config_dir=config_dir)
    
    # Projects root (for DLC/LP training projects)
    if p.get("projects_root"):
        projects_root = robust_resolve(p["projects_root"], config_dir=config_dir)
    elif (analysis_root / "projects").exists():
        projects_root = analysis_root / "projects"
    else:
        projects_root = robust_resolve("projects", config_dir=config_dir)

    # Calibration root — normalize to the anipose project directory regardless
    # of whether the user passed a project dir, a calibration/ subdir, a
    # config.toml file, or a video file inside the project.
    if p.get("calibration_root"):
        calibration_root = _resolve_calib_root(robust_resolve(p["calibration_root"], config_dir=config_dir))
    elif (analysis_root / "calibration").exists():
        calibration_root = analysis_root / "calibration"
    else:
        calibration_root = robust_resolve(".", config_dir=config_dir)
        
    # Model dir (for pre-trained inference models)
    if p.get("model_dir"):
        model_dir = robust_resolve(p["model_dir"], config_dir=config_dir)
    elif (analysis_root / "models").exists():
        model_dir = analysis_root / "models"
    else:
        model_dir = projects_root.parent / "outputs"

    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs

    selected_trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
    labeling_trial_dir = selected_trial_dirs[0] if selected_trial_dirs else None

    dlc_projects_root = Path(p.get("dlc_projects_root", projects_root)).resolve()

    return {
        "raw_root":          raw_root,
        "analysis_root":     analysis_root,
        "projects_root":     projects_root,
        "model_dir":         model_dir,
        "dlc_projects_root": dlc_projects_root,
        "calibration_root":  calibration_root,
        "labeling_trial_dir": labeling_trial_dir,
        "selected_trial_dirs": selected_trial_dirs,
        "config_path":        config_path,
    }
