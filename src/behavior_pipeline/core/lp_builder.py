import logging
import yaml
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

def scaffold_single_view(cam: str, root: str, projects_root: Path, base_config: dict) -> Path:
    """Scaffold a Lightning Pose project directory for a single camera view."""
    project_dir = projects_root / f"LP_{cam}_{root}"
    project_dir.mkdir(parents=True, exist_ok=True)
    
    # Symlink or create labeled-data structure
    labeled_dir = project_dir / "labeled-data" / f"default_{cam}"
    labeled_dir.mkdir(parents=True, exist_ok=True)
    
    videos_dir = project_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    
    # Write config
    config_path = project_dir / "config.yaml"
    if not config_path.exists():
        with config_path.open('w', encoding='utf-8') as f:
            yaml.safe_dump(base_config, f, default_flow_style=False)
            
    logger.info(f"Scaffolded single-view project at {project_dir}")
    return project_dir


def scaffold_multiview(cameras: List[str], root: str, projects_root: Path, base_config: dict) -> Path:
    """
    Scaffold a unified Multiview Lightning Pose project.
    Combines views, sets up pca_multiview / temporal losses, and symlinks data.
    """
    mv_dir = projects_root / "multiview" / f"LP_Multiview_{root}"
    mv_dir.mkdir(parents=True, exist_ok=True)
    
    labeled_dir = mv_dir / "labeled-data"
    videos_dir = mv_dir / "videos"
    
    labeled_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)
    
    # Define view names (stripping 'Cam' to avoid substring matching bugs as per previous fixes)
    view_names = []
    for cam in cameras:
        # E.g. "FaceCam" -> "Face", "MirrorSideCam" -> "Mirror"
        clean_name = cam.replace("Cam", "").replace("Side", "") if cam == "MirrorSideCam" else cam.replace("Cam", "")
        # Fallback if clean name is empty
        clean_name = clean_name or cam
        if cam == "MirrorSideCam":
            clean_name = "Mirror"
            
        view_names.append(clean_name)
        
        # Structure expects labeled-data/default_{cam}
        cam_labeled = labeled_dir / f"default_{cam}"
        cam_labeled.mkdir(parents=True, exist_ok=True)
        # Note: Symlinking of actual frames/videos would happen here based on raw data availability
        # For scaffolding, we just prepare the directory structure correctly.

    # Update base config for Multiview
    mv_config = base_config.copy()
    
    # Enforce Multiview training settings
    mv_config['data'] = mv_config.get('data', {})
    mv_config['data']['view_names'] = view_names
    mv_config['data']['mirrored_column_matches'] = [0, 1, 2] # Prevent NoneType indexing bug
    
    # Enable losses
    mv_config['losses'] = mv_config.get('losses', {})
    mv_config['losses']['pca_multiview'] = {'log_weight': 5.0}
    mv_config['losses']['temporal'] = {'log_weight': 5.0}
    
    # Optimize batch sizes for multiview
    mv_config['training'] = mv_config.get('training', {})
    mv_config['training']['train_batch_size'] = 16
    mv_config['training']['val_batch_size'] = 16
    mv_config['training']['test_batch_size'] = 16
    
    config_path = mv_dir / "config.yaml"
    with config_path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(mv_config, f, default_flow_style=False)
        
    logger.info(f"Scaffolded unified multiview project at {mv_dir}")
    return mv_dir


def scaffold_projects(config: dict) -> None:
    """Main entrypoint to scaffold both single and multiview projects."""
    projects_root = Path(config.get('paths', {}).get('projects_root', 'projects'))
    active_root = config.get('paths', {}).get('active_analysis_root', 'default_root')
    cameras = config.get('cameras', [])
    
    # Base LP Config parameters
    lp_params = config.get('lightning_pose', {})
    base_config = {
        'model': {'backbone': lp_params.get('backbone', 'resnet50_animal_ap10k')},
        'training': {'max_epochs': lp_params.get('max_epochs', 300)}
    }
    
    # 1. Single View Scaffolding
    for cam in cameras:
        scaffold_single_view(cam, active_root, projects_root, base_config)
        
    # 2. Unified Multiview Scaffolding
    if len(cameras) > 1:
        scaffold_multiview(cameras, active_root, projects_root, base_config)
