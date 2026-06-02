import os
import yaml
import subprocess
import logging
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

def get_hardware_defaults() -> Dict[str, Any]:
    """Dynamically determine safe defaults based on available hardware."""
    defaults = {}
    
    # CPU Workers for FFmpeg
    cpu_count = os.cpu_count() or 4
    # Use 75% of available CPUs, ensuring at least 1 worker
    defaults['ffmpeg_workers'] = max(1, int(cpu_count * 0.75))
    
    # GPU detection for Lightning Pose batch size
    try:
        # Use nvidia-smi to count GPUs cleanly without relying on torch
        result = subprocess.run(
            ["nvidia-smi", "-L"], 
            capture_output=True, 
            text=True, 
            check=True
        )
        gpu_count = len([line for line in result.stdout.strip().split('\n') if line])
    except (FileNotFoundError, subprocess.CalledProcessError):
        gpu_count = 0
        
    # Safe defaults
    defaults['gpus'] = gpu_count
    defaults['train_batch_size'] = 16 if gpu_count > 0 else 4
    
    logger.info(
        f"Hardware Arbitration: {cpu_count} CPUs -> {defaults['ffmpeg_workers']} FFmpeg workers. "
        f"{gpu_count} GPUs detected -> Batch size {defaults['train_batch_size']}."
    )
    return defaults


def generate_dynamic_config(template_path: Path, output_path: Path, discovered_trials: List[str]) -> None:
    """
    Load static template, dynamically inject hardware and dataset context, and save.
    """
    if not template_path.exists():
        logger.error(f"Template not found at {template_path}. Cannot generate config.")
        raise FileNotFoundError(f"Missing configuration template: {template_path}")
        
    with template_path.open('r', encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}
        
    # Inject Hardware Defaults
    config['hardware'] = get_hardware_defaults()
    
    # Inject Discovered Datasets
    config['datasets'] = discovered_trials
    
    with output_path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)
        
    logger.info(f"Generated dynamic configuration at {output_path}")

def load_config(config_path: Path) -> Dict[str, Any]:
    """Load the generated run configuration."""
    if not config_path.exists():
        logger.warning(f"Config not found at {config_path}.")
        return {}
        
    with config_path.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}
