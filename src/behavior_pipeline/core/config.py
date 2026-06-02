import os
import socket
import yaml
import logging
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)

class DynamicConfigManager:
    """Manages dynamic hostname routing and hardware arbitration."""
    
    def __init__(self, template_path: Path):
        self.template_path = template_path
        self.hostname = socket.gethostname().lower()
        self.config = self._load_template()

    def _load_template(self) -> Dict[str, Any]:
        if not self.template_path.exists():
            logger.error(f"Config template not found at {self.template_path}")
            raise FileNotFoundError(f"Missing config template: {self.template_path}")
            
        with self.template_path.open('r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}

    def _resolve_paths(self) -> None:
        """Route raw_root and projects_root based on hostname."""
        host_routing = self.config.get('host_routing', {})
        matched = False
        
        for host_key, paths in host_routing.items():
            # Support fuzzy matching (e.g. if hostname is 'hpc-node-01' and host_key is 'hpc')
            if host_key.lower() in self.hostname:
                logger.info(f"Hostname '{self.hostname}' matched routing rule '{host_key}'")
                self.config['paths']['raw_root'] = paths.get('raw_root')
                self.config['paths']['projects_root'] = paths.get('projects_root')
                matched = True
                break
                
        if not matched:
            default_paths = host_routing.get('default', {})
            logger.warning(f"Hostname '{self.hostname}' not recognized. Falling back to 'default' routing.")
            self.config['paths']['raw_root'] = default_paths.get('raw_root', '/tmp/data')
            self.config['paths']['projects_root'] = default_paths.get('projects_root', '/tmp/projects')

    def _arbitrate_hardware(self) -> None:
        """Scale ffmpeg and Lightning Pose batches based on hardware."""
        # CPU Arbitration
        cpu_count = os.cpu_count() or 4
        ffmpeg_workers = max(1, int(cpu_count * 0.75))
        
        # GPU Arbitration using torch (per requirements)
        try:
            import torch
            gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except ImportError:
            logger.debug("PyTorch not found in current environment. Assuming 0 GPUs.")
            gpu_count = 0
            
        train_batch_size = 16 if gpu_count > 0 else 4
        
        self.config['hardware'] = {
            'ffmpeg_workers': ffmpeg_workers,
            'gpus': gpu_count,
            'train_batch_size': train_batch_size
        }
        logger.info(f"Hardware scaling: {cpu_count} CPUs -> {ffmpeg_workers} workers | {gpu_count} GPUs -> {train_batch_size} batch size")

    def build_config(self, output_path: Path) -> Dict[str, Any]:
        """Resolve paths, arbitrate hardware, and save the final config."""
        if 'paths' not in self.config:
            self.config['paths'] = {}
            
        self._resolve_paths()
        self._arbitrate_hardware()
        
        with output_path.open('w', encoding='utf-8') as f:
            yaml.safe_dump(self.config, f, default_flow_style=False, sort_keys=False)
            
        logger.info(f"Dynamic configuration written to {output_path}")
        return self.config
