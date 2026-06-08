import pytest
from unittest.mock import patch
import yaml
from behavior_pipeline.core.config import DynamicConfigManager

def test_dynamic_config_manager_known_host(tmp_path):
    """Test that a known hostname (e.g. wsl) routes to the correct paths."""
    template_path = tmp_path / "config_template.yml"
    template_data = {
        "host_routing": {
            "wsl": {"raw_root": "/mnt/c/data", "projects_root": "/mnt/c/projects"},
            "default": {"raw_root": "/tmp/raw", "projects_root": "/tmp/projects"}
        }
    }
    with template_path.open('w') as f:
        yaml.safe_dump(template_data, f)
        
    with patch("socket.gethostname", return_value="my-wsl-machine"):
        manager = DynamicConfigManager(template_path)
        manager._resolve_paths()
        
        assert manager.config['paths']['raw_root'] == "/mnt/c/data"
        assert manager.config['paths']['projects_root'] == "/mnt/c/projects"

def test_dynamic_config_manager_unknown_host_fallback(tmp_path):
    """Test that an unknown hostname falls back to the default routing."""
    template_path = tmp_path / "config_template.yml"
    template_data = {
        "host_routing": {
            "hpc": {"raw_root": "/scratch/raw", "projects_root": "/scratch/projects"},
            "default": {"raw_root": "/tmp/fallback/raw", "projects_root": "/tmp/fallback/projects"}
        }
    }
    with template_path.open('w') as f:
        yaml.safe_dump(template_data, f)
        
    # 'random-laptop' does not match 'hpc'
    with patch("socket.gethostname", return_value="random-laptop"):
        manager = DynamicConfigManager(template_path)
        manager._resolve_paths()
        
        assert manager.config['paths']['raw_root'] == "/tmp/fallback/raw"
        assert manager.config['paths']['projects_root'] == "/tmp/fallback/projects"
