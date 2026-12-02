import json
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

def _build_env_command(module_name: str, step: str, env_pkg_name: str, registry_path=None) -> tuple[str, list[str], dict]:
    if registry_path is None:
        registry_path = Path.home() / ".behavior_pipeline_envs.json"
    
    if not registry_path.exists():
        raise RuntimeError(f"Cannot run '{step}'. The environment registry is missing.\nRun 'behavior-pipeline setup-envs' first.")
        
    try:
        with open(registry_path, 'r') as f:
            registry = json.load(f)
    except json.JSONDecodeError:
        raise RuntimeError(f"Environment registry is corrupted. Run 'behavior-pipeline setup-envs' to rebuild registry.")
        
    env_data = registry.get(env_pkg_name)
    if not env_data or "path" not in env_data:
        raise RuntimeError(f"No valid path found for {env_pkg_name} in registry. Run 'behavior-pipeline setup-envs' to rebuild registry.")
        
    python_bin = env_data["path"]
    
    # Prevent infinite loops if the target environment is broken/missing dependencies
    if Path(sys.executable).resolve() == Path(python_bin).resolve():
        logger.error(f"Failed to import '{module_name}' even after switching to the correct environment.")
        logger.error(f"Your '{env_pkg_name}' environment appears to be broken or missing dependencies.")
        sys.exit(1)
    
    # Inject LD_LIBRARY_PATH
    env = os.environ.copy()
    python_dir = Path(python_bin).parent
    env_root = python_dir if os.name == "nt" else python_dir.parent
    env_bins = (
        [env_root, env_root / "Library" / "bin", env_root / "Scripts"]
        if os.name == "nt"
        else [python_dir]
    )
    
    current_path = env.get("PATH", "")
    env["PATH"] = os.pathsep.join([*(str(path) for path in env_bins), *([current_path] if current_path else [])])
    
    if os.name != "nt":
        env_lib = str(env_root / "lib")
        current_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{env_lib}{os.pathsep}{current_ld}" if current_ld else env_lib
    
    # Inject PYTHONPATH so behavior_pipeline is available without pip installation
    src_dir = str(Path(__file__).resolve().parents[2])
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{current_pythonpath}" if current_pythonpath else src_dir
    
    args = sys.argv[1:]
    cmd = [python_bin, "-m", "behavior_pipeline.cli"] + args
    
    return python_bin, cmd, env

def _require_env(module_name: str, step: str, env_pkg_name: str) -> None:
    """Try to import module_name. If fail, auto-switch using absolute path in env registry."""
    try:
        __import__(module_name)
    except ImportError:
        python_bin, cmd, env = _build_env_command(module_name, step, env_pkg_name)
        
        # We use a clean info log so the user doesn't think it's a crash.
        logger.info(f"Loading isolated '{env_pkg_name}' environment for this step...")
        
        # Completely replace the current process with the new environment process.
        os.execve(python_bin, cmd, env)
