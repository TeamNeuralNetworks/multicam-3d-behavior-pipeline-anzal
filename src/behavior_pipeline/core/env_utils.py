import json
import subprocess
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

ENV_REGISTRY = Path(__file__).resolve().parent.parent / "utils" / "env_registry.json"

def get_conda_python(env_package_name: str) -> str:
    """Find the path to the Python binary for a specific mapped package environment."""
    if not ENV_REGISTRY.exists():
        logger.warning(f"Environment registry not found at {ENV_REGISTRY}. Please run setup_envs.py.")
        # Fallback to assuming the environment has the same name as the package
        return f"conda run -n {env_package_name} python"
        
    with ENV_REGISTRY.open('r') as f:
        registry = json.load(f)
        
    env_name = registry.get(env_package_name)
    if not env_name:
        logger.warning(f"No mapped environment found for {env_package_name}. Fallback to {env_package_name}.")
        env_name = env_package_name
        
    # Attempt to locate the exact path to avoid `conda run` overhead/issues
    try:
        result = subprocess.run(["conda", "env", "list", "--json"], capture_output=True, text=True)
        if result.returncode == 0:
            envs = json.loads(result.stdout).get("envs", [])
            for env_path in envs:
                if env_path.endswith(f"/{env_name}") or env_path.endswith(f"\\{env_name}"):
                    py_path = Path(env_path) / "bin" / "python"
                    if py_path.exists():
                        return str(py_path)
    except Exception as e:
        logger.debug(f"Failed to query conda env list: {e}")
        
    # Fallback to conda run
    return f"conda run -n {env_name} python"


def run_isolated_step(env_package_name: str, script_path: Path, args: list) -> None:
    """Run a Python script inside a specific mapped Conda environment."""
    python_bin = get_conda_python(env_package_name)
    
    if "conda run" in python_bin:
        cmd = python_bin.split() + [str(script_path)] + args
    else:
        cmd = [python_bin, str(script_path)] + args
        
    logger.info(f"Running isolated step for {env_package_name}: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
