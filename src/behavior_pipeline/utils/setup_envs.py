#!/usr/bin/env python3
import subprocess
import json
from pathlib import Path
import sys

import sys

ENV_REGISTRY = Path.home() / ".behavior_pipeline_envs.json"

def get_conda_envs():
    """Retrieve a list of all conda environments."""
    try:
        result = subprocess.run(["conda", "env", "list", "--json"], capture_output=True, text=True, check=True)
        envs = json.loads(result.stdout).get("envs", [])
        return envs
    except Exception as e:
        print(f"Error querying Conda: {e}")
        return []

def prompt_for_env(package_name, available_envs):
    """Interactively map a package to a Conda environment."""
    print(f"\n--- Select Conda Environment for {package_name} ---")
    
    env_names = []
    for i, env_path in enumerate(available_envs):
        # Extract environment name from path
        env_name = Path(env_path).name
        if env_path == available_envs[0] and "envs" not in env_path:
            env_name = "base"
        env_names.append(env_name)
        print(f"  [{i}] {env_name} ({env_path})")
    print(f"  [n] Create a NEW environment via pip for {package_name}")
    
    while True:
        choice = input(f"Select environment for {package_name} (0-{len(available_envs)-1}, n): ").strip().lower()
        if choice == 'n':
            return create_new_env(package_name)
        try:
            idx = int(choice)
            if 0 <= idx < len(available_envs):
                if sys.platform == "win32":
                    py_path = Path(available_envs[idx]) / "python.exe"
                else:
                    py_path = Path(available_envs[idx]) / "bin" / "python"
                return {"name": env_names[idx], "path": str(py_path)}
            else:
                print("Invalid index. Try again.")
        except ValueError:
            print("Invalid input. Try again.")

def create_new_env(package_name):
    """Creates a fresh isolated Conda environment and pip installs dependencies."""
    env_name = f"bp_{package_name.lower()}"
    print(f"\nCreating new isolated Conda environment '{env_name}' (Python 3.10)...")
    try:
        subprocess.run(["conda", "create", "-n", env_name, "python=3.10", "-y"], check=True)
        print(f"\nEnvironment '{env_name}' created. Installing {package_name} via pip...")
        
        pip_cmd = ["conda", "run", "-n", env_name, "pip", "install"]
        if package_name.lower() == "deeplabcut":
            pip_cmd.extend(["deeplabcut[gui]", "tensorflow", "numpy<2.0.0"])
        elif package_name.lower() == "lightning-pose-eks":
            pip_cmd.extend(["lightning-pose", "ensemble-kalman-smoother", "numpy<2.0.0"])
        elif package_name.lower() == "anipose":
            pip_cmd.extend(["anipose", "tables", "numpy<2.0.0"])
            
        subprocess.run(pip_cmd, check=True)
        print(f"\nSuccessfully created and provisioned {env_name}.")
        
        # Look up the new path
        envs = get_conda_envs()
        for env_path in envs:
            if Path(env_path).name == env_name:
                if sys.platform == "win32":
                    py_path = Path(env_path) / "python.exe"
                else:
                    py_path = Path(env_path) / "bin" / "python"
                return {"name": env_name, "path": str(py_path)}
                
        # Fallback if not found
        return {"name": env_name, "path": f"conda run -n {env_name} python"}
    except subprocess.CalledProcessError as e:
        print(f"\nFailed to create or provision environment {env_name}: {e}")
        print("Please ensure conda is functioning correctly.")
        sys.exit(1)

def main():
    print("==============================================")
    print(" Behavior Pipeline — Environment Setup Script")
    print("==============================================")
    
    envs = get_conda_envs()
    if not envs:
        print("Warning: Conda could not be found or returned no environments.")
        sys.exit(1)
        
    print("\nMapping isolated environments for DeepLabCut, Lightning Pose + EKS, and Anipose.")
    
    dlc_env = prompt_for_env("DeepLabCut", envs)
    lp_env = prompt_for_env("Lightning-Pose-EKS", envs)
    anipose_env = prompt_for_env("Anipose", envs)
    
    registry = {
        "DEEPLABCUT": dlc_env,
        "lightning-pose": lp_env,
        "anipose": anipose_env
    }
    
    ENV_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with ENV_REGISTRY.open('w', encoding='utf-8') as f:
        json.dump(registry, f, indent=4)
        
    print(f"\nSuccess! Environment mappings saved to {ENV_REGISTRY}")
    print("Note: If you need to change these mappings in the future, you can directly edit this JSON file.")
    

if __name__ == "__main__":
    main()
