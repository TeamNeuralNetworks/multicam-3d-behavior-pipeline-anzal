#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

from behavior_pipeline.compute.env_manager import (
    _detect_wsl2,
    _discover_conda_envs,
    _find_conda_executable,
    set_wsl2_dali_patch,
)

ENV_REGISTRY = Path.home() / ".behavior_pipeline_envs.json"


def get_conda_envs():
    """Retrieve a list of all discovered Conda environment prefix paths."""
    conda_ok, discovered = _discover_conda_envs()
    if conda_ok and discovered:
        return [item["prefix"] for item in discovered if item.get("prefix")]
    conda_bin = _find_conda_executable() or "conda"
    try:
        result = subprocess.run([conda_bin, "env", "list", "--json"], capture_output=True, text=True, check=True)
        return json.loads(result.stdout).get("envs", [])
    except Exception as e:
        print(f"Error querying Conda: {e}")
        return []


def prompt_for_env(package_name, available_envs, *, optional=False):
    """Interactively map a package role to a Conda environment."""
    opt_tag = " (Optional)" if optional else ""
    print(f"\n--- Select Conda Environment for {package_name}{opt_tag} ---")

    env_names = []
    for i, env_path in enumerate(available_envs):
        env_name = Path(env_path).name
        if i == 0 and "envs" not in Path(env_path).parts:
            env_name = "base"
        env_names.append(env_name)
        print(f"  [{i}] {env_name} ({env_path})")
    print(f"  [n] Create a NEW environment via Conda + pip for {package_name}")
    if optional:
        print(f"  [s] Skip {package_name} (not required when labeling in 'behavior-pipeline ui')")

    prompt_opts = f"0-{len(available_envs)-1}, n" + (", s" if optional else "")
    while True:
        choice = input(f"Select environment for {package_name} ({prompt_opts}): ").strip().lower()
        if optional and choice in ("s", "skip"):
            print(f"Skipping optional {package_name} mapping.")
            return None
        if choice == "n":
            return create_new_env(package_name)
        try:
            idx = int(choice)
            if 0 <= idx < len(available_envs):
                py_path = Path(available_envs[idx]) / ("python.exe" if sys.platform == "win32" else "bin/python")
                entry = {"name": env_names[idx], "path": str(py_path)}
                _maybe_apply_wsl2_dali_patch(package_name, Path(available_envs[idx]))
                return entry
            print("Invalid index. Try again.")
        except ValueError:
            print("Invalid input. Try again.")


def _maybe_apply_wsl2_dali_patch(package_name: str, env_prefix: Path) -> None:
    if package_name.lower() not in ("lightning-pose-eks", "lightning-pose") or not _detect_wsl2():
        return
    candidates = sorted((env_prefix / "lib").glob("python*/site-packages/lightning_pose/data/dali.py"))
    if not candidates:
        print(
            f"Warning: Could not find lightning_pose/data/dali.py under {env_prefix} "
            "to apply the WSL2 CPU video reader patch."
        )
        return
    res = set_wsl2_dali_patch(enable=True, dali_py_path=candidates[0])
    if res.get("ok"):
        print(f"WSL2 detected: automatically applied NVIDIA DALI CPU video reader patch ({candidates[0]}).")
    else:
        print(f"Warning: Could not apply WSL2 DALI patch ({candidates[0]}): {res.get('error')}")


def create_new_env(package_name):
    """Create a fresh isolated Conda environment and install role dependencies."""
    env_name = f"bp_{package_name.lower()}"
    conda_bin = _find_conda_executable() or "conda"
    print(f"\nCreating new isolated Conda environment '{env_name}' (Python 3.10)...")
    try:
        subprocess.run([conda_bin, "create", "-n", env_name, "python=3.10", "-y"], check=True)
        print(f"\nEnvironment '{env_name}' created. Installing {package_name} via pip...")

        pip_cmd = [conda_bin, "run", "-n", env_name, "pip", "install"]
        if package_name.lower() == "deeplabcut":
            pip_cmd.extend(["deeplabcut[gui]", "tensorflow", "tables", "fasteners", "pyyaml", "numpy<2.0.0"])
        elif package_name.lower() == "lightning-pose-eks":
            pip_cmd.extend([
                "lightning-pose",
                "ensemble-kalman-smoother",
                "tables",
                "fasteners",
                "pyyaml",
                "tomli; python_version < '3.11'",
                "numpy<2.0.0",
            ])
        elif package_name.lower() == "anipose":
            pip_cmd.extend([
                "anipose",
                "tables",
                "fasteners",
                "pyyaml",
                "opencv-python",
                "scipy",
                "tomli; python_version < '3.11'",
                "numpy<2.0.0",
            ])

        subprocess.run(pip_cmd, check=True)
        print(f"\nSuccessfully created and provisioned {env_name}.")

        envs = get_conda_envs()
        for env_path in envs:
            if Path(env_path).name == env_name:
                p_obj = Path(env_path)
                py_path = p_obj / ("python.exe" if sys.platform == "win32" else "bin/python")
                _maybe_apply_wsl2_dali_patch(package_name, p_obj)
                return {"name": env_name, "path": str(py_path)}

        return {"name": env_name, "path": f"{conda_bin} run -n {env_name} python"}
    except subprocess.CalledProcessError as e:
        print(f"\nFailed to create or provision environment {env_name}: {e}")
        print("Ensure Conda is installed inside your Linux / WSL2 environment.")
        sys.exit(1)


def main():
    print("==============================================")
    print(" Behavior Pipeline - Environment Setup Script")
    print("==============================================")

    envs = get_conda_envs()
    if not envs:
        print("Warning: Conda could not be found or returned no environments.")
        print("Ensure a Linux Conda distribution (Miniforge / Miniconda) is installed.")
        sys.exit(1)

    print("\nMapping isolated environments for Lightning Pose + EKS, Anipose, and optional DeepLabCut.")

    dlc_env = prompt_for_env("DeepLabCut", envs, optional=True)
    lp_env = prompt_for_env("Lightning-Pose-EKS", envs, optional=False)
    anipose_env = prompt_for_env("Anipose", envs, optional=False)

    registry = {
        "lightning-pose": lp_env,
        "anipose": anipose_env,
    }
    if dlc_env is not None:
        registry["DEEPLABCUT"] = dlc_env

    ENV_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with ENV_REGISTRY.open("w", encoding="utf-8") as f:
        json.dump(registry, f, indent=4)

    print(f"\nSuccess! Environment mappings saved to {ENV_REGISTRY}")
    print("Note: You can also inspect or update these mappings anytime from 'System' in 'behavior-pipeline ui'.")


if __name__ == "__main__":
    main()
