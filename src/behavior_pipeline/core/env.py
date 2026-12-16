import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


class EnvSubprocessCompleted(Exception):
    """Raised when a single step inside a multi-step phase completed in a child Conda environment."""

    def __init__(self, step: str, returncode: int) -> None:
        super().__init__(f"Isolated step '{step}' exited with code {returncode}")
        self.step = step
        self.returncode = int(returncode)
        self.ok = self.returncode == 0


def enforce_supported_platform() -> None:
    """Abort execution on native Windows Python/Conda unless explicitly overridden for tests."""
    if sys.platform != "win32" or os.environ.get("BEHAVIOR_ALLOW_NATIVE_WINDOWS") == "1":
        return
    msg = (
        "Native Windows Python/Conda execution is not supported by behavior-pipeline.\n"
        "  Supported environments: Ubuntu on WSL2 (for Windows workstations) or Linux servers/HPC.\n"
        "  How to run on a Windows machine:\n"
        "    1. Open an Ubuntu WSL2 terminal ('wsl -d Ubuntu').\n"
        "    2. Use a Linux Conda install inside WSL ('which python' must point to /home/... or /opt/...,\n"
        "       NOT /mnt/c/... Windows python.exe or conda.exe).\n"
        "    3. Install with: conda create -n behavior-pipeline -c conda-forge python=3.10 pip ffmpeg -y\n"
        "    4. Access Windows files via /mnt/c/Users/... and open http://127.0.0.1:8765 in your browser."
    )
    sys.stderr.write(f"CRITICAL: {msg}\n")
    raise SystemExit(1)


def _isolated_package_pythonpath(pkg_root: Path) -> str:
    """Return a PYTHONPATH entry exposing strictly `behavior_pipeline` without leaking `site-packages`."""
    pkg_dir = pkg_root / "behavior_pipeline"
    is_shared_site = pkg_root.name in {"site-packages", "dist-packages"} or any(
        p.name.endswith(".dist-info") and not p.name.lower().startswith("behavior_pipeline")
        for p in pkg_root.glob("*.dist-info")
    )
    if not is_shared_site or not pkg_dir.is_dir():
        return str(pkg_root)

    uid = str(os.getuid()) if hasattr(os, "getuid") else "user"
    bridge_dir = Path(tempfile.gettempdir()) / f"behavior_pipeline_bridge_{uid}"
    try:
        bridge_dir.mkdir(parents=True, exist_ok=True)
        link = bridge_dir / "behavior_pipeline"
        if link.is_symlink() or link.exists():
            try:
                if link.resolve() == pkg_dir.resolve():
                    return str(bridge_dir)
            except OSError:
                pass
            if link.is_symlink() or link.is_file():
                link.unlink()
        link.symlink_to(pkg_dir.resolve(), target_is_directory=True)
        return str(bridge_dir)
    except OSError:
        return str(pkg_root)

def _resolve_orchestrator_python() -> str | None:
    """Locate the base behavior-pipeline orchestrator interpreter when running inside an isolated env."""
    recorded = os.environ.get("BEHAVIOR_ORCHESTRATOR_PYTHON", "").strip()
    if recorded and Path(recorded).is_file():
        return recorded

    cur_exe = Path(sys.executable)
    for exe_cand in (cur_exe, cur_exe.resolve() if cur_exe.exists() else cur_exe):
        parts = exe_cand.parts
        if "envs" in parts:
            idx = parts.index("envs")
            conda_root = Path(*parts[:idx])
            for env_name in ("behavior-pipeline", "behavior_pipeline"):
                py_cand = conda_root / "envs" / env_name / (
                    "python.exe" if os.name == "nt" else "bin/python"
                )
                if py_cand.is_file():
                    return str(py_cand)
    return None


def _infer_conda_env_label(python_bin: str, recorded_name: str | None = None) -> str:
    if recorded_name and str(recorded_name).strip():
        return str(recorded_name).strip()
    py_path = Path(python_bin)
    if py_path.parent.name.lower() in {"bin", "scripts"}:
        return py_path.parent.parent.name
    return py_path.parent.name


_ROLE_TITLES = {
    "lightning-pose": "Lightning Pose + EKS",
    "anipose": "Anipose 3D",
    "DEEPLABCUT": "DeepLabCut",
    "orchestrator": "Behavior Pipeline Orchestrator",
}


def _describe_target_env(env_pkg_name: str, python_bin: str, registry_path: Path | None = None) -> tuple[str, str]:
    recorded_name = None
    if env_pkg_name != "orchestrator":
        reg = registry_path or (Path.home() / ".behavior_pipeline_envs.json")
        if reg.is_file():
            try:
                data = json.loads(reg.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get(env_pkg_name), dict):
                    recorded_name = data[env_pkg_name].get("name")
            except (OSError, json.JSONDecodeError):
                pass
    env_label = _infer_conda_env_label(python_bin, recorded_name)
    role_title = _ROLE_TITLES.get(env_pkg_name, env_pkg_name)
    return env_label, role_title


def _build_env_command(module_name: str, step: str, env_pkg_name: str, registry_path=None) -> tuple[str, list[str], dict]:
    if env_pkg_name == "orchestrator":
        python_bin = _resolve_orchestrator_python()
        if not python_bin:
            raise RuntimeError(
                f"Cannot run '{step}' because '{module_name}' is not installed in {sys.executable} "
                "and the base 'behavior-pipeline' environment could not be located."
            )
    else:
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
        env_label, role_title = _describe_target_env(env_pkg_name, python_bin, registry_path)
        logger.error(
            "Failed to import '%s' inside mapped Conda environment '%s' (%s) for role '%s'.",
            module_name,
            env_label,
            python_bin,
            role_title,
        )
        logger.error(
            "Verify the environment mapping in 'System' inside 'behavior-pipeline ui' "
            "(or run 'behavior-pipeline setup-envs') and ensure required packages are installed."
        )
        sys.exit(1)

    # Inject LD_LIBRARY_PATH
    env = os.environ.copy()
    env.setdefault("BEHAVIOR_ORCHESTRATOR_PYTHON", sys.executable)
    python_dir = Path(python_bin).parent
    env_root = python_dir if os.name == "nt" else python_dir.parent
    env_bins = (
        [env_root, env_root / "Library" / "bin", env_root / "Scripts"]
        if os.name == "nt"
        else [python_dir]
    )

    current_path = env.get("PATH", "")
    wsl_driver_dir = Path("/usr/lib/wsl/lib")
    has_wsl_drivers = os.name != "nt" and wsl_driver_dir.is_dir()
    path_entries = [str(path) for path in env_bins]
    if current_path:
        path_entries.append(current_path)
    if has_wsl_drivers and str(wsl_driver_dir) not in current_path.split(os.pathsep):
        path_entries.append(str(wsl_driver_dir))
    env["PATH"] = os.pathsep.join(path_entries)

    if os.name != "nt":
        env_lib = str(env_root / "lib")
        current_ld = env.get("LD_LIBRARY_PATH", "")
        ld_parts: list[str] = []
        # On WSL2, host-paravirtualized libcuda.so.1 / libnvidia-ml.so.1 live in
        # /usr/lib/wsl/lib and must precede <conda_env>/lib so Conda CUDA stub
        # libraries never shadow the real WSL2 GPU driver.
        if has_wsl_drivers:
            ld_parts.append(str(wsl_driver_dir))
        ld_parts.append(env_lib)
        for existing in current_ld.split(os.pathsep):
            if existing and existing not in ld_parts:
                ld_parts.append(existing)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)

    # Inject PYTHONPATH exposing strictly behavior_pipeline without leaking base site-packages
    src_dir = _isolated_package_pythonpath(Path(__file__).resolve().parents[2])
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{current_pythonpath}" if current_pythonpath else src_dir

    args = list(sys.argv[1:])
    cmd = [python_bin, "-m", "behavior_pipeline.cli"] + args

    return python_bin, cmd, env


_SLOT_FORCE_STEPS = {"train", "predict", "eks"}


def _phase_args_to_step_args(args: list[str], step: str) -> list[str] | None:
    """If *args* represents a ``phase <name>`` CLI invocation, rewrite it as ``step <step>``."""
    phase_idx = None
    for idx, token in enumerate(args):
        if token == "phase" and idx + 1 < len(args) and not args[idx + 1].startswith("-"):
            phase_idx = idx
            break
    if phase_idx is None:
        return None

    rewritten = [*args[:phase_idx], "step", step]
    tail = args[phase_idx + 2 :]
    i = 0
    while i < len(tail):
        tok = tail[i]
        if tok == "--force" and step not in _SLOT_FORCE_STEPS:
            rewritten.append("--force")
            i += 1
            while i < len(tail) and not tail[i].startswith("-"):
                i += 1
            continue
        rewritten.append(tok)
        i += 1
    return rewritten


def _require_env(
    module_name: str,
    step: str,
    env_pkg_name: str,
    *,
    extra_modules: tuple[str, ...] = (),
) -> None:
    """Try to import *module_name* (and any *extra_modules*). If missing, switch to mapped Conda env."""
    missing_mod: str | None = None
    for mod in (module_name, *extra_modules):
        try:
            __import__(mod)
        except ImportError:
            missing_mod = mod
            break

    if missing_mod is not None:
        python_bin, cmd, env = _build_env_command(missing_mod, step, env_pkg_name)
        env_label, role_title = _describe_target_env(env_pkg_name, python_bin)

        # Log the actual mapped Conda environment name and interpreter path rather than the
        # internal registry key ('lightning-pose') so users with multiple envs see exact truth.
        logger.info(
            "Loading isolated Conda environment '%s' (%s) for step '%s' [role: %s]...",
            env_label,
            python_bin,
            step,
            role_title,
        )

        # When orchestrating a multi-step `phase`, execute just this single step in a child
        # process so subsequent steps in the phase continue in the orchestrator environment.
        step_args = _phase_args_to_step_args(list(sys.argv[1:]), step)
        if step_args is not None:
            child_cmd = [python_bin, "-m", "behavior_pipeline.cli", *step_args]
            completed = subprocess.run(child_cmd, env=env, check=False)
            raise EnvSubprocessCompleted(step=step, returncode=int(completed.returncode))

        # Completely replace the current process with the new environment process.
        os.execve(python_bin, cmd, env)
