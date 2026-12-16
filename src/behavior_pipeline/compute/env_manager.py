"""
Non-interactive Conda environment discovery, role mapping, package provisioning,
and WSL2 NVIDIA DALI software video reader patch management.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

ROLE_SPECS: dict[str, dict[str, Any]] = {
    "lightning-pose": {
        "canonical_key": "lightning-pose",
        "display_name": "Lightning Pose + EKS",
        "default_env_name": "bp_lightning-pose-eks",
        "required": True,
        "packages": [
            "lightning-pose",
            "ensemble-kalman-smoother",
            "tables",
            "fasteners",
            "pyyaml",
            "tomli; python_version < '3.11'",
            "numpy<2.0.0",
        ],
        "required_imports": {
            "lightning_pose": "lightning-pose",
            "eks": "ensemble-kalman-smoother",
            "tables": "tables",
            "fasteners": "fasteners",
            "yaml": "pyyaml",
        },
    },
    "anipose": {
        "canonical_key": "anipose",
        "display_name": "Anipose 3D",
        "default_env_name": "bp_anipose",
        "required": True,
        "packages": [
            "anipose",
            "tables",
            "fasteners",
            "pyyaml",
            "opencv-python",
            "scipy",
            "tomli; python_version < '3.11'",
            "numpy<2.0.0",
        ],
        "required_imports": {
            "anipose": "anipose",
            "tables": "tables",
            "fasteners": "fasteners",
            "cv2": "opencv-python",
            "yaml": "pyyaml",
        },
    },
    "DEEPLABCUT": {
        "canonical_key": "DEEPLABCUT",
        "display_name": "DeepLabCut (Optional Legacy)",
        "default_env_name": "bp_deeplabcut",
        "required": False,
        "packages": [
            "deeplabcut[gui]",
            "tensorflow",
            "tables",
            "fasteners",
            "pyyaml",
            "numpy<2.0.0",
        ],
        "required_imports": {
            "deeplabcut": "deeplabcut[gui]",
        },
    },
}

_ROLE_ALIASES: dict[str, str] = {
    "lightning-pose": "lightning-pose",
    "lightning_pose": "lightning-pose",
    "lightning-pose-eks": "lightning-pose",
    "bp_lightning-pose-eks": "lightning-pose",
    "lp": "lightning-pose",
    "anipose": "anipose",
    "bp_anipose": "anipose",
    "deeplabcut": "DEEPLABCUT",
    "bp_deeplabcut": "DEEPLABCUT",
    "dlc": "DEEPLABCUT",
}

ORIGINAL_DALI_BLOCK: str = (
    '        video = fn.readers.video(\n'
    '            device="gpu",\n'
    '            filenames=filename_list,\n'
    '            random_shuffle=random_shuffle,\n'
    '            sequence_length=sequence_length,\n'
    '            step=step,\n'
    '            pad_sequences=pad_sequences,\n'
    '            initial_fill=initial_fill,\n'
    '            normalized=False,\n'
    '            name=f"{name}_{f}",\n'
    '            dtype=types.DALIDataType.FLOAT,\n'
    '            pad_last_batch=pad_last_batch,  # Important for context loaders\n'
    '            file_list_include_preceding_frame=True,  # to get rid of dali warnings\n'
    '            skip_vfr_check=skip_vfr_check,\n'
    '        )\n'
    '        orig_size = fn.shapes(video)'
)

WRONG_DALI_PATCH_BLOCK: str = (
    '        video = fn.readers.video(\n'
    '            device="cpu",  # WSL2: NVDEC unavailable; read on CPU then move to GPU\n'
    '            filenames=filename_list,\n'
    '            random_shuffle=random_shuffle,\n'
    '            sequence_length=sequence_length,\n'
    '            step=step,\n'
    '            pad_sequences=pad_sequences,\n'
    '            initial_fill=initial_fill,\n'
    '            normalized=False,\n'
    '            name=f"{name}_{f}",\n'
    '            dtype=types.DALIDataType.FLOAT,\n'
    '            pad_last_batch=pad_last_batch,  # Important for context loaders\n'
    '            file_list_include_preceding_frame=True,  # to get rid of dali warnings\n'
    '            skip_vfr_check=skip_vfr_check,\n'
    '        )\n'
    '        video = video.gpu()  # WSL2: NVDEC unavailable, move CPU-decoded frames to GPU\n'
    '        orig_size = fn.shapes(video)'
)

CORRECT_DALI_PATCH_BLOCK: str = (
    '        video = fn.experimental.readers.video(\n'
    '            device="cpu",  # WSL2: fn.readers.video has no cpu backend; use experimental\n'
    '            filenames=filename_list,\n'
    '            random_shuffle=random_shuffle,\n'
    '            sequence_length=sequence_length,\n'
    '            step=step,\n'
    '            pad_mode="constant" if pad_sequences else "none",\n'
    '            initial_fill=initial_fill,\n'
    '            name=f"{name}_{f}",\n'
    '            pad_last_batch=pad_last_batch,\n'
    '        )\n'
    '        video = fn.cast(video, dtype=types.DALIDataType.FLOAT)\n'
    '        video = video.gpu()\n'
    '        orig_size = fn.shapes(video)'
)


def _emit_log(on_log: Callable[[str], None] | None, message: str) -> None:
    logger.info("%s", message)
    if on_log is not None:
        on_log(message)


def _resolve_registry_path(registry_path: Path | str | None = None) -> Path:
    if registry_path is not None:
        return Path(registry_path)
    return Path.home() / ".behavior_pipeline_envs.json"


def normalize_role_key(role_key: str) -> str:
    """Normalize a user-provided environment role identifier to its canonical registry key."""
    raw = str(role_key or "").strip()
    if raw in ROLE_SPECS:
        return raw
    lowered = raw.lower()
    if lowered in _ROLE_ALIASES:
        return _ROLE_ALIASES[lowered]
    raise ValueError(
        f"Unsupported environment role '{role_key}'. "
        f"Expected one of {tuple(ROLE_SPECS.keys())}."
    )


def _detect_wsl2() -> bool:
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    proc_version = Path("/proc/version")
    if proc_version.is_file():
        try:
            content = proc_version.read_text(encoding="utf-8", errors="ignore").lower()
            return "microsoft" in content or "wsl" in content
        except OSError:
            return False
    return False


def _python_in_conda_prefix(prefix: Path) -> Path:
    posix_py = prefix / "bin" / "python"
    win_py = prefix / "python.exe"
    if posix_py.is_file():
        return posix_py
    if win_py.is_file():
        return win_py
    return win_py if sys.platform == "win32" else posix_py


def _conda_binaries_in_root(conda_root: Path) -> list[Path]:
    return [
        conda_root / "bin" / "conda",
        conda_root / "condabin" / "conda",
        conda_root / "Scripts" / "conda.exe",
        conda_root / "condabin" / "conda.bat",
    ]


def _inferred_conda_roots_from_python(executable: str | Path | None = None) -> list[Path]:
    raw_exe = Path(executable) if executable is not None else Path(sys.executable)
    candidates: list[Path] = [raw_exe]
    try:
        resolved_exe = raw_exe.resolve()
        if resolved_exe != raw_exe:
            candidates.append(resolved_exe)
    except OSError:
        pass

    roots: list[Path] = []
    seen: set[str] = set()
    for exe_path in candidates:
        parts = exe_path.parts
        if "envs" in parts:
            idx = parts.index("envs")
            if idx > 0:
                root = Path(*parts[:idx])
                key = str(root)
                if key not in seen:
                    seen.add(key)
                    roots.append(root)
        else:
            parent = exe_path.parent
            maybe_root = parent.parent if parent.name.lower() in {"bin", "scripts"} else parent
            key = str(maybe_root)
            if key not in seen and (
                (maybe_root / "conda-meta").is_dir() or (maybe_root / "envs").is_dir()
            ):
                seen.add(key)
                roots.append(maybe_root)
    return roots


def _standard_conda_roots() -> list[Path]:
    home = Path.home()
    return [
        home / "miniconda3",
        home / "miniforge3",
        home / "mambaforge",
        home / "anaconda3",
        Path("/opt/conda"),
    ]


def _find_conda_executable() -> str | None:
    """
    Locate a usable Conda or Mamba executable even when Conda is absent from PATH.

    Resolution order:
      1. ``CONDA_EXE`` environment variable (if the file exists).
      2. ``shutil.which("conda")`` or ``shutil.which("mamba")``.
      3. Conda installation root inferred from ``sys.executable`` (e.g. ``<root>/envs/<name>/bin/python``).
      4. Standard user and system installation directories (``~/miniconda3``, ``~/miniforge3``,
         ``~/mambaforge``, ``~/anaconda3``, ``/opt/conda``).
    """
    env_conda = os.environ.get("CONDA_EXE", "").strip()
    if env_conda:
        env_path = Path(env_conda).expanduser()
        if env_path.is_file():
            return str(env_path)

    which_bin = shutil.which("conda") or shutil.which("mamba")
    if which_bin:
        return which_bin

    for root in _inferred_conda_roots_from_python():
        for candidate in _conda_binaries_in_root(root):
            if candidate.is_file():
                return str(candidate)

    for std_root in _standard_conda_roots():
        candidate = std_root / "bin" / "conda"
        if candidate.is_file():
            return str(candidate)
        win_candidate = std_root / "Scripts" / "conda.exe"
        if win_candidate.is_file():
            return str(win_candidate)

    return None


def _candidate_conda_roots(conda_exe: str | None = None) -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(root: Path) -> None:
        key = str(root)
        if key and key not in seen:
            seen.add(key)
            roots.append(root)

    if conda_exe:
        exe_p = Path(conda_exe).expanduser()
        if exe_p.parent.name.lower() in {"bin", "condabin", "scripts"}:
            _add(exe_p.parent.parent)

    for root in _inferred_conda_roots_from_python():
        _add(root)

    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        pref_p = Path(conda_prefix).expanduser()
        if "envs" in pref_p.parts:
            idx = pref_p.parts.index("envs")
            if idx > 0:
                _add(Path(*pref_p.parts[:idx]))
        else:
            _add(pref_p)

    for std_root in _standard_conda_roots():
        _add(std_root)

    return roots


def _scan_conda_roots_on_disk(roots: list[Path]) -> list[dict[str, Any]]:
    discovered: list[dict[str, Any]] = []
    seen_prefixes: set[str] = set()

    for root in roots:
        envs_dir = root / "envs"
        if not envs_dir.is_dir():
            continue

        base_py = _python_in_conda_prefix(root)
        base_key = str(root)
        if base_key not in seen_prefixes and (base_py.is_file() or (root / "conda-meta").is_dir()):
            seen_prefixes.add(base_key)
            discovered.append(
                {
                    "name": "base",
                    "prefix": str(root),
                    "python_path": str(base_py),
                    "exists": base_py.is_file(),
                }
            )

        try:
            children = sorted(envs_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            continue

        for child in children:
            if not child.is_dir() or child.name.startswith("."):
                continue
            prefix_key = str(child)
            if prefix_key in seen_prefixes:
                continue
            seen_prefixes.add(prefix_key)
            py_bin = _python_in_conda_prefix(child)
            discovered.append(
                {
                    "name": child.name,
                    "prefix": str(child),
                    "python_path": str(py_bin),
                    "exists": py_bin.is_file(),
                }
            )

    return discovered


def _discover_conda_envs() -> tuple[bool, list[dict[str, Any]]]:
    conda_exe = _find_conda_executable()
    cmd_bin = conda_exe or "conda"
    cli_ok = False
    discovered: list[dict[str, Any]] = []

    try:
        proc = subprocess.run(
            [cmd_bin, "env", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            payload = json.loads(proc.stdout or "{}")
            raw_envs = payload.get("envs", [])
            if isinstance(raw_envs, list):
                cli_ok = True
                for idx, raw_prefix in enumerate(raw_envs):
                    p = Path(str(raw_prefix))
                    env_name = p.name
                    if idx == 0 and "envs" not in p.parts:
                        env_name = "base"
                    py_bin = _python_in_conda_prefix(p)
                    discovered.append(
                        {
                            "name": env_name,
                            "prefix": str(p),
                            "python_path": str(py_bin),
                            "exists": py_bin.is_file(),
                        }
                    )
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        cli_ok = False

    if cli_ok and discovered:
        return True, discovered

    disk_envs = _scan_conda_roots_on_disk(_candidate_conda_roots(conda_exe))
    if disk_envs:
        return True, disk_envs

    return bool(cli_ok or conda_exe), discovered


def _find_nvidia_smi_binary() -> str | None:
    """Locate nvidia-smi across standard Linux, HPC, and WSL2 driver paths."""
    if shutil.which("nvidia-smi"):
        return "nvidia-smi"
    for candidate in (
        "/usr/lib/wsl/lib/nvidia-smi",
        "/usr/bin/nvidia-smi",
        "/usr/local/nvidia/bin/nvidia-smi",
    ):
        cand_path = Path(candidate)
        if cand_path.is_file() and os.access(cand_path, os.X_OK):
            return str(cand_path)
    return None


def _query_nvidia_gpus() -> list[dict[str, Any]]:
    smi_bin = _find_nvidia_smi_binary()
    if not smi_bin:
        return []
    try:
        proc = subprocess.run(
            [
                smi_bin,
                "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []

    if proc.returncode != 0:
        return []

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 2 or not cols[0]:
            continue
        gpus.append(
            {
                "index": int(cols[0]) if cols[0].isdigit() else cols[0],
                "name": cols[1],
                "memory_total_mb": int(cols[2]) if len(cols) > 2 and cols[2].isdigit() else None,
                "memory_free_mb": int(cols[3]) if len(cols) > 3 and cols[3].isdigit() else None,
                "driver_version": cols[4] if len(cols) > 4 else None,
            }
        )
    return gpus


def _read_registry(registry_path: Path) -> tuple[dict[str, Any], str | None]:
    if not registry_path.is_file():
        return {}, None
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data, None
        return {}, "Environment registry root is not a JSON object."
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"Failed to parse environment registry: {exc}"


def _write_registry(registry_path: Path, data: dict[str, Any]) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=registry_path.parent, prefix=".envs_tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=4)
        Path(tmp_name).replace(registry_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _find_host_binary(name: str) -> str | None:
    """Locate *name* on PATH or inside the active Conda/Python environment prefix."""
    found = shutil.which(name)
    if found:
        return found
    py_dir = Path(sys.executable).resolve().parent
    conda_pref = os.environ.get("CONDA_PREFIX", "").strip()
    candidates = [py_dir / name]
    if conda_pref:
        candidates.append(Path(conda_pref) / "bin" / name)
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _env_root_from_python(py_path: Path) -> Path:
    if py_path.parent.name.lower() in {"bin", "scripts"}:
        return py_path.parent.parent
    return py_path.parent


def _check_env_missing_packages(
    py_path: Path,
    required_imports: dict[str, str] | None,
) -> list[str]:
    """Fast filesystem check for missing required libraries inside a real Conda environment."""
    if not required_imports or not py_path.is_file():
        return []
    env_root = _env_root_from_python(py_path)
    if not (env_root / "conda-meta").is_dir():
        return []

    site_dirs: list[Path] = []
    posix_lib = env_root / "lib"
    if posix_lib.is_dir():
        site_dirs.extend(sorted(posix_lib.glob("python*/site-packages")))
    win_site = env_root / "Lib" / "site-packages"
    if win_site.is_dir():
        site_dirs.append(win_site)
    if not site_dirs:
        return []

    missing: list[str] = []
    for mod_name, pkg_spec in required_imports.items():
        base_pkg = pkg_spec.split("[", 1)[0].split(";", 1)[0].split("<", 1)[0].strip()
        norm_pkg = base_pkg.lower().replace("-", "_")
        found = False
        for sdir in site_dirs:
            if (
                (sdir / mod_name).exists()
                or (sdir / f"{mod_name}.py").is_file()
                or any(sdir.glob(f"{mod_name}.*.so"))
                or any(sdir.glob(f"{mod_name}.*.pyd"))
                or any(
                    p.name.lower().replace("-", "_").startswith(f"{norm_pkg}_")
                    or p.name.lower().replace("-", "_").startswith(f"{mod_name.lower()}_")
                    for p in sdir.glob("*.dist-info")
                )
                or any(
                    p.name.lower().replace("-", "_").startswith(f"{norm_pkg}_")
                    for p in sdir.glob("*.egg-info")
                )
                or any(mod_name.lower() in p.name.lower() or norm_pkg in p.name.lower() for p in sdir.glob("*.pth"))
            ):
                found = True
                break
        if not found:
            missing.append(base_pkg)
    return missing


def inspect_environments(registry_path: Path | None = None) -> dict[str, Any]:
    """
    Inspect local Conda environments, pipeline role mappings, FFmpeg binaries, and GPUs.
    """
    reg_path = _resolve_registry_path(registry_path)
    conda_ok, conda_envs = _discover_conda_envs()
    registry_data, registry_error = _read_registry(reg_path)

    mappings: dict[str, dict[str, Any]] = {}
    for role_key, spec in ROLE_SPECS.items():
        entry = registry_data.get(role_key)
        if isinstance(entry, dict) and entry.get("path"):
            py_str = str(entry["path"])
            py_obj = Path(py_str)
            name_str = str(entry.get("name") or "") or _infer_env_name_from_python(py_obj)
            exists = py_obj.is_file()
            missing_pkgs = _check_env_missing_packages(py_obj, spec.get("required_imports")) if exists else []
            mappings[role_key] = {
                "role": role_key,
                "display_name": spec["display_name"],
                "required": spec["required"],
                "mapped": True,
                "name": name_str or None,
                "path": py_str,
                "valid": exists,
                "missing_packages": missing_pkgs,
            }
        else:
            mappings[role_key] = {
                "role": role_key,
                "display_name": spec["display_name"],
                "required": spec["required"],
                "mapped": False,
                "name": None,
                "path": None,
                "valid": False,
                "missing_packages": [],
            }

    ffmpeg_path = _find_host_binary("ffmpeg")
    ffprobe_path = _find_host_binary("ffprobe")
    ssh_path = _find_host_binary("ssh")
    rsync_path = _find_host_binary("rsync")
    gpus = _query_nvidia_gpus()
    is_wsl2 = _detect_wsl2()

    return {
        "registry_path": str(reg_path),
        "registry_error": registry_error,
        "conda_available": conda_ok,
        "conda_envs": conda_envs,
        "mappings": mappings,
        "ffmpeg": {"available": ffmpeg_path is not None, "path": ffmpeg_path},
        "ffprobe": {"available": ffprobe_path is not None, "path": ffprobe_path},
        "ssh": {"available": ssh_path is not None, "path": ssh_path},
        "rsync": {"available": rsync_path is not None, "path": rsync_path},
        "gpus": gpus,
        "is_wsl2": is_wsl2,
        "host_platform": "wsl2" if is_wsl2 else sys.platform,
    }


def inspect_environment_status(registry_path: Path | None = None) -> dict[str, Any]:
    """Alias for ``inspect_environments`` returning host platform and WSL2 detection metadata."""
    return inspect_environments(registry_path=registry_path)


def _infer_env_name_from_python(py_path: Path) -> str:
    if py_path.parent.name.lower() in {"bin", "scripts"}:
        return py_path.parent.parent.name
    return py_path.parent.name


def map_environment(
    role_key: str,
    python_path: str,
    env_name: str | None = None,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """
    Bind a pipeline role (``lightning-pose``, ``anipose``, ``DEEPLABCUT``) to a Python binary.

    If ``python_path`` points to a Conda environment prefix directory, the
    interpreter path (``bin/python`` or ``python.exe``) is resolved automatically.
    """
    canonical_role = normalize_role_key(role_key)
    raw_target = str(python_path or "").strip()
    if not raw_target:
        raise ValueError("python_path must be a non-empty string.")

    candidate = Path(raw_target).expanduser()
    if candidate.is_dir():
        candidate = _python_in_conda_prefix(candidate)
    # Resolve parent directories without dereferencing the leaf `bin/python` symlink
    # (dereferencing `bin/python` -> `bin/python3.10` breaks dropdown path matching
    # against `conda env list` and virtual-env sys.prefix resolution).
    if candidate.parent.exists():
        candidate = candidate.parent.resolve() / candidate.name
    else:
        candidate = Path(os.path.abspath(str(candidate)))
    if not candidate.is_file():
        raise ValueError(f"Python interpreter does not exist on this host: {candidate}")

    resolved_name = (
        str(env_name).strip()
        if env_name is not None and str(env_name).strip()
        else _infer_env_name_from_python(candidate)
    )

    reg_path = _resolve_registry_path(registry_path)
    registry_data, _ = _read_registry(reg_path)
    entry = {"name": resolved_name, "path": str(candidate)}
    registry_data[canonical_role] = entry
    _write_registry(reg_path, registry_data)

    missing_pkgs = _check_env_missing_packages(
        candidate,
        ROLE_SPECS[canonical_role].get("required_imports"),
    )

    return {
        "ok": True,
        "role": canonical_role,
        "name": resolved_name,
        "path": str(candidate),
        "valid": candidate.is_file(),
        "missing_packages": missing_pkgs,
        "entry": entry,
        "registry_path": str(reg_path),
    }


def provision_environment(
    role_key: str,
    on_log: Callable[[str], None] | None = None,
    registry_path: Path | None = None,
    *,
    env_name: str | None = None,
    python_version: str = "3.10",
) -> dict[str, Any]:
    """
    Non-interactively create a Conda environment, install required packages, and register it.
    """
    canonical_role = normalize_role_key(role_key)
    spec = ROLE_SPECS[canonical_role]
    target_env_name = (
        str(env_name).strip()
        if env_name is not None and str(env_name).strip()
        else str(spec["default_env_name"])
    )
    packages: list[str] = list(spec["packages"])
    commands: list[list[str]] = []

    conda_bin = _find_conda_executable() or "conda"
    conda_ok, existing_envs = _discover_conda_envs()
    existing_by_name = {item["name"]: item for item in existing_envs}

    if target_env_name not in existing_by_name:
        create_cmd = [conda_bin, "create", "-n", target_env_name, f"python={python_version}", "-y"]
        commands.append(create_cmd)
        _emit_log(on_log, f"Creating Conda environment '{target_env_name}' (Python {python_version})...")
        try:
            proc_create = subprocess.run(
                create_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            err = f"Failed to execute conda create: {exc}"
            _emit_log(on_log, err)
            return {
                "ok": False,
                "role": canonical_role,
                "env_name": target_env_name,
                "python_path": None,
                "commands": commands,
                "error": err,
            }
        if proc_create.returncode != 0:
            err = proc_create.stderr.strip() or f"conda create failed with code {proc_create.returncode}"
            _emit_log(on_log, err)
            return {
                "ok": False,
                "role": canonical_role,
                "env_name": target_env_name,
                "python_path": None,
                "commands": commands,
                "error": err,
            }

    pip_cmd = [conda_bin, "run", "-n", target_env_name, "pip", "install", *packages]
    commands.append(pip_cmd)
    _emit_log(
        on_log,
        f"Installing packages for role '{canonical_role}' into '{target_env_name}': {', '.join(packages)}",
    )
    try:
        proc_pip = subprocess.run(
            pip_cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        err = f"Failed to execute conda run pip install: {exc}"
        _emit_log(on_log, err)
        return {
            "ok": False,
            "role": canonical_role,
            "env_name": target_env_name,
            "python_path": None,
            "commands": commands,
            "error": err,
        }

    if proc_pip.returncode != 0:
        err = proc_pip.stderr.strip() or f"pip install failed with code {proc_pip.returncode}"
        _emit_log(on_log, err)
        return {
            "ok": False,
            "role": canonical_role,
            "env_name": target_env_name,
            "python_path": None,
            "commands": commands,
            "error": err,
        }

    _, refreshed_envs = _discover_conda_envs()
    resolved_py: str | None = None
    for item in refreshed_envs:
        if item["name"] == target_env_name:
            resolved_py = item["python_path"]
            break

    if not resolved_py:
        return {
            "ok": False, "role": canonical_role, "env_name": target_env_name, "python_path": None,
            "commands": commands, "error": f"Conda did not report a Python interpreter for '{target_env_name}'.",
        }

    mapping = map_environment(
        canonical_role,
        resolved_py,
        env_name=target_env_name,
        registry_path=registry_path,
    )
    _emit_log(on_log, f"Registered '{canonical_role}' -> {resolved_py}.")

    dali_patch_result: dict[str, Any] | None = None
    if canonical_role == "lightning-pose" and _detect_wsl2():
        dali_patch_result = set_wsl2_dali_patch(enable=True, registry_path=registry_path)
        if dali_patch_result.get("ok"):
            _emit_log(
                on_log,
                f"WSL2 detected: automatically applied NVIDIA DALI CPU video reader patch to '{target_env_name}'.",
            )
        elif dali_patch_result.get("error"):
            _emit_log(
                on_log,
                f"WSL2 DALI patch note: {dali_patch_result['error']}",
            )

    return {
        "ok": True,
        "role": canonical_role,
        "env_name": target_env_name,
        "python_path": resolved_py,
        "mapping": mapping,
        "dali_patch": dali_patch_result,
        "commands": commands,
        "error": None,
    }


_GENERIC_GPU_READER_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)video\s*=\s*fn\.readers\.video\(\s*\n"
    r"(?:[^\n]*\n){0,20}?[ \t]*device\s*=\s*[\"']gpu[\"'][^\n]*\n"
    r"(?:[^\n]*\n){0,20}?[ \t]*\)\s*\n"
    r"[ \t]*orig_size\s*=\s*fn\.shapes\(video\)"
)


def detect_dali_patch_state(source_text: str) -> str:
    """Classify the state of ``lightning_pose/data/dali.py`` source text."""
    if CORRECT_DALI_PATCH_BLOCK in source_text:
        return "patched"
    if "fn.experimental.readers.video(" in source_text and (
        'device="cpu"' in source_text or "device='cpu'" in source_text
    ):
        return "patched"
    if WRONG_DALI_PATCH_BLOCK in source_text:
        return "wrong_patch"
    if ORIGINAL_DALI_BLOCK in source_text:
        return "original"
    if _GENERIC_GPU_READER_RE.search(source_text):
        return "original"
    return "unknown"


def _locate_lightning_pose_dali_py(
    registry_path: Path,
    explicit_dali_py: Path | None = None,
) -> tuple[Path | None, str | None]:
    if explicit_dali_py is not None:
        p = Path(explicit_dali_py)
        if p.is_file():
            return p, None
        return p, f"Specified dali.py path does not exist: {p}"

    registry_data, reg_err = _read_registry(registry_path)
    if reg_err:
        return None, reg_err

    lp_entry = registry_data.get("lightning-pose")
    if not isinstance(lp_entry, dict) or not lp_entry.get("path"):
        return None, "Role 'lightning-pose' is not mapped in the environment registry."

    py_path = Path(str(lp_entry["path"]))
    if py_path.parent.name.lower() in {"bin", "scripts"}:
        env_root = py_path.parent.parent
    else:
        env_root = py_path.parent

    # 1. Direct filesystem lookup inside standard Conda site-packages layouts
    candidates: list[Path] = []
    posix_lib = env_root / "lib"
    if posix_lib.is_dir():
        candidates.extend(
            sorted(posix_lib.glob("python*/site-packages/lightning_pose/data/dali.py"))
        )
    win_site = env_root / "Lib" / "site-packages" / "lightning_pose" / "data" / "dali.py"
    if win_site.is_file():
        candidates.append(win_site)

    for candidate in candidates:
        if candidate.is_file():
            return candidate, None

    # 2. Fallback to querying importlib inside the mapped interpreter (for editable installs)
    if py_path.is_file():
        try:
            proc = subprocess.run(
                [
                    str(py_path),
                    "-c",
                    (
                        "import importlib.util; "
                        "s = importlib.util.find_spec('lightning_pose.data.dali'); "
                        "print(s.origin if s and s.origin else '')"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                origin = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
                if origin and Path(origin).is_file():
                    return Path(origin), None
        except (OSError, subprocess.TimeoutExpired):
            pass

    return None, f"Could not locate lightning_pose/data/dali.py under '{env_root}'."


def get_wsl2_dali_status(
    registry_path: Path | None = None,
    *,
    dali_py_path: Path | None = None,
) -> dict[str, Any]:
    """
    Inspect whether the mapped ``lightning-pose`` environment has the WSL2 DALI CPU patch applied.
    """
    reg_path = _resolve_registry_path(registry_path)
    dali_path, loc_err = _locate_lightning_pose_dali_py(reg_path, explicit_dali_py=dali_py_path)
    is_wsl2 = _detect_wsl2()

    if dali_path is None or not dali_path.is_file():
        state = (
            "unmapped"
            if loc_err and "not mapped" in loc_err
            else "not_found"
        )
        return {
            "ok": False,
            "available": False,
            "patched": False,
            "state": state,
            "dali_py_path": str(dali_path) if dali_path else None,
            "is_wsl2": is_wsl2,
            "message": loc_err or "lightning_pose/data/dali.py was not found.",
        }

    text = dali_path.read_text(encoding="utf-8")
    state = detect_dali_patch_state(text)
    messages = {
        "patched": (
            "WSL2 patch active: DALI uses fn.experimental.readers.video(device='cpu') "
            "with explicit FLOAT cast and GPU transfer."
        ),
        "original": "Unpatched: DALI uses default fn.readers.video(device='gpu') NVDEC reader.",
        "wrong_patch": (
            "Legacy incompatible patch detected: fn.readers.video(device='cpu') is unsupported; "
            "apply the WSL2 patch to upgrade to fn.experimental.readers.video."
        ),
        "unknown": "Unrecognized dali.py video reader block; manual inspection required.",
    }
    return {
        "ok": state in {"patched", "original", "wrong_patch"},
        "available": True,
        "patched": state == "patched",
        "state": state,
        "dali_py_path": str(dali_path),
        "is_wsl2": is_wsl2,
        "message": messages[state],
    }


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".dali_tmp_", suffix=".py")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        Path(tmp_name).replace(path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def set_wsl2_dali_patch(
    enable: bool,
    registry_path: Path | None = None,
    *,
    dali_py_path: Path | None = None,
) -> dict[str, Any]:
    """
    Apply (``enable=True``) or revert (``enable=False``) the WSL2 DALI video reader patch.
    """
    reg_path = _resolve_registry_path(registry_path)
    dali_path, loc_err = _locate_lightning_pose_dali_py(reg_path, explicit_dali_py=dali_py_path)

    if dali_path is None or not dali_path.is_file():
        state = "unmapped" if loc_err and "not mapped" in loc_err else "not_found"
        return {
            "ok": False,
            "patched": False,
            "state": state,
            "previous_state": state,
            "changed": False,
            "dali_py_path": str(dali_path) if dali_path else None,
            "error": loc_err or "lightning_pose/data/dali.py was not found.",
        }

    text = dali_path.read_text(encoding="utf-8")
    prev_state = detect_dali_patch_state(text)

    if prev_state == "unknown":
        return {
            "ok": False,
            "patched": False,
            "state": "unknown",
            "previous_state": "unknown",
            "changed": False,
            "dali_py_path": str(dali_path),
            "error": (
                f"Target video reader block was not recognized in {dali_path}; "
                "refusing to modify file."
            ),
        }

    if enable:
        if prev_state == "patched":
            return {
                "ok": True,
                "patched": True,
                "state": "patched",
                "previous_state": "patched",
                "changed": False,
                "dali_py_path": str(dali_path),
                "error": None,
            }
        source_block = ORIGINAL_DALI_BLOCK if prev_state == "original" else WRONG_DALI_PATCH_BLOCK
        if source_block in text:
            updated = text.replace(source_block, CORRECT_DALI_PATCH_BLOCK, 1)
        else:
            match = _GENERIC_GPU_READER_RE.search(text)
            if not match:
                return {
                    "ok": False,
                    "patched": False,
                    "state": "unknown",
                    "previous_state": prev_state,
                    "changed": False,
                    "dali_py_path": str(dali_path),
                    "error": f"Could not match GPU video reader block in {dali_path}.",
                }
            indent = match.group("indent")
            reindented = "\n".join(
                (indent + ln.lstrip()) if ln.strip() else ln
                for ln in CORRECT_DALI_PATCH_BLOCK.splitlines()
            )
            updated = text[: match.start()] + reindented + text[match.end() :]
        _atomic_write_text(dali_path, updated)
        return {
            "ok": True,
            "patched": True,
            "state": "patched",
            "previous_state": prev_state,
            "changed": True,
            "dali_py_path": str(dali_path),
            "error": None,
        }

    # enable is False -> revert to ORIGINAL_DALI_BLOCK
    if prev_state == "original":
        return {
            "ok": True,
            "patched": False,
            "state": "original",
            "previous_state": "original",
            "changed": False,
            "dali_py_path": str(dali_path),
            "error": None,
        }

    source_block = CORRECT_DALI_PATCH_BLOCK if prev_state == "patched" else WRONG_DALI_PATCH_BLOCK
    updated = text.replace(source_block, ORIGINAL_DALI_BLOCK, 1)
    _atomic_write_text(dali_path, updated)
    return {
        "ok": True,
        "patched": False,
        "state": "original",
        "previous_state": prev_state,
        "changed": True,
        "dali_py_path": str(dali_path),
        "error": None,
    }
