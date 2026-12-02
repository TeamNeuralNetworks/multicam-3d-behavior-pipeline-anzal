"""
Compute target profile definitions, persistence, and batch script generation.

This module defines portable execution profiles covering local workstations,
generic SSH servers, and institutional HPC clusters managed by Slurm, Sun Grid
Engine (SGE), PBS/Torque, or custom batch schedulers.
"""
from __future__ import annotations

import json
import logging
import os
import posixpath
import re
import shlex
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from behavior_pipeline.utils.path_utils import robust_resolve

logger = logging.getLogger(__name__)

VALID_PROFILE_KINDS: tuple[str, ...] = ("local", "ssh", "hpc")
VALID_SCHEDULERS: tuple[str, ...] = ("slurm", "sge", "pbs", "custom")
VALID_SESSION_MODES: tuple[str, ...] = ("auto", "slurm", "tmux", "nohup")

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:@/%-]+$")
_SAFE_JOB_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _quote_posix(value: str) -> str:
    """Quote a string for POSIX shells while keeping clean paths unquoted when safe."""
    text = str(value)
    if text and _SAFE_TOKEN_RE.match(text):
        return text
    return shlex.quote(text)


def _sanitize_job_name(job_name: str) -> str:
    """Return a scheduler-safe job identifier."""
    cleaned = _SAFE_JOB_NAME_RE.sub("_", str(job_name or "").strip()).strip("._-")
    return cleaned or "bp_job"


def _coerce_str_list(values: Any) -> list[str]:
    """Normalize an optional string or sequence into a clean list of non-empty strings."""
    if values is None:
        return []
    if isinstance(values, str):
        items = [line.strip() for line in values.splitlines()]
        return [item for item in items if item]
    if isinstance(values, Sequence):
        result: list[str] = []
        for item in values:
            text = str(item).strip()
            if text:
                result.append(text)
        return result
    text = str(values).strip()
    return [text] if text else []


@dataclass
class ComputeProfile:
    """Declarative specification for a local, SSH, or HPC compute target."""

    id: str
    name: str
    kind: str = "local"
    description: str = ""

    # SSH and HPC connection attributes
    host: str = ""
    port: int = 22
    user: str = ""
    ssh_key_path: str = ""
    use_control_master: bool = True
    session_mode: str = "auto"
    remote_data_root: str = ""
    remote_pipeline_root: str = ""
    env_activate: str = ""

    # HPC batch scheduler attributes (applicable when kind == "hpc")
    scheduler: str = "slurm"
    partition: str = ""
    account: str = ""
    qos: str = ""
    gpus: int = 1
    gpu_type: str | None = None
    cpus_per_task: int = 8
    mem_gb: int = 32
    walltime: str = "24:00:00"
    module_loads: list[str] = field(default_factory=list)
    extra_directives: list[str] = field(default_factory=list)
    custom_submit_cmd: str = ""
    custom_status_cmd: str = ""
    custom_cancel_cmd: str = ""

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip()
        if not self.id:
            raise ValueError("ComputeProfile 'id' must be a non-empty string.")

        self.name = str(self.name or self.id).strip()
        self.kind = str(self.kind or "local").strip().lower()
        if self.kind not in VALID_PROFILE_KINDS:
            raise ValueError(
                f"Invalid ComputeProfile kind '{self.kind}'. "
                f"Expected one of {VALID_PROFILE_KINDS}."
            )

        self.description = str(self.description or "").strip()
        self.host = str(self.host or "").strip()
        self.port = int(self.port if self.port is not None else 22)
        if self.port <= 0 or self.port > 65535:
            raise ValueError(f"SSH port must be in [1, 65535], received {self.port}.")

        self.user = str(self.user or "").strip()
        self.ssh_key_path = str(self.ssh_key_path or "").strip()
        self.use_control_master = bool(self.use_control_master)
        self.session_mode = str(self.session_mode or "auto").strip().lower()
        if self.session_mode not in VALID_SESSION_MODES:
            raise ValueError(
                f"Invalid ComputeProfile session_mode '{self.session_mode}'. "
                f"Expected one of {VALID_SESSION_MODES}."
            )
        self.remote_data_root = str(self.remote_data_root or "").strip()
        self.remote_pipeline_root = str(self.remote_pipeline_root or "").strip()
        self.env_activate = str(self.env_activate or "").strip()

        self.scheduler = str(self.scheduler or "slurm").strip().lower()
        if self.kind == "hpc" and self.scheduler not in VALID_SCHEDULERS:
            raise ValueError(
                f"Invalid HPC scheduler '{self.scheduler}'. "
                f"Expected one of {VALID_SCHEDULERS}."
            )

        self.partition = str(self.partition or "").strip()
        self.account = str(self.account or "").strip()
        self.qos = str(self.qos or "").strip()
        self.gpus = int(self.gpus if self.gpus is not None else 0)
        if self.gpus < 0:
            raise ValueError(f"GPU count cannot be negative, received {self.gpus}.")

        if self.gpu_type is not None:
            cleaned_gpu = str(self.gpu_type).strip()
            self.gpu_type = cleaned_gpu if cleaned_gpu else None

        self.cpus_per_task = int(self.cpus_per_task if self.cpus_per_task is not None else 8)
        if self.cpus_per_task <= 0:
            raise ValueError(
                f"cpus_per_task must be a positive integer, received {self.cpus_per_task}."
            )

        self.mem_gb = int(self.mem_gb if self.mem_gb is not None else 32)
        if self.mem_gb <= 0:
            raise ValueError(f"mem_gb must be a positive integer, received {self.mem_gb}.")

        self.walltime = str(self.walltime or "24:00:00").strip()
        self.module_loads = _coerce_str_list(self.module_loads)
        self.extra_directives = _coerce_str_list(self.extra_directives)
        self.custom_submit_cmd = str(self.custom_submit_cmd or "").strip()
        self.custom_status_cmd = str(self.custom_status_cmd or "").strip()
        self.custom_cancel_cmd = str(self.custom_cancel_cmd or "").strip()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the compute profile into a JSON/YAML-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ComputeProfile":
        """Construct a ComputeProfile from a raw configuration dictionary."""
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for ComputeProfile, received {type(data).__name__}.")

        known_fields = set(cls.__dataclass_fields__.keys())
        filtered: dict[str, Any] = {
            key: value for key, value in data.items() if key in known_fields
        }
        if "id" not in filtered and "name" in filtered:
            slug = _SAFE_JOB_NAME_RE.sub("_", str(filtered["name"]).strip().lower()).strip("_")
            filtered["id"] = slug or "profile"
        if "name" not in filtered and "id" in filtered:
            filtered["name"] = str(filtered["id"])
        return cls(**filtered)


def default_local_profile() -> ComputeProfile:
    """Return the built-in local workstation compute profile."""
    return ComputeProfile(
        id="local",
        name="Local Workstation",
        kind="local",
        description="Execute pipeline steps directly on the local machine.",
    )


def _default_user_profiles_path() -> Path:
    override = os.environ.get("BEHAVIOR_PIPELINE_PROFILES_PATH", "").strip()
    if override:
        return robust_resolve(override)
    return Path.home() / ".behavior_pipeline" / "compute_profiles.json"


def _resolve_config_path(config_path: Path | str | None) -> Path | None:
    if config_path is None:
        return None
    if isinstance(config_path, Path) and config_path.is_absolute():
        return config_path
    return robust_resolve(str(config_path))


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        loaded = json.loads(text)
        return loaded if isinstance(loaded, dict) else {}


def _write_yaml_dict(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".cfg_tmp_", suffix=".yml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            try:
                import yaml

                yaml.dump(payload, handle, default_flow_style=False, sort_keys=False)
            except ImportError:
                json.dump(payload, handle, indent=2)
        Path(tmp_name).replace(path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".profiles_tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        Path(tmp_name).replace(path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_compute_profiles(
    config_path: Path | str | None = None,
    *,
    user_store_path: Path | None = None,
) -> list[ComputeProfile]:
    """
    Load configured compute profiles from the user store and optional project config.

    A built-in ``local`` profile is guaranteed to be present in the returned list.
    When ``config_path`` is provided and contains ``compute.profiles``, entries in
    ``config.yml`` take precedence over entries with matching ``id`` values in
    ``~/.behavior_pipeline/compute_profiles.json``.
    """
    by_id: dict[str, ComputeProfile] = {"local": default_local_profile()}
    order: list[str] = ["local"]

    store_path = (
        Path(user_store_path)
        if user_store_path is not None
        else _default_user_profiles_path()
    )
    if store_path.is_file():
        try:
            raw_json = json.loads(store_path.read_text(encoding="utf-8"))
            entries = raw_json.get("profiles", raw_json) if isinstance(raw_json, dict) else raw_json
            if isinstance(entries, list):
                for item in entries:
                    if not isinstance(item, Mapping):
                        continue
                    prof = ComputeProfile.from_dict(item)
                    if prof.id == "local":
                        prof.kind = "local"
                    by_id[prof.id] = prof
                    if prof.id not in order:
                        order.append(prof.id)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse user compute profile store %s: %s", store_path, exc)

    resolved_cfg = _resolve_config_path(config_path)
    if resolved_cfg is not None and resolved_cfg.is_file():
        try:
            cfg_data = _read_yaml_dict(resolved_cfg)
            compute_section = cfg_data.get("compute") or {}
            cfg_profiles = compute_section.get("profiles") if isinstance(compute_section, Mapping) else None
            if isinstance(cfg_profiles, list):
                for item in cfg_profiles:
                    if not isinstance(item, Mapping):
                        continue
                    prof = ComputeProfile.from_dict(item)
                    if prof.id == "local":
                        prof.kind = "local"
                    by_id[prof.id] = prof
                    if prof.id not in order:
                        order.append(prof.id)
        except Exception as exc:
            logger.warning("Failed to read compute.profiles from %s: %s", resolved_cfg, exc)

    if "local" not in by_id:
        by_id["local"] = default_local_profile()
        order.insert(0, "local")

    return [by_id[pid] for pid in order if pid in by_id]


def save_compute_profiles(
    profiles: Sequence[ComputeProfile | Mapping[str, Any]],
    config_path: Path | str | None = None,
    *,
    user_store_path: Path | None = None,
) -> None:
    """
    Persist compute profiles to the user JSON registry and optional project config.yml.

    The built-in ``local`` profile is always preserved. When ``config_path`` is
    supplied, profiles are also written under ``compute.profiles`` in that YAML
    configuration file without disturbing unrelated configuration keys.
    """
    normalized: list[ComputeProfile] = []
    seen_ids: set[str] = set()

    for raw in profiles:
        prof = raw if isinstance(raw, ComputeProfile) else ComputeProfile.from_dict(raw)
        if prof.id == "local":
            prof.kind = "local"
        if prof.id in seen_ids:
            # Replace prior entry in place to preserve ordering
            normalized = [existing if existing.id != prof.id else prof for existing in normalized]
        else:
            normalized.append(prof)
            seen_ids.add(prof.id)

    if "local" not in seen_ids:
        normalized.insert(0, default_local_profile())

    serialized = [prof.to_dict() for prof in normalized]

    store_path = (
        Path(user_store_path)
        if user_store_path is not None
        else _default_user_profiles_path()
    )
    _atomic_write_json(store_path, {"version": 1, "profiles": serialized})

    resolved_cfg = _resolve_config_path(config_path)
    if resolved_cfg is not None:
        cfg_data: dict[str, Any] = {}
        if resolved_cfg.is_file():
            cfg_data = _read_yaml_dict(resolved_cfg)
        compute_section = cfg_data.get("compute")
        if not isinstance(compute_section, dict):
            compute_section = {}
            cfg_data["compute"] = compute_section
        compute_section["profiles"] = serialized
        _write_yaml_dict(resolved_cfg, cfg_data)


def get_compute_profile(
    profile_id: str,
    config_path: Path | str | None = None,
    *,
    user_store_path: Path | None = None,
) -> ComputeProfile:
    """Retrieve a single ComputeProfile by identifier or raise KeyError."""
    profiles = load_compute_profiles(config_path=config_path, user_store_path=user_store_path)
    for prof in profiles:
        if prof.id == profile_id:
            return prof
    raise KeyError(f"ComputeProfile '{profile_id}' was not found.")


def _normalize_directive(line: str, prefix: str) -> str:
    stripped = line.strip()
    if stripped.startswith(prefix):
        return stripped
    return f"{prefix} {stripped}"


def render_scheduler_script(
    profile: ComputeProfile | Mapping[str, Any],
    steps: list[str],
    remote_config_path: str,
    job_name: str = "bp_job",
    extra_cli_args: list[str] | None = None,
    *,
    step_cli_args: list[list[str]] | None = None,
    exit_path: str | None = None,
    batch_log_path: str | None = None,
) -> str:
    """
    Generate a POSIX batch submission script for Slurm, SGE, PBS, or custom execution.

    Parameters
    ----------
    profile : ComputeProfile | Mapping[str, Any]
        Target compute profile containing scheduler resource allocations and environment setup.
    steps : list[str]
        Ordered pipeline steps to execute sequentially via ``behavior-pipeline step``.
    remote_config_path : str
        Path to ``config.yml`` on the remote execution filesystem.
    job_name : str, optional
        Scheduler job identifier, by default ``"bp_job"``.
    extra_cli_args : list[str] | None, optional
        Additional CLI flags appended to each ``behavior-pipeline step`` invocation.

    Returns
    -------
    str
        Complete UTF-8 shell script with LF line endings and ``set -euo pipefail``.
    """
    prof = profile if isinstance(profile, ComputeProfile) else ComputeProfile.from_dict(profile)

    cleaned_steps = [str(s).strip() for s in steps if str(s).strip()]
    if not cleaned_steps:
        raise ValueError("At least one pipeline step is required to render a scheduler script.")
    if not str(remote_config_path or "").strip():
        raise ValueError("remote_config_path must be a non-empty string.")

    safe_job = _sanitize_job_name(job_name)
    log_dir = (
        posixpath.join(prof.remote_data_root.rstrip("/"), "slurm_logs")
        if prof.remote_data_root
        else "slurm_logs"
    )

    lines: list[str] = ["#!/usr/bin/env bash"]

    scheduler = prof.scheduler if prof.kind == "hpc" else "ssh"
    if prof.kind == "hpc" and scheduler == "slurm":
        lines.append(f"#SBATCH --job-name={safe_job}")
        if prof.partition:
            lines.append(f"#SBATCH --partition={prof.partition}")
        if prof.account:
            lines.append(f"#SBATCH --account={prof.account}")
        if prof.qos:
            lines.append(f"#SBATCH --qos={prof.qos}")
        if prof.gpus > 0:
            if prof.gpu_type:
                lines.append(f"#SBATCH --gres=gpu:{prof.gpu_type}:{prof.gpus}")
            else:
                lines.append(f"#SBATCH --gres=gpu:{prof.gpus}")
        lines.append(f"#SBATCH --cpus-per-task={prof.cpus_per_task}")
        lines.append(f"#SBATCH --mem={prof.mem_gb}G")
        lines.append(f"#SBATCH --time={prof.walltime}")
        lines.append(f"#SBATCH --output={_quote_posix(f'{log_dir}/{safe_job}_%j.out')}")
        lines.append(f"#SBATCH --error={_quote_posix(f'{log_dir}/{safe_job}_%j.err')}")
        for directive in prof.extra_directives:
            lines.append(_normalize_directive(directive, "#SBATCH"))

    elif prof.kind == "hpc" and scheduler == "sge":
        lines.append(f"#$ -N {safe_job}")
        lines.append("#$ -cwd")
        lines.append("#$ -j y")
        if prof.partition:
            lines.append(f"#$ -q {prof.partition}")
        if prof.account:
            lines.append(f"#$ -P {prof.account}")
        if prof.gpus > 0:
            lines.append(f"#$ -l gpu={prof.gpus}")
            if prof.gpu_type:
                lines.append(f"#$ -l gpu_type={prof.gpu_type}")
        lines.append(f"#$ -pe smp {prof.cpus_per_task}")
        lines.append(f"#$ -l h_vmem={prof.mem_gb}G")
        lines.append(f"#$ -l h_rt={prof.walltime}")
        lines.append(f"#$ -o {_quote_posix(batch_log_path) if batch_log_path else f'{log_dir}/{safe_job}_$JOB_ID.out'}")
        for directive in prof.extra_directives:
            lines.append(_normalize_directive(directive, "#$"))

    elif prof.kind == "hpc" and scheduler == "pbs":
        lines.append(f"#PBS -N {safe_job}")
        if prof.partition:
            lines.append(f"#PBS -q {prof.partition}")
        if prof.account:
            lines.append(f"#PBS -A {prof.account}")
        select_parts = [
            "1",
            f"ncpus={prof.cpus_per_task}",
            f"mem={prof.mem_gb}gb",
        ]
        if prof.gpus > 0:
            select_parts.append(f"ngpus={prof.gpus}")
            if prof.gpu_type:
                select_parts.append(f"gpu_type={prof.gpu_type}")
        lines.append(f"#PBS -l select={':'.join(select_parts)}")
        lines.append(f"#PBS -l walltime={prof.walltime}")
        lines.append("#PBS -j oe")
        lines.append(f"#PBS -o {_quote_posix(batch_log_path or f'{log_dir}/{safe_job}.out')}")
        for directive in prof.extra_directives:
            lines.append(_normalize_directive(directive, "#PBS"))

    else:
        for directive in prof.extra_directives:
            lines.append(directive.strip())

    lines.append("")
    lines.append("set -euo pipefail")
    if exit_path:
        record_exit = f'rc=$?; printf "%s\\n" "$rc" > {_quote_posix(exit_path)}'
        lines.append(f"trap {shlex.quote(record_exit)} EXIT")
    lines.append("")

    if prof.module_loads:
        for mod in prof.module_loads:
            lines.append(f"module load {_quote_posix(mod)}")
        lines.append("")

    if prof.env_activate:
        if "conda activate" in prof.env_activate:
            lines.append(
                'if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)"; fi'
            )
        lines.append(prof.env_activate)
        lines.append("")

    if prof.remote_pipeline_root:
        lines.append(f"cd {_quote_posix(prof.remote_pipeline_root)}")
        lines.append("")

    quoted_cfg = _quote_posix(str(remote_config_path).strip())
    if step_cli_args is not None and len(step_cli_args) != len(cleaned_steps):
        raise ValueError("Provide one argument list for each pipeline step.")
    for index, step_name in enumerate(cleaned_steps):
        args = step_cli_args[index] if step_cli_args is not None else (extra_cli_args or [])
        formatted_extra = "".join(f" {_quote_posix(str(arg))}" for arg in args if str(arg).strip())
        quoted_step = _quote_posix(step_name)
        lines.append(f"behavior-pipeline step {quoted_step} --config {quoted_cfg}{formatted_extra}")

    lines.append("")
    return "\n".join(lines)


def build_tmux_attach_command(
    profile: ComputeProfile | Mapping[str, Any],
    tmux_session: str,
) -> str:
    """
    Construct an interactive SSH terminal command to attach to a remote tmux session.

    Returns e.g. ``ssh -t -p 22 [-i <key>] <user@host> "tmux attach -t <tmux_session>"``.
    """
    prof = profile if isinstance(profile, ComputeProfile) else ComputeProfile.from_dict(profile)
    session = str(tmux_session or "").strip()
    if not session:
        raise ValueError("tmux_session must be a non-empty string.")
    quoted_session = _quote_posix(session)
    if prof.kind == "local":
        return f"tmux attach -t {quoted_session}"
    if not prof.host:
        raise ValueError(f"ComputeProfile '{prof.id}' has no SSH 'host' configured.")

    from behavior_pipeline.compute.ssh_sync import _identity_path, _posix_tool, control_socket_path

    target = f"{prof.user}@{prof.host}" if prof.user else prof.host
    parts: list[str] = ["ssh", "-t", "-p", str(prof.port)]
    if prof.use_control_master:
        parts.extend(["-S", control_socket_path(prof)])
    if os.name == "nt":
        if prof.ssh_key_path:
            parts.extend(["-i", _identity_path(prof.ssh_key_path)])
        return subprocess.list2cmdline(_posix_tool([*parts, target, f"tmux attach -t {quoted_session}"]))
    if prof.ssh_key_path:
        key_raw = (
            prof.ssh_key_path
            if prof.ssh_key_path.startswith("~/")
            else os.path.expanduser(prof.ssh_key_path)
        )
        if key_raw.startswith("~/") and _SAFE_TOKEN_RE.match(key_raw[2:]):
            quoted_key = key_raw
        else:
            quoted_key = _quote_posix(key_raw)
        parts.extend(["-i", quoted_key])
    parts.append(_quote_posix(target))
    parts.append(f'"tmux attach -t {quoted_session}"')
    return " ".join(parts)
