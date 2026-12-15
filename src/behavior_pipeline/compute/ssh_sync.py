"""
SSH connection multiplexing, rsync data transfer, untracked trial selection,
and remote video cleanup utilities for distributed pipeline execution.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import csv
import inspect
import json
import logging
import math
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from behavior_pipeline.compute.env_manager import ROLE_SPECS, normalize_role_key
from behavior_pipeline.compute.profiles import ComputeProfile
from behavior_pipeline.core.pose_quality import (
    DEFAULT_MAX_REPROJECTION_ERROR_PX, pose3d_quality, supported_observation, verified_pose3d_record,
)
from behavior_pipeline.utils.file_io import file_digest
from behavior_pipeline.utils.path_utils import (
    RESERVED_DIRECTORIES,
    configured_trial_selectors,
    get_configured_trial_dirs,
    robust_resolve,
    trial_pose3d_dir,
)

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mkv", ".mov")
_SAFE_MODEL_TAG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FORBIDDEN_REMOTE_ROOTS: frozenset[str] = frozenset(
    {"/", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64", "/opt", "/proc", "/root", "/run", "/sbin", "/scratch", "/srv", "/sys", "/tmp", "/usr", "/var"}
)


def _ensure_profile(profile: ComputeProfile | Mapping[str, Any]) -> ComputeProfile:
    return profile if isinstance(profile, ComputeProfile) else ComputeProfile.from_dict(profile)


def _emit_log(on_log: Callable[[str], None] | None, message: str) -> None:
    logger.info("%s", message)
    if on_log is not None:
        on_log(message)


def validate_remote_data_root(remote_data_root: str) -> str:
    """Validate that a remote POSIX data root is absolute and safely scoped."""
    raw = str(remote_data_root or "").strip()
    if not raw:
        raise ValueError("Profile 'remote_data_root' must be configured for remote operations.")
    normalized = posixpath.normpath(raw)
    if not normalized.startswith("/"):
        raise ValueError(
            f"Profile 'remote_data_root' must be an absolute POSIX path, received '{raw}'."
        )
    parts = [segment for segment in normalized.split("/") if segment]
    if normalized in _FORBIDDEN_REMOTE_ROOTS or len(parts) < 2:
        raise ValueError(
            f"Refusing to operate on shallow or system-level remote_data_root '{normalized}'."
        )
    return normalized


def validate_model_tag(model_tag: str) -> str:
    """Validate that a model tag is a single safe directory token."""
    cleaned = str(model_tag or "").strip()
    if not cleaned or not _SAFE_MODEL_TAG_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid model_tag '{model_tag}'. Expected alphanumeric/underscore/hyphen characters only."
        )
    return cleaned


def remote_target(profile: ComputeProfile | Mapping[str, Any]) -> str:
    """Construct the ``[user@]host`` target specifier for SSH and rsync."""
    prof = _ensure_profile(profile)
    if prof.kind == "local":
        raise ValueError("Cannot build an SSH target string for a 'local' compute profile.")
    if not prof.host:
        raise ValueError(f"ComputeProfile '{prof.id}' has no SSH 'host' configured.")
    return f"{prof.user}@{prof.host}" if prof.user else prof.host


def _posix_tool(command: list[str]) -> list[str]:
    """Run SSH and rsync in the default WSL distribution on Windows."""
    return ["wsl.exe", "--exec", *command] if os.name == "nt" else command


def _identity_path(path: str) -> str:
    if os.name == "nt" and not path.startswith("~/"):
        return _format_local_rsync_path(Path(path).expanduser())
    return path if os.name == "nt" else os.path.expanduser(path)


def control_socket_path(profile: ComputeProfile | Mapping[str, Any]) -> str:
    """Return a deterministic, length-bounded POSIX ControlMaster socket path."""
    prof = _ensure_profile(profile)
    ident = f"{prof.user}@{prof.host}:{prof.port}"
    digest = hashlib.sha1(ident.encode("utf-8")).hexdigest()[:12]
    user_slug = re.sub(r"[^A-Za-z0-9_-]+", "", prof.user)[:16] or "ssh"
    return f"/tmp/bp_ctl_{user_slug}_{digest}"


def build_ssh_options(
    profile: ComputeProfile | Mapping[str, Any],
    *,
    socket_path: str | None = None,
) -> list[str]:
    """Construct standard non-interactive OpenSSH CLI flags for a ComputeProfile."""
    prof = _ensure_profile(profile)
    opts: list[str] = ["-p", str(prof.port)]
    if prof.ssh_key_path:
        expanded_key = _identity_path(prof.ssh_key_path)
        opts.extend(["-i", expanded_key])
    if prof.use_control_master:
        sock = socket_path or control_socket_path(prof)
        opts.extend(
            [
                "-o",
                "ControlMaster=auto",
                "-o",
                f"ControlPath={sock}",
                "-o",
                "ControlPersist=12h",
            ]
        )
    opts.extend(
        [
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ConnectTimeout=15",
        ]
    )
    return opts


def interactive_login_command(
    profile: ComputeProfile | Mapping[str, Any],
    *,
    socket_path: str | None = None,
) -> str:
    """
    Return the user-runnable terminal command to authenticate an OpenSSH ControlMaster
    session supporting password and institutional 2FA/Duo prompts (12h persistence).
    """
    prof = _ensure_profile(profile)
    if prof.kind == "local" or not prof.host:
        return ""
    target = remote_target(prof)
    sock = socket_path or control_socket_path(prof)
    parts: list[str] = [
        "ssh",
        "-MNf",
        "-o",
        "ControlPersist=12h",
        "-S",
        sock,
        "-p",
        str(prof.port),
    ]
    if prof.ssh_key_path:
        parts.extend(["-i", prof.ssh_key_path if prof.ssh_key_path.startswith("~/") else _identity_path(prof.ssh_key_path)])
    parts.append(target)
    if os.name == "nt":
        return subprocess.list2cmdline(_posix_tool(parts))
    return " ".join(shlex.quote(part) for part in parts)


def check_master_connection(
    profile: ComputeProfile | Mapping[str, Any],
    *,
    socket_path: str | None = None,
) -> dict[str, Any]:
    """
    Inspect OpenSSH ControlMaster socket health and probe remote non-interactive connectivity.
    """
    prof = _ensure_profile(profile)
    if prof.kind == "local":
        return {
            "ok": True,
            "profile_id": prof.id,
            "kind": prof.kind,
            "connected": True,
            "multiplex_active": False,
            "socket_path": "",
            "interactive_login_cmd": "",
            "tmux_available": shutil.which("tmux") is not None,
            "scheduler_available": True,
            "message": "Local execution profile active.",
        }

    if not prof.host:
        return {
            "ok": False,
            "profile_id": prof.id,
            "kind": prof.kind,
            "connected": False,
            "multiplex_active": False,
            "socket_path": "",
            "interactive_login_cmd": "",
            "tmux_available": False,
            "scheduler_available": False,
            "message": "SSH host is not configured.",
        }

    target = remote_target(prof)
    sock = socket_path or control_socket_path(prof)
    login_cmd = interactive_login_command(prof, socket_path=sock)

    multiplex_active = False
    if prof.use_control_master:
        check_cmd = ["ssh", "-p", str(prof.port), "-S", sock, "-O", "check", target]
        try:
            proc_check = subprocess.run(
                _posix_tool(check_cmd), capture_output=True, text=True, timeout=10, check=False,
            )
            multiplex_active = proc_check.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            pass

    scheduler = _expected_scheduler_binary(prof)
    scheduler_probe = f"command -v {shlex.quote(scheduler)} >/dev/null 2>&1" if scheduler else "true"
    probe_cmd = (
        "command -v tmux >/dev/null 2>&1 && echo TMUX_YES || echo TMUX_NO; "
        f"{scheduler_probe} && echo SCHEDULER_YES || echo SCHEDULER_NO"
    )
    probe_res = ssh_exec(prof, probe_cmd, socket_path=sock, timeout=10)
    connected = bool(probe_res["ok"])
    stdout = probe_res.get("stdout") or ""
    tmux_available = "TMUX_YES" in stdout
    scheduler_available = "SCHEDULER_YES" in stdout

    if connected and multiplex_active:
        msg = "Connected (multiplexed SSH session active)."
    elif connected:
        msg = "Connected via non-interactive SSH."
    else:
        err_detail = (probe_res.get("stderr") or "").strip()
        msg = (
            f"Not connected: {err_detail}"
            if err_detail
            else "Not connected. Authenticate once in your terminal if 2FA or password login is required."
        )

    return {
        "ok": True,
        "profile_id": prof.id,
        "kind": prof.kind,
        "connected": connected,
        "multiplex_active": multiplex_active,
        "socket_path": sock,
        "interactive_login_cmd": login_cmd,
        "tmux_available": tmux_available,
        "scheduler_available": scheduler_available,
        "message": msg,
    }


def open_master_connection(
    profile: ComputeProfile | Mapping[str, Any],
    *,
    socket_path: str | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Establish a multiplexed OpenSSH ControlMaster background connection."""
    prof = _ensure_profile(profile)
    target = remote_target(prof)
    sock = socket_path or control_socket_path(prof)
    if not prof.use_control_master:
        return {"ok": False, "stderr": "SSH multiplexing is disabled for this profile.", "socket_path": sock}
    opts = build_ssh_options(prof, socket_path=sock)
    cmd = ["ssh", *opts, "-nNf", target]
    try:
        proc = subprocess.run(
            _posix_tool(cmd),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "socket_path": sock,
            "command": cmd,
            "returncode": proc.returncode,
            "stdout": _ssh_text(proc.stdout).strip(),
            "stderr": _ssh_text(proc.stderr).strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "socket_path": sock,
            "command": cmd,
            "returncode": -1,
            "stdout": "",
            "stderr": _transport_error(exc),
        }


def close_master_connection(
    profile: ComputeProfile | Mapping[str, Any],
    *,
    socket_path: str | None = None,
    timeout: int = 15,
) -> dict[str, Any]:
    """Close an active OpenSSH ControlMaster socket if present."""
    prof = _ensure_profile(profile)
    target = remote_target(prof)
    sock = socket_path or control_socket_path(prof)
    cmd = ["ssh", "-p", str(prof.port), "-S", sock, "-O", "exit", target]
    try:
        proc = subprocess.run(
            _posix_tool(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "socket_path": sock,
            "command": cmd,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "socket_path": sock,
            "command": cmd,
            "returncode": -1,
            "stderr": str(exc),
        }


def ssh_exec(
    profile: ComputeProfile | Mapping[str, Any],
    remote_cmd: str,
    *,
    socket_path: str | None = None,
    timeout: int = 120,
    check: bool = False,
    stdin_text: str | None = None,
) -> dict[str, Any]:
    """Execute a shell command on a remote SSH/HPC profile and capture output."""
    prof = _ensure_profile(profile)
    target = remote_target(prof)
    opts = build_ssh_options(prof, socket_path=socket_path)
    cmd = ["ssh", *opts, target, remote_cmd]
    try:
        proc = subprocess.run(
            _posix_tool(cmd),
            input=stdin_text.encode("utf-8") if stdin_text is not None else None,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        result = {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": _ssh_text(proc.stdout),
            "stderr": _ssh_text(proc.stderr),
            "command": cmd,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        result = {
            "ok": False,
            "returncode": -1,
            "stdout": "",
            "stderr": _transport_error(exc),
            "command": cmd,
        }

    if check and not result["ok"]:
        raise RuntimeError(
            f"Remote SSH command failed (exit {result['returncode']}): {result['stderr'].strip()}"
        )
    return result


def _ssh_text(value: str | bytes) -> str:
    if isinstance(value, bytes):
        encoding = "utf-16-le" if b"\x00" in value[:32] else "utf-8"
        return value.decode(encoding, errors="replace")
    return value


def _transport_error(exc: Exception) -> str:
    if os.name == "nt" and isinstance(exc, FileNotFoundError):
        return "Windows remote compute requires a default WSL distribution with SSH and rsync installed."
    return str(exc)


def parse_df_pk_output(df_stdout: str) -> dict[str, Any]:
    """Parse POSIX ``df -Pk`` output into total, used, and available byte counts."""
    lines = [line.strip() for line in (df_stdout or "").splitlines() if line.strip()]
    if len(lines) < 2:
        return {"free_bytes": None, "free_gb": None, "total_bytes": None, "used_percent": None}

    # POSIX df -P guarantees one filesystem record per line after the header
    tokens = lines[-1].split()
    if len(tokens) < 5:
        return {"free_bytes": None, "free_gb": None, "total_bytes": None, "used_percent": None}

    try:
        total_kb = int(tokens[1])
        avail_kb = int(tokens[3])
        cap_raw = tokens[4].rstrip("%")
        used_pct = float(cap_raw) if cap_raw.isdigit() else None
        free_bytes = avail_kb * 1024
        total_bytes = total_kb * 1024
        return {
            "free_bytes": free_bytes,
            "free_gb": round(free_bytes / (1024 ** 3), 2),
            "total_bytes": total_bytes,
            "used_percent": used_pct,
        }
    except ValueError:
        return {"free_bytes": None, "free_gb": None, "total_bytes": None, "used_percent": None}


def _expected_scheduler_binary(profile: ComputeProfile) -> str | None:
    if profile.session_mode == "slurm":
        return "sbatch"
    if profile.session_mode in {"tmux", "nohup"}:
        return profile.session_mode
    if profile.kind != "hpc":
        return None
    if profile.scheduler == "slurm":
        return "sbatch"
    if profile.scheduler in {"sge", "pbs"}:
        return "qsub"
    if profile.scheduler == "custom" and profile.custom_submit_cmd:
        parts = shlex.split(profile.custom_submit_cmd)
        return parts[0] if parts else None
    return None


def test_compute_profile(
    profile: ComputeProfile | Mapping[str, Any],
    *,
    timeout: int = 30,
) -> dict[str, Any]:
    """
    Validate connectivity, disk capacity, GPUs, scheduler CLI, and pipeline installation.

    Supports both ``local`` and remote (``ssh`` / ``hpc``) profiles.
    """
    prof = _ensure_profile(profile)
    errors: list[str] = []

    if prof.kind == "local":
        usage = shutil.disk_usage(Path.cwd())
        bp_path = shutil.which("behavior-pipeline")
        gpus: list[str] = []
        if shutil.which("nvidia-smi"):
            try:
                gpu_proc = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if gpu_proc.returncode == 0:
                    gpus = [ln.strip() for ln in gpu_proc.stdout.splitlines() if ln.strip()]
            except (OSError, subprocess.TimeoutExpired):
                pass
        return {
            "ok": True,
            "profile_id": prof.id,
            "kind": prof.kind,
            "ssh_reachable": True,
            "free_bytes": usage.free,
            "free_gb": round(usage.free / (1024 ** 3), 2),
            "total_bytes": usage.total,
            "gpu_available": len(gpus) > 0,
            "gpus": gpus,
            "scheduler_available": True,
            "scheduler_binary": None,
            "pipeline_available": bp_path is not None,
            "pipeline_path": bp_path,
            "errors": errors,
        }

    if not prof.host:
        return {
            "ok": False,
            "profile_id": prof.id,
            "kind": prof.kind,
            "ssh_reachable": False,
            "free_bytes": None,
            "free_gb": None,
            "total_bytes": None,
            "gpu_available": False,
            "gpus": [],
            "scheduler_available": False,
            "scheduler_binary": None,
            "pipeline_available": False,
            "pipeline_path": None,
            "errors": ["SSH host is empty."],
        }

    sched_bin = _expected_scheduler_binary(prof)
    disk_target = shlex.quote(prof.remote_data_root) if prof.remote_data_root else "$HOME"

    activate_snippet = ""
    if prof.env_activate:
        if "conda activate" in prof.env_activate:
            activate_snippet = (
                'if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)"; fi; '
                f"{prof.env_activate} >/dev/null 2>&1 || true; "
            )
        else:
            activate_snippet = f"{prof.env_activate} >/dev/null 2>&1 || true; "

    sched_probe = (
        f"command -v {shlex.quote(sched_bin)} 2>/dev/null || true"
        if sched_bin
        else "echo NOT_REQUIRED"
    )

    probe_script = (
        "echo __BP_SSH_OK__; "
        f"mkdir -p {disk_target} 2>/dev/null || true; "
        "echo __BP_DF_START__; "
        f"df -Pk {disk_target} 2>/dev/null || df -Pk $HOME 2>/dev/null || true; "
        "echo __BP_GPU_START__; "
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true; "
        "echo __BP_SCHED_START__; "
        f"{sched_probe}; "
        "echo __BP_PIPE_START__; "
        f"{activate_snippet}command -v behavior-pipeline 2>/dev/null || true; "
        "echo __BP_END__"
    )

    res = ssh_exec(prof, f"bash -lc {shlex.quote(probe_script)}", timeout=timeout)
    if not res["ok"] or "__BP_SSH_OK__" not in res["stdout"]:
        err_msg = res["stderr"].strip() or "SSH probe failed to reach remote host."
        errors.append(err_msg)
        return {
            "ok": False,
            "profile_id": prof.id,
            "kind": prof.kind,
            "ssh_reachable": False,
            "free_bytes": None,
            "free_gb": None,
            "total_bytes": None,
            "gpu_available": False,
            "gpus": [],
            "scheduler_available": False,
            "scheduler_binary": None,
            "pipeline_available": False,
            "pipeline_path": None,
            "errors": errors,
        }

    def _extract_section(stdout: str, start_marker: str, end_marker: str) -> str:
        if start_marker not in stdout or end_marker not in stdout:
            return ""
        after = stdout.split(start_marker, 1)[1]
        return after.split(end_marker, 1)[0].strip()

    df_section = _extract_section(res["stdout"], "__BP_DF_START__", "__BP_GPU_START__")
    gpu_section = _extract_section(res["stdout"], "__BP_GPU_START__", "__BP_SCHED_START__")
    sched_section = _extract_section(res["stdout"], "__BP_SCHED_START__", "__BP_PIPE_START__")
    pipe_section = _extract_section(res["stdout"], "__BP_PIPE_START__", "__BP_END__")

    df_info = parse_df_pk_output(df_section)
    gpus = [ln.strip() for ln in gpu_section.splitlines() if ln.strip()]

    if sched_bin is None:
        scheduler_available = True
        scheduler_path = None
    else:
        scheduler_path = sched_section.splitlines()[0].strip() if sched_section else None
        scheduler_available = bool(scheduler_path)
        if not scheduler_available:
            errors.append(f"Scheduler binary '{sched_bin}' was not found on remote host.")

    pipeline_path = pipe_section.splitlines()[0].strip() if pipe_section else None
    pipeline_available = bool(pipeline_path)
    if not pipeline_available:
        errors.append("Remote 'behavior-pipeline' executable was not found in PATH.")

    overall_ok = scheduler_available and (df_info["free_bytes"] is not None)
    return {
        "ok": overall_ok,
        "profile_id": prof.id,
        "kind": prof.kind,
        "ssh_reachable": True,
        "free_bytes": df_info["free_bytes"],
        "free_gb": df_info["free_gb"],
        "total_bytes": df_info["total_bytes"],
        "used_percent": df_info["used_percent"],
        "gpu_available": len(gpus) > 0,
        "gpus": gpus,
        "scheduler_available": scheduler_available,
        "scheduler_binary": scheduler_path,
        "pipeline_available": pipeline_available,
        "pipeline_path": pipeline_path,
        "errors": errors,
    }


# Prevent pytest from collecting this public API helper as a test case when imported into test modules.
test_compute_profile.__test__ = False  # type: ignore[attr-defined]


def has_valid_pose3d_csv(trial_dir: Path, model_tag: str, *, cfg=None, locations=None, workspace_paths=None) -> bool:
    """Check that the requested model tag has complete, current trajectories."""
    from behavior_pipeline.core.provenance import freshness

    directory = trial_pose3d_dir(Path(trial_dir), model_tag)
    if (Path(trial_dir) / ".preflight_failed").exists():
        return False
    quality = None if cfg is None else cfg.get("quality_control") or {}
    files = sorted(directory.glob("*.csv"))
    for path in files:
        try:
            verified_pose3d_record(path, model_tag, quality=quality)
        except (OSError, ValueError, TypeError):
            return False
        if freshness(path, cfg or {}, locations=locations, workspace_paths=workspace_paths) != "current":
            return False
    return bool(files)


def _directory_size_bytes(directory: Path) -> int:
    total = 0
    for dirpath, _, filenames in os.walk(directory):
        base = Path(dirpath)
        for fname in filenames:
            fpath = base / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                continue
    return total


def _discover_candidate_trials(local_data_root: Path, cfg: dict | None = None) -> list[Path]:
    """Discover eligible trials using the same scope as local processing."""
    return get_configured_trial_dirs(local_data_root, cfg, strict=False)


def select_untracked_trials(
    local_data_root: Path | str,
    model_tag: str,
    budget_gb: float | None = None,
    per_group: int | None = None,
    *,
    cfg: dict | None = None,
) -> dict[str, Any]:
    """
    Select local trial directories lacking non-empty ``pose-3d/<model_tag>/*.csv`` outputs.

    Parameters
    ----------
    local_data_root : Path | str
        Local root directory containing ``run_*`` trees or direct trial directories.
    model_tag : str
        Active prediction tag namespace under ``pose-3d/<model_tag>``.
    budget_gb : float | None, optional
        Sequential transfer cap in decimal gigabytes (``1e9`` bytes). Mutually
        exclusive with ``per_group``.
    per_group : int | None, optional
        Maximum number of untracked trials selected from each immediate parent
        experiment directory. Mutually exclusive with ``budget_gb``.
    cfg : dict | None, optional
        Optional project configuration dictionary passed to ``get_configured_trial_dirs``.

    Returns
    -------
    dict[str, Any]
        ``{"selected": list[Path], "total_untracked": int, "selected_bytes": int, "remaining": int}``
    """
    if budget_gb is not None and per_group is not None:
        raise ValueError(
            "Parameters 'budget_gb' and 'per_group' are mutually exclusive; provide at most one."
        )
    if budget_gb is not None and (not math.isfinite(float(budget_gb)) or float(budget_gb) <= 0):
        raise ValueError(f"budget_gb must be strictly positive, received {budget_gb}.")
    if per_group is not None and int(per_group) <= 0:
        raise ValueError(f"per_group must be a positive integer, received {per_group}.")

    tag = validate_model_tag(model_tag)
    root = (
        local_data_root
        if isinstance(local_data_root, Path) and local_data_root.is_absolute()
        else robust_resolve(str(local_data_root))
    )

    all_trials = _discover_candidate_trials(root, cfg=cfg)
    from behavior_pipeline.core.provenance import load_workspace_locations
    from behavior_pipeline.core.config import resolve_paths

    locations = load_workspace_locations(root)
    workspace_paths = resolve_paths(cfg) if cfg else None
    untracked = [trial for trial in all_trials if not has_valid_pose3d_csv(
        trial, tag, cfg=cfg, locations=locations, workspace_paths=workspace_paths)]

    total_untracked = len(untracked)

    if per_group is not None:
        limit_n = int(per_group)
        groups: dict[Path, list[Path]] = defaultdict(list)
        for trial_path in untracked:
            groups[trial_path.parent].append(trial_path)

        selected: list[Path] = []
        for parent_dir in sorted(groups.keys(), key=lambda p: p.as_posix()):
            ordered_group = sorted(groups[parent_dir], key=lambda p: p.as_posix())
            selected.extend(ordered_group[:limit_n])
        selected.sort(key=lambda p: p.as_posix())
        selected_bytes = sum(_directory_size_bytes(p) for p in selected)

    elif budget_gb is not None:
        budget_bytes = float(budget_gb) * 1e9
        cumulative = 0
        selected = []
        for trial_path in untracked:
            trial_bytes = _directory_size_bytes(trial_path)
            if cumulative + trial_bytes > budget_bytes:
                continue
            cumulative += trial_bytes
            selected.append(trial_path)
        selected_bytes = cumulative

    else:
        selected = list(untracked)
        selected_bytes = sum(_directory_size_bytes(p) for p in selected)

    return {
        "selected": selected,
        "total_untracked": total_untracked,
        "selected_bytes": int(selected_bytes),
        "remaining": total_untracked - len(selected),
    }


def _format_local_rsync_path(path: Path) -> str:
    """Format a local path for rsync while avoiding colon ambiguity on Windows drives."""
    raw = path.as_posix()
    if len(raw) >= 3 and raw[1] == ":" and raw[2] == "/":
        drive = raw[0].lower()
        rest = raw[3:]
        return f"/mnt/{drive}/{rest}"
    if os.name == "nt" and raw.startswith("//"):
        raise ValueError("Choose a mounted Windows drive or start the UI in WSL to use Linux or network paths.")
    return raw


def build_rsync_base_args(
    profile: ComputeProfile | Mapping[str, Any],
    *,
    socket_path: str | None = None,
    dry_run: bool = False,
    append_verify: bool = True,
) -> list[str]:
    """Construct standard resumable rsync flags with multiplexed SSH transport."""
    prof = _ensure_profile(profile)
    ssh_opts = build_ssh_options(prof, socket_path=socket_path)
    ssh_cmd = " ".join(["ssh", *(shlex.quote(opt) for opt in ssh_opts)])
    args = [
        "rsync",
        "-avz",
        "--protect-args",
        "--progress",
        "--stats",
        "--partial",
        *(["--append-verify"] if append_verify else ["--partial-dir=.bp-rsync-partial"]),
        "-e",
        ssh_cmd,
    ]
    if dry_run:
        args.append("--dry-run")
    return args


def _run_rsync_command(
    cmd: list[str],
    *,
    on_log: Callable[[str], None] | None = None,
    tolerate_missing_source: bool = False,
) -> dict[str, Any]:
    _emit_log(on_log, f"Executing: {' '.join(cmd)}")
    try:
        proc = subprocess.run(
            _posix_tool(cmd),
            capture_output=True,
            text=True,
            check=False,
            timeout=3600,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        err = f"Rsync failed: {_transport_error(exc)}"
        _emit_log(on_log, err)
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": err}

    if proc.stdout:
        for line in proc.stdout.splitlines():
            if line.strip() and on_log is not None:
                on_log(line)

    # Rsync exit code 23 indicates partial transfer due to vanished/missing optional source
    if proc.returncode == 0 or (
        tolerate_missing_source and proc.returncode == 23
        and "No such file or directory" in proc.stderr
        and all("No such file or directory" in line for line in proc.stderr.splitlines() if "failed:" in line)
    ):
        return {
            "ok": True,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    err_text = proc.stderr.strip() or f"rsync exited with status {proc.returncode}"
    _emit_log(on_log, f"Rsync error: {err_text}")
    return {
        "ok": False,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": err_text,
    }


def sync_trials_to_remote(
    profile: ComputeProfile | Mapping[str, Any],
    local_data_root: Path | str,
    trial_dirs: Sequence[Path | str],
    include_projects: bool = False,
    include_calibration: bool = False,
    dry_run: bool = False,
    on_log: Callable[[str], None] | None = None,
    *,
    include_metadata: bool = True,
    exclude_pose3d: bool = False,
    workspace_paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """
    Upload selected trial directories and optional project artifacts to a remote host.

    Excludes ``dlc_source_videos/`` local symlinks when ``include_projects=True`` and
    synchronizes ``config.yml`` and ``pipeline_state.json`` when present under
    ``local_data_root``.
    """
    prof = _ensure_profile(profile)
    target = remote_target(prof)
    remote_root = validate_remote_data_root(prof.remote_data_root)
    local_root = (
        Path(local_data_root).resolve()
        if isinstance(local_data_root, Path) and local_data_root.is_absolute()
        else robust_resolve(str(local_data_root))
    )
    local_root_rsync = _format_local_rsync_path(local_root).rstrip("/")

    relative_trials: list[str] = []
    for item in trial_dirs:
        t_path = Path(item).resolve()
        try:
            rel = t_path.relative_to(local_root).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"Trial directory '{t_path}' does not reside under local_data_root '{local_root}'."
            ) from exc
        relative_trials.append(rel)

    rsync_base = build_rsync_base_args(prof, dry_run=dry_run, append_verify=include_metadata)
    commands: list[list[str]] = []
    errors: list[str] = []

    if relative_trials:
        fd, manifest_name = tempfile.mkstemp(prefix="bp_trials_", suffix=".txt")
        manifest_path = Path(manifest_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("\0".join(relative_trials) + "\0")
            manifest_arg = _format_local_rsync_path(manifest_path.resolve())
            cmd_trials = [
                *rsync_base,
                "--recursive",
                "--from0",
                *(
                    ["--copy-links", "--exclude=labeled_videos/", "--exclude=/.bp_runs/", "--exclude=/projects/", "--exclude=/calibration/",
                     "--exclude=/models/", "--exclude=/outputs/", "--exclude=/config.yml",
                     "--exclude=/pipeline_state.json", "--exclude=/slurm_logs/"]
                    if not include_metadata else []
                ),
                *(["--exclude=pose-3d/"] if exclude_pose3d else []),
                f"--files-from={manifest_arg}",
                f"{local_root_rsync}/",
                f"{target}:{remote_root}/",
            ]
            commands.append(cmd_trials)
            res = _run_rsync_command(cmd_trials, on_log=on_log)
            if not res["ok"]:
                errors.append(res["stderr"])
        finally:
            try:
                manifest_path.unlink()
            except OSError:
                pass

    if include_projects:
        projects_dir = (
            Path(workspace_paths["projects_root"]).resolve()
            if workspace_paths and workspace_paths.get("projects_root")
            else (local_root / "projects")
        )
        if projects_dir.is_dir():
            cmd_projects = [
                *rsync_base,
                "--recursive",
                "--exclude",
                "dlc_source_videos/",
                f"{_format_local_rsync_path(projects_dir).rstrip('/')}/",
                f"{target}:{remote_root}/projects/",
            ]
            commands.append(cmd_projects)
            res = _run_rsync_command(cmd_projects, on_log=on_log)
            if not res["ok"]:
                errors.append(res["stderr"])

    if include_calibration:
        calib_dir = (
            Path(workspace_paths["calibration_root"]).resolve()
            if workspace_paths and workspace_paths.get("calibration_root")
            else (local_root / "calibration")
        )
        if calib_dir.is_dir():
            cmd_calib = [
                *rsync_base,
                "--recursive",
                f"{_format_local_rsync_path(calib_dir).rstrip('/')}/",
                f"{target}:{remote_root}/calibration/",
            ]
            commands.append(cmd_calib)
            res = _run_rsync_command(cmd_calib, on_log=on_log)
            if not res["ok"]:
                errors.append(res["stderr"])

    meta_sources: list[str] = []
    for meta_name in ("config.yml", "pipeline_state.json") if include_metadata else ():
        candidate = local_root / meta_name
        if candidate.is_file():
            meta_sources.append(_format_local_rsync_path(candidate))

    if meta_sources:
        cmd_meta = [
            *rsync_base,
            *meta_sources,
            f"{target}:{remote_root}/",
        ]
        commands.append(cmd_meta)
        res = _run_rsync_command(cmd_meta, on_log=on_log)
        if not res["ok"]:
            errors.append(res["stderr"])

    return {
        "ok": len(errors) == 0,
        "dry_run": dry_run,
        "trials_synced": len(relative_trials),
        "relative_trials": relative_trials,
        "commands": commands,
        "errors": errors,
    }


def new_remote_workspace(profile: ComputeProfile) -> ComputeProfile:
    root = validate_remote_data_root(profile.remote_data_root)
    return replace(profile, remote_data_root=posixpath.join(root, ".bp_runs", uuid.uuid4().hex))


def stage_remote_workspace(
    profile: ComputeProfile,
    paths: Mapping[str, Path],
    cfg: Mapping[str, Any],
    trial_dirs: Sequence[Path],
    steps: Sequence[str],
    model_tag: str,
    *,
    reuse_remote_root: str | None = None,
    on_log: Callable[[str], None] | None = None,
) -> None:
    """Stage an isolated config, the selected trials, and the inputs needed by the requested steps."""
    root = validate_remote_data_root(profile.remote_data_root)
    local_root = paths["analysis_root"].resolve()
    tag = validate_model_tag(model_tag)
    includes_projects = any(step in {"train", "build-lp", "extract-outliers"} for step in steps)
    includes_calibration = any(step in {"calibrate", "triangulate"} for step in steps)
    includes_models = any(step in {"train", "predict"} for step in steps)
    relative_trials = [trial.resolve().relative_to(local_root).as_posix() for trial in trial_dirs]
    snapshot = deepcopy(dict(cfg))
    mapping = snapshot.setdefault("paths", {})
    dlc_projects = paths.get("dlc_projects_root") or paths["projects_root"]
    separate_dlc_projects = not reuse_remote_root and dlc_projects != paths["projects_root"]
    for key in ("analysis_roots", "active_analysis_root", "trial_names", "active_trials", "config_path"):
        mapping.pop(key, None)
    mapping.update(
        analysis_root=root,
        projects_root=f"{root}/projects",
        dlc_projects_root=f"{root}/{'dlc_projects' if separate_dlc_projects else 'projects'}",
        calibration_root=f"{root}/calibration",
        model_dir=f"{root}/models",
        selected_trials=relative_trials,
        trial_scope=relative_trials,
        active_model_tag=tag[:-3] if tag.endswith(("_sv", "_mv")) else tag,
        model_tag=tag,
        portable_workspace=True,
    )
    snapshot.pop("compute", None)
    roots = [root]
    if includes_models:
        roots.append(f"{root}/models")
    cfg_path = shlex.quote(f"{root}/config.yml")
    temporary_cfg = shlex.quote(f"{root}/config.yml.tmp")
    setup = ssh_exec(
        profile,
        f"{shlex.join(['mkdir', '-p', *roots])} && cat > {temporary_cfg} && mv {temporary_cfg} {cfg_path}",
        stdin_text=yaml.safe_dump(snapshot, sort_keys=False),
    )
    if not setup["ok"]:
        raise RuntimeError(setup["stderr"].strip() or "Could not stage the remote workspace config.")

    def transfer(source: Path, destination: str, *, optional: bool = False, exclusions: Sequence[str] = ()) -> None:
        if reuse_remote_root:
            remote_source = f"{validate_remote_data_root(reuse_remote_root)}/{source.as_posix().strip('/')}"
            test_source = f"test -d {shlex.quote(remote_source)}"
            args = ["rsync", "-aL", "--update", *[f"--exclude={value}" for value in exclusions],
                    f"{remote_source}/", f"{root}/{destination}/"]
            command = f"{test_source} && mkdir -p {shlex.quote(f'{root}/{destination}')} && {shlex.join(args)}"
            if optional:
                command = f"if {test_source}; then {command}; fi"
            result = ssh_exec(profile, command, timeout=3600)
        else:
            if not source.is_dir():
                if optional:
                    return
                raise ValueError(f"Required workspace directory does not exist: {source}")
            args = [
                *build_rsync_base_args(profile, append_verify=False), "--copy-links", "--update",
                *[f"--exclude={value}" for value in exclusions],
                f"{_format_local_rsync_path(source).rstrip('/')}/", f"{remote_target(profile)}:{root}/{destination}/",
            ]
            result = _run_rsync_command(args, on_log=on_log)
        if not result["ok"]:
            raise RuntimeError(result["stderr"].strip() or f"Could not stage {destination}.")

    if reuse_remote_root:
        for relative in relative_trials:
            transfer(Path(relative), relative, exclusions=(
                "labeled_videos/", "/.bp_runs/", "/projects/", "/calibration/", "/outputs/", "/models/",
                "/config.yml", "/pipeline_state.json", "/slurm_logs/",
                *(("pose-3d/",) if "triangulate" in steps else ()),
            ))
    else:
        uploaded = sync_trials_to_remote(
            profile, local_root, trial_dirs, on_log=on_log, include_metadata=False,
            exclude_pose3d="triangulate" in steps,
        )
        if not uploaded["ok"]:
            raise RuntimeError("; ".join(uploaded["errors"]) or "Could not upload the selected trials.")
    if includes_projects:
        source = Path("projects") if reuse_remote_root else paths["projects_root"]
        transfer(source, "projects", exclusions=("dlc_source_videos/",))
        if ("build-lp" in steps or "extract-outliers" in steps) and separate_dlc_projects:
            transfer(dlc_projects, "dlc_projects", exclusions=("dlc_source_videos/",))
        if "train" in steps and not reuse_remote_root:
            checkpoint_dir = f"{root}/models/.checkpoints"
            base_tag = tag[:-3] if tag.endswith(("_sv", "_mv")) else tag
            lp_patterns = [f"LP_*_{tag}/config.yaml", f"LP_*_{base_tag}/config.yaml"]
            if base_tag == "default":
                lp_patterns.append("LP_*/config.yaml")
            seen_cfgs: set[Path] = set()
            for pattern in lp_patterns:
                for project_cfg in source.rglob(pattern):
                    resolved_cfg = project_cfg.resolve()
                    if resolved_cfg in seen_cfgs:
                        continue
                    if pattern == "LP_*/config.yaml":
                        p_name = project_cfg.parent.name
                        if "_" in p_name[3:] and not p_name.endswith(("_default", f"_{tag}")):
                            continue
                    seen_cfgs.add(resolved_cfg)
                    with project_cfg.open(encoding="utf-8") as handle:
                        project = yaml.safe_load(handle) or {}
                    checkpoint = (project.get("model") or {}).get("checkpoint")
                    if checkpoint:
                        checkpoint_path = robust_resolve(str(checkpoint), config_dir=project_cfg.parent)
                        if not checkpoint_path.is_file():
                            raise ValueError(f"Transfer-learning checkpoint does not exist: {checkpoint_path}")
                        mkdir = ssh_exec(profile, f"mkdir -p {shlex.quote(checkpoint_dir)}")
                        if not mkdir["ok"]:
                            raise RuntimeError(mkdir["stderr"].strip() or "Could not stage transfer-learning checkpoints.")
                        key = hashlib.sha256(str(checkpoint).encode("utf-8")).hexdigest()
                        result = _run_rsync_command([
                            *build_rsync_base_args(profile, append_verify=False), "--copy-links",
                            _format_local_rsync_path(checkpoint_path),
                            f"{remote_target(profile)}:{checkpoint_dir}/{key}.ckpt",
                        ], on_log=on_log)
                        if not result["ok"]:
                            raise RuntimeError(result["stderr"].strip() or "Could not stage a transfer-learning checkpoint.")
    if includes_calibration:
        source = Path("calibration") if reuse_remote_root else paths["calibration_root"]
        calib_exclusions: tuple[str, ...] = ()
        if not reuse_remote_root:
            resolved_src = source.resolve()
            if not (resolved_src / "config.toml").is_file() and (resolved_src / "calibration" / "config.toml").is_file():
                source = resolved_src / "calibration"
                resolved_src = source
            if not (resolved_src / "config.toml").is_file():
                raise ValueError(f"Calibration config.toml was not found in {source}.")
            if resolved_src == local_root or resolved_src in local_root.parents:
                calib_exclusions = (
                    "/.bp_runs/", "/projects/", "/dlc_projects/", "/outputs/", "/models/",
                    "/slurm_logs/", "/tracking_export/", "/comparisons/",
                )
        transfer(source, "calibration", exclusions=calib_exclusions)
    if includes_models:
        optional_models = "predict" not in steps or "train" in steps
        if reuse_remote_root:
            remote_base = validate_remote_data_root(reuse_remote_root)
            models_cand = f"{remote_base}/models/{tag}"
            outputs_cand = f"{remote_base}/outputs/{tag}"
            dest_dir = f"{root}/models/{tag}"
            dest_q = shlex.quote(dest_dir)
            cmd_models_stage = (
                f"if test -d {shlex.quote(models_cand)}; then "
                f"mkdir -p {dest_q} && {shlex.join(['rsync', '-aL', '--update', f'{models_cand}/', f'{dest_dir}/'])}; "
                f"elif test -d {shlex.quote(outputs_cand)}; then "
                f"mkdir -p {dest_q} && {shlex.join(['rsync', '-aL', '--update', f'{outputs_cand}/', f'{dest_dir}/'])}; "
                + (
                    "fi"
                    if optional_models
                    else f"else echo 'Required remote model directory missing for {tag}' >&2; exit 1; fi"
                )
            )
            res_stage_m = ssh_exec(profile, cmd_models_stage, timeout=3600)
            if not res_stage_m["ok"]:
                raise RuntimeError(res_stage_m["stderr"].strip() or f"Could not stage models/{tag}.")
        else:
            source = paths["model_dir"] / tag
            transfer(source, f"models/{tag}", optional=optional_models)


def pull_workspace_results(
    profile: ComputeProfile,
    paths: Mapping[str, Path],
    model_tag: str,
    steps: Sequence[str],
    *,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Pull artifacts from an isolated workspace without importing its config or step state."""
    root = validate_remote_data_root(profile.remote_data_root)
    target = remote_target(profile)
    tag = validate_model_tag(model_tag)
    base = [*build_rsync_base_args(profile, append_verify=False), "--delay-updates"]
    if "triangulate" in steps:
        base.append("--checksum")
    else:
        base.append("--update")
    errors = []

    def download(remote: str, local: Path, filters: Sequence[str] = ()) -> None:
        local.mkdir(parents=True, exist_ok=True)
        result = _run_rsync_command(
            [*base, *filters, f"{target}:{root}/{remote}", f"{_format_local_rsync_path(local).rstrip('/')}/"],
            on_log=on_log,
        )
        if not result["ok"]:
            errors.append(result["stderr"])

    if "train" in steps:
        download(f"models/{tag}/", paths["model_dir"] / tag)
    if "build-lp" in steps:
        download("projects/", paths["projects_root"], ("--exclude=*.mp4", "--exclude=dlc_source_videos/"))
    if "extract-outliers" in steps:
        dlc_dest = paths.get("dlc_projects_root") or paths["projects_root"]
        remote_dlc = "dlc_projects/" if dlc_dest != paths["projects_root"] else "projects/"
        if remote_dlc != "projects/" or "build-lp" not in steps:
            download(remote_dlc, dlc_dest, ("--exclude=*.mp4", "--exclude=dlc_source_videos/"))
    if "calibrate" in steps:
        download("calibration/", paths["calibration_root"], ("--include=*.toml", "--include=*.metadata.json", "--exclude=*"))
    if set(steps) & {"predict", "eks", "eks2anipose", "triangulate", "label-videos", "visualize-3d"}:
        filters = [f"--include=**/{folder}/{tag}/***" for folder in ("predictions", "pose-2d", "pose-3d")]
        if "label-videos" in steps:
            filters.append("--include=**/labeled_videos/***")
        if "visualize-3d" in steps:
            filters.append(f"--include=/outputs/3D_trajectory/**/*__tag-{tag}__*")
        download("", paths["analysis_root"], ("--exclude=/projects/", "--exclude=/models/",
                 "--exclude=/calibration/", "--exclude=/slurm_logs/", *filters,
                 "--include=*/", "--exclude=*", "--prune-empty-dirs"))
    if not errors:
        from behavior_pipeline.core.provenance import record_workspace_locations

        try:
            record_workspace_locations(dict(paths), root)
        except (OSError, ValueError) as exc:
            errors.append(f"Could not record downloaded provenance paths: {exc}")
    return {"ok": not errors, "errors": errors}


def sync_results_from_remote(
    profile: ComputeProfile | Mapping[str, Any],
    local_data_root: Path | str,
    pull_models: bool = True,
    dry_run: bool = False,
    on_log: Callable[[str], None] | None = None,
    *,
    workspace_paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """
    Download trained weights, predictions, calibration, and state from a remote host.

    Protects the local ``config.yml`` by excluding it from recursive pulls and
    downloading the remote ``config.yml`` exclusively to ``config.hpc.yml``.
    """
    prof = _ensure_profile(profile)
    target = remote_target(prof)
    remote_root = validate_remote_data_root(prof.remote_data_root)
    local_root = (
        Path(local_data_root).resolve()
        if isinstance(local_data_root, Path) and local_data_root.is_absolute()
        else robust_resolve(str(local_data_root))
    )
    local_root.mkdir(parents=True, exist_ok=True)
    local_root_rsync = _format_local_rsync_path(local_root).rstrip("/")

    rsync_base = build_rsync_base_args(prof, dry_run=dry_run)
    commands: list[list[str]] = []
    errors: list[str] = []

    projects_dest = (
        Path(workspace_paths["projects_root"]).resolve()
        if workspace_paths and workspace_paths.get("projects_root")
        else (local_root / "projects")
    )
    outputs_dest = (
        Path(workspace_paths["model_dir"]).resolve()
        if workspace_paths and workspace_paths.get("model_dir")
        else (local_root / "outputs")
    )
    calib_dest = (
        Path(workspace_paths["calibration_root"]).resolve()
        if workspace_paths and workspace_paths.get("calibration_root")
        else (local_root / "calibration")
    )
    projects_rsync = _format_local_rsync_path(projects_dest).rstrip("/")
    outputs_rsync = _format_local_rsync_path(outputs_dest).rstrip("/")
    calib_rsync = _format_local_rsync_path(calib_dest).rstrip("/")

    if pull_models:
        projects_dest.mkdir(parents=True, exist_ok=True)
        cmd_models = [
            *rsync_base,
            "--recursive",
            "--exclude",
            "labeled-data/",
            "--exclude",
            "dlc_source_videos/",
            "--exclude",
            "*.mp4",
            f"{target}:{remote_root}/projects/",
            f"{projects_rsync}/",
        ]
        commands.append(cmd_models)
        res = _run_rsync_command(cmd_models, on_log=on_log, tolerate_missing_source=True)
        if not res["ok"]:
            errors.append(res["stderr"])

    outputs_dest.mkdir(parents=True, exist_ok=True)
    cmd_outputs = [
        *rsync_base,
        "--recursive",
        f"{target}:{remote_root}/outputs/",
        f"{outputs_rsync}/",
    ]
    commands.append(cmd_outputs)
    res_outputs = _run_rsync_command(cmd_outputs, on_log=on_log, tolerate_missing_source=True)
    if not res_outputs["ok"]:
        errors.append(res_outputs["stderr"])

    cmd_trials = [
        *rsync_base,
        "--recursive",
        "--exclude",
        "*.mp4",
        "--exclude",
        "*.avi",
        "--exclude",
        "*.mkv",
        "--exclude",
        "*.mov",
        "--exclude",
        "prediction_logs/",
        "--exclude",
        "tb_logs/",
        "--exclude",
        "projects/",
        "--exclude",
        "outputs/",
        "--exclude",
        "calibration/",
        "--exclude",
        "slurm_logs/",
        "--exclude",
        "config.yml",
        "--exclude",
        "pipeline_state.json",
        f"{target}:{remote_root}/",
        f"{local_root_rsync}/",
    ]
    commands.append(cmd_trials)
    res_trials = _run_rsync_command(cmd_trials, on_log=on_log)
    if not res_trials["ok"]:
        errors.append(res_trials["stderr"])

    calib_dest.mkdir(parents=True, exist_ok=True)
    cmd_calib = [
        *rsync_base,
        "--recursive",
        "--exclude",
        "*.mp4",
        "--exclude",
        "*.avi",
        "--exclude",
        "*.mkv",
        f"{target}:{remote_root}/calibration/",
        f"{calib_rsync}/",
    ]
    commands.append(cmd_calib)
    res_calib = _run_rsync_command(cmd_calib, on_log=on_log, tolerate_missing_source=True)
    if not res_calib["ok"]:
        errors.append(res_calib["stderr"])

    hpc_cfg_dest = f"{local_root_rsync}/config.hpc.yml"
    cmd_cfg = [
        *rsync_base,
        f"{target}:{remote_root}/config.yml",
        hpc_cfg_dest,
    ]
    commands.append(cmd_cfg)
    res_cfg = _run_rsync_command(cmd_cfg, on_log=on_log, tolerate_missing_source=True)
    if not res_cfg["ok"]:
        errors.append(res_cfg["stderr"])

    cmd_state = [
        *rsync_base,
        f"{target}:{remote_root}/pipeline_state.json",
        f"{local_root_rsync}/pipeline_state.hpc.json",
    ]
    commands.append(cmd_state)
    res_state = _run_rsync_command(cmd_state, on_log=on_log, tolerate_missing_source=True)
    if not res_state["ok"]:
        errors.append(res_state["stderr"])

    return {
        "ok": len(errors) == 0,
        "dry_run": dry_run,
        "commands": commands,
        "remote_config_saved_as": str(local_root / "config.hpc.yml"),
        "errors": errors,
    }


def scan_tracked_trial_videos(
    data_root: Path,
    model_tag: str,
    *,
    confirm_delete: bool = False,
) -> dict[str, Any]:
    """
    Inspect or delete top-level camera videos inside tracked trial directories under ``data_root``.

    Safety invariants:
      1. ``data_root`` must exist as a directory.
      2. A trial directory is eligible ONLY when ``pose-3d/<model_tag>/*.csv``
         currently exists and has size strictly greater than 0 bytes.
      3. Only regular files at ``maxdepth 1`` directly inside the trial directory
         matching ``.mp4``, ``.avi``, ``.mkv``, or ``.mov`` are eligible. Nested
         subdirectories (such as ``labeled_videos/``, ``pose-2d/``, ``pose-3d/``,
         ``predictions/``, ``outputs/``) and symlinks are never touched.
      4. ``confirm_delete`` defaults to ``False`` (dry-run preview).
    """
    tag = validate_model_tag(model_tag)
    resolved_root = Path(data_root).resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {resolved_root}")

    do_delete = bool(confirm_delete)
    matched_trials: list[str] = []
    file_details: list[dict[str, Any]] = []
    total_bytes = 0

    for dirpath, dirnames, _ in os.walk(resolved_root):
        current = Path(dirpath)
        if current.name == tag and current.parent.name == "pose-3d":
            dirnames[:] = []
            trial_dir = current.parent.parent
            try:
                trial_dir.resolve().relative_to(resolved_root)
            except ValueError:
                continue
            if trial_dir.name in RESERVED_DIRECTORIES or (trial_dir / ".preflight_failed").exists():
                continue

            if not _result_hashes(current, tag):
                continue

            trial_videos: list[Path] = []
            for entry in sorted(trial_dir.iterdir(), key=lambda p: p.name):
                if entry.is_symlink() or not entry.is_file():
                    continue
                if entry.suffix.lower() in VIDEO_EXTENSIONS:
                    trial_videos.append(entry)

            if not trial_videos:
                continue

            matched_trials.append(str(trial_dir))
            for vid_path in trial_videos:
                size_b = vid_path.stat().st_size
                total_bytes += size_b
                deleted_flag = False
                if do_delete:
                    vid_path.unlink()
                    deleted_flag = True
                file_details.append(
                    {
                        "path": str(vid_path),
                        "size_bytes": size_b,
                        "deleted": deleted_flag,
                    }
                )

    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = resolved_root / f"cleanup_hpc_videos_{timestamp}.log"
    try:
        log_lines = [item["path"] for item in file_details]
        log_path.write_text("\n".join(log_lines) + ("\n" if log_lines else ""), encoding="utf-8")
        log_file_str: str | None = str(log_path)
    except OSError:
        log_file_str = None

    return {
        "ok": True,
        "dry_run": not do_delete,
        "confirm_delete": do_delete,
        "model_tag": tag,
        "trials_matched": len(matched_trials),
        "files": [item["path"] for item in file_details],
        "file_details": file_details,
        "would_free_bytes": total_bytes,
        "freed_bytes": total_bytes if do_delete else 0,
        "log_file": log_file_str,
    }


def _result_hashes(directory: Path, tag: str) -> dict[str, str]:
    hashes = {}
    for path in sorted(directory.glob("*.csv")):
        try:
            metadata = verified_pose3d_record(path, tag)
            sidecar = path.with_suffix(".metadata.json")
            hashes[path.name] = metadata["output_sha256"]
            hashes[sidecar.name] = file_digest(sidecar)
        except (OSError, ValueError, TypeError):
            return {}
    return hashes


def verify_cleanup_download(
    local_root: Path, tag: str, remote_outputs: Mapping[str, Mapping[str, str]],
    *, cfg: dict | None = None, workspace_paths: dict | None = None,
) -> dict[str, dict[str, str]]:
    """Validate local provenance and match the downloaded CSVs and sidecars."""
    from behavior_pipeline.core.provenance import load_workspace_locations

    resolved_local_root = Path(local_root).expanduser().resolve()
    locations = load_workspace_locations(resolved_local_root)
    verified = {}
    for trial, expected in remote_outputs.items():
        relative = Path(trial)
        if relative.is_absolute() or ".." in relative.parts or not expected:
            continue
        trial_path = resolved_local_root / relative
        directory = trial_pose3d_dir(trial_path, tag)
        expected_dir = resolved_local_root / relative / "pose-3d" / tag
        try:
            if (not directory.is_symlink()
                    and directory.resolve() == expected_dir
                    and _result_hashes(directory, tag) == expected
                    and has_valid_pose3d_csv(trial_path, tag, cfg=cfg,
                                             locations=locations, workspace_paths=workspace_paths)):
                verified[trial] = dict(expected)
        except OSError:
            continue
    return verified


def _cleanup_audit(data_root, model_tag, trial_scope, approved_files, expected_outputs, do_delete,
                   journal_id=None):
    import os
    import uuid
    from pathlib import Path

    data_root = data_root.resolve()
    if not data_root.is_dir():
        return {"ok": False, "error": f"Data root does not exist: {data_root}"}

    reserved = {"labeled_videos", "pose-2d", "pose-3d", "predictions", "outputs",
                "projects", "comparisons", "calibration", "models", ".snakemake", ".bp_runs"}
    extensions = {".mp4", ".avi", ".mkv", ".mov"}
    videos = []
    outputs = {}
    freed_bytes = 0
    error = None
    log_file = None
    absent_after_attempt = set()

    def video_identity(path):
        status = path.lstat()
        return {"path": str(path), "size_bytes": status.st_size, "mtime_ns": status.st_mtime_ns,
                "inode": status.st_ino, "device": status.st_dev}

    try:
        for folder, dirs, _ in os.walk(data_root):
            dirs[:] = sorted(d for d in dirs if d not in reserved)
            trial = Path(folder)
            relative = trial.relative_to(data_root).as_posix()
            if trial_scope is not None and relative not in trial_scope:
                continue
            if do_delete and relative not in expected_outputs:
                continue
            result_dir = trial / "pose-3d" / model_tag
            if result_dir.resolve() != result_dir or (trial / ".preflight_failed").exists():
                continue
            hashes = _result_hashes(result_dir, model_tag)
            if not hashes:
                continue
            found = [
                video_identity(path) for path in sorted(trial.iterdir())
                if path.suffix.lower() in extensions and not path.is_symlink() and path.is_file()
            ]
            videos.extend(found)
            if found or trial_scope is not None or do_delete:
                outputs[relative] = hashes

        if do_delete:
            if outputs != expected_outputs:
                raise ValueError("Remote 3D results or trial videos changed since download verification.")
            current = {entry["path"]: entry for entry in videos}
            path = data_root / f"cleanup_hpc_videos_{journal_id or uuid.uuid4().hex}.log"
            with path.open("a+", encoding="utf-8") as audit:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(audit, fcntl.LOCK_EX | fcntl.LOCK_NB)
                log_file = str(path)
                audit.seek(0)
                events = [json.loads(line) for line in audit if line.strip()]
                approval = {"event": "approved", "model_tag": model_tag,
                            "files": list(approved_files.values()), "outputs": outputs}
                if events and events[0] != approval:
                    raise ValueError("Cleanup journal belongs to a different approved file set.")

                deleted = {event["path"] for event in events if event["event"] == "deleted"}
                attempted = {event["path"] for event in events if event["event"] == "attempt"}
                confirmed_absent = {event["path"] for event in events if event["event"] == "absent_after_attempt"}
                absent_after_attempt = {name for name in attempted if name not in current and name not in deleted}
                remaining = {name: entry for name, entry in approved_files.items()
                             if name not in deleted | absent_after_attempt}
                if current != remaining:
                    raise ValueError("Audited files changed. Run the cleanup audit again.")

                def record(event):
                    audit.write(json.dumps(event) + "\n")
                    audit.flush()
                    os.fsync(audit.fileno())

                if not events:
                    record(approval)
                if os.name == "posix":
                    fd = os.open(data_root, os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                for name in sorted(absent_after_attempt - confirmed_absent):
                    record({"event": "absent_after_attempt", "path": name})

                videos = [dict(entry, deleted=name in deleted, absent_after_attempt=name in absent_after_attempt)
                          for name, entry in approved_files.items()]
                freed_bytes = sum(entry["size_bytes"] for entry in videos if entry["deleted"])
                for entry in videos:
                    name = entry["path"]
                    if name not in remaining:
                        continue
                    video = Path(name)
                    record({"event": "attempt", "path": name})
                    try:
                        if video.is_symlink() or video_identity(video) != remaining[name]:
                            raise OSError("file changed since approval")
                        video.unlink()
                    except OSError as exc:
                        entry["error"] = str(exc)
                        record({"event": "failed", "path": name, "error": str(exc)})
                        raise OSError(f"Could not delete {video}: {exc}") from exc
                    entry["deleted"] = True
                    freed_bytes += entry["size_bytes"]
                    record({"event": "deleted", "path": name})
    except (OSError, ValueError) as exc:
        error = str(exc)

    for entry in videos:
        entry.setdefault("deleted", False)
    return {
        "ok": error is None, "error": error, "dry_run": not do_delete, "confirm_delete": do_delete,
        "model_tag": model_tag, "trials_matched": len(outputs), "outputs": outputs,
        "files": [entry["path"] for entry in videos], "file_details": videos,
        "would_free_bytes": sum(entry["size_bytes"] for entry in videos),
        "freed_bytes": freed_bytes, "log_file": log_file,
        "absent_after_attempt": sorted(absent_after_attempt),
    }


def cleanup_remote_tracked_videos(
    profile: ComputeProfile | Mapping[str, Any],
    model_tag: str,
    confirm_delete: bool = False,
    on_log: Callable[[str], None] | None = None,
    *,
    trial_rel_paths: Sequence[str] | None = None,
    approved_files: Sequence[Mapping[str, Any]] | None = None,
    expected_outputs: Mapping[str, Mapping[str, str]] | None = None,
    journal_id: str | None = None,
) -> dict[str, Any]:
    """
    Preview or delete raw top-level trial videos on a remote host for tracked trials.

    Defaults strictly to dry-run mode (``confirm_delete=False``). Deletion occurs
    only within locally verified trial paths or a reviewed file manifest, and
    only when the remote trial still has finite 3D coordinates for the tag.
    """
    prof = _ensure_profile(profile)
    if prof.kind not in {"ssh", "hpc"}:
        raise ValueError(
            "cleanup_remote_tracked_videos is restricted to remote 'ssh' and 'hpc' profiles."
        )

    remote_root = validate_remote_data_root(prof.remote_data_root)
    tag = validate_model_tag(model_tag)
    do_delete = bool(confirm_delete)
    if do_delete and (not approved_files or not expected_outputs):
        raise ValueError("Remote deletion requires approved files and verified downloaded 3D outputs.")
    if trial_rel_paths is not None and any(
        posixpath.isabs(path) or ".." in path.split("/") for path in trial_rel_paths
    ):
        raise ValueError("Cleanup trial paths must be relative to the remote workspace.")
    file_manifest = None if approved_files is None else {
        str(item["path"]): {key: item[key] for key in ("path", "size_bytes", "mtime_ns", "inode", "device")}
        for item in approved_files
    }
    if journal_id is not None and not re.fullmatch(r"[a-f0-9]{12,32}", journal_id):
        raise ValueError("Invalid cleanup journal identifier.")
    mode_flag = "DELETE" if do_delete else "DRY_RUN"

    _emit_log(
        on_log,
        f"Remote video cleanup ({mode_flag}) on {remote_target(prof)}:{remote_root} for tag '{tag}'.",
    )

    remote_cmd = f"python3 - {shlex.quote(remote_root)} {shlex.quote(tag)} {mode_flag}"
    script = "\n".join((
        "import csv, hashlib, json, math, sys",
        "from pathlib import Path",
        f"DEFAULT_MAX_REPROJECTION_ERROR_PX = {DEFAULT_MAX_REPROJECTION_ERROR_PX!r}",
        inspect.getsource(file_digest),
        inspect.getsource(supported_observation),
        inspect.getsource(pose3d_quality),
        inspect.getsource(verified_pose3d_record),
        inspect.getsource(_result_hashes),
        inspect.getsource(_cleanup_audit),
        f"print(json.dumps(_cleanup_audit(Path(sys.argv[1]), sys.argv[2], "
        f"{list(trial_rel_paths) if trial_rel_paths is not None else None!r}, "
        f"{file_manifest!r}, {dict(expected_outputs or {})!r}, sys.argv[3] == 'DELETE', {journal_id!r})))",
    ))
    res = ssh_exec(prof, remote_cmd, stdin_text="from __future__ import annotations\n" + script)

    if not res["ok"]:
        err = res["stderr"].strip() or res["stdout"].strip() or "Remote cleanup command failed."
        _emit_log(on_log, f"Remote video cleanup failed: {err}")
        return {
            "ok": False,
            "dry_run": not do_delete,
            "confirm_delete": do_delete,
            "model_tag": tag,
            "trials_matched": 0,
            "files": [],
            "file_details": [],
            "would_free_bytes": 0,
            "freed_bytes": 0,
            "log_file": None,
            "error": err,
        }

    lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]
    if not lines:
        return {
            "ok": False,
            "dry_run": not do_delete,
            "confirm_delete": do_delete,
            "model_tag": tag,
            "trials_matched": 0,
            "files": [],
            "file_details": [],
            "would_free_bytes": 0,
            "freed_bytes": 0,
            "log_file": None,
            "error": "Remote cleanup returned empty output.",
        }

    payload = json.loads(lines[-1])
    summary = (
        f"Remote cleanup {'deleted' if do_delete else 'identified'} "
        f"{sum(item['deleted'] for item in payload.get('file_details', [])) if do_delete else len(payload.get('files', []))} video file(s) across "
        f"{payload.get('trials_matched', 0)} tracked trial(s) "
        f"({payload.get('would_free_bytes', 0) / (1024 ** 3):.2f} GiB)."
    )
    _emit_log(on_log, summary)
    return payload


_REMOTE_DISCOVER_ENVS_PYTHON = """
import json, os, shutil, subprocess
from pathlib import Path

home = Path.home()
std_roots = [
    home / "miniconda3",
    home / "miniforge3",
    home / "mambaforge",
    home / "anaconda3",
    Path("/opt/conda"),
]

conda_bin = None
env_exe = os.environ.get("CONDA_EXE", "").strip()
if env_exe and Path(env_exe).expanduser().is_file():
    conda_bin = str(Path(env_exe).expanduser())
if not conda_bin:
    conda_bin = shutil.which("conda") or shutil.which("mamba")
if not conda_bin:
    for r in std_roots:
        for cand in (r / "bin" / "conda", r / "condabin" / "conda", r / "bin" / "mamba"):
            if cand.is_file():
                conda_bin = str(cand)
                break
        if conda_bin:
            break

discovered = []
seen_prefixes = set()

def add_prefix(p, force_base=False):
    key = str(p)
    if key in seen_prefixes:
        return
    seen_prefixes.add(key)
    py_bin = p / "bin" / "python"
    name = "base" if force_base else p.name
    discovered.append({
        "name": name,
        "prefix": str(p),
        "python_path": str(py_bin),
        "exists": py_bin.is_file(),
    })

cli_ok = False
if conda_bin:
    try:
        proc = subprocess.run(
            [conda_bin, "env", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        if proc.returncode == 0:
            data = json.loads(proc.stdout or "{}")
            envs_list = data.get("envs", [])
            if isinstance(envs_list, list):
                cli_ok = True
                for idx, raw_p in enumerate(envs_list):
                    p_obj = Path(str(raw_p))
                    add_prefix(p_obj, force_base=(idx == 0 and "envs" not in p_obj.parts))
    except Exception:
        cli_ok = False

roots_to_scan = list(std_roots)
if conda_bin:
    cb_path = Path(conda_bin)
    if cb_path.parent.name in ("bin", "condabin"):
        roots_to_scan.insert(0, cb_path.parent.parent)

for root in roots_to_scan:
    envs_dir = root / "envs"
    if not envs_dir.is_dir():
        continue
    if (root / "bin" / "python").is_file() or (root / "conda-meta").is_dir():
        add_prefix(root, force_base=True)
    try:
        children = sorted(envs_dir.iterdir(), key=lambda x: x.name)
    except OSError:
        continue
    for child in children:
        if child.is_dir() and not child.name.startswith("."):
            add_prefix(child, force_base=False)

reg_path = home / ".behavior_pipeline_envs.json"
reg_data = {}
if reg_path.is_file():
    try:
        loaded = json.loads(reg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            reg_data = loaded
    except Exception:
        reg_data = {}

gpus = []
if shutil.which("nvidia-smi"):
    try:
        gproc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if gproc.returncode == 0:
            for line in gproc.stdout.splitlines():
                parts = [c.strip() for c in line.split(",")]
                if len(parts) < 2 or not parts[0]:
                    continue
                gpus.append({
                    "index": parts[0],
                    "name": parts[1],
                    "utilization_pct": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0,
                    "memory_used_mib": int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0,
                    "memory_free_mib": int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0,
                    "memory_total_mib": int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 0,
                    "temperature_c": int(parts[6]) if len(parts) > 6 and parts[6].isdigit() else None,
                })
    except Exception:
        pass

print(json.dumps({
    "ok": True,
    "conda_available": bool(conda_bin or discovered or cli_ok),
    "tmux_available": shutil.which("tmux") is not None,
    "registry_path": str(reg_path),
    "registry": reg_data,
    "discovered_envs": discovered,
    "gpus": gpus,
}))
""".strip()


_REMOTE_SAVE_ROLE_PYTHON = """
import json, os, sys, tempfile
from pathlib import Path

role_key = sys.argv[1]
raw_py = sys.argv[2]
fallback_name = sys.argv[3]

cand = Path(raw_py).expanduser()
if cand.is_dir():
    cand = cand / "bin" / "python"

if cand.parent.name in ("bin", "Scripts"):
    env_name = cand.parent.parent.name
else:
    env_name = fallback_name or cand.parent.name

reg_path = Path.home() / ".behavior_pipeline_envs.json"
reg_path.parent.mkdir(parents=True, exist_ok=True)
data = {}
if reg_path.is_file():
    try:
        loaded = json.loads(reg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except Exception:
        data = {}

entry = {"name": env_name, "path": str(cand)}
data[role_key] = entry

fd, tmp_name = tempfile.mkstemp(dir=str(reg_path.parent), prefix=".envs_tmp_", suffix=".json")
try:
    with os.fdopen(fd, "w", encoding="utf-8", newline="\\n") as fh:
        json.dump(data, fh, indent=4)
    Path(tmp_name).replace(reg_path)
except Exception:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise

exists = cand.is_file()
print(json.dumps({
    "ok": True,
    "role": role_key,
    "name": env_name,
    "path": str(cand),
    "python_path": str(cand),
    "valid": exists,
    "exists": exists,
    "mapping": entry,
    "registry_path": str(reg_path),
}))
""".strip()


def _format_remote_roles(registry_data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    roles: dict[str, dict[str, Any]] = {}
    for role_key, spec in ROLE_SPECS.items():
        entry = registry_data.get(role_key) if isinstance(registry_data, Mapping) else None
        if isinstance(entry, Mapping) and (entry.get("path") or entry.get("python_path")):
            py_str = str(entry.get("path") or entry.get("python_path") or "")
            name_str = str(entry.get("name") or "")
            exists = bool(entry.get("exists", entry.get("valid", True)))
            roles[role_key] = {
                "role": role_key,
                "label": spec["display_name"],
                "display_name": spec["display_name"],
                "required": bool(spec["required"]),
                "mapped": True,
                "name": name_str,
                "path": py_str,
                "python_path": py_str,
                "exists": exists,
                "valid": exists,
            }
        else:
            roles[role_key] = {
                "role": role_key,
                "label": spec["display_name"],
                "display_name": spec["display_name"],
                "required": bool(spec["required"]),
                "mapped": False,
                "name": "",
                "path": None,
                "python_path": "",
                "exists": False,
                "valid": False,
            }
    return roles


def discover_remote_conda_envs(
    profile: ComputeProfile | Mapping[str, Any],
) -> dict[str, Any]:
    """
    Discover Conda environments, pipeline role mappings, GPUs, and tmux availability
    on a remote SSH or HPC host via ``ssh_exec``.
    """
    prof = _ensure_profile(profile)
    if prof.kind not in {"ssh", "hpc"}:
        raise ValueError("discover_remote_conda_envs requires a remote 'ssh' or 'hpc' ComputeProfile.")

    empty_roles = _format_remote_roles({})
    if not prof.host:
        return {
            "ok": False,
            "profile_id": prof.id,
            "host": "",
            "conda_available": False,
            "tmux_available": False,
            "discovered_envs": [],
            "roles": empty_roles,
            "gpus": [],
            "error": "SSH host is empty.",
        }

    res = ssh_exec(prof, "python3 -", stdin_text=_REMOTE_DISCOVER_ENVS_PYTHON, timeout=45)
    if not res["ok"]:
        err = (res.get("stderr") or "").strip() or "Failed to query remote environments over SSH."
        return {
            "ok": False,
            "profile_id": prof.id,
            "host": prof.host,
            "conda_available": False,
            "tmux_available": False,
            "discovered_envs": [],
            "roles": empty_roles,
            "gpus": [],
            "error": err,
        }

    lines = [ln.strip() for ln in (res.get("stdout") or "").splitlines() if ln.strip()]
    if not lines:
        return {
            "ok": False,
            "profile_id": prof.id,
            "host": prof.host,
            "conda_available": False,
            "tmux_available": False,
            "discovered_envs": [],
            "roles": empty_roles,
            "gpus": [],
            "error": "Remote environment probe returned empty output.",
        }

    try:
        raw = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "profile_id": prof.id,
            "host": prof.host,
            "conda_available": False,
            "tmux_available": False,
            "discovered_envs": [],
            "roles": empty_roles,
            "gpus": [],
            "error": f"Failed to parse remote environment JSON: {exc}",
        }

    discovered = list(raw.get("discovered_envs") or [])
    discovered_by_path = {
        str(item.get("python_path") or ""): bool(item.get("exists", True))
        for item in discovered
        if isinstance(item, Mapping)
    }

    if isinstance(raw.get("roles"), dict) and raw["roles"]:
        roles = dict(raw["roles"])
    else:
        reg_dict = raw.get("registry") if isinstance(raw.get("registry"), Mapping) else {}
        roles = _format_remote_roles(reg_dict)
        for role_info in roles.values():
            py_p = role_info.get("python_path") or ""
            if py_p and py_p in discovered_by_path:
                role_info["exists"] = discovered_by_path[py_p]
                role_info["valid"] = discovered_by_path[py_p]

    return {
        "ok": bool(raw.get("ok", True)),
        "profile_id": prof.id,
        "host": prof.host,
        "conda_available": bool(raw.get("conda_available", bool(discovered))),
        "tmux_available": bool(raw.get("tmux_available", False)),
        "registry_path": str(raw.get("registry_path") or "~/.behavior_pipeline_envs.json"),
        "discovered_envs": discovered,
        "roles": roles,
        "gpus": list(raw.get("gpus") or []),
        "error": raw.get("error"),
    }


def save_remote_conda_role(
    profile: ComputeProfile | Mapping[str, Any],
    role: str,
    python_path: str,
) -> dict[str, Any]:
    """
    Validate ``role`` and atomically persist its Python interpreter path to
    ``~/.behavior_pipeline_envs.json`` on the remote SSH/HPC host.
    """
    prof = _ensure_profile(profile)
    if prof.kind not in {"ssh", "hpc"}:
        raise ValueError("save_remote_conda_role requires a remote 'ssh' or 'hpc' ComputeProfile.")

    canonical_role = normalize_role_key(role)
    cleaned_py = str(python_path or "").strip()
    if not cleaned_py:
        raise ValueError("python_path must be a non-empty string.")
    if not prof.host:
        return {
            "ok": False,
            "role": canonical_role,
            "error": "SSH host is empty.",
        }

    norm_posix = cleaned_py.rstrip("/")
    parent_name = posixpath.basename(posixpath.dirname(norm_posix))
    if parent_name.lower() in {"bin", "scripts"}:
        inferred_name = posixpath.basename(posixpath.dirname(posixpath.dirname(norm_posix)))
    else:
        inferred_name = posixpath.basename(norm_posix) or canonical_role

    remote_cmd = (
        f"python3 - {shlex.quote(canonical_role)} "
        f"{shlex.quote(cleaned_py)} {shlex.quote(inferred_name)}"
    )
    res = ssh_exec(prof, remote_cmd, stdin_text=_REMOTE_SAVE_ROLE_PYTHON, timeout=30)
    if not res["ok"]:
        err = (res.get("stderr") or "").strip() or "Failed to write remote environment registry."
        return {
            "ok": False,
            "role": canonical_role,
            "name": inferred_name,
            "path": cleaned_py,
            "python_path": cleaned_py,
            "error": err,
        }

    lines = [ln.strip() for ln in (res.get("stdout") or "").splitlines() if ln.strip()]
    if not lines:
        return {
            "ok": False,
            "role": canonical_role,
            "name": inferred_name,
            "path": cleaned_py,
            "python_path": cleaned_py,
            "error": "Remote registry write returned empty output.",
        }

    parsed = json.loads(lines[-1])
    parsed.setdefault("error", None)
    return parsed
