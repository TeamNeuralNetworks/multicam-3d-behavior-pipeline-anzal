"""
Remote batch job submission, scheduler state polling, cancellation, and
quota-aware iterative HPC backlog coordination.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import uuid
import logging
import posixpath
import re
import shlex
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from behavior_pipeline.compute.profiles import (
    VALID_SESSION_MODES,
    ComputeProfile,
    build_tmux_attach_command,
    render_scheduler_script,
)
from behavior_pipeline.compute.ssh_sync import (
    _directory_size_bytes,
    cleanup_remote_tracked_videos,
    has_valid_pose3d_csv,
    verify_cleanup_download,
    new_remote_workspace,
    parse_df_pk_output,
    pull_workspace_results,
    select_untracked_trials,
    ssh_exec,
    stage_remote_workspace,
    sync_results_from_remote,
    sync_trials_to_remote,
    validate_remote_data_root,
)
from behavior_pipeline.utils.path_utils import robust_resolve
from behavior_pipeline.utils.file_io import atomic_destination, locked_path

logger = logging.getLogger(__name__)

TERMINAL_JOB_STATES: frozenset[str] = frozenset({"COMPLETED", "FAILED", "CANCELLED"})

_SLURM_PENDING_STATES: frozenset[str] = frozenset(
    {
        "PD",
        "PENDING",
        "CF",
        "CONFIGURING",
        "RH",
        "REQUEUE_HOLD",
        "RF",
        "REQUEUE_FED",
        "RD",
        "RESV_DEL_HOLD",
        "SE",
        "SPECIAL_EXIT",
    }
)
_SLURM_RUNNING_STATES: frozenset[str] = frozenset(
    {
        "R",
        "RUNNING",
        "CG",
        "COMPLETING",
        "SO",
        "STAGE_OUT",
        "S",
        "SUSPENDED",
        "ST",
        "STOPPED",
    }
)
_SLURM_COMPLETED_STATES: frozenset[str] = frozenset({"CD", "COMPLETED"})
_SLURM_CANCELLED_STATES: frozenset[str] = frozenset({"CA", "CANCELLED"})
_SLURM_FAILED_STATES: frozenset[str] = frozenset(
    {
        "F",
        "FAILED",
        "TO",
        "TIMEOUT",
        "OOM",
        "OUT_OF_MEMORY",
        "NF",
        "NODE_FAIL",
        "BF",
        "BOOT_FAIL",
        "DL",
        "DEADLINE",
        "PR",
        "PREEMPTED",
        "RV",
        "REVOKED",
    }
)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9._:-]+$")


def _ensure_profile(profile: ComputeProfile | Mapping[str, Any]) -> ComputeProfile:
    return profile if isinstance(profile, ComputeProfile) else ComputeProfile.from_dict(profile)


def _emit_log(on_log: Callable[[str], None] | None, message: str) -> None:
    logger.info("%s", message)
    if on_log is not None:
        on_log(message)


def _validate_job_id(job_id: str) -> str:
    cleaned = str(job_id or "").strip()
    if not cleaned or not _SAFE_JOB_ID_RE.match(cleaned):
        raise ValueError(f"Invalid remote job identifier '{job_id}'.")
    return cleaned


def _normalize_slurm_token(raw_state: str) -> str:
    """Normalize a raw Slurm state string (e.g. ``CANCELLED by 1001``) to canonical state."""
    token = str(raw_state or "").strip().upper()
    if not token:
        return "UNKNOWN"
    token = token.split()[0].rstrip("+")
    if token in _SLURM_PENDING_STATES:
        return "PENDING"
    if token in _SLURM_RUNNING_STATES:
        return "RUNNING"
    if token in _SLURM_COMPLETED_STATES:
        return "COMPLETED"
    if token in _SLURM_CANCELLED_STATES or token.startswith("CANCEL"):
        return "CANCELLED"
    if token in _SLURM_FAILED_STATES:
        return "FAILED"
    return "UNKNOWN"


def parse_submitted_job_id(scheduler: str, submit_stdout: str) -> str:
    """Extract the scheduler job ID from ``sbatch``, ``qsub``, or background PID stdout."""
    text = (submit_stdout or "").strip()
    if not text:
        raise RuntimeError("Submission command produced empty stdout; unable to determine job ID.")

    sched = str(scheduler or "").lower()
    if sched == "slurm":
        match = re.search(r"Submitted batch job\s+(\d+)", text, flags=re.IGNORECASE)
        if match:
            return match.group(1)
        first_token = text.splitlines()[-1].strip().split(";")[0].strip()
        if first_token.isdigit():
            return first_token

    if sched == "sge":
        match = re.search(r"Your job\s+(\d+)", text, flags=re.IGNORECASE)
        if match:
            return match.group(1)

    last_line = text.splitlines()[-1].strip()
    tokens = last_line.split()
    candidate = tokens[0] if tokens else last_line
    if _SAFE_JOB_ID_RE.match(candidate):
        return candidate

    digits = re.search(r"(\d+)", text)
    if digits:
        return digits.group(1)
    raise RuntimeError(f"Unable to parse job identifier from submission output: '{text}'")


def parse_slurm_state(
    squeue_stdout: str = "",
    sacct_stdout: str = "",
    job_id: str = "",
) -> dict[str, Any]:
    """
    Parse ``squeue`` and ``sacct`` pipe-delimited outputs into a canonical job status dict.

    Expected ``squeue`` format: ``%i|%T|%M|%R`` (headerless).
    Expected ``sacct`` format: ``JobIDRaw|JobID|State|ExitCode`` (headerless, ``-P``).
    """
    target_id = str(job_id or "").strip()

    for raw_line in (squeue_stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("|")
        row_id = parts[0].strip()
        if target_id and row_id != target_id and not row_id.startswith(f"{target_id}_"):
            continue
        raw_state = parts[1].strip() if len(parts) > 1 else ""
        elapsed = parts[2].strip() if len(parts) > 2 else None
        reason = parts[3].strip() if len(parts) > 3 else None
        canonical = _normalize_slurm_token(raw_state)
        return {
            "job_id": target_id or row_id,
            "state": canonical,
            "raw_state": raw_state,
            "terminal": canonical in TERMINAL_JOB_STATES,
            "exit_code": None,
            "elapsed": elapsed,
            "reason": reason,
        }

    parent_record: tuple[str, str] | None = None
    step_records: list[tuple[str, str]] = []

    for raw_line in (sacct_stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) < 3:
            continue
        job_raw = parts[0].strip()
        job_label = parts[1].strip()
        raw_state = parts[2].strip()
        exit_code = parts[3].strip() if len(parts) > 3 else None

        is_step = "." in job_raw or "." in job_label
        if target_id:
            base_raw = job_raw.split(".")[0].split("_")[0]
            base_lbl = job_label.split(".")[0].split("_")[0]
            if target_id not in {base_raw, base_lbl}:
                continue

        if not is_step and parent_record is None:
            parent_record = (raw_state, exit_code or "")
        else:
            step_records.append((raw_state, exit_code or ""))

    chosen = parent_record or (step_records[0] if step_records else None)
    if chosen is not None:
        raw_state, exit_code = chosen
        canonical = _normalize_slurm_token(raw_state)
        if canonical == "COMPLETED" and exit_code and not exit_code.startswith("0:"):
            canonical = "FAILED"
        if canonical == "COMPLETED":
            for step_state, step_exit in step_records:
                norm_step = _normalize_slurm_token(step_state)
                if norm_step == "FAILED" or (step_exit and not step_exit.startswith("0:")):
                    canonical = "FAILED"
                    exit_code = step_exit or exit_code
                    break
        return {
            "job_id": target_id,
            "state": canonical,
            "raw_state": raw_state,
            "terminal": canonical in TERMINAL_JOB_STATES,
            "exit_code": exit_code or None,
            "elapsed": None,
            "reason": None,
        }

    return {
        "job_id": target_id,
        "state": "UNKNOWN",
        "raw_state": "",
        "terminal": False,
        "exit_code": None,
        "elapsed": None,
        "reason": "The job is not visible in Slurm queue or accounting data yet.",
    }


def _space_limits(report: str) -> tuple[int | None, int | None]:
    disk, _, quota = report.partition("__BP_QUOTA__")
    free = parse_df_pk_output(disk)["free_bytes"]
    if free is None:
        return None, None
    row = disk.strip().splitlines()[-1].split()
    devices = {row[0], row[-1]}
    remaining = []
    for line in quota.splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[0] not in devices:
            continue
        try:
            used, soft, hard = (int(value.rstrip("*")) for value in fields[1:4])
        except ValueError:
            continue
        limits = [limit for limit in (soft, hard) if limit > 0]
        if limits:
            remaining.append(max(0, min(limits) - used) * 1024)
    return free, min(remaining) if remaining else None


def _remote_jobs_dir(profile: ComputeProfile) -> str:
    if profile.remote_data_root:
        return posixpath.join(profile.remote_data_root.rstrip("/"), "slurm_logs")
    return "/tmp/bp_slurm_logs"


def submit_remote_job(
    profile: ComputeProfile | Mapping[str, Any],
    steps: list[str],
    remote_config_path: str,
    extra_cli_args: list[str] | None = None,
    *,
    job_name: str = "bp_job",
    session_mode: str | None = None,
    step_cli_args: list[list[str]] | None = None,
    submission_key: str | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    Render, stage, and submit a remote batch, detached tmux, or background SSH pipeline job.

    Returns
    -------
    dict[str, Any]
        ``{"ok": bool, "job_id": str | None, "mode": str, "scheduler": str, "tmux_session": str | None, "tmux_attach_cmd": str | None, "remote_script_path": str, "remote_log_path": str, "script_content": str, ...}``
    """
    prof = _ensure_profile(profile)
    if prof.kind not in {"ssh", "hpc"}:
        raise ValueError("submit_remote_job requires a remote 'ssh' or 'hpc' ComputeProfile.")

    effective_mode = str(session_mode or prof.session_mode or "auto").strip().lower()
    if effective_mode not in VALID_SESSION_MODES:
        raise ValueError(
            f"Invalid session_mode '{effective_mode}'. Expected one of {VALID_SESSION_MODES}."
        )

    render_prof = prof
    if effective_mode == "slurm":
        render_prof = ComputeProfile.from_dict({**prof.to_dict(), "kind": "hpc", "scheduler": "slurm"})

    jobs_dir = _remote_jobs_dir(prof)
    if submission_key is not None and not re.fullmatch(r"[a-f0-9]{12}", submission_key):
        raise ValueError("Invalid submission key.")
    ts = submission_key or (datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:12])
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", job_name).strip("._-") or "bp_job"
    remote_script_path = posixpath.join(jobs_dir, f"{safe_name}_{ts}.sh")
    receipt = None
    batch_log = None
    if render_prof.kind == "hpc" and render_prof.scheduler in {"sge", "pbs"} and effective_mode == "auto":
        receipt = posixpath.join(jobs_dir, f"{safe_name}_{ts}.exit")
        batch_log = posixpath.join(jobs_dir, f"{safe_name}_{ts}.out")

    script_content = render_scheduler_script(
        render_prof,
        steps=steps,
        remote_config_path=remote_config_path,
        job_name=job_name,
        extra_cli_args=extra_cli_args,
        step_cli_args=step_cli_args,
        exit_path=receipt,
        batch_log_path=batch_log,
    )

    quoted_dir = shlex.quote(jobs_dir)
    quoted_script = shlex.quote(remote_script_path)

    probe_tmux_during_stage = prof.kind == "ssh" and effective_mode == "auto"
    stage_cmd = f"mkdir -p {quoted_dir} && cat > {quoted_script} && chmod 700 {quoted_script}"
    if submission_key is not None:
        stage_cmd = (
            f"mkdir -p {quoted_dir} && "
            f"if test -f {quoted_script}; then cat >/dev/null; else "
            f"cat > {quoted_script}.stage.$$ && chmod 700 {quoted_script}.stage.$$ "
            f"&& mv {quoted_script}.stage.$$ {quoted_script}; fi"
        )
    if probe_tmux_during_stage:
        stage_cmd += " && (command -v tmux >/dev/null 2>&1 && echo __BP_TMUX_YES__ || echo __BP_TMUX_NO__)"

    stage_res = ssh_exec(prof, stage_cmd, stdin_text=script_content)
    if not stage_res["ok"]:
        err = stage_res["stderr"].strip() or "Failed to stage remote job script."
        _emit_log(on_log, f"Job staging failed: {err}")
        fallback_sched = prof.scheduler if prof.kind == "hpc" else "ssh"
        return {
            "ok": False,
            "job_id": None,
            "mode": effective_mode if effective_mode != "auto" else fallback_sched,
            "scheduler": fallback_sched,
            "tmux_session": None,
            "tmux_attach_cmd": None,
            "remote_script_path": remote_script_path,
            "remote_log_path": posixpath.join(jobs_dir, f"{safe_name}_{ts}.out"),
            "script_content": script_content,
            "stdout": stage_res["stdout"],
            "stderr": err,
        }

    def submit_once(command: str, scheduler: str) -> dict:
        if submission_key is None:
            return ssh_exec(prof, command)
        receipt_path = shlex.quote(f"{jobs_dir}/{safe_name}_{ts}.submitted")
        claim = shlex.quote(f"{jobs_dir}/{safe_name}_{ts}.submitting")
        # A lost SSH response can be replayed using the remote submission receipt.
        # An unresolved claim blocks a second scheduler submission.
        guarded = (
            f"if test -f {receipt_path}; then cat {receipt_path}; "
            f"elif mkdir {claim} 2>/dev/null; then "
            f"if ( {command} ) > {receipt_path}.tmp; then "
            f"mv {receipt_path}.tmp {receipt_path} && cat {receipt_path}; "
            f'else rc=$?; rmdir {claim}; exit "$rc"; fi; '
            "else echo 'Submission outcome is pending reconciliation.' >&2; exit 75; fi"
        )
        result = ssh_exec(prof, guarded)
        if not result["ok"] and result.get("stderr", "").strip() == "Submission outcome is pending reconciliation.":
            if scheduler == "slurm":
                lookup = ssh_exec(
                    prof, f"squeue --noheader --name={shlex.quote(safe_name)} --format=%A; "
                    f"sacct -X -n -P --name={shlex.quote(safe_name)} --format=JobIDRaw",
                )
                ids = {line.strip() for line in lookup["stdout"].splitlines() if line.strip().isdigit()}
                if len(ids) == 1:
                    return {**lookup, "ok": True, "stdout": f"Submitted batch job {ids.pop()}"}
            elif scheduler == "tmux":
                found = ssh_exec(prof, f"tmux has-session -t ={quoted_tmux} || test -f {quoted_exit}")
                if found["ok"]:
                    return found
            else:
                job_name_arg = shlex.quote(safe_name)
                if scheduler == "pbs":
                    lookup_cmd = f"qselect -x -N {job_name_arg} 2>/dev/null || qselect -N {job_name_arg}"
                elif scheduler == "sge":
                    script = (
                        "import sys, xml.etree.ElementTree as ET; "
                        "tree = ET.parse(sys.stdin); "
                        "[print(job.findtext('JB_job_number')) for job in tree.iter('job_list') "
                        "if job.findtext('JB_name') == sys.argv[1]]"
                    )
                    listing = f"qstat -xml | python3 -c {shlex.quote(script)} {job_name_arg}"
                    accounting = f"qacct -j {job_name_arg} 2>/dev/null | awk -v key=jobnumber '$1 == key {{print $2}}'"
                    lookup_cmd = f'ids=$({listing}); if test -n "$ids"; then printf "%s\n" "$ids"; else {accounting}; fi'
                elif scheduler == "custom" and prof.custom_find_job_cmd:
                    lookup_cmd = prof.custom_find_job_cmd.replace("{job_name}", job_name_arg)
                elif scheduler == "ssh":
                    lookup_cmd = f"cat {quoted_pid_file}"
                else:
                    lookup_cmd = None
                if lookup_cmd:
                    found = ssh_exec(prof, lookup_cmd)
                    ids = {line.strip() for line in found["stdout"].splitlines()
                           if _SAFE_JOB_ID_RE.fullmatch(line.strip())}
                    if found["ok"] and len(ids) == 1:
                        return {**found, "stdout": ids.pop()}
        return result

    use_tmux = effective_mode == "tmux" or (
        probe_tmux_during_stage and "__BP_TMUX_YES__" in (stage_res.get("stdout") or "")
    )

    if use_tmux:
        base_slug = safe_name[3:] if safe_name.startswith("bp_") and len(safe_name) > 3 else safe_name
        tmux_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", base_slug).strip("_") or "job"
        tmux_session = f"bp_{tmux_slug}_{ts}"
        remote_log_path = posixpath.join(jobs_dir, f"{tmux_session}.out")
        exit_file_path = posixpath.join(jobs_dir, f"{tmux_session}.exit")
        quoted_tmux = shlex.quote(tmux_session)
        quoted_log = shlex.quote(remote_log_path)
        quoted_exit = shlex.quote(exit_file_path)

        command = f'bash {quoted_script} > {quoted_log} 2>&1; printf "%s\\n" "$?" > {quoted_exit}'
        shell_command = f"bash -c {shlex.quote(command)}"
        submit_cmd = f"tmux new-session -d -s {quoted_tmux} {shlex.quote(shell_command)}"
        _emit_log(on_log, f"Submitting remote job via detached tmux: {submit_cmd}")
        sub_res = submit_once(submit_cmd, "tmux")
        if not sub_res["ok"]:
            err = sub_res["stderr"].strip() or sub_res["stdout"].strip() or "tmux session launch failed."
            _emit_log(on_log, f"tmux submission error: {err}")
            return {
                "ok": False,
                "job_id": None,
                "mode": "tmux",
                "scheduler": "tmux",
                "tmux_session": tmux_session,
                "tmux_attach_cmd": None,
                "remote_script_path": remote_script_path,
                "remote_log_path": remote_log_path,
                "script_content": script_content,
                "stdout": sub_res["stdout"],
                "stderr": err,
            }

        attach_cmd = build_tmux_attach_command(prof, tmux_session)
        _emit_log(on_log, f"Remote detached tmux session launched: {tmux_session}.")
        return {
            "ok": True,
            "job_id": tmux_session,
            "mode": "tmux",
            "scheduler": "tmux",
            "tmux_session": tmux_session,
            "tmux_attach_cmd": attach_cmd,
            "remote_script_path": remote_script_path,
            "remote_log_path": remote_log_path,
            "script_content": script_content,
            "stdout": sub_res["stdout"].strip(),
            "stderr": sub_res["stderr"].strip(),
        }

    use_batch = (prof.kind == "hpc" and effective_mode != "nohup") or effective_mode == "slurm"
    if use_batch:
        scheduler_kind = render_prof.scheduler
        if scheduler_kind == "slurm":
            submit_cmd = f"sbatch {quoted_script}"
        elif scheduler_kind in {"sge", "pbs"}:
            submit_cmd = f"qsub {quoted_script}"
        elif scheduler_kind == "custom":
            if not prof.custom_submit_cmd:
                raise ValueError("Custom HPC profile requires 'custom_submit_cmd'.")
            if "{script}" in prof.custom_submit_cmd:
                submit_cmd = prof.custom_submit_cmd.replace("{script}", quoted_script)
            else:
                submit_cmd = f"{prof.custom_submit_cmd} {quoted_script}"
        else:
            raise ValueError(f"Unsupported scheduler '{scheduler_kind}'.")

        _emit_log(on_log, f"Submitting remote job via {scheduler_kind}: {submit_cmd}")
        sub_res = submit_once(submit_cmd, scheduler_kind)
        if not sub_res["ok"]:
            err = sub_res["stderr"].strip() or sub_res["stdout"].strip() or "Job submission failed."
            _emit_log(on_log, f"Job submission error: {err}")
            return {
                "ok": False,
                "job_id": None,
                "mode": scheduler_kind,
                "scheduler": scheduler_kind,
                "tmux_session": None,
                "tmux_attach_cmd": None,
                "remote_script_path": remote_script_path,
                "remote_log_path": posixpath.join(jobs_dir, f"{safe_name}_{ts}.out"),
                "script_content": script_content,
                "stdout": sub_res["stdout"],
                "stderr": err,
            }

        job_id = parse_submitted_job_id(scheduler_kind, sub_res["stdout"])
        remote_log_path = batch_log or f"{jobs_dir}/{safe_name}_{job_id}.out"
        _emit_log(on_log, f"Remote job submitted with ID {job_id}.")
        return {
            "ok": True,
            "job_id": job_id,
            "mode": scheduler_kind,
            "scheduler": scheduler_kind,
            "tmux_session": None,
            "tmux_attach_cmd": None,
            "remote_script_path": remote_script_path,
            "remote_log_path": remote_log_path,
            "remote_exit_path": receipt,
            "script_content": script_content,
            "stdout": sub_res["stdout"].strip(),
            "stderr": sub_res["stderr"].strip(),
        }

    log_file_unquoted = posixpath.join(jobs_dir, f"{safe_name}_{ts}.out")
    log_file = shlex.quote(log_file_unquoted)
    exit_prefix = shlex.quote(posixpath.join(jobs_dir, "ssh_pid_"))
    quoted_pid_file = shlex.quote(f"{jobs_dir}/{safe_name}_{ts}.pid")
    command = f'bash {quoted_script}; rc=$?; printf "%s\\n" "$rc" > {exit_prefix}$$'
    if submission_key:
        command = f'printf "%s\n" "$$" > {quoted_pid_file}.tmp && mv {quoted_pid_file}.tmp {quoted_pid_file} && ' + command
    submit_cmd = f"nohup setsid bash -c {shlex.quote(command)} > {log_file} 2>&1 < /dev/null & echo $!"

    _emit_log(on_log, f"Submitting remote job via ssh: {submit_cmd}")
    sub_res = submit_once(submit_cmd, "ssh")
    if not sub_res["ok"]:
        err = sub_res["stderr"].strip() or sub_res["stdout"].strip() or "Job submission failed."
        _emit_log(on_log, f"Job submission error: {err}")
        return {
            "ok": False,
            "job_id": None,
            "mode": "nohup",
            "scheduler": "ssh",
            "tmux_session": None,
            "tmux_attach_cmd": None,
            "remote_script_path": remote_script_path,
            "remote_log_path": log_file_unquoted,
            "script_content": script_content,
            "stdout": sub_res["stdout"],
            "stderr": err,
        }

    job_id = parse_submitted_job_id("ssh", sub_res["stdout"])
    _emit_log(on_log, f"Remote job submitted with ID {job_id}.")
    return {
        "ok": True,
        "job_id": job_id,
        "mode": "nohup",
        "scheduler": "ssh",
        "tmux_session": None,
        "tmux_attach_cmd": None,
        "remote_script_path": remote_script_path,
        "remote_log_path": log_file_unquoted,
        "script_content": script_content,
        "stdout": sub_res["stdout"].strip(),
        "stderr": sub_res["stderr"].strip(),
    }


def poll_remote_job(
    profile: ComputeProfile | Mapping[str, Any],
    job_id: str,
    *,
    mode: str | None = None,
    remote_log_path: str | None = None,
    remote_exit_path: str | None = None,
) -> dict[str, Any]:
    """
    Query the execution state of a remote Slurm, SGE, PBS, custom, detached tmux, or SSH PID job.

    Returns a dictionary with canonical ``state`` in
    ``{"PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED", "UNKNOWN"}``
    and boolean ``terminal``.
    """
    prof = _ensure_profile(profile)
    if prof.kind not in {"ssh", "hpc"}:
        raise ValueError("poll_remote_job requires a remote 'ssh' or 'hpc' ComputeProfile.")

    safe_id = _validate_job_id(job_id)
    quoted_id = shlex.quote(safe_id)
    norm_mode = str(mode or "").strip().lower()

    if norm_mode == "tmux" or (not norm_mode and safe_id.startswith("bp_")):
        jobs_dir = _remote_jobs_dir(prof)
        if remote_log_path and str(remote_log_path).strip().endswith(".out"):
            exit_path = str(remote_log_path).strip()[:-4] + ".exit"
        else:
            exit_path = posixpath.join(jobs_dir, f"{safe_id}.exit")
        quoted_exit = shlex.quote(exit_path)
        tmux_probe = (
            f"if tmux has-session -t {quoted_id} 2>/dev/null; then echo RUNNING; "
            f"elif [ -f {quoted_exit} ]; then echo EXIT:$(cat {quoted_exit}); "
            "else echo UNKNOWN; fi"
        )
        res = ssh_exec(prof, tmux_probe)
        if not res["ok"]:
            return {
                "ok": False,
                "job_id": safe_id,
                "mode": "tmux",
                "state": "UNKNOWN",
                "raw_state": "",
                "terminal": False,
                "exit_code": None,
                "reason": res["stderr"].strip() or "SSH tmux poll command failed.",
            }
        token = res["stdout"].strip().splitlines()[-1].strip() if res["stdout"].strip() else ""
        if token == "RUNNING":
            return {
                "ok": True,
                "job_id": safe_id,
                "mode": "tmux",
                "state": "RUNNING",
                "raw_state": token,
                "terminal": False,
                "exit_code": None,
                "reason": None,
            }
        if re.fullmatch(r"EXIT:\d+", token):
            code = token.split(":", 1)[1].strip()
            final_state = "COMPLETED" if code == "0" else "FAILED"
            return {
                "ok": True,
                "job_id": safe_id,
                "mode": "tmux",
                "state": final_state,
                "raw_state": token,
                "terminal": True,
                "exit_code": code,
                "reason": None,
            }
        return {
            "ok": True,
            "job_id": safe_id,
            "mode": "tmux",
            "state": "UNKNOWN",
            "raw_state": token,
            "terminal": False,
            "exit_code": None,
            "reason": "The tmux session ended without an exit record.",
        }

    if norm_mode == "slurm" or (
        not norm_mode and prof.kind == "hpc" and prof.scheduler == "slurm"
    ):
        probe = (
            f'squeue -j {quoted_id} -h -o "%i|%T|%M|%R" 2>/dev/null || true; '
            "echo __BP_SACCT__; "
            f"sacct -j {quoted_id} -n -P -o JobIDRaw,JobID,State,ExitCode 2>/dev/null || true"
        )
        res = ssh_exec(prof, probe)
        if not res["ok"]:
            return {
                "ok": False,
                "job_id": safe_id,
                "state": "UNKNOWN",
                "raw_state": "",
                "terminal": False,
                "exit_code": None,
                "reason": res["stderr"].strip() or "SSH poll command failed.",
            }
        parts = res["stdout"].split("__BP_SACCT__", 1)
        sq_out = parts[0] if parts else ""
        sa_out = parts[1] if len(parts) > 1 else ""
        parsed = parse_slurm_state(squeue_stdout=sq_out, sacct_stdout=sa_out, job_id=safe_id)
        parsed["ok"] = True
        return parsed

    if (norm_mode or prof.scheduler) in {"sge", "pbs"} and prof.kind == "hpc":
        probe = (
            f"qstat -j {quoted_id} 2>/dev/null || qstat {quoted_id} 2>/dev/null || echo __BP_QSTAT_ABSENT__"
        )
        if remote_exit_path:
            receipt = shlex.quote(remote_exit_path)
            probe = f'if [ -s {receipt} ]; then echo EXIT:$(cat {receipt}); else {probe}; fi'
        res = ssh_exec(prof, probe)
        if not res["ok"]:
            return {
                "ok": False,
                "job_id": safe_id,
                "state": "UNKNOWN",
                "raw_state": "",
                "terminal": False,
                "exit_code": None,
                "reason": res["stderr"].strip(),
            }
        out = res["stdout"]
        receipt_match = re.fullmatch(r"EXIT:(\d+)", out.strip())
        if receipt_match:
            code = receipt_match.group(1)
            return {"ok": True, "job_id": safe_id, "state": "COMPLETED" if code == "0" else "FAILED",
                    "raw_state": out.strip(), "terminal": True, "exit_code": code, "reason": None}
        if "__BP_QSTAT_ABSENT__" in out or not out.strip():
            return {
                "ok": True,
                "job_id": safe_id,
                "state": "UNKNOWN",
                "raw_state": out.strip(),
                "terminal": False,
                "exit_code": None,
                "reason": "The scheduler no longer lists this job and no exit record is available.",
            }
        lowered = out.lower()
        if "qw" in lowered or "queued" in lowered or " q " in lowered:
            state = "PENDING"
        else:
            state = "RUNNING"
        return {
            "ok": True,
            "job_id": safe_id,
            "state": state,
            "raw_state": out.strip().splitlines()[-1],
            "terminal": False,
            "exit_code": None,
            "reason": None,
        }

    if (norm_mode or prof.scheduler) == "custom" and prof.kind == "hpc":
        if not prof.custom_status_cmd:
            raise ValueError("Custom HPC profile requires 'custom_status_cmd' for polling.")
        cmd = (
            prof.custom_status_cmd.replace("{job_id}", quoted_id)
            if "{job_id}" in prof.custom_status_cmd
            else f"{prof.custom_status_cmd} {quoted_id}"
        )
        res = ssh_exec(prof, cmd)
        raw = res["stdout"].strip()
        norm = _normalize_slurm_token(raw)
        return {
            "ok": res["ok"],
            "job_id": safe_id,
            "state": norm,
            "raw_state": raw,
            "terminal": norm in TERMINAL_JOB_STATES,
            "exit_code": None,
            "reason": res["stderr"].strip() or None,
        }

    # Generic SSH background PID status
    jobs_dir = _remote_jobs_dir(prof)
    exit_file = shlex.quote(posixpath.join(jobs_dir, f"ssh_pid_{safe_id}"))
    ssh_probe = (
        f"if [ -s {exit_file} ]; then echo EXIT:$(cat {exit_file}); "
        f"elif kill -0 {quoted_id} 2>/dev/null; then echo RUNNING; "
        "else echo UNKNOWN; fi"
    )
    res = ssh_exec(prof, ssh_probe)
    if not res["ok"]:
        return {
            "ok": False,
            "job_id": safe_id,
            "state": "UNKNOWN",
            "raw_state": "",
            "terminal": False,
            "exit_code": None,
            "reason": res["stderr"].strip(),
        }
    token = res["stdout"].strip().splitlines()[-1].strip() if res["stdout"].strip() else ""
    if token == "RUNNING":
        return {
            "ok": True,
            "job_id": safe_id,
            "state": "RUNNING",
            "raw_state": token,
            "terminal": False,
            "exit_code": None,
            "reason": None,
        }
    if re.fullmatch(r"EXIT:\d+", token):
        code = token.split(":", 1)[1].strip()
        final_state = "COMPLETED" if code == "0" else "FAILED"
        return {
            "ok": True,
            "job_id": safe_id,
            "state": final_state,
            "raw_state": token,
            "terminal": True,
            "exit_code": code,
            "reason": None,
        }
    return {
        "ok": True,
        "job_id": safe_id,
        "state": "UNKNOWN",
        "raw_state": token,
        "terminal": False,
        "exit_code": None,
        "reason": "The remote process ended without an exit record.",
    }


def fetch_remote_job_logs(
    profile: ComputeProfile | Mapping[str, Any],
    *,
    job_id: str,
    mode: str = "slurm",
    remote_log_path: str | None = None,
    tail_lines: int = 160,
) -> dict[str, Any]:
    """
    Read the latest log lines from a remote Slurm, SGE, PBS, nohup, or detached tmux job.
    """
    prof = _ensure_profile(profile)
    if prof.kind not in {"ssh", "hpc"}:
        raise ValueError("fetch_remote_job_logs requires a remote 'ssh' or 'hpc' ComputeProfile.")

    safe_id = _validate_job_id(job_id)
    n_lines = max(1, int(tail_lines))
    norm_mode = str(mode or ("tmux" if safe_id.startswith("bp_") else "slurm")).strip().lower()
    jobs_dir = _remote_jobs_dir(prof)

    if remote_log_path and str(remote_log_path).strip():
        resolved_log_path = str(remote_log_path).strip()
    elif norm_mode == "tmux":
        resolved_log_path = posixpath.join(jobs_dir, f"{safe_id}.out")
    else:
        resolved_log_path = posixpath.join(jobs_dir, f"bp_job_{safe_id}.out")

    attach_cmd = build_tmux_attach_command(prof, safe_id) if norm_mode == "tmux" else None
    quoted_log = shlex.quote(resolved_log_path)
    quoted_id = shlex.quote(safe_id)
    quoted_dir = shlex.quote(jobs_dir)

    if norm_mode == "tmux":
        log_cmd = (
            f"if [ -s {quoted_log} ]; then tail -n {n_lines} {quoted_log}; "
            f"elif tmux has-session -t {quoted_id} 2>/dev/null; then "
            f"tmux capture-pane -pt {quoted_id} -S -{n_lines} 2>/dev/null || true; "
            f"elif [ -f {quoted_log} ]; then cat {quoted_log}; fi"
        )
    else:
        err_clause = ""
        if resolved_log_path.endswith(".out"):
            quoted_err = shlex.quote(resolved_log_path[:-4] + ".err")
            err_clause = (
                f"if [ -s {quoted_err} ]; then echo '--- stderr ---'; tail -n {n_lines} {quoted_err}; fi; "
            )
        log_cmd = (
            f"if [ -f {quoted_log} ]; then tail -n {n_lines} {quoted_log}; {err_clause}"
            f"else for f in {quoted_dir}/*_{safe_id}.out {quoted_dir}/*_{safe_id}.err; do "
            f"if [ -f \"$f\" ]; then tail -n {n_lines} \"$f\"; fi; done; fi"
        )

    res = ssh_exec(prof, log_cmd)
    if not res["ok"]:
        err = res["stderr"].strip() or "Failed to read remote job logs."
        return {
            "ok": False,
            "lines": "",
            "remote_log_path": resolved_log_path,
            "tmux_attach_cmd": attach_cmd,
            "error": err,
        }

    return {
        "ok": True,
        "lines": res["stdout"],
        "remote_log_path": resolved_log_path,
        "tmux_attach_cmd": attach_cmd,
        "error": None,
    }


def _format_elapsed_from_epoch(created_raw: str) -> str | None:
    text = str(created_raw or "").strip()
    if not text.isdigit():
        return text or None
    created_sec = int(text)
    now_sec = int(datetime.now(tz=timezone.utc).timestamp())
    delta = max(0, now_sec - created_sec)
    hours, rem = divmod(delta, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def discover_live_remote_sessions(
    profile: ComputeProfile | Mapping[str, Any],
) -> dict[str, Any]:
    """
    Discover active ``bp_*`` detached tmux sessions and ``bp_*`` Slurm jobs on a remote host.
    """
    prof = _ensure_profile(profile)
    if prof.kind not in {"ssh", "hpc"}:
        raise ValueError("discover_live_remote_sessions requires a remote 'ssh' or 'hpc' ComputeProfile.")

    if not prof.host:
        return {"ok": False, "sessions": [], "error": "SSH host is empty."}

    probe_cmd = (
        'echo __BP_TMUX__; '
        'tmux list-sessions -F "#{session_name}|#{session_created}" 2>/dev/null || true; '
        'echo __BP_SQUEUE__; '
        'squeue -u "$USER" -h -o "%i|%j|%T|%M" 2>/dev/null || true'
    )
    res = ssh_exec(prof, probe_cmd)
    if not res["ok"]:
        return {
            "ok": False,
            "sessions": [],
            "error": res["stderr"].strip() or "Failed to query live remote sessions.",
        }

    stdout = res.get("stdout") or ""
    if "__BP_SQUEUE__" in stdout:
        before_sq, squeue_part = stdout.split("__BP_SQUEUE__", 1)
        tmux_part = before_sq.split("__BP_TMUX__", 1)[-1] if "__BP_TMUX__" in before_sq else before_sq
    else:
        tmux_part = stdout
        squeue_part = ""

    sessions: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for raw_line in tmux_part.splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 2 and parts[0].startswith("bp_"):
            sess_name, created_str = parts[0], parts[1]
            key = ("tmux", sess_name)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            sessions.append(
                {
                    "remote_job_id": sess_name,
                    "name": sess_name,
                    "mode": "tmux",
                    "state": "RUNNING",
                    "elapsed": _format_elapsed_from_epoch(created_str),
                    "tmux_attach_cmd": build_tmux_attach_command(prof, sess_name),
                }
            )

    for raw_line in squeue_part.splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3:
            jid = parts[0]
            jname = parts[1]
            raw_state = parts[2]
            elapsed = parts[3] if len(parts) > 3 and parts[3] else None
            if not jname.startswith("bp_"):
                continue
            key = ("slurm", jid)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            sessions.append(
                {
                    "remote_job_id": jid,
                    "name": jname,
                    "mode": "slurm",
                    "state": _normalize_slurm_token(raw_state),
                    "elapsed": elapsed,
                    "tmux_attach_cmd": None,
                }
            )

    return {"ok": True, "sessions": sessions, "error": None}


def cancel_remote_job(
    profile: ComputeProfile | Mapping[str, Any],
    job_id: str,
    *,
    mode: str | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Cancel a queued or running remote job via ``scancel``, ``qdel``, ``tmux kill-session``, or ``kill``."""
    prof = _ensure_profile(profile)
    if prof.kind not in {"ssh", "hpc"}:
        raise ValueError("cancel_remote_job requires a remote 'ssh' or 'hpc' ComputeProfile.")

    safe_id = _validate_job_id(job_id)
    quoted_id = shlex.quote(safe_id)
    norm_mode = str(mode or "").strip().lower()

    if norm_mode == "tmux" or (not norm_mode and safe_id.startswith("bp_")):
        cancel_cmd = f"tmux kill-session -t {quoted_id}"
    elif norm_mode == "nohup":
        cancel_cmd = f"kill -TERM -- -{quoted_id} 2>/dev/null || kill -TERM {quoted_id}"
    elif norm_mode == "slurm" or (
        not norm_mode and prof.kind == "hpc" and prof.scheduler == "slurm"
    ):
        cancel_cmd = f"scancel {quoted_id}"
    elif prof.kind == "hpc" and norm_mode != "nohup":
        if (norm_mode or prof.scheduler) in {"sge", "pbs"}:
            cancel_cmd = f"qdel {quoted_id}"
        elif prof.scheduler == "custom" and prof.custom_cancel_cmd:
            cancel_cmd = (
                prof.custom_cancel_cmd.replace("{job_id}", quoted_id)
                if "{job_id}" in prof.custom_cancel_cmd
                else f"{prof.custom_cancel_cmd} {quoted_id}"
            )
        else:
            cancel_cmd = f"kill -TERM {quoted_id}"
    else:
        cancel_cmd = f"kill -TERM {quoted_id}"

    _emit_log(on_log, f"Cancelling remote job {safe_id} via: {cancel_cmd}")
    res = ssh_exec(prof, cancel_cmd)
    return {
        "ok": res["ok"],
        "job_id": safe_id,
        "command": cancel_cmd,
        "stdout": res["stdout"].strip(),
        "stderr": res["stderr"].strip(),
    }


class BacklogCoordinator:
    """
    Quota-aware multi-batch HPC coordinator for large untracked trial backlogs.

    Executes iterative batches:
      1. Discover local trials lacking non-empty ``pose-3d/<model_tag>/*.csv``.
      2. Upload batch videos and metadata via ``sync_trials_to_remote``.
      3. Submit remote inference/triangulation job (``predict``, ``eks``,
         ``eks2anipose``, ``triangulate``).
      4. Poll job state until completion or ``stop_event`` cancellation.
      5. Download tracking outputs via ``sync_results_from_remote`` (preserving
         local ``config.yml``).
      6. Verify local ``pose-3d/<model_tag>/*.csv`` files exist and are non-empty.
      7. Optionally free remote disk space via ``cleanup_remote_tracked_videos``.
    """

    DEFAULT_STEPS: tuple[str, ...] = ("predict", "eks", "eks2anipose", "triangulate")

    def __init__(
        self,
        profile: ComputeProfile | Mapping[str, Any],
        local_data_root: Path | str,
        model_tag: str = "default_sv",
        remote_config_path: str | None = None,
        *,
        budget_gb: float | None = None,
        per_group: int | None = None,
        steps: Sequence[str] | None = None,
        extra_cli_args: list[str] | None = None,
        include_projects: bool = False,
        include_calibration: bool = False,
        cleanup_remote_videos: bool = False,
        dry_run: bool = False,
        poll_interval_sec: float = 15.0,
        max_batches: int | None = None,
        max_unknown_polls: int = 20,
        cfg: dict | None = None,
        workspace_paths: Mapping[str, Path] | None = None,
        stop_event: threading.Event | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.profile = _ensure_profile(profile)
        self.local_data_root = (
            Path(local_data_root).resolve()
            if isinstance(local_data_root, Path) and local_data_root.is_absolute()
            else robust_resolve(str(local_data_root))
        )
        if not self.local_data_root.is_dir():
            raise ValueError(f"Local dataset does not exist: {self.local_data_root}")
        self.model_tag = str(model_tag or "default_sv").strip()
        if remote_config_path:
            self.remote_config_path = str(remote_config_path).strip()
        elif self.profile.remote_data_root:
            self.remote_config_path = posixpath.join(
                self.profile.remote_data_root.rstrip("/"), "config.yml"
            )
        else:
            self.remote_config_path = "config.yml"

        if budget_gb is not None and per_group is not None:
            raise ValueError("budget_gb and per_group are mutually exclusive.")

        self.budget_gb = budget_gb
        self.per_group = per_group
        self.steps: list[str] = list(steps) if steps is not None else list(self.DEFAULT_STEPS)
        self.extra_cli_args = list(extra_cli_args) if extra_cli_args else None
        self.include_projects = bool(include_projects)
        self.include_calibration = bool(include_calibration)
        self.cleanup_remote_videos = bool(cleanup_remote_videos)
        self.dry_run = bool(dry_run)
        self.poll_interval_sec = max(0.0, float(poll_interval_sec))
        self.max_batches = max_batches
        self.max_unknown_polls = max(1, int(max_unknown_polls))
        self.cfg = cfg
        self.workspace_paths = workspace_paths
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.on_progress = on_progress
        self.on_log = on_log

        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "phase": "idle",
            "running": False,
            "batch_index": 0,
            "current_job_id": None,
            "current_job_state": None,
            "trials_completed": 0,
            "remaining_untracked": None,
            "freed_remote_bytes": 0,
            "stopped": False,
            "error": None,
        }

    @property
    def status(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of the coordinator execution state."""
        with self._lock:
            return dict(self._state)

    def stop(self) -> None:
        """Signal cooperative cancellation to the running backlog loop."""
        self.stop_event.set()

    def _update_progress(self, **updates: Any) -> dict[str, Any]:
        with self._lock:
            self._state.update(updates)
            snapshot = dict(self._state)
        if self.on_progress is not None:
            self.on_progress(snapshot)
        return snapshot

    def run(self) -> dict[str, Any]:
        """Resume or execute quota-aware batches for this workspace and profile."""
        if self.workspace_paths is None or self.dry_run:
            return self._run(None)
        identity = (self.profile.id, self.profile.host, self.profile.user,
                    self.profile.remote_data_root, self.model_tag)
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
        checkpoint = self.local_data_root / ".bp_runs" / f"backlog-{key}.json"
        try:
            with locked_path(checkpoint, timeout=0):
                return self._run(checkpoint)
        except BlockingIOError as exc:
            self._update_progress(phase="failed", running=False, error=str(exc))
            return {"ok": False, "error": str(exc)}

    def _run(self, checkpoint: Path | None) -> dict[str, Any]:
        pending = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint and checkpoint.exists() else None

        def persist(batch: dict | None) -> None:
            if checkpoint is None:
                return
            if batch is None:
                checkpoint.unlink(missing_ok=True)
            else:
                with atomic_destination(checkpoint) as target:
                    target.write_text(json.dumps(batch, indent=2, default=str), encoding="utf-8")

        batch_history: list[dict[str, Any]] = []
        total_verified = 0
        total_freed_bytes = 0
        batch_idx = 0

        self._update_progress(
            phase="starting",
            running=True,
            batch_index=0,
            current_job_id=None,
            current_job_state=None,
            trials_completed=0,
            freed_remote_bytes=0,
            stopped=False,
            error=None,
        )

        while True:
            if self.stop_event.is_set():
                _emit_log(self.on_log, "Backlog run cancelled prior to next batch selection.")
                self._update_progress(phase="stopped", running=False, stopped=True)
                return {
                    "ok": False,
                    "stopped": True,
                    "dry_run": self.dry_run,
                    "batches_completed": len(batch_history),
                    "trials_completed": total_verified,
                    "freed_remote_bytes": total_freed_bytes,
                    "batch_history": batch_history,
                    "error": None,
                }

            if self.max_batches is not None and batch_idx >= self.max_batches:
                _emit_log(self.on_log, f"Reached max_batches={self.max_batches}; stopping.")
                break

            if pending:
                _emit_log(self.on_log, f"Resuming {pending['phase']} for {pending['profile']['remote_data_root']}.")
                selection = {
                    "selected": [self.local_data_root / item for item in pending["trials"]],
                    "total_untracked": pending["total_untracked"],
                    "selected_bytes": pending["selected_bytes"],
                }
            else:
                selection = select_untracked_trials(
                    self.local_data_root,
                    self.model_tag,
                    budget_gb=self.budget_gb,
                    per_group=self.per_group,
                    cfg=self.cfg,
                )
            batch_trials: list[Path] = selection["selected"]
            total_untracked: int = selection["total_untracked"]

            self._update_progress(
                phase="selecting",
                remaining_untracked=total_untracked,
            )

            if not batch_trials:
                if total_untracked:
                    error = f"{total_untracked} untracked trial(s) exceed the available batch budget."
                    self._update_progress(phase="failed", running=False, error=error)
                    return {"ok": False, "error": error, "batches_completed": len(batch_history),
                            "trials_completed": total_verified, "batch_history": batch_history}
                _emit_log(
                    self.on_log,
                    f"No untracked verified trials remain under {self.local_data_root} for '{self.model_tag}'.",
                )
                break

            batch_idx += 1
            self._update_progress(
                phase=pending["phase"] if pending else "uploading",
                batch_index=batch_idx,
                remaining_untracked=total_untracked,
            )
            _emit_log(
                self.on_log,
                f"Batch {batch_idx}: selected {len(batch_trials)}/{total_untracked} untracked trial(s) "
                f"({selection['selected_bytes'] / 1e9:.2f} GB).",
            )

            if self.dry_run:
                sync_preview = {"ok": True} if self.workspace_paths is not None else sync_trials_to_remote(
                    self.profile,
                    self.local_data_root,
                    batch_trials,
                    include_projects=(batch_idx == 1 and self.include_projects),
                    include_calibration=(batch_idx == 1 and self.include_calibration),
                    dry_run=True,
                    on_log=self.on_log,
                )
                if not sync_preview["ok"]:
                    error = "; ".join(sync_preview.get("errors", [])) or "The transfer preview failed."
                    self._update_progress(phase="failed", running=False, error=error)
                    return {"ok": False, "error": error, "dry_run": True, "batches_completed": 0,
                            "trials_completed": 0, "batch_history": batch_history}
                batch_history.append(
                    {
                        "batch_index": batch_idx,
                        "dry_run": True,
                        "selected_trials": [str(p) for p in batch_trials],
                        "selected_bytes": selection["selected_bytes"],
                        "remaining_after_selection": selection["remaining"],
                        "sync_ok": sync_preview["ok"],
                    }
                )
                break

            execution_profile = self.profile
            remote_config_path = self.remote_config_path
            steps = self.steps
            workspace_paths = self.workspace_paths
            if workspace_paths is not None:
                if pending is None:
                    execution_profile = new_remote_workspace(self.profile)
                    pending = {
                        "profile": execution_profile.to_dict(), "phase": "uploading",
                        "trials": [trial.relative_to(self.local_data_root).as_posix() for trial in batch_trials],
                        "total_untracked": total_untracked, "selected_bytes": selection["selected_bytes"],
                        "steps": self.steps, "extra_cli_args": self.extra_cli_args,
                        "workspace_paths": {key: str(path) for key, path in workspace_paths.items() if path is not None},
                        "config": self.cfg or {},
                        "submission_key": uuid.uuid4().hex[:12],
                    }
                    persist(pending)
                else:
                    execution_profile = ComputeProfile.from_dict(pending["profile"])
                steps = pending["steps"]
                workspace_paths = {key: Path(path) for key, path in pending["workspace_paths"].items()}
                remote_config_path = f"{execution_profile.remote_data_root}/config.yml"
                upload_res = {"ok": True, "errors": []}
                if pending["phase"] == "uploading":
                    root = shlex.quote(validate_remote_data_root(execution_profile.remote_data_root))
                    try:
                        available = ssh_exec(
                            execution_profile,
                            f"mkdir -p {root} && df -Pk {root} && "
                            "printf '\n__BP_QUOTA__\n' && ( (quota -vw; quota -gvw) 2>/dev/null || true)",
                        )
                        if not available["ok"]:
                            raise RuntimeError(available["stderr"].strip() or "Could not check remote free space.")
                        filesystem_free, quota_free = _space_limits(available["stdout"])
                        if execution_profile.quota_bytes_cmd:
                            command = execution_profile.quota_bytes_cmd.replace("{path}", root)
                            quota_result = ssh_exec(execution_profile, command)
                            quota_value = quota_result["stdout"].strip()
                            if not quota_result["ok"] or not quota_value.isdecimal():
                                raise RuntimeError("The configured quota command did not return available bytes.")
                            quota_free = min(int(quota_value), quota_free) if quota_free is not None else int(quota_value)
                        free = min(filesystem_free, quota_free) if filesystem_free is not None and quota_free is not None else filesystem_free
                        if quota_free is None:
                            _emit_log(self.on_log, "Account quota is unavailable. The space estimate uses filesystem free space.")
                        else:
                            _emit_log(self.on_log, f"Remote quota has {quota_free:,} bytes available.")

                        calib_bytes = (
                            _directory_size_bytes(workspace_paths["calibration_root"])
                            if set(steps) & {"calibrate", "triangulate"} else 0
                        )
                        model_bytes = (
                            _directory_size_bytes(workspace_paths["model_dir"] / self.model_tag)
                            if set(steps) & {"train", "predict"} else 0
                        )
                        proj_bytes = (
                            _directory_size_bytes(workspace_paths["projects_root"])
                            if set(steps) & {"train", "build-lp", "extract-outliers"} else 0
                        )
                        input_bytes = selection["selected_bytes"] + calib_bytes + model_bytes + proj_bytes
                        staged = ssh_exec(execution_profile, f"du -sk {root}")
                        staged_fields = staged["stdout"].split()
                        staged_bytes = (
                            int(staged_fields[0]) * 1024
                            if staged["ok"] and staged_fields and staged_fields[0].isdigit() else 0
                        )
                        required = input_bytes - min(input_bytes, staged_bytes) + input_bytes + 64 * 1024**2
                        if free is None or required > free:
                            raise RuntimeError(
                                f"Batch needs {required:,} bytes for remaining inputs, results, and staging. "
                                f"Available remote space: {free if free is not None else 'unknown'}."
                            )
                        stage_remote_workspace(
                            execution_profile, workspace_paths, pending["config"], batch_trials,
                            steps, self.model_tag, on_log=self.on_log,
                        )
                        pending["phase"] = "submitting"
                        persist(pending)
                    except (OSError, ValueError, RuntimeError) as exc:
                        upload_res = {"ok": False, "errors": [str(exc)]}
            else:
                upload_res = sync_trials_to_remote(
                    self.profile, self.local_data_root, batch_trials,
                    include_projects=(batch_idx == 1 and self.include_projects),
                    include_calibration=(batch_idx == 1 and self.include_calibration),
                    dry_run=False, on_log=self.on_log,
                )
            if not upload_res["ok"]:
                err = "; ".join(upload_res["errors"]) or "Failed to upload trial batch."
                self._update_progress(phase="failed", running=False, error=err)
                return {
                    "ok": False,
                    "stopped": False,
                    "dry_run": False,
                    "batches_completed": len(batch_history),
                    "trials_completed": total_verified,
                    "freed_remote_bytes": total_freed_bytes,
                    "batch_history": batch_history,
                    "error": err,
                }

            if self.stop_event.is_set():
                self._update_progress(phase="stopped", running=False, stopped=True)
                return {
                    "ok": False,
                    "stopped": True,
                    "dry_run": False,
                    "batches_completed": len(batch_history),
                    "trials_completed": total_verified,
                    "freed_remote_bytes": total_freed_bytes,
                    "batch_history": batch_history,
                    "error": None,
                }

            submit_res = pending.get("submission") if pending else None
            if submit_res is None:
                submission_key = pending["submission_key"] if pending else None
                submit_res = submit_remote_job(
                    execution_profile,
                    steps=steps,
                    remote_config_path=remote_config_path,
                    extra_cli_args=pending["extra_cli_args"] if pending else self.extra_cli_args,
                    job_name=f"bp_backlog_{submission_key}" if submission_key else f"bp_backlog_b{batch_idx}",
                    on_log=self.on_log,
                    **({"submission_key": submission_key} if submission_key else {}),
                )
                if pending and submit_res["ok"] and submit_res["job_id"]:
                    pending["submission"] = {key: value for key, value in submit_res.items() if key != "script_content"}
                    pending["phase"] = "polling"
                    persist(pending)
            if not submit_res["ok"] or not submit_res["job_id"]:
                err = submit_res.get("stderr") or "Remote job submission failed."
                self._update_progress(phase="failed", running=False, error=err)
                return {
                    "ok": False,
                    "stopped": False,
                    "dry_run": False,
                    "batches_completed": len(batch_history),
                    "trials_completed": total_verified,
                    "freed_remote_bytes": total_freed_bytes,
                    "batch_history": batch_history,
                    "error": err,
                }

            job_id = str(submit_res["job_id"])
            poll_options = {
                key: submit_res[key]
                for key in ("mode", "remote_log_path", "remote_exit_path") if submit_res.get(key)
            }
            self._update_progress(
                phase="polling",
                current_job_id=job_id,
                current_job_state="SUBMITTED",
                remote_job={
                    "profile": execution_profile.to_dict(),
                    "remote_job_id": job_id,
                    "steps": steps,
                    "result_paths": pending["workspace_paths"] if pending else None,
                    **poll_options,
                },
            )

            unknown_polls = 0
            while not pending or pending["phase"] not in {"downloading", "cleaning"}:
                poll_res = poll_remote_job(execution_profile, job_id, **poll_options)
                job_state = poll_res.get("state", "UNKNOWN")
                self._update_progress(
                    phase="polling",
                    current_job_id=job_id,
                    current_job_state=job_state,
                    current_job_reason=poll_res.get("reason"),
                )

                if job_state == "COMPLETED":
                    if pending:
                        pending["phase"] = "downloading"
                        persist(pending)
                    _emit_log(self.on_log, f"Batch {batch_idx}: remote job {job_id} completed.")
                    break

                if job_state in {"FAILED", "CANCELLED"}:
                    # Only a confirmed terminal state permits the next Start to submit a new batch.
                    persist(None)
                    err = (
                        f"Remote job {job_id} terminated in state '{job_state}' "
                        f"(exit_code={poll_res.get('exit_code')})."
                    )
                    _emit_log(self.on_log, err)
                    self._update_progress(
                        phase="failed",
                        running=False,
                        current_job_state=job_state,
                        error=err,
                    )
                    return {
                        "ok": False,
                        "stopped": False,
                        "dry_run": False,
                        "batches_completed": len(batch_history),
                        "trials_completed": total_verified,
                        "freed_remote_bytes": total_freed_bytes,
                        "batch_history": batch_history,
                        "error": err,
                    }

                if job_state == "UNKNOWN":
                    unknown_polls += 1
                    if unknown_polls >= self.max_unknown_polls:
                        err = (
                            f"Remote job {job_id} remained in UNKNOWN state for "
                            f"{unknown_polls} consecutive polls."
                        )
                        _emit_log(self.on_log, err)
                        self._update_progress(phase="failed", running=False, error=err)
                        return {
                            "ok": False,
                            "stopped": False,
                            "dry_run": False,
                            "batches_completed": len(batch_history),
                            "trials_completed": total_verified,
                            "freed_remote_bytes": total_freed_bytes,
                            "batch_history": batch_history,
                            "error": err,
                        }
                else:
                    unknown_polls = 0

                if self.stop_event.wait(timeout=self.poll_interval_sec):
                    cancel_options = {"mode": poll_options["mode"]} if "mode" in poll_options else {}
                    result = cancel_remote_job(execution_profile, job_id, on_log=self.on_log, **cancel_options)
                    if not result.get("ok"):
                        error = result.get("stderr") or f"Could not cancel remote job {job_id}."
                        self._update_progress(phase="failed", running=False, error=error)
                        return {"ok": False, "error": error, "batches_completed": len(batch_history),
                                "trials_completed": total_verified, "batch_history": batch_history}
                    self._update_progress(
                        phase="stopped",
                        running=False,
                        stopped=True,
                        current_job_state="CANCELLED",
                    )
                    # Cancellation may still be in progress. A later poll must confirm it.
                    return {
                        "ok": False,
                        "stopped": True,
                        "cancelled_job_id": job_id,
                        "dry_run": False,
                        "batches_completed": len(batch_history),
                        "trials_completed": total_verified,
                        "freed_remote_bytes": total_freed_bytes,
                        "batch_history": batch_history,
                        "error": None,
                    }

            cleanup_plan = pending.get("cleanup") if pending else None
            if cleanup_plan is None:
                self._update_progress(phase="downloading", current_job_state="COMPLETED")
                if self.workspace_paths is not None:
                    pull_res = pull_workspace_results(
                        execution_profile, workspace_paths, self.model_tag, steps, on_log=self.on_log,
                    )
                else:
                    pull_res = sync_results_from_remote(
                        self.profile, self.local_data_root, pull_models=False, dry_run=False, on_log=self.on_log,
                    )
                if not pull_res["ok"]:
                    err = "; ".join(pull_res["errors"]) or "Failed to download results from remote."
                    self._update_progress(phase="failed", running=False, error=err)
                    return {
                        "ok": False,
                        "stopped": False,
                        "dry_run": False,
                        "batches_completed": len(batch_history),
                        "trials_completed": total_verified,
                        "freed_remote_bytes": total_freed_bytes,
                        "batch_history": batch_history,
                        "error": err,
                    }

            self._update_progress(phase="verifying")
            trial_paths = [trial.relative_to(self.local_data_root).as_posix() for trial in batch_trials]
            cleanup_preview = None
            downloaded = {}
            if self.workspace_paths is not None:
                cleanup_preview = cleanup_plan or cleanup_remote_tracked_videos(
                    execution_profile, self.model_tag, trial_rel_paths=trial_paths,
                )
                if cleanup_preview.get("ok"):
                    downloaded = verify_cleanup_download(
                        self.local_data_root,
                        self.model_tag,
                        cleanup_preview.get("outputs", {}),
                        cfg=(pending["config"] if pending and "config" in pending else self.cfg),
                        workspace_paths=workspace_paths,
                    )
                verified_trials = [
                    trial for trial, relative in zip(batch_trials, trial_paths) if relative in downloaded
                ]
            else:
                from behavior_pipeline.core.provenance import load_workspace_locations

                locations = load_workspace_locations(self.local_data_root)
                verified_trials = [trial for trial in batch_trials if has_valid_pose3d_csv(
                    trial, self.model_tag, cfg=self.cfg, locations=locations)]
            unverified_trials = [
                t for t in batch_trials if t not in verified_trials
            ]

            if not verified_trials:
                err = (
                    f"Batch {batch_idx} completed remotely, but 0 of {len(batch_trials)} "
                    f"trial(s) produced non-empty local pose-3d/{self.model_tag}/*.csv files."
                )
                _emit_log(self.on_log, err)
                self._update_progress(phase="failed", running=False, error=err)
                return {
                    "ok": False,
                    "stopped": False,
                    "dry_run": False,
                    "batches_completed": len(batch_history),
                    "trials_completed": total_verified,
                    "freed_remote_bytes": total_freed_bytes,
                    "batch_history": batch_history,
                    "error": err,
                }

            total_verified += len(verified_trials)
            batch_freed = 0
            cleanup_error = None
            if (self.cleanup_remote_videos or cleanup_plan) and not unverified_trials and not self.stop_event.is_set():
                if cleanup_preview is None:
                    cleanup_error = "Automatic cleanup requires an isolated batch with verified downloads."
                elif cleanup_preview["file_details"]:
                    if cleanup_plan is None:
                        pending["cleanup"] = {
                            "ok": True, "outputs": downloaded, "file_details": cleanup_preview["file_details"],
                            "journal_id": pending["submission_key"],
                        }
                        pending["phase"] = "cleaning"
                        persist(pending)
                    self._update_progress(phase="cleaning")
                    cleanup_res = cleanup_remote_tracked_videos(
                        execution_profile, self.model_tag, confirm_delete=True, on_log=self.on_log,
                        trial_rel_paths=trial_paths, approved_files=cleanup_preview["file_details"],
                        expected_outputs=downloaded, journal_id=pending["submission_key"],
                    )
                    batch_freed = int(cleanup_res.get("freed_bytes", 0))
                    total_freed_bytes += batch_freed
                    if not cleanup_res.get("ok"):
                        cleanup_error = cleanup_res.get("error") or "Remote cleanup did not complete."
                        self._update_progress(phase="failed", running=False, error=cleanup_error)
                        return {"ok": False, "error": cleanup_error, "trials_completed": total_verified,
                                "batches_completed": len(batch_history), "batch_history": batch_history,
                                "cleanup": cleanup_res}
                if cleanup_error:
                    _emit_log(self.on_log, cleanup_error)

            batch_history.append(
                {
                    "batch_index": batch_idx,
                    "job_id": job_id,
                    "selected_trials": [str(p) for p in batch_trials],
                    "verified_trials": [str(p) for p in verified_trials],
                    "unverified_trials": [str(p) for p in unverified_trials],
                    "freed_remote_bytes": batch_freed,
                    "cleanup_error": cleanup_error,
                }
            )

            if not unverified_trials:
                persist(None)
                pending = None

            self._update_progress(
                trials_completed=total_verified,
                freed_remote_bytes=total_freed_bytes,
                remaining_untracked=max(0, total_untracked - len(verified_trials)),
            )

            if unverified_trials:
                err = (
                    f"Batch {batch_idx}: {len(unverified_trials)} trial(s) did not produce "
                    f"non-empty local pose-3d/{self.model_tag}/*.csv outputs; halting further batches."
                )
                _emit_log(self.on_log, err)
                self._update_progress(phase="failed", running=False, error=err)
                return {
                    "ok": False,
                    "stopped": False,
                    "dry_run": False,
                    "batches_completed": len(batch_history),
                    "trials_completed": total_verified,
                    "freed_remote_bytes": total_freed_bytes,
                    "batch_history": batch_history,
                    "error": err,
                }

        self._update_progress(
            phase="completed",
            running=False,
            current_job_id=None,
            current_job_state=None,
            remaining_untracked=self._state.get("remaining_untracked"),
        )
        return {
            "ok": True,
            "stopped": False,
            "dry_run": self.dry_run,
            "batches_completed": len(batch_history),
            "trials_completed": total_verified,
            "freed_remote_bytes": total_freed_bytes,
            "batch_history": batch_history,
            "error": None,
        }
