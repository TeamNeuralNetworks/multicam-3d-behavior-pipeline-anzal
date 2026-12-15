"""
behavior_pipeline.web.jobs
==========================
Subprocess and background-task execution engine with real-time SQLite log
persistence, SIGTERM/SIGKILL cancellation, and WebSocket event broadcasting.

Process-Isolation Guarantee
---------------------------
`behavior_pipeline.core.env._require_env` invokes `os.execve` to switch Conda
environments, which would replace the FastAPI server process if executed
in-process. All CLI pipeline commands (`step`, `phase`, `ingest`, `evaluate`,
`ssim-audit`, `visualize-3d`) are strictly executed via `subprocess.Popen`
invoking `[sys.executable, "-m", "behavior_pipeline.cli", ...]`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from behavior_pipeline.web.db import WebDatabase

logger = logging.getLogger(__name__)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_STEP_EVENT_RE = re.compile(r"\[(PASS|FAIL|DONE|SKIP)\]\s+([A-Za-z0-9_:-]+)(?![A-Za-z0-9_:-]|\s*\|)")


def _utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def strip_ansi(text: str) -> str:
    """Remove terminal ANSI escape sequences from subprocess output lines."""
    return _ANSI_ESCAPE_RE.sub("", text)


class EventHub:
    """Thread-safe pub/sub broker bridging background worker threads to WebSockets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

    def subscribe(self) -> Tuple[asyncio.AbstractEventLoop, asyncio.Queue]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=512)
        with self._lock:
            self._subscribers.append((loop, queue))
        return loop, queue

    def unsubscribe(self, entry: Tuple[asyncio.AbstractEventLoop, asyncio.Queue]) -> None:
        with self._lock:
            if entry in self._subscribers:
                self._subscribers.remove(entry)

    def publish(self, event: Dict[str, Any]) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        for loop, queue in subscribers:
            if loop.is_closed():
                continue

            def _deliver(q: asyncio.Queue = queue, item: Dict[str, Any] = event) -> None:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(item)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_deliver)
            except RuntimeError:
                pass


class JobManager:
    """Manages child CLI subprocesses and cancellable background callables."""

    def __init__(self, db: WebDatabase, hub: EventHub) -> None:
        self.db = db
        self.hub = hub
        self._lock = threading.RLock()
        self._procs: Dict[str, subprocess.Popen] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._cancelled_ids: set[str] = set()
        self._workers: set[threading.Thread] = set()

    def has_active_workers(self) -> bool:
        """Return whether this server is still running pipeline or coordination work."""
        with self._lock:
            return any(worker.is_alive() for worker in self._workers)

    def _start_worker(self, worker: threading.Thread) -> None:
        with self._lock:
            self._workers = {active for active in self._workers if active.is_alive()}
            worker.start()
            self._workers.add(worker)

    def _src_pythonpath(self) -> str:
        src_dir = str(Path(__file__).resolve().parents[2])
        existing = os.environ.get("PYTHONPATH", "")
        if existing:
            parts = existing.split(os.pathsep)
            if src_dir not in parts:
                return f"{src_dir}{os.pathsep}{existing}"
            return existing
        return src_dir

    def start_cli_job(
        self,
        kind: str,
        cli_args: List[str],
        *,
        config_path: Optional[Path] = None,
        profile_id: str = "local",
        cwd: Optional[Path] = None,
        env_overrides: Optional[Dict[str, str]] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Spawn `[sys.executable, '-m', 'behavior_pipeline.cli', ...]` in a child process."""
        job_id = uuid.uuid4().hex[:12]
        cmd = [sys.executable, "-m", "behavior_pipeline.cli", *[str(a) for a in cli_args]]
        cmd_display = " ".join(cmd)

        env = os.environ.copy()
        env["PYTHONPATH"] = self._src_pythonpath()
        env["PYTHONUNBUFFERED"] = "1"
        if kind == "ingest":
            env["BEHAVIOR_JOB_EVENTS"] = "1"
        env.setdefault("MPLBACKEND", "Agg")
        # Ensure PYTEST_CURRENT_TEST does not leak into child CLI processes,
        # because load_config() returns {} when PYTEST_CURRENT_TEST is set.
        env.pop("PYTEST_CURRENT_TEST", None)
        if env_overrides:
            env.update(env_overrides)

        work_dir = str(cwd.resolve()) if cwd else str(Path.cwd().resolve())
        popen_kwargs: Dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
            "encoding": "utf-8",
            "errors": "replace",
            "cwd": work_dir,
            "env": env,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        else:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        proc = subprocess.Popen(cmd, **popen_kwargs)
        with self._lock:
            self._procs[job_id] = proc

        cfg_str = str(Path(config_path).resolve()) if config_path else None
        job = self.db.create_job(
            job_id=job_id,
            kind=kind,
            command=cmd_display,
            profile_id=profile_id,
            config_path=cfg_str,
            status="running",
            pid=proc.pid,
            summary=summary or {"cli_args": cli_args},
        )
        self.hub.publish({"type": "job_update", "job": job})

        reader = threading.Thread(
            target=self._stream_process_output,
            args=(job_id, proc),
            name=f"bp-job-reader-{job_id}",
            daemon=True,
        )
        self._start_worker(reader)
        return job

    def start_cli_sequence_job(
        self,
        kind: str,
        cli_commands: List[List[str]],
        *,
        config_path: Optional[Path] = None,
        profile_id: str = "local",
        cwd: Optional[Path] = None,
        env_overrides: Optional[Dict[str, str]] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute multiple CLI commands sequentially in isolated child subprocesses."""
        if not cli_commands:
            raise ValueError("cli_commands must contain at least one command.")

        job_id = uuid.uuid4().hex[:12]
        cmd_display = " && ".join(
            " ".join([sys.executable, "-m", "behavior_pipeline.cli", *[str(a) for a in args]])
            for args in cli_commands
        )
        cfg_str = str(Path(config_path).resolve()) if config_path else None
        job = self.db.create_job(
            job_id=job_id,
            kind=kind,
            command=cmd_display,
            profile_id=profile_id,
            config_path=cfg_str,
            status="running",
            summary=summary or {"commands": cli_commands},
        )
        self.hub.publish({"type": "job_update", "job": job})

        env = os.environ.copy()
        env["PYTHONPATH"] = self._src_pythonpath()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("MPLBACKEND", "Agg")
        env.pop("PYTEST_CURRENT_TEST", None)
        if env_overrides:
            env.update(env_overrides)

        work_dir = str(cwd.resolve()) if cwd else str(Path.cwd().resolve())

        def _sequence_worker() -> None:
            seq = 0
            last_exit = 0
            was_cancelled = False
            total = len(cli_commands)

            def _emit(line: str, stream: str = "stdout") -> None:
                nonlocal seq
                seq += 1
                entry = self.db.append_job_log(job_id, seq, line, stream=stream)
                self.hub.publish({"type": "job_log", **entry})

            try:
                for idx, cli_args in enumerate(cli_commands, start=1):
                    with self._lock:
                        if job_id in self._cancelled_ids:
                            was_cancelled = True
                            break

                    cmd = [sys.executable, "-m", "behavior_pipeline.cli", *[str(a) for a in cli_args]]
                    _emit(f"[sequence {idx}/{total}] Running: behavior-pipeline {' '.join(str(a) for a in cli_args)}")

                    popen_kwargs: Dict[str, Any] = {
                        "stdout": subprocess.PIPE,
                        "stderr": subprocess.STDOUT,
                        "text": True,
                        "bufsize": 1,
                        "encoding": "utf-8",
                        "errors": "replace",
                        "cwd": work_dir,
                        "env": env,
                    }
                    if os.name != "nt":
                        popen_kwargs["start_new_session"] = True
                    else:
                        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

                    proc = subprocess.Popen(cmd, **popen_kwargs)
                    with self._lock:
                        self._procs[job_id] = proc
                    self.db.update_job(job_id, pid=proc.pid)

                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        clean = strip_ansi(raw_line.rstrip("\r\n"))
                        _emit(clean, stream="stdout")
                        match = _STEP_EVENT_RE.search(clean)
                        if match:
                            tag_state, step_name = match.group(1), match.group(2)
                            mapped = {
                                "PASS": "done",
                                "DONE": "done",
                                "SKIP": "done",
                                "FAIL": "failed",
                            }.get(tag_state, "running")
                            self.hub.publish(
                                {
                                    "type": "step_state",
                                    "job_id": job_id,
                                    "step": step_name,
                                    "status": mapped,
                                }
                            )

                    last_exit = proc.wait()
                    with self._lock:
                        self._procs.pop(job_id, None)
                        if job_id in self._cancelled_ids:
                            was_cancelled = True

                    if was_cancelled or last_exit != 0:
                        break
            except Exception as exc:
                last_exit = 1
                _emit(f"[job-runner] Sequence execution error: {exc}", stream="stderr")
            finally:
                with self._lock:
                    self._procs.pop(job_id, None)
                    if job_id in self._cancelled_ids:
                        was_cancelled = True
                    self._cancelled_ids.discard(job_id)

                if was_cancelled:
                    final_status = "cancelled"
                elif last_exit == 0:
                    final_status = "completed"
                else:
                    final_status = "failed"

                updated = self.db.update_job(
                    job_id,
                    status=final_status,
                    exit_code=last_exit,
                    finished_at=_utc_now_iso(),
                )
                if updated:
                    self.hub.publish({"type": "job_update", "job": updated})

        worker = threading.Thread(target=_sequence_worker, name=f"bp-seq-{job_id}", daemon=True)
        self._start_worker(worker)
        return job

    def _stream_process_output(self, job_id: str, proc: subprocess.Popen) -> None:
        seq = 0
        outcome = None
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                clean = strip_ansi(raw_line.rstrip("\r\n"))
                if clean.startswith("[INGEST_RESULT] "):
                    try:
                        outcome = json.loads(clean.removeprefix("[INGEST_RESULT] "))
                        continue
                    except ValueError:
                        pass
                seq += 1
                entry = self.db.append_job_log(job_id, seq, clean, stream="stdout")
                self.hub.publish({"type": "job_log", **entry})

                match = _STEP_EVENT_RE.search(clean)
                if match:
                    tag_state, step_name = match.group(1), match.group(2)
                    mapped = {
                        "PASS": "done",
                        "DONE": "done",
                        "SKIP": "done",
                        "FAIL": "failed",
                    }.get(tag_state, "running")
                    self.hub.publish(
                        {
                            "type": "step_state",
                            "job_id": job_id,
                            "step": step_name,
                            "status": mapped,
                        }
                    )
        except Exception as exc:
            seq += 1
            err_line = f"[job-runner] Log stream error: {exc}"
            entry = self.db.append_job_log(job_id, seq, err_line, stream="stderr")
            self.hub.publish({"type": "job_log", **entry})
        finally:
            exit_code = proc.wait()
            with self._lock:
                self._procs.pop(job_id, None)
                was_cancelled = job_id in self._cancelled_ids
                self._cancelled_ids.discard(job_id)

            if was_cancelled:
                final_status = "cancelled"
            elif exit_code == 0:
                final_status = "completed"
            else:
                final_status = "failed"

            current = self.db.get_job(job_id) if outcome is not None else None
            summary = {**(current.get("summary") or {}), "ingest_result": outcome} if current else None
            updated = self.db.update_job(
                job_id,
                status=final_status,
                summary=summary,
                exit_code=exit_code,
                finished_at=_utc_now_iso(),
            )
            if updated:
                self.hub.publish({"type": "job_update", "job": updated})

    def start_callable_job(
        self,
        kind: str,
        description: str,
        target_fn: Callable[[Callable[[str], None], threading.Event], Optional[Dict[str, Any]]],
        *,
        profile_id: str = "local",
        config_path: Optional[Path] = None,
        summary: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Run a non-execve Python workflow (SSH/Slurm submission, backlog loop, env provisioning) in a background thread."""
        job_id = uuid.uuid4().hex[:12]
        cancel_event = cancel_event if cancel_event is not None else threading.Event()
        with self._lock:
            self._cancel_events[job_id] = cancel_event

        cfg_str = str(Path(config_path).resolve()) if config_path else None
        job = self.db.create_job(
            job_id=job_id,
            kind=kind,
            command=description,
            profile_id=profile_id,
            config_path=cfg_str,
            status="running",
            summary=summary or {},
        )
        self.hub.publish({"type": "job_update", "job": job})

        def _runner() -> None:
            seq = 0
            seq_lock = threading.Lock()

            def on_log(msg: str) -> None:
                nonlocal seq
                for sub_line in str(msg).splitlines() or [""]:
                    clean = strip_ansi(sub_line.rstrip("\r\n"))
                    with seq_lock:
                        seq += 1
                        cur_seq = seq
                    entry = self.db.append_job_log(job_id, cur_seq, clean, stream="stdout")
                    self.hub.publish({"type": "job_log", **entry})

            try:
                result = target_fn(on_log, cancel_event) or {}
                remote_job_id = result.get("remote_job_id")
                merged_summary = dict(summary or {})
                merged_summary.update(result)
                if cancel_event.is_set():
                    final_status = "cancelled"
                    code = -1
                else:
                    final_status = "completed"
                    code = 0
                updated = self.db.update_job(
                    job_id,
                    status=final_status,
                    remote_job_id=remote_job_id,
                    exit_code=code,
                    finished_at=_utc_now_iso(),
                    summary=merged_summary,
                )
            except Exception as exc:
                on_log(f"[ERROR] {exc}")
                merged_summary = dict(summary or {})
                merged_summary["error"] = str(exc)
                updated = self.db.update_job(
                    job_id,
                    status="cancelled" if cancel_event.is_set() else "failed",
                    exit_code=1,
                    finished_at=_utc_now_iso(),
                    summary=merged_summary,
                )
            finally:
                with self._lock:
                    self._cancel_events.pop(job_id, None)
                    self._cancelled_ids.discard(job_id)

            if updated:
                self.hub.publish({"type": "job_update", "job": updated})

        worker = threading.Thread(target=_runner, name=f"bp-task-{job_id}", daemon=True)
        self._start_worker(worker)
        return job

    def cancel_job(self, job_id: str, grace_seconds: float = 2.0) -> Optional[Dict[str, Any]]:
        """Terminate a running subprocess (`SIGTERM` -> `SIGKILL`) or signal a callable task."""
        job = self.db.get_job(job_id)
        if job is None:
            return None
        if job["status"] not in ("running", "queued", "cancelling"):
            return job

        with self._lock:
            self._cancelled_ids.add(job_id)
            proc = self._procs.get(job_id)
            cancel_event = self._cancel_events.get(job_id)

        self.db.update_job(job_id, status="cancelling")

        if cancel_event is not None:
            cancel_event.set()

        if proc is not None and proc.poll() is None:
            try:
                if os.name != "nt":
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                else:
                    proc.terminate()
            except OSError:
                pass

            deadline = time.monotonic() + grace_seconds
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)

            if proc.poll() is None:
                try:
                    if os.name != "nt":
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    else:
                        proc.kill()
                except OSError:
                    pass

        return self.db.get_job(job_id)
