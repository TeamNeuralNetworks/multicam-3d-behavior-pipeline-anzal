"""
behavior_pipeline.web.db
========================
Stdlib SQLite persistence layer (WAL mode) tracking registered workspace
projects, subprocess/remote jobs, streaming log lines, and HPC backlog runs.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class WebDatabase:
    """Thread-safe SQLite store configured with Write-Ahead Logging (WAL)."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if db_path is None:
            env_override = os.environ.get("BEHAVIOR_WEB_DB")
            if env_override:
                db_path = Path(env_override)
            else:
                db_path = Path.home() / ".behavior_pipeline" / "web_state.db"
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    config_path TEXT UNIQUE NOT NULL,
                    analysis_root TEXT,
                    last_opened_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    command TEXT NOT NULL,
                    profile_id TEXT NOT NULL DEFAULT 'local',
                    config_path TEXT,
                    status TEXT NOT NULL,
                    pid INTEGER,
                    remote_job_id TEXT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    exit_code INTEGER,
                    summary_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS job_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    stream TEXT NOT NULL DEFAULT 'stdout',
                    line TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_job_logs_job_seq
                    ON job_logs(job_id, seq);

                CREATE TABLE IF NOT EXISTS backlog_runs (
                    id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL,
                    config_path TEXT,
                    model_tag TEXT,
                    budget_gb REAL,
                    per_group INTEGER,
                    dry_run INTEGER NOT NULL DEFAULT 0,
                    auto_cleanup INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    batches_completed INTEGER NOT NULL DEFAULT 0,
                    trials_completed INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    summary_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )
            # Mark any orphaned running jobs from a previous server lifetime as interrupted
            conn.execute(
                """
                UPDATE jobs
                   SET status = 'interrupted',
                       finished_at = ?
                 WHERE status IN ('running', 'cancelling', 'queued')
                """,
                (_utc_now_iso(),),
            )
            conn.commit()

    # -- Projects --------------------------------------------------------------

    def register_project(
        self,
        config_path: Path,
        name: Optional[str] = None,
        analysis_root: Optional[str] = None,
    ) -> Dict[str, Any]:
        resolved = str(Path(config_path).resolve())
        proj_name = name or Path(resolved).parent.name or "workspace"
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (name, config_path, analysis_root, last_opened_at, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(config_path) DO UPDATE SET
                    name = excluded.name,
                    analysis_root = COALESCE(excluded.analysis_root, projects.analysis_root),
                    last_opened_at = excluded.last_opened_at
                """,
                (proj_name, resolved, analysis_root, now, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM projects WHERE config_path = ?", (resolved,)
            ).fetchone()
            return dict(row) if row else {}

    def list_projects(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY last_opened_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    # -- Jobs ------------------------------------------------------------------

    def create_job(
        self,
        job_id: str,
        kind: str,
        command: str,
        profile_id: str = "local",
        config_path: Optional[str] = None,
        status: str = "running",
        pid: Optional[int] = None,
        remote_job_id: Optional[str] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = _utc_now_iso()
        summary_str = json.dumps(summary or {})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, kind, command, profile_id, config_path, status,
                    pid, remote_job_id, started_at, summary_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    kind,
                    command,
                    profile_id,
                    config_path,
                    status,
                    pid,
                    remote_job_id,
                    now,
                    summary_str,
                ),
            )
            conn.commit()
            return self.get_job(job_id) or {}

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        pid: Optional[int] = None,
        remote_job_id: Optional[str] = None,
        finished_at: Optional[str] = None,
        exit_code: Optional[int] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        fields: List[str] = []
        values: List[Any] = []
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if pid is not None:
            fields.append("pid = ?")
            values.append(pid)
        if remote_job_id is not None:
            fields.append("remote_job_id = ?")
            values.append(remote_job_id)
        if finished_at is not None:
            fields.append("finished_at = ?")
            values.append(finished_at)
        if exit_code is not None:
            fields.append("exit_code = ?")
            values.append(exit_code)
        if summary is not None:
            fields.append("summary_json = ?")
            values.append(json.dumps(summary))
        if not fields:
            return self.get_job(job_id)
        values.append(job_id)
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?",
                tuple(values),
            )
            conn.commit()
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._deserialize_job(row) if row else None

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY started_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [self._deserialize_job(r) for r in rows]

    @staticmethod
    def _deserialize_job(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        try:
            d["summary"] = json.loads(d.get("summary_json") or "{}")
        except json.JSONDecodeError:
            d["summary"] = {}
        return d

    # -- Job Logs --------------------------------------------------------------

    def append_job_log(
        self,
        job_id: str,
        seq: int,
        line: str,
        stream: str = "stdout",
    ) -> Dict[str, Any]:
        ts = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO job_logs (job_id, seq, stream, line, ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job_id, seq, stream, line, ts),
            )
            conn.commit()
        return {"job_id": job_id, "seq": seq, "stream": stream, "line": line, "ts": ts}

    def get_job_logs(
        self,
        job_id: str,
        after_seq: int = 0,
        limit: int = 2000,
    ) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job_id, seq, stream, line, ts
                  FROM job_logs
                 WHERE job_id = ? AND seq > ?
                 ORDER BY seq ASC
                 LIMIT ?
                """,
                (job_id, int(after_seq), int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    # -- HPC Backlog Runs ------------------------------------------------------

    def create_backlog_run(
        self,
        run_id: str,
        profile_id: str,
        config_path: Optional[str],
        model_tag: str,
        budget_gb: Optional[float] = None,
        per_group: Optional[int] = None,
        dry_run: bool = False,
        auto_cleanup: bool = False,
        status: str = "running",
        summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO backlog_runs (
                    id, profile_id, config_path, model_tag,
                    budget_gb, per_group, dry_run, auto_cleanup,
                    status, started_at, summary_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    profile_id,
                    config_path,
                    model_tag,
                    budget_gb,
                    per_group,
                    1 if dry_run else 0,
                    1 if auto_cleanup else 0,
                    status,
                    now,
                    json.dumps(summary or {}),
                ),
            )
            conn.commit()
        return self.get_backlog_run(run_id) or {}

    def update_backlog_run(
        self,
        run_id: str,
        *,
        status: Optional[str] = None,
        batches_completed: Optional[int] = None,
        trials_completed: Optional[int] = None,
        finished_at: Optional[str] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        fields: List[str] = []
        values: List[Any] = []
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if batches_completed is not None:
            fields.append("batches_completed = ?")
            values.append(int(batches_completed))
        if trials_completed is not None:
            fields.append("trials_completed = ?")
            values.append(int(trials_completed))
        if finished_at is not None:
            fields.append("finished_at = ?")
            values.append(finished_at)
        if summary is not None:
            fields.append("summary_json = ?")
            values.append(json.dumps(summary))
        if not fields:
            return self.get_backlog_run(run_id)
        values.append(run_id)
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE backlog_runs SET {', '.join(fields)} WHERE id = ?",
                tuple(values),
            )
            conn.commit()
        return self.get_backlog_run(run_id)

    def get_backlog_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM backlog_runs WHERE id = ?", (run_id,)
            ).fetchone()
            return self._deserialize_backlog(row) if row else None

    def list_backlog_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM backlog_runs ORDER BY started_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._deserialize_backlog(r) for r in rows]

    @staticmethod
    def _deserialize_backlog(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["dry_run"] = bool(d.get("dry_run"))
        d["auto_cleanup"] = bool(d.get("auto_cleanup"))
        try:
            d["summary"] = json.loads(d.get("summary_json") or "{}")
        except json.JSONDecodeError:
            d["summary"] = {}
        return d
