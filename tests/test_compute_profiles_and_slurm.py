"""
Offline unit tests for ComputeProfile CRUD, Slurm/SGE/PBS batch script generation,
job queue parsing, and iterative quota-aware BacklogCoordinator execution.
"""
from __future__ import annotations

from tests.pose_fixtures import record_pose3d

import threading
import os
from pathlib import Path
from typing import Any

import pytest

from behavior_pipeline.compute import (
    BacklogCoordinator,
    ComputeProfile,
    build_tmux_attach_command,
    cancel_remote_job,
    discover_live_remote_sessions,
    fetch_remote_job_logs,
    get_compute_profile,
    load_compute_profiles,
    parse_slurm_state,
    parse_submitted_job_id,
    poll_remote_job,
    render_scheduler_script,
    save_compute_profiles,
    submit_remote_job,
)
from behavior_pipeline.compute.ssh_sync import control_socket_path


def _load_web_database_cls() -> Any:
    try:
        from behavior_pipeline.web.db import WebDatabase

        return WebDatabase
    except ImportError:
        import importlib.util

        db_mod_path = Path(__file__).resolve().parents[1] / "src" / "behavior_pipeline" / "web" / "db.py"
        spec = importlib.util.spec_from_file_location("_bp_web_db_direct", db_mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.WebDatabase


def _sample_hpc_profile(**overrides: Any) -> ComputeProfile:
    base: dict[str, Any] = {
        "id": "strasbourg_slurm",
        "name": "Strasbourg GPU Cluster",
        "kind": "hpc",
        "description": "Institutional Slurm A100 partition",
        "host": "hpc-login.example.org",
        "port": 2222,
        "user": "researcher",
        "ssh_key_path": "~/.ssh/id_ed25519",
        "use_control_master": True,
        "remote_data_root": "/scratch/researcher/rodent_data",
        "remote_pipeline_root": "/home/researcher/Behavior_Pipeline_Multicam",
        "env_activate": "conda activate behavior_pipeline",
        "scheduler": "slurm",
        "partition": "gpu",
        "account": "neuro_lab",
        "qos": "normal",
        "gpus": 2,
        "gpu_type": "a100",
        "cpus_per_task": 16,
        "mem_gb": 64,
        "walltime": "12:00:00",
        "module_loads": ["cuda/12.1", "ffmpeg/6.0"],
        "extra_directives": ["--mail-type=FAIL"],
    }
    base.update(overrides)
    return ComputeProfile(**base)


def test_compute_profile_validation_and_serialization() -> None:
    prof = _sample_hpc_profile()
    payload = prof.to_dict()
    reconstructed = ComputeProfile.from_dict(payload)
    assert reconstructed == prof
    assert reconstructed.port == 2222
    assert reconstructed.gpus == 2
    assert reconstructed.gpu_type == "a100"

    with pytest.raises(ValueError, match="kind"):
        ComputeProfile(id="bad", name="Bad", kind="kubernetes")

    with pytest.raises(ValueError, match="scheduler"):
        ComputeProfile(id="bad_sched", name="Bad", kind="hpc", scheduler="lsf")

    with pytest.raises(ValueError, match="port"):
        ComputeProfile(id="bad_port", name="Bad", kind="ssh", port=70000)

    with pytest.raises(ValueError, match="GPU"):
        ComputeProfile(id="bad_gpu", name="Bad", kind="hpc", gpus=-1)

    with pytest.raises(ValueError, match="session_mode"):
        ComputeProfile(id="bad_mode", name="Bad", kind="ssh", session_mode="screen")

    attach_cmd = build_tmux_attach_command(prof, "bp_train_20261201T174500Z")
    assert attach_cmd == (
        ("wsl.exe --exec " if os.name == "nt" else "")
        + f'ssh -t -p 2222 -S {control_socket_path(prof)} -i ~/.ssh/id_ed25519 researcher@hpc-login.example.org '
        '"tmux attach -t bp_train_20261201T174500Z"'
    )


def test_load_and_save_compute_profiles_crud(tmp_path: Path) -> None:
    user_store = tmp_path / "home" / ".behavior_pipeline" / "compute_profiles.json"
    cfg_path = tmp_path / "project" / "config.yml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text('{"cameras": ["SideCam", "FaceCam"], "bodyparts": ["nose"]}\n', encoding="utf-8")

    # Even with no saved profiles, built-in local profile is always returned
    initial = load_compute_profiles(config_path=cfg_path, user_store_path=user_store)
    assert len(initial) == 1
    assert initial[0].id == "local"
    assert initial[0].kind == "local"

    ssh_prof = ComputeProfile(
        id="lab_workstation",
        name="Lab GPU Tower",
        kind="ssh",
        host="10.0.0.42",
        user="labuser",
        remote_data_root="/data/behavior",
    )
    hpc_prof = _sample_hpc_profile()

    # Save without explicitly passing "local" -- built-in "local" must still be preserved
    save_compute_profiles([ssh_prof, hpc_prof], config_path=cfg_path, user_store_path=user_store)
    assert user_store.is_file()
    assert cfg_path.is_file()

    loaded = load_compute_profiles(config_path=cfg_path, user_store_path=user_store)
    ids = [p.id for p in loaded]
    assert ids == ["local", "lab_workstation", "strasbourg_slurm"]

    fetched = get_compute_profile("strasbourg_slurm", config_path=cfg_path, user_store_path=user_store)
    assert fetched.gpu_type == "a100"
    assert fetched.partition == "gpu"

    with pytest.raises(KeyError):
        get_compute_profile("nonexistent_profile", config_path=cfg_path, user_store_path=user_store)

    # Verify unrelated config.yml keys remained intact
    raw_text = cfg_path.read_text(encoding="utf-8")
    assert "SideCam" in raw_text
    assert "strasbourg_slurm" in raw_text


def test_render_slurm_sge_pbs_and_custom_scripts() -> None:
    slurm_prof = _sample_hpc_profile()
    slurm_script = render_scheduler_script(
        slurm_prof,
        steps=["predict", "eks", "eks2anipose", "triangulate"],
        remote_config_path="/scratch/researcher/rodent_data/config.yml",
        job_name="batch_01",
        extra_cli_args=["--singleview"],
    )
    assert slurm_script.startswith("#!/usr/bin/env bash\n")
    assert "#SBATCH --job-name=batch_01" in slurm_script
    assert "#SBATCH --partition=gpu" in slurm_script
    assert "#SBATCH --account=neuro_lab" in slurm_script
    assert "#SBATCH --qos=normal" in slurm_script
    assert "#SBATCH --gres=gpu:a100:2" in slurm_script
    assert "#SBATCH --cpus-per-task=16" in slurm_script
    assert "#SBATCH --mem=64G" in slurm_script
    assert "#SBATCH --time=12:00:00" in slurm_script
    assert "#SBATCH --output=/scratch/researcher/rodent_data/slurm_logs/batch_01_%j.out" in slurm_script
    assert "#SBATCH --mail-type=FAIL" in slurm_script
    assert "set -euo pipefail" in slurm_script
    assert "module load cuda/12.1" in slurm_script
    assert 'eval "$(conda shell.bash hook)"' in slurm_script
    assert "conda activate behavior_pipeline" in slurm_script
    assert "cd /home/researcher/Behavior_Pipeline_Multicam" in slurm_script
    assert (
        "behavior-pipeline step predict --config /scratch/researcher/rodent_data/config.yml --singleview"
        in slurm_script
    )
    assert (
        "behavior-pipeline step triangulate --config /scratch/researcher/rodent_data/config.yml --singleview"
        in slurm_script
    )

    # Slurm without gpu_type uses --gres=gpu:<N>
    slurm_generic_gpu = _sample_hpc_profile(gpu_type=None, gpus=1)
    generic_script = render_scheduler_script(
        slurm_generic_gpu,
        steps=["train"],
        remote_config_path="/scratch/researcher/rodent_data/config.yml",
    )
    assert "#SBATCH --gres=gpu:1\n" in generic_script

    # SGE script
    sge_prof = _sample_hpc_profile(scheduler="sge", extra_directives=["-V"])
    sge_script = render_scheduler_script(
        sge_prof,
        steps=["predict", "eks"],
        remote_config_path="/scratch/researcher/rodent_data/config.yml",
        job_name="sge_run",
    )
    assert "#$ -N sge_run" in sge_script
    assert "#$ -q gpu" in sge_script
    assert "#$ -P neuro_lab" in sge_script
    assert "#$ -l gpu=2" in sge_script
    assert "#$ -pe smp 16" in sge_script
    assert "#$ -l h_vmem=64G" in sge_script
    assert "#$ -l h_rt=12:00:00" in sge_script
    assert "#$ -V" in sge_script

    # PBS script
    pbs_prof = _sample_hpc_profile(scheduler="pbs", extra_directives=[])
    pbs_script = render_scheduler_script(
        pbs_prof,
        steps=["triangulate"],
        remote_config_path="/scratch/researcher/rodent_data/config.yml",
        job_name="pbs_run",
    )
    assert "#PBS -N pbs_run" in pbs_script
    assert "#PBS -q gpu" in pbs_script
    assert "#PBS -A neuro_lab" in pbs_script
    assert "#PBS -l select=1:ncpus=16:mem=64gb:ngpus=2:gpu_type=a100" in pbs_script
    assert "#PBS -l walltime=12:00:00" in pbs_script

    with pytest.raises(ValueError, match="At least one pipeline step"):
        render_scheduler_script(slurm_prof, steps=[], remote_config_path="/tmp/config.yml")


def test_parse_job_submission_and_slurm_states() -> None:
    assert parse_submitted_job_id("slurm", "Submitted batch job 847291\n") == "847291"
    assert parse_submitted_job_id("slurm", "847291;cluster_a\n") == "847291"
    assert (
        parse_submitted_job_id("sge", 'Your job 44012 ("bp_job") has been submitted\n')
        == "44012"
    )
    assert parse_submitted_job_id("pbs", "99102.pbs-server.local\n") == "99102.pbs-server.local"
    assert parse_submitted_job_id("ssh", "31942\n") == "31942"

    pending = parse_slurm_state(squeue_stdout="847291|PENDING|0:00|(Resources)\n", job_id="847291")
    assert pending["state"] == "PENDING"
    assert pending["terminal"] is False

    running = parse_slurm_state(squeue_stdout="847291|R|12:34|gpu-node04\n", job_id="847291")
    assert running["state"] == "RUNNING"
    assert running["terminal"] is False

    completed = parse_slurm_state(
        squeue_stdout="",
        sacct_stdout=(
            "847291|847291|COMPLETED|0:0\n"
            "847291.batch|847291.batch|COMPLETED|0:0\n"
        ),
        job_id="847291",
    )
    assert completed["state"] == "COMPLETED"
    assert completed["terminal"] is True
    assert completed["exit_code"] == "0:0"

    failed_oom = parse_slurm_state(
        squeue_stdout="",
        sacct_stdout="847291|847291|OUT_OF_MEMORY|0:125\n",
        job_id="847291",
    )
    assert failed_oom["state"] == "FAILED"
    assert failed_oom["terminal"] is True

    cancelled = parse_slurm_state(
        squeue_stdout="",
        sacct_stdout="847291|847291|CANCELLED by 50021|0:0\n",
        job_id="847291",
    )
    assert cancelled["state"] == "CANCELLED"
    assert cancelled["terminal"] is True


def test_submit_poll_and_cancel_remote_job_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    prof = _sample_hpc_profile()
    recorded_cmds: list[str] = []

    def fake_ssh_exec(profile: Any, remote_cmd: str, **kwargs: Any) -> dict[str, Any]:
        recorded_cmds.append(remote_cmd)
        if "cat >" in remote_cmd:
            assert "#SBATCH --job-name=test_submit" in (kwargs.get("stdin_text") or "")
            return {"ok": True, "returncode": 0, "stdout": "", "stderr": "", "command": []}
        if remote_cmd.startswith("sbatch "):
            return {
                "ok": True,
                "returncode": 0,
                "stdout": "Submitted batch job 555001\n",
                "stderr": "",
                "command": [],
            }
        if "__BP_SACCT__" in remote_cmd:
            return {
                "ok": True,
                "returncode": 0,
                "stdout": "\n__BP_SACCT__\n555001|555001|COMPLETED|0:0\n",
                "stderr": "",
                "command": [],
            }
        if remote_cmd.startswith("scancel "):
            return {"ok": True, "returncode": 0, "stdout": "", "stderr": "", "command": []}
        raise AssertionError(f"Unexpected remote command: {remote_cmd}")

    monkeypatch.setattr("behavior_pipeline.compute.backlog_runner.ssh_exec", fake_ssh_exec)

    sub = submit_remote_job(
        prof,
        steps=["predict", "eks"],
        remote_config_path="/scratch/researcher/rodent_data/config.yml",
        job_name="test_submit",
    )
    assert sub["ok"] is True
    assert sub["job_id"] == "555001"

    polled = poll_remote_job(prof, "555001")
    assert polled["ok"] is True
    assert polled["state"] == "COMPLETED"
    assert polled["terminal"] is True

    cancelled = cancel_remote_job(prof, "555001")
    assert cancelled["ok"] is True
    assert cancelled["command"] == "scancel 555001"


def test_backlog_coordinator_multi_batch_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prof = _sample_hpc_profile()
    data_root = tmp_path / "local_data"
    run_dir = data_root / "run_20260701_100000" / "exp_01"

    # Create 5 trials, each ~400 bytes -> budget_gb=1e-6 (1000 bytes) fits 2 trials per batch (3 batches: 2, 2, 1)
    trials: list[Path] = []
    for idx in range(1, 6):
        t_dir = run_dir / f"trial_{idx:02d}"
        t_dir.mkdir(parents=True)
        (t_dir / "SideCam.mp4").write_bytes(b"v" * 400)
        trials.append(t_dir)

    uploaded_batches: list[list[Path]] = []
    submitted_jobs: list[str] = []
    poll_counts: dict[str, int] = {}
    cleanup_calls: list[bool] = []
    progress_events: list[dict[str, Any]] = []
    log_lines: list[str] = []

    def fake_sync_to_remote(
        profile: Any,
        local_root: Path,
        trial_dirs: list[Path],
        **kwargs: Any,
    ) -> dict[str, Any]:
        batch = [Path(p) for p in trial_dirs]
        uploaded_batches.append(batch)
        return {
            "ok": True,
            "dry_run": False,
            "trials_synced": len(batch),
            "relative_trials": [p.name for p in batch],
            "commands": [],
            "errors": [],
        }

    def fake_submit_job(
        profile: Any,
        steps: list[str],
        remote_config_path: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        assert steps == ["predict", "eks", "eks2anipose", "triangulate"]
        jid = str(1000 + len(submitted_jobs) + 1)
        submitted_jobs.append(jid)
        poll_counts[jid] = 0
        return {
            "ok": True,
            "job_id": jid,
            "scheduler": "slurm",
            "remote_script_path": f"/tmp/job_{jid}.sh",
            "script_content": "",
            "stdout": "",
            "stderr": "",
        }

    def fake_poll_job(profile: Any, job_id: str) -> dict[str, Any]:
        poll_counts[job_id] += 1
        count = poll_counts[job_id]
        if count == 1:
            return {"ok": True, "job_id": job_id, "state": "PENDING", "terminal": False}
        if count == 2:
            return {"ok": True, "job_id": job_id, "state": "RUNNING", "terminal": False}
        return {
            "ok": True,
            "job_id": job_id,
            "state": "COMPLETED",
            "terminal": True,
            "exit_code": "0:0",
        }

    def fake_sync_from_remote(
        profile: Any,
        local_root: Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Simulate downloading pose-3d CSVs for the latest uploaded batch
        for trial_path in uploaded_batches[-1]:
            pose3d = trial_path / "pose-3d" / "default_sv"
            pose3d.mkdir(parents=True, exist_ok=True)
            (pose3d / "pose3d.csv").write_text("frame,nose_x,nose_y,nose_z\n0,1.0,2.0,3.0\n1,2.0,3.0,4.0\n", encoding="utf-8")
            record_pose3d(pose3d / "pose3d.csv", next(trial_path.glob("*.mp4")))
        return {"ok": True, "dry_run": False, "commands": [], "errors": []}

    def fake_cleanup(
        profile: Any,
        model_tag: str,
        confirm_delete: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        cleanup_calls.append(confirm_delete)
        assert kwargs["trial_rel_paths"] == [
            trial.relative_to(data_root).as_posix() for trial in uploaded_batches[-1]
        ]
        batch_bytes = len(uploaded_batches[-1]) * 400
        return {
            "ok": True,
            "dry_run": not confirm_delete,
            "confirm_delete": confirm_delete,
            "freed_bytes": batch_bytes,
            "would_free_bytes": batch_bytes,
            "files": [],
        }

    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.sync_trials_to_remote", fake_sync_to_remote
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.submit_remote_job", fake_submit_job
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.poll_remote_job", fake_poll_job
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.sync_results_from_remote", fake_sync_from_remote
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.cleanup_remote_tracked_videos", fake_cleanup
    )

    coordinator = BacklogCoordinator(
        profile=prof,
        local_data_root=data_root,
        model_tag="default_sv",
        budget_gb=1e-6,  # 1000 bytes -> 2 x 400-byte trials per batch
        cleanup_remote_videos=True,
        poll_interval_sec=0.0,
        on_progress=progress_events.append,
        on_log=log_lines.append,
    )
    summary = coordinator.run()

    assert summary["ok"] is True
    assert summary["stopped"] is False
    assert summary["batches_completed"] == 3
    assert summary["trials_completed"] == 5
    assert summary["freed_remote_bytes"] == 0
    assert all(batch["cleanup_error"] for batch in summary["batch_history"])
    assert [len(b) for b in uploaded_batches] == [2, 2, 1]
    assert cleanup_calls == []
    assert coordinator.status["phase"] == "completed"
    assert any(ev["phase"] == "polling" for ev in progress_events)
    assert len(log_lines) > 0


def test_backlog_coordinator_stop_event_cancels_active_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prof = _sample_hpc_profile()
    data_root = tmp_path / "data"
    trial_dir = data_root / "run_1" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "SideCam.mp4").write_bytes(b"x" * 100)

    stop_event = threading.Event()
    cancelled_ids: list[str] = []

    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.sync_trials_to_remote",
        lambda *a, **kw: {"ok": True, "errors": [], "commands": []},
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.submit_remote_job",
        lambda *a, **kw: {"ok": True, "job_id": "77701", "scheduler": "slurm"},
    )

    def fake_poll_and_trigger_stop(profile: Any, job_id: str) -> dict[str, Any]:
        stop_event.set()
        return {"ok": True, "job_id": job_id, "state": "RUNNING", "terminal": False}

    def fake_cancel(profile: Any, job_id: str, **kwargs: Any) -> dict[str, Any]:
        cancelled_ids.append(job_id)
        return {"ok": True, "job_id": job_id, "command": f"scancel {job_id}"}

    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.poll_remote_job", fake_poll_and_trigger_stop
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.cancel_remote_job", fake_cancel
    )

    coordinator = BacklogCoordinator(
        profile=prof,
        local_data_root=data_root,
        model_tag="default_sv",
        poll_interval_sec=0.01,
        stop_event=stop_event,
    )
    result = coordinator.run()

    assert result["ok"] is False
    assert result["stopped"] is True
    assert result["cancelled_job_id"] == "77701"
    assert cancelled_ids == ["77701"]


@pytest.mark.parametrize("verified_count", [0, 1])
def test_backlog_coordinator_aborts_if_local_pose3d_missing_without_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verified_count: int
) -> None:
    prof = _sample_hpc_profile()
    data_root = tmp_path / "data"
    trials = [data_root / "run_1" / f"trial_{index:02d}" for index in range(verified_count + 1)]
    for trial in trials:
        trial.mkdir(parents=True)
        (trial / "SideCam.mp4").write_bytes(b"x" * 100)

    cleanup_invoked = False

    def fake_cleanup(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal cleanup_invoked
        cleanup_invoked = True
        return {"ok": True, "freed_bytes": 0}

    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.sync_trials_to_remote",
        lambda *a, **kw: {"ok": True, "errors": [], "commands": []},
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.submit_remote_job",
        lambda *a, **kw: {"ok": True, "job_id": "88801", "scheduler": "slurm"},
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.poll_remote_job",
        lambda *a, **kw: {"ok": True, "job_id": "88801", "state": "COMPLETED", "terminal": True},
    )
    def fake_pull(*args, **kwargs):
        for trial in trials[:verified_count]:
            pose = trial / "pose-3d" / "default_sv"
            pose.mkdir(parents=True)
            (pose / "pose3d.csv").write_text("frame,x,y,z\n0,1,2,3\n1,2,3,4\n", encoding="utf-8")
            record_pose3d(pose / "pose3d.csv", next(trial.glob("*.mp4")))
        return {"ok": True, "errors": []}

    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.sync_results_from_remote",
        fake_pull,
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.cleanup_remote_tracked_videos",
        fake_cleanup,
    )

    coordinator = BacklogCoordinator(
        profile=prof,
        local_data_root=data_root,
        model_tag="default_sv",
        cleanup_remote_videos=True,
        poll_interval_sec=0.0,
    )
    res = coordinator.run()
    assert res["ok"] is False
    assert res["trials_completed"] == verified_count
    assert cleanup_invoked is False


def test_config_override_precedence_and_ssh_sge_job_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_store = tmp_path / "compute_profiles.json"
    cfg_path = tmp_path / "config.yml"

    global_prof = _sample_hpc_profile(id="shared_cluster", mem_gb=32, partition="short")
    extra_prof = ComputeProfile(
        id="ssh_box",
        name="SSH Box",
        kind="ssh",
        host="ssh.example.org",
        user="alice",
        remote_data_root="/data/alice/exp",
    )
    save_compute_profiles([global_prof, extra_prof], config_path=None, user_store_path=user_store)

    override_prof = _sample_hpc_profile(id="shared_cluster", mem_gb=128, partition="long")
    save_compute_profiles([override_prof], config_path=cfg_path, user_store_path=tmp_path / "other.json")

    merged = load_compute_profiles(config_path=cfg_path, user_store_path=user_store)
    by_id = {p.id: p for p in merged}
    assert set(by_id.keys()) == {"local", "shared_cluster", "ssh_box"}
    assert by_id["shared_cluster"].mem_gb == 128
    assert by_id["shared_cluster"].partition == "long"

    # Generic SSH PID submit, poll, and cancel
    def fake_ssh_pid(profile: Any, remote_cmd: str, **kwargs: Any) -> dict[str, Any]:
        if "cat >" in remote_cmd:
            return {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}
        if "nohup setsid bash" in remote_cmd:
            return {"ok": True, "returncode": 0, "stdout": "42420\n", "stderr": ""}
        if "kill -0" in remote_cmd:
            return {"ok": True, "returncode": 0, "stdout": "EXIT:0\n", "stderr": ""}
        if remote_cmd.startswith("kill -TERM"):
            return {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}
        raise AssertionError(f"Unexpected SSH command: {remote_cmd}")

    monkeypatch.setattr("behavior_pipeline.compute.backlog_runner.ssh_exec", fake_ssh_pid)

    sub_ssh = submit_remote_job(
        extra_prof,
        steps=["predict"],
        remote_config_path="/data/alice/exp/config.yml",
    )
    assert sub_ssh["ok"] is True
    assert sub_ssh["job_id"] == "42420"
    assert sub_ssh["scheduler"] == "ssh"

    poll_ssh = poll_remote_job(extra_prof, "42420")
    assert poll_ssh["state"] == "COMPLETED"
    assert poll_ssh["terminal"] is True

    cancel_ssh = cancel_remote_job(extra_prof, "42420")
    assert cancel_ssh["ok"] is True
    assert cancel_ssh["command"] == "kill -TERM 42420"


def test_backlog_coordinator_dry_run_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prof = _sample_hpc_profile()
    data_root = tmp_path / "dry_data"
    for grp in ("exp_a", "exp_b"):
        for idx in (1, 2):
            t = data_root / "run_1" / grp / f"trial_{idx}"
            t.mkdir(parents=True)
            (t / "SideCam.mp4").write_bytes(b"m" * 200)

    submit_called = False

    def fake_submit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal submit_called
        submit_called = True
        return {"ok": True, "job_id": "1"}

    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.sync_trials_to_remote",
        lambda *a, **kw: {"ok": True, "dry_run": kw.get("dry_run", False), "errors": [], "commands": []},
    )
    monkeypatch.setattr("behavior_pipeline.compute.backlog_runner.submit_remote_job", fake_submit)

    coord = BacklogCoordinator(
        profile=prof,
        local_data_root=data_root,
        model_tag="default_sv",
        per_group=1,
        dry_run=True,
    )
    summary = coord.run()
    assert summary["ok"] is True
    assert summary["dry_run"] is True
    assert summary["batches_completed"] == 1
    assert len(summary["batch_history"][0]["selected_trials"]) == 2
    assert submit_called is False


def test_detached_tmux_lifecycle_logs_and_session_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ssh_prof = ComputeProfile(
        id="gpu_workstation",
        name="Remote GPU Server",
        kind="ssh",
        host="gpu-box.university.edu",
        port=2222,
        user="researcher",
        ssh_key_path="~/.ssh/id_ed25519",
        session_mode="tmux",
        remote_data_root="/scratch/researcher/data",
    )

    executed_cmds: list[str] = []
    poll_responses = ["RUNNING\n", "EXIT:0\n", "EXIT:1\n"]

    def fake_ssh_exec(profile: Any, remote_cmd: str, **kwargs: Any) -> dict[str, Any]:
        executed_cmds.append(remote_cmd)
        if "cat >" in remote_cmd:
            return {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}
        if remote_cmd.startswith("tmux new-session -d -s "):
            return {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}
        if "tmux has-session -t" in remote_cmd and "EXIT:" in remote_cmd:
            next_out = poll_responses.pop(0)
            return {"ok": True, "returncode": 0, "stdout": next_out, "stderr": ""}
        if "tail -n 120" in remote_cmd:
            return {
                "ok": True,
                "returncode": 0,
                "stdout": "Epoch 10/300: val_loss=0.0142\nEpoch 11/300: val_loss=0.0138\n",
                "stderr": "",
            }
        if "__BP_TMUX__" in remote_cmd and "__BP_SQUEUE__" in remote_cmd:
            sample = (
                "__BP_TMUX__\n"
                "bp_train_20261201T174500Z|1733075100\n"
                "personal_shell|1733070000\n"
                "__BP_SQUEUE__\n"
                "901234|bp_track_batch|RUNNING|05:12\n"
                "901235|unrelated_job|PENDING|0:00\n"
            )
            return {"ok": True, "returncode": 0, "stdout": sample, "stderr": ""}
        if remote_cmd.startswith("tmux kill-session -t "):
            return {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}
        raise AssertionError(f"Unexpected remote command: {remote_cmd}")

    monkeypatch.setattr("behavior_pipeline.compute.backlog_runner.ssh_exec", fake_ssh_exec)

    sub = submit_remote_job(
        ssh_prof,
        steps=["train"],
        remote_config_path="/scratch/researcher/data/config.yml",
        job_name="bp_train",
        session_mode="tmux",
    )
    assert sub["ok"] is True
    assert sub["mode"] == "tmux"
    assert sub["scheduler"] == "tmux"
    tmux_id = sub["tmux_session"]
    assert tmux_id is not None and tmux_id.startswith("bp_train_")
    assert sub["job_id"] == tmux_id
    assert sub["remote_log_path"] == f"/scratch/researcher/data/slurm_logs/{tmux_id}.out"
    assert f'"tmux attach -t {tmux_id}"' in (sub["tmux_attach_cmd"] or "")
    assert any(c.startswith(f"tmux new-session -d -s {tmux_id} ") for c in executed_cmds)

    # Poll 1: RUNNING
    p_run = poll_remote_job(ssh_prof, tmux_id, mode="tmux", remote_log_path=sub["remote_log_path"])
    assert p_run["ok"] is True
    assert p_run["state"] == "RUNNING"
    assert p_run["terminal"] is False

    # Poll 2: EXIT:0 -> COMPLETED
    p_done = poll_remote_job(ssh_prof, tmux_id, mode="tmux", remote_log_path=sub["remote_log_path"])
    assert p_done["ok"] is True
    assert p_done["state"] == "COMPLETED"
    assert p_done["terminal"] is True
    assert p_done["exit_code"] == "0"

    # Poll 3: EXIT:1 -> FAILED
    p_fail = poll_remote_job(ssh_prof, tmux_id, mode="tmux", remote_log_path=sub["remote_log_path"])
    assert p_fail["ok"] is True
    assert p_fail["state"] == "FAILED"
    assert p_fail["terminal"] is True
    assert p_fail["exit_code"] == "1"

    # Fetch remote logs
    logs = fetch_remote_job_logs(
        ssh_prof,
        job_id=tmux_id,
        mode="tmux",
        remote_log_path=sub["remote_log_path"],
        tail_lines=120,
    )
    assert logs["ok"] is True
    assert "val_loss=0.0138" in logs["lines"]
    assert logs["tmux_attach_cmd"] == sub["tmux_attach_cmd"]

    # Discover live remote sessions (both bp_* tmux and bp_* Slurm, ignoring non-bp_*)
    live = discover_live_remote_sessions(ssh_prof)
    assert live["ok"] is True
    assert len(live["sessions"]) == 2
    by_mode = {item["mode"]: item for item in live["sessions"]}
    assert by_mode["tmux"]["remote_job_id"] == "bp_train_20261201T174500Z"
    assert by_mode["tmux"]["state"] == "RUNNING"
    assert by_mode["tmux"]["tmux_attach_cmd"] is not None
    assert by_mode["slurm"]["remote_job_id"] == "901234"
    assert by_mode["slurm"]["name"] == "bp_track_batch"
    assert by_mode["slurm"]["state"] == "RUNNING"
    assert by_mode["slurm"]["elapsed"] == "05:12"

    # Cancel detached tmux session
    cancelled = cancel_remote_job(ssh_prof, tmux_id, mode="tmux")
    assert cancelled["ok"] is True
    assert cancelled["command"] == f"tmux kill-session -t {tmux_id}"


def test_web_database_restart_survival_for_remote_sessions_and_jobs(tmp_path: Path) -> None:
    WebDatabase = _load_web_database_cls()
    db_file = tmp_path / "web_state.db"
    db1 = WebDatabase(db_path=db_file)

    # 1. Local subprocess job (no remote_job_id, profile_id == 'local')
    db1.create_job(
        job_id="local_subproc_1",
        kind="step:train",
        command="behavior-pipeline step train --config config.yml",
        profile_id="local",
        status="running",
        pid=99999,
        remote_job_id=None,
    )

    # 2. Remote Slurm job stored in jobs table
    db1.create_job(
        job_id="remote_slurm_1",
        kind="remote:step:train",
        command="[strasbourg_slurm] step train",
        profile_id="strasbourg_slurm",
        status="running",
        remote_job_id="884422",
    )

    # 3. Remote job identified by remote_job_id
    db1.create_job(
        job_id="remote_tmux_job_1",
        kind="remote:step:predict",
        command="[gpu_box] step predict",
        profile_id="local",
        status="RUNNING",
        remote_job_id="bp_predict_20261201T180000Z",
    )

    # 4. Disconnect-safe remote_sessions entry
    saved_sess = db1.upsert_remote_session(
        "strasbourg_slurm:bp_train_20261201T180000Z",
        profile_id="strasbourg_slurm",
        remote_job_id="bp_train_20261201T180000Z",
        mode="tmux",
        config_path="/workspace/config.yml",
        model_tag="default_mv",
        tmux_session="bp_train_20261201T180000Z",
        remote_script_path="/scratch/slurm_logs/bp_train.sh",
        remote_log_path="/scratch/slurm_logs/bp_train_20261201T180000Z.out",
        steps=["build-lp", "train"],
        status="RUNNING",
        summary={"tmux_attach_cmd": 'ssh -t user@host "tmux attach -t bp_train_20261201T180000Z"'},
    )
    assert saved_sess["status"] == "RUNNING"
    assert saved_sess["steps"] == ["build-lp", "train"]

    db1.create_backlog_run("backlog_1", "strasbourg_slurm", "/workspace/config.yml", "default_mv")
    db1.create_job("backlog_job", "hpc:backlog", "HPC Backlog", profile_id="strasbourg_slurm")

    # Simulate shutting down behavior-pipeline ui and opening a fresh WebDatabase on the same file
    db2 = WebDatabase(db_path=db_file)
    assert db2.get_backlog_run("backlog_1")["status"] == "interrupted"
    assert db2.get_job("backlog_job")["status"] == "interrupted"
    assert db2.request_backlog_stop("backlog_1")["status"] == "interrupted"

    local_after = db2.get_job("local_subproc_1")
    assert local_after is not None
    assert local_after["status"] == "interrupted"
    assert local_after["finished_at"] is not None

    remote_slurm_after = db2.get_job("remote_slurm_1")
    assert remote_slurm_after is not None
    assert remote_slurm_after["status"] == "running"
    assert remote_slurm_after["finished_at"] is None

    remote_tmux_after = db2.get_job("remote_tmux_job_1")
    assert remote_tmux_after is not None
    assert remote_tmux_after["status"] == "RUNNING"
    assert remote_tmux_after["finished_at"] is None

    persisted_sess = db2.get_remote_session("strasbourg_slurm:bp_train_20261201T180000Z")
    assert persisted_sess is not None
    assert persisted_sess["status"] == "RUNNING"
    assert persisted_sess["steps"] == ["build-lp", "train"]
    assert persisted_sess["tmux_attach_cmd"] == 'ssh -t user@host "tmux attach -t bp_train_20261201T180000Z"'

    # Partial status update preserves steps and metadata
    updated_sess = db2.upsert_remote_session(
        "strasbourg_slurm:bp_train_20261201T180000Z",
        profile_id="strasbourg_slurm",
        remote_job_id="bp_train_20261201T180000Z",
        mode="tmux",
        status="COMPLETED",
        exit_code="0",
    )
    assert updated_sess["status"] == "COMPLETED"
    assert updated_sess["exit_code"] == "0"
    assert updated_sess["steps"] == ["build-lp", "train"]
    assert updated_sess["config_path"] == "/workspace/config.yml"

    listed = db2.list_remote_sessions(profile_id="strasbourg_slurm")
    assert len(listed) == 1
    assert listed[0]["session_id"] == "strasbourg_slurm:bp_train_20261201T180000Z"

    assert db2.delete_remote_session("strasbourg_slurm:bp_train_20261201T180000Z") is True
    assert db2.get_remote_session("strasbourg_slurm:bp_train_20261201T180000Z") is None


def test_submission_uses_unique_scripts_and_explicit_scheduler(monkeypatch):
    from behavior_pipeline.compute import backlog_runner

    calls = []

    def fake_ssh(profile, command, **kwargs):
        calls.append((command, kwargs.get("stdin_text", "")))
        return {"ok": True, "stdout": "Submitted batch job 42", "stderr": ""}

    monkeypatch.setattr(backlog_runner, "ssh_exec", fake_ssh)
    profile = _sample_hpc_profile(scheduler="sge")
    first = submit_remote_job(
        profile, ["predict", "triangulate"], "/scratch/lab/config.yml", session_mode="slurm",
        step_cli_args=[["--force", "2"], ["--score-threshold", "0.8"]],
    )
    second = submit_remote_job(profile, ["predict"], "/scratch/lab/config.yml", session_mode="slurm")
    assert calls[1][0].startswith("sbatch ") and first["mode"] == "slurm"
    assert first["remote_script_path"] != second["remote_script_path"]
    assert "step predict --config /scratch/lab/config.yml --force 2" in calls[0][1]
    assert "step triangulate --config /scratch/lab/config.yml --score-threshold 0.8" in calls[0][1]


@pytest.mark.parametrize(("mode", "job_id", "output"), [
    ("tmux", "bp_train", "UNKNOWN"),
    ("nohup", "42", "UNKNOWN"),
    ("sge", "42", "__BP_QSTAT_ABSENT__"),
    ("pbs", "42", "__BP_QSTAT_ABSENT__"),
])
def test_missing_remote_exit_record_is_unknown(monkeypatch, mode, job_id, output):
    monkeypatch.setattr(
        "behavior_pipeline.compute.backlog_runner.ssh_exec",
        lambda *args, **kwargs: {"ok": True, "stdout": output, "stderr": ""},
    )
    result = poll_remote_job(_sample_hpc_profile(), job_id, mode=mode)
    assert result["state"] == "UNKNOWN"
    assert result["exit_code"] is None
    assert not result["terminal"]


def test_backlog_cancel_uses_actual_mode_and_reports_remote_failure(tmp_path, monkeypatch):
    from behavior_pipeline.compute import backlog_runner

    stop = threading.Event()
    trial = tmp_path / "trial"
    monkeypatch.setattr(backlog_runner, "select_untracked_trials", lambda *a, **k: {
        "selected": [trial], "total_untracked": 1, "selected_bytes": 100,
    })
    monkeypatch.setattr(backlog_runner, "sync_trials_to_remote", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(backlog_runner, "submit_remote_job", lambda *a, **k: {
        "ok": True, "job_id": "42", "mode": "nohup", "remote_log_path": "/scratch/lab/job.out",
    })

    def poll(profile, job_id, **kwargs):
        assert kwargs["mode"] == "nohup"
        stop.set()
        return {"state": "RUNNING"}

    def cancel(profile, job_id, **kwargs):
        assert kwargs["mode"] == "nohup"
        return {"ok": False, "stderr": "Connection expired"}

    monkeypatch.setattr(backlog_runner, "poll_remote_job", poll)
    monkeypatch.setattr(backlog_runner, "cancel_remote_job", cancel)
    result = BacklogCoordinator(_sample_hpc_profile(), tmp_path, stop_event=stop).run()
    assert not result["ok"] and not result.get("stopped")
    assert "Connection expired" in result["error"]


def test_backlog_budget_block_is_not_completion(tmp_path, monkeypatch):
    subject = BacklogCoordinator(_sample_hpc_profile(), tmp_path, budget_gb=1.0)
    monkeypatch.setattr("behavior_pipeline.compute.backlog_runner.select_untracked_trials", lambda *args, **kwargs: {
        "selected": [], "total_untracked": 1, "selected_bytes": 0, "remaining": 1,
    })
    result = subject.run()
    assert not result["ok"]
    assert subject.status["remaining_untracked"] == 1


def test_isolated_backlog_resumes_interrupted_pull_without_resubmitting(tmp_path, monkeypatch):
    from behavior_pipeline.compute import backlog_runner as runner
    from behavior_pipeline.compute.ssh_sync import _result_hashes

    local = tmp_path / "analysis"
    trial = local / "trial"
    trial.mkdir(parents=True)
    (trial / "SideCam.mp4").write_bytes(b"video")
    profile = _sample_hpc_profile()
    paths = {key: local for key in ("analysis_root", "calibration_root", "projects_root", "model_dir")}
    staged, submitted, polled, pulled = [], [], [], []

    def stage(execution, *_args, **_kwargs):
        staged.append(execution.remote_data_root)

    def submit(execution, **kwargs):
        submitted.append((execution.remote_data_root, kwargs["submission_key"]))
        return {"ok": True, "job_id": "45", "mode": "slurm"}

    def poll(_profile, job_id, **_kwargs):
        polled.append(job_id)
        return {"ok": True, "state": "COMPLETED"}

    def pull(execution, *_args, **_kwargs):
        pulled.append(execution.remote_data_root)
        if len(pulled) == 1:
            return {"ok": False, "errors": ["SSH expired"]}
        pose3d = trial / "pose-3d" / "default_sv"
        pose3d.mkdir(parents=True)
        (pose3d / "result.csv").write_text("x,y,z\n1,2,3\n2,3,4\n", encoding="utf-8")
        record_pose3d(pose3d / "result.csv", trial / "SideCam.mp4", tag="default_sv")
        return {"ok": True, "errors": []}

    monkeypatch.setattr(runner, "stage_remote_workspace", stage)
    monkeypatch.setattr(runner, "submit_remote_job", submit)
    monkeypatch.setattr(runner, "poll_remote_job", poll)
    monkeypatch.setattr(runner, "pull_workspace_results", pull)
    monkeypatch.setattr(runner, "ssh_exec", lambda *_args, **_kwargs: {
        "ok": True, "stdout": "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
                             "/dev/test 10000000 0 10000000 0% /scratch\n", "stderr": "",
    })
    monkeypatch.setattr(runner, "cleanup_remote_tracked_videos", lambda *_args, **_kwargs: {
        "ok": True, "outputs": {"trial": _result_hashes(trial / "pose-3d" / "default_sv", "default_sv")},
    })

    def coordinator():
        return BacklogCoordinator(profile, local, workspace_paths=paths, max_batches=1, poll_interval_sec=0)

    assert coordinator().run()["error"] == "SSH expired"
    assert coordinator().run()["trials_completed"] == 1
    assert len(submitted) == len(staged) == len(polled) == 1
    assert pulled == [submitted[0][0], submitted[0][0]]
