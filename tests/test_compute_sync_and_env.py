"""
Offline unit tests for untracked trial selection, rsync command construction,
remote video cleanup safety guards, Conda environment management, WSL2 DALI
patch state transitions, and repository rule compliance.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from behavior_pipeline.compute import (
    CORRECT_DALI_PATCH_BLOCK,
    ORIGINAL_DALI_BLOCK,
    WRONG_DALI_PATCH_BLOCK,
    ComputeProfile,
    _find_conda_executable,
    build_ssh_options,
    check_master_connection,
    cleanup_remote_tracked_videos,
    close_master_connection,
    default_local_profile,
    discover_remote_conda_envs,
    get_wsl2_dali_status,
    inspect_environment_status,
    inspect_environments,
    interactive_login_command,
    map_environment,
    open_master_connection,
    provision_environment,
    save_remote_conda_role,
    scan_tracked_trial_videos,
    select_untracked_trials,
    set_wsl2_dali_patch,
    sync_results_from_remote,
    sync_trials_to_remote,
    test_compute_profile,
)


def _remote_profile(**overrides: Any) -> ComputeProfile:
    data: dict[str, Any] = {
        "id": "hpc_cluster",
        "name": "HPC Cluster",
        "kind": "hpc",
        "host": "cluster.university.edu",
        "port": 22,
        "user": "scientist",
        "ssh_key_path": "/home/scientist/.ssh/hpc_ed25519",
        "remote_data_root": "/scratch/scientist/behavior_data",
        "remote_pipeline_root": "/home/scientist/Behavior_Pipeline_Multicam",
        "env_activate": "conda activate behavior_pipeline",
        "scheduler": "slurm",
    }
    data.update(overrides)
    return ComputeProfile(**data)


def test_select_untracked_trials_modes_and_exclusions(tmp_path: Path) -> None:
    root = tmp_path / "anthime_data"
    run_a = root / "run_20260625_153823"

    # Group 1: 3 untracked trials (500 bytes each)
    for idx in (1, 2, 3):
        t = run_a / "2026-06-25" / "exp_01" / f"trial_{idx:02d}"
        t.mkdir(parents=True)
        (t / "SideCam.mp4").write_bytes(b"a" * 500)

    # Group 2: 2 untracked trials (500 bytes each) + 1 already-tracked + 1 empty-csv + 1 preflight_failed
    for idx in (1, 2):
        t = run_a / "2026-06-26" / "exp_02" / f"trial_{idx:02d}"
        t.mkdir(parents=True)
        (t / "FrontCam.mkv").write_bytes(b"b" * 500)

    tracked = run_a / "2026-06-26" / "exp_02" / "trial_tracked"
    (tracked / "pose-3d" / "default_sv").mkdir(parents=True)
    (tracked / "SideCam.mp4").write_bytes(b"c" * 500)
    (tracked / "pose-3d" / "default_sv" / "triangulated.csv").write_text(
        "frame,x,y,z\n0,1,2,3\n1,2,3,4\n", encoding="utf-8"
    )
    from tests.pose_fixtures import record_pose3d

    record_pose3d(tracked / "pose-3d" / "default_sv" / "triangulated.csv", next(tracked.glob("*.mp4")))

    empty_csv_trial = run_a / "2026-06-26" / "exp_02" / "trial_zero_csv"
    (empty_csv_trial / "pose-3d" / "default_sv").mkdir(parents=True)
    (empty_csv_trial / "SideCam.mp4").write_bytes(b"d" * 500)
    (empty_csv_trial / "pose-3d" / "default_sv" / "triangulated.csv").write_bytes(b"")

    failed_preflight = run_a / "2026-06-26" / "exp_02" / "trial_bad_sync"
    failed_preflight.mkdir(parents=True)
    (failed_preflight / "SideCam.mp4").write_bytes(b"e" * 500)
    (failed_preflight / ".preflight_failed").write_text("drift > 2ms\n", encoding="utf-8")

    # Reserved directories containing videos MUST be ignored
    for reserved_name in ("labeled_videos", "calibration", "projects", "outputs"):
        res_dir = run_a / reserved_name
        res_dir.mkdir(parents=True)
        (res_dir / "preview.mp4").write_bytes(b"z" * 500)

    # 1. Select all untracked: 3 in exp_01 + 2 in exp_02 + 1 zero-byte CSV = 6
    res_all = select_untracked_trials(root, "default_sv")
    assert res_all["total_untracked"] == 6
    assert len(res_all["selected"]) == 6
    assert res_all["remaining"] == 0
    assert res_all["selected_bytes"] == 3000
    selected_names = {p.name for p in res_all["selected"]}
    assert "trial_tracked" not in selected_names
    assert "trial_bad_sync" not in selected_names
    assert "trial_zero_csv" in selected_names

    # 2. Sequential budget cap: 1200 bytes (1.2e-6 GB) -> fits first 2 trials (1000 bytes), leaves 4
    res_budget = select_untracked_trials(root, "default_sv", budget_gb=1.2e-6)
    assert res_budget["total_untracked"] == 6
    assert len(res_budget["selected"]) == 2
    assert res_budget["selected_bytes"] == 1000
    assert res_budget["remaining"] == 4
    assert all("exp_01" in p.as_posix() for p in res_budget["selected"])

    # 3. Per-group sampling: per_group=1 picks 1 from exp_01 and 1 from exp_02 = 2 trials
    res_group = select_untracked_trials(root, "default_sv", per_group=1)
    assert res_group["total_untracked"] == 6
    assert len(res_group["selected"]) == 2
    assert res_group["remaining"] == 4
    parents = {p.parent.name for p in res_group["selected"]}
    assert parents == {"exp_01", "exp_02"}

    # 4. Mutually exclusive guard
    with pytest.raises(ValueError, match="mutually exclusive"):
        select_untracked_trials(root, "default_sv", budget_gb=1.0, per_group=2)

    # 5. Configured trial selector filtering (Rule 14 compliance)
    cfg_filtered = {"paths": {"selected_trials": ["run_20260625_153823/2026-06-25/exp_01/trial_02"]}}
    res_cfg = select_untracked_trials(root, "default_sv", cfg=cfg_filtered)
    assert [p.name for p in res_cfg["selected"]] == ["trial_02"]


def test_rsync_upload_and_download_command_construction_and_config_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prof = _remote_profile()
    local_root = tmp_path / "local_analysis"
    trial_dir = local_root / "run_01" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "SideCam.mp4").write_bytes(b"video")

    (local_root / "projects" / "dlc_source_videos").mkdir(parents=True)
    (local_root / "calibration").mkdir(parents=True)
    local_cfg = local_root / "config.yml"
    local_cfg.write_text("paths:\n  analysis_root: /local/path\n", encoding="utf-8")
    (local_root / "pipeline_state.json").write_text('{"version": 1, "steps": {}}\n', encoding="utf-8")

    executed_rsync_cmds: list[list[str]] = []

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        executed_rsync_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="sent 100 bytes\n", stderr="")

    monkeypatch.setattr("behavior_pipeline.compute.ssh_sync.subprocess.run", fake_subprocess_run)

    up_res = sync_trials_to_remote(
        prof,
        local_root,
        [trial_dir],
        include_projects=True,
        include_calibration=True,
        dry_run=True,
    )
    assert up_res["ok"] is True
    assert up_res["trials_synced"] == 1
    assert up_res["relative_trials"] == ["run_01/trial_01"]
    assert len(executed_rsync_cmds) == 4  # trials, projects, calibration, config+state
    assert all("--partial" in cmd and "--append-verify" in cmd and "--dry-run" in cmd for cmd in executed_rsync_cmds)
    projects_up_cmd = executed_rsync_cmds[1]
    assert "dlc_source_videos/" in projects_up_cmd

    executed_rsync_cmds.clear()
    down_res = sync_results_from_remote(prof, local_root, pull_models=True, dry_run=False)
    assert down_res["ok"] is True
    assert len(executed_rsync_cmds) == 6

    # Model download excludes labeled-data/, dlc_source_videos/, and *.mp4
    models_cmd = executed_rsync_cmds[0]
    assert "labeled-data/" in models_cmd
    assert "dlc_source_videos/" in models_cmd
    assert "*.mp4" in models_cmd

    # Trial results download excludes raw videos AND excludes config.yml
    trials_down_cmd = executed_rsync_cmds[2]
    for pattern in ("*.mp4", "*.avi", "*.mkv", "*.mov", "config.yml"):
        assert pattern in trials_down_cmd

    # Remote config.yml is downloaded to config.hpc.yml, never overwriting local config.yml
    cfg_down_cmd = executed_rsync_cmds[4]
    assert cfg_down_cmd[-2].endswith(":/scratch/scientist/behavior_data/config.yml")
    assert cfg_down_cmd[-1].endswith("/config.hpc.yml")
    assert local_cfg.read_text(encoding="utf-8") == "paths:\n  analysis_root: /local/path\n"


def test_test_compute_profile_ssh_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    prof = _remote_profile()
    sample_stdout = (
        "__BP_SSH_OK__\n"
        "__BP_DF_START__\n"
        "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
        "/dev/nvme0n1 1073741824 536870912 536870912 50% /scratch\n"
        "__BP_GPU_START__\n"
        "NVIDIA A100-SXM4-80GB, 81920 MiB\n"
        "__BP_SCHED_START__\n"
        "/usr/bin/sbatch\n"
        "__BP_PIPE_START__\n"
        "/home/scientist/miniconda3/envs/behavior_pipeline/bin/behavior-pipeline\n"
        "__BP_END__\n"
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.ssh_sync.ssh_exec",
        lambda *a, **kw: {"ok": True, "returncode": 0, "stdout": sample_stdout, "stderr": ""},
    )

    diag = test_compute_profile(prof)
    assert diag["ok"] is True
    assert diag["ssh_reachable"] is True
    assert diag["free_gb"] == 512.0
    assert diag["gpu_available"] is True
    assert diag["gpus"] == ["NVIDIA A100-SXM4-80GB, 81920 MiB"]
    assert diag["scheduler_available"] is True
    assert diag["scheduler_binary"] == "/usr/bin/sbatch"
    assert diag["pipeline_available"] is True

    # Local profile diagnostics and SSH ControlMaster open/close helpers
    local_diag = test_compute_profile(default_local_profile())
    assert local_diag["ok"] is True
    assert local_diag["ssh_reachable"] is True
    assert local_diag["free_bytes"] > 0

    ssh_calls: list[list[str]] = []

    def fake_master_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        ssh_calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("behavior_pipeline.compute.ssh_sync.subprocess.run", fake_master_run)
    opened = open_master_connection(prof)
    assert opened["ok"] is True
    assert "-nNf" in ssh_calls[0]
    assert "ControlMaster=auto" in ssh_calls[0]

    closed = close_master_connection(prof, socket_path=opened["socket_path"])
    assert closed["ok"] is True
    assert "-O" in ssh_calls[1] and "exit" in ssh_calls[1]


def test_remote_video_cleanup_safety_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote_root = tmp_path / "remote_hpc_data"

    from tests.pose_fixtures import record_pose3d

    # 1. Eligible tracked trial: has verified pose-3d/default_sv/out.csv, top-level videos + nested overlay
    tracked = remote_root / "run_01" / "trial_tracked"
    (tracked / "pose-3d" / "default_sv").mkdir(parents=True)
    (tracked / "pose-3d" / "default_sv" / "out.csv").write_text("x,y,z\n1,2,3\n2,3,4\n", encoding="utf-8")
    vid_mp4 = tracked / "SideCam.mp4"
    vid_avi = tracked / "FaceCam.avi"
    vid_mp4.write_bytes(b"1" * 1024)
    vid_avi.write_bytes(b"2" * 2048)
    record_pose3d(tracked / "pose-3d" / "default_sv" / "out.csv", vid_mp4, tag="default_sv")
    nested_overlay = tracked / "labeled_videos" / "SideCam_labeled.mp4"
    nested_overlay.parent.mkdir(parents=True)
    nested_overlay.write_bytes(b"keep_overlay" * 100)

    # 2. Untracked trial: NO pose-3d -> top-level video MUST NOT be touched
    untracked = remote_root / "run_01" / "trial_untracked"
    untracked.mkdir(parents=True)
    untracked_vid = untracked / "SideCam.mp4"
    untracked_vid.write_bytes(b"keep_raw" * 100)

    # 3. Empty CSV trial: 0-byte pose-3d CSV -> top-level video MUST NOT be touched
    zero_csv = remote_root / "run_01" / "trial_zero_csv"
    (zero_csv / "pose-3d" / "default_sv").mkdir(parents=True)
    (zero_csv / "pose-3d" / "default_sv" / "out.csv").write_bytes(b"")
    zero_vid = zero_csv / "SideCam.mp4"
    zero_vid.write_bytes(b"keep_zero" * 100)

    # 4. Unverified finite CSV without provenance -> top-level video MUST NOT be touched
    unverified_csv = remote_root / "run_01" / "trial_no_provenance"
    (unverified_csv / "pose-3d" / "default_sv").mkdir(parents=True)
    (unverified_csv / "pose-3d" / "default_sv" / "out.csv").write_text("x,y,z\n1,2,3\n2,3,4\n", encoding="utf-8")
    unverified_vid = unverified_csv / "SideCam.mp4"
    unverified_vid.write_bytes(b"keep_unverified" * 100)

    # Dry-run preview (confirm_delete=False): zero files deleted!
    preview = scan_tracked_trial_videos(remote_root, "default_sv", confirm_delete=False)
    assert preview["ok"] is True
    assert preview["dry_run"] is True
    assert preview["trials_matched"] == 1
    assert preview["would_free_bytes"] == 3072
    assert preview["freed_bytes"] == 0
    assert vid_mp4.exists() and vid_avi.exists()
    assert nested_overlay.exists()
    assert untracked_vid.exists()
    assert zero_vid.exists()

    # Confirmed deletion (confirm_delete=True): ONLY tracked maxdepth-1 videos deleted
    deleted = scan_tracked_trial_videos(remote_root, "default_sv", confirm_delete=True)
    assert deleted["ok"] is True
    assert deleted["dry_run"] is False
    assert deleted["freed_bytes"] == 3072
    assert not vid_mp4.exists()
    assert not vid_avi.exists()
    assert nested_overlay.exists()
    assert untracked_vid.exists()
    assert zero_vid.exists()
    assert unverified_vid.exists()
    assert deleted["log_file"] is not None and Path(deleted["log_file"]).is_file()

    # Profile & path safety checks on cleanup_remote_tracked_videos
    local_prof = ComputeProfile(id="local", name="Local", kind="local")
    with pytest.raises(ValueError, match="remote"):
        cleanup_remote_tracked_videos(local_prof, "default_sv")

    shallow_prof = _remote_profile(remote_data_root="/scratch")
    with pytest.raises(ValueError, match="shallow"):
        cleanup_remote_tracked_videos(shallow_prof, "default_sv")

    prof = _remote_profile()
    with pytest.raises(ValueError, match="model_tag"):
        cleanup_remote_tracked_videos(prof, "../escape")

    # End-to-end SSH wrapper dry-run by default
    captured_ssh: list[str] = []

    def fake_ssh(profile: Any, cmd: str, **kwargs: Any) -> dict[str, Any]:
        captured_ssh.append(cmd)
        payload = {
            "ok": True,
            "dry_run": True,
            "confirm_delete": False,
            "model_tag": "default_sv",
            "trials_matched": 2,
            "files": ["/scratch/scientist/behavior_data/run_1/t1/SideCam.mp4"],
            "file_details": [{"path": "/scratch/scientist/behavior_data/run_1/t1/SideCam.mp4", "size_bytes": 4096, "deleted": False}],
            "would_free_bytes": 4096,
            "freed_bytes": 0,
            "log_file": "/scratch/scientist/behavior_data/cleanup.log",
        }
        return {"ok": True, "returncode": 0, "stdout": json.dumps(payload) + "\n", "stderr": ""}

    monkeypatch.setattr("behavior_pipeline.compute.ssh_sync.ssh_exec", fake_ssh)
    ssh_preview = cleanup_remote_tracked_videos(prof, "default_sv")
    assert ssh_preview["dry_run"] is True
    assert ssh_preview["freed_bytes"] == 0
    assert "DRY_RUN" in captured_ssh[0]


def test_env_manager_inspect_map_and_provision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_file = tmp_path / ".behavior_pipeline_envs.json"
    fake_conda_root = tmp_path / "miniconda3"
    lp_env = fake_conda_root / "envs" / "bp_lightning-pose-eks"
    lp_py = lp_env / "bin" / "python"
    lp_py.parent.mkdir(parents=True)
    lp_py.write_text("#!/bin/sh\n", encoding="utf-8")

    anipose_env = fake_conda_root / "envs" / "bp_anipose"
    anipose_py = anipose_env / "bin" / "python"
    anipose_py.parent.mkdir(parents=True)
    anipose_py.write_text("#!/bin/sh\n", encoding="utf-8")

    conda_cmds: list[list[str]] = []
    environments = [fake_conda_root, lp_env, anipose_env]

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        conda_cmds.append(list(cmd))
        bin_stem = Path(cmd[0]).stem.lower()
        if bin_stem in {"conda", "mamba"} and cmd[1:3] == ["create", "-n"]:
            prefix = fake_conda_root / "envs" / cmd[3]
            interpreter = prefix / "bin" / "python"
            interpreter.parent.mkdir(parents=True)
            interpreter.touch()
            environments.append(prefix)
        if bin_stem in {"conda", "mamba"} and cmd[1:3] == ["env", "list"]:
            out = json.dumps({"envs": [str(prefix) for prefix in environments]})
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="0, NVIDIA RTX 4090, 24564, 22100, 550.54\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr("behavior_pipeline.compute.env_manager.subprocess.run", fake_run)
    monkeypatch.setattr(
        "behavior_pipeline.compute.env_manager.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"ffmpeg", "ffprobe", "nvidia-smi"} else None,
    )

    # Map lightning-pose by Conda prefix directory; verify DEEPLABCUT remains optional
    mapped = map_environment("lightning-pose", str(lp_env), registry_path=registry_file)
    assert mapped["ok"] is True
    assert mapped["role"] == "lightning-pose"
    assert mapped["path"] == str(lp_py)
    assert mapped["valid"] is True

    info = inspect_environments(registry_path=registry_file)
    assert info["conda_available"] is True
    assert "is_wsl2" in info
    assert "host_platform" in info
    assert len(info["conda_envs"]) == 3
    assert info["mappings"]["lightning-pose"]["mapped"] is True
    assert info["mappings"]["lightning-pose"]["valid"] is True
    assert info["mappings"]["lightning-pose"]["required"] is True
    assert info["mappings"]["DEEPLABCUT"]["mapped"] is False
    assert info["mappings"]["DEEPLABCUT"]["required"] is False
    assert info["ffmpeg"]["available"] is True
    assert info["ffprobe"]["available"] is True
    assert info["gpus"][0]["name"] == "NVIDIA RTX 4090"

    status_alias = inspect_environment_status(registry_path=registry_file)
    assert status_alias["host_platform"] == info["host_platform"]
    assert status_alias["is_wsl2"] == info["is_wsl2"]

    # Non-interactive provisioning for a fresh environment
    prov = provision_environment(
        "anipose",
        registry_path=registry_file,
        env_name="bp_anipose_new",
    )
    assert prov["ok"] is True
    assert any(Path(c[0]).stem.lower() in {"conda", "mamba"} and c[1:3] == ["create", "-n"] for c in prov["commands"])
    assert any("anipose" in c for c in prov["commands"])

    with pytest.raises(ValueError, match="Unsupported environment role"):
        map_environment("unknown_framework", str(lp_py), registry_path=registry_file)
    saved_registry = registry_file.read_bytes()
    with pytest.raises(ValueError, match="does not exist"):
        map_environment("anipose", str(tmp_path / "missing-python"), registry_path=registry_file)
    assert registry_file.read_bytes() == saved_registry


def test_find_conda_executable_from_sys_executable_and_disk_scan_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "isolated_home"
    fake_home.mkdir(parents=True)
    monkeypatch.setenv("CONDA_EXE", "")
    monkeypatch.setenv("CONDA_PREFIX", "")
    monkeypatch.setattr("behavior_pipeline.compute.env_manager.Path.home", lambda: fake_home)
    monkeypatch.setattr("behavior_pipeline.compute.env_manager.shutil.which", lambda _name: None)

    # Create <root>/envs/behavior_pipeline/bin/python and <root>/bin/conda outside PATH
    conda_root = tmp_path / "opt_miniconda3"
    conda_bin = conda_root / "bin" / "conda"
    conda_bin.parent.mkdir(parents=True)
    conda_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    base_py = conda_root / "bin" / "python"
    base_py.write_text("#!/bin/sh\n", encoding="utf-8")

    ui_env_py = conda_root / "envs" / "behavior_pipeline" / "bin" / "python"
    ui_env_py.parent.mkdir(parents=True)
    ui_env_py.write_text("#!/bin/sh\n", encoding="utf-8")

    lp_env_py = conda_root / "envs" / "bp_lightning-pose-eks" / "bin" / "python"
    lp_env_py.parent.mkdir(parents=True)
    lp_env_py.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr("behavior_pipeline.compute.env_manager.sys.executable", str(ui_env_py))

    found_exe = _find_conda_executable()
    assert found_exe == str(conda_bin)

    # Even if `conda env list --json` fails, disk scan of <conda_root>/envs/* populates envs
    def failing_conda_list(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="conda broken")

    monkeypatch.setattr("behavior_pipeline.compute.env_manager.subprocess.run", failing_conda_list)
    reg_file = tmp_path / "envs_reg.json"
    info = inspect_environments(registry_path=reg_file)
    assert info["conda_available"] is True
    names = [item["name"] for item in info["conda_envs"]]
    assert "base" in names
    assert "behavior_pipeline" in names
    assert "bp_lightning-pose-eks" in names


def test_ssh_control_persist_12h_login_and_remote_conda_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prof = _remote_profile()
    opts = build_ssh_options(prof)
    assert "ControlPersist=12h" in opts

    login_cmd = interactive_login_command(prof, socket_path="/tmp/bp_ctl_test")
    assert login_cmd == (
        ("wsl.exe --exec " if os.name == "nt" else "") + "ssh -MNf -o ControlPersist=12h -S /tmp/bp_ctl_test -p 22 "
        "-i /home/scientist/.ssh/hpc_ed25519 scientist@cluster.university.edu"
    )

    monkeypatch.setattr(
        "behavior_pipeline.compute.ssh_sync.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="Master running\n", stderr=""),
    )
    monkeypatch.setattr(
        "behavior_pipeline.compute.ssh_sync.ssh_exec",
        lambda *a, **kw: {
            "ok": True,
            "returncode": 0,
            "stdout": "TMUX_YES\nSCHEDULER_YES\n",
            "stderr": "",
        },
    )
    conn = check_master_connection(prof, socket_path="/tmp/bp_ctl_test")
    assert conn["connected"] is True
    assert conn["multiplex_active"] is True
    assert conn["tmux_available"] is True
    assert conn["scheduler_available"] is True
    assert conn["interactive_login_cmd"] == login_cmd

    # Mock remote Conda discovery and role mapping over ssh_exec
    remote_calls: list[tuple[str, str | None]] = []

    def fake_remote_env_ssh(profile: Any, remote_cmd: str, **kwargs: Any) -> dict[str, Any]:
        remote_calls.append((remote_cmd, kwargs.get("stdin_text")))
        if remote_cmd == "python3 -":
            payload = {
                "ok": True,
                "conda_available": True,
                "tmux_available": True,
                "registry_path": "/home/scientist/.behavior_pipeline_envs.json",
                "registry": {
                    "lightning-pose": {
                        "name": "bp_lightning-pose-eks",
                        "path": "/home/scientist/miniconda3/envs/bp_lightning-pose-eks/bin/python",
                    }
                },
                "discovered_envs": [
                    {
                        "name": "base",
                        "prefix": "/home/scientist/miniconda3",
                        "python_path": "/home/scientist/miniconda3/bin/python",
                        "exists": True,
                    },
                    {
                        "name": "bp_lightning-pose-eks",
                        "prefix": "/home/scientist/miniconda3/envs/bp_lightning-pose-eks",
                        "python_path": "/home/scientist/miniconda3/envs/bp_lightning-pose-eks/bin/python",
                        "exists": True,
                    },
                    {
                        "name": "bp_anipose",
                        "prefix": "/home/scientist/miniconda3/envs/bp_anipose",
                        "python_path": "/home/scientist/miniconda3/envs/bp_anipose/bin/python",
                        "exists": True,
                    },
                ],
                "gpus": [{"index": "0", "name": "NVIDIA A100", "memory_total_mib": 81920}],
            }
            return {"ok": True, "returncode": 0, "stdout": json.dumps(payload) + "\n", "stderr": ""}
        if remote_cmd.startswith("python3 - anipose "):
            saved = {
                "ok": True,
                "role": "anipose",
                "name": "bp_anipose",
                "path": "/home/scientist/miniconda3/envs/bp_anipose/bin/python",
                "python_path": "/home/scientist/miniconda3/envs/bp_anipose/bin/python",
                "valid": True,
                "exists": True,
                "mapping": {
                    "name": "bp_anipose",
                    "path": "/home/scientist/miniconda3/envs/bp_anipose/bin/python",
                },
                "registry_path": "/home/scientist/.behavior_pipeline_envs.json",
            }
            return {"ok": True, "returncode": 0, "stdout": json.dumps(saved) + "\n", "stderr": ""}
        raise AssertionError(f"Unexpected remote_cmd: {remote_cmd}")

    monkeypatch.setattr("behavior_pipeline.compute.ssh_sync.ssh_exec", fake_remote_env_ssh)

    discovered = discover_remote_conda_envs(prof)
    assert discovered["ok"] is True
    assert discovered["profile_id"] == "hpc_cluster"
    assert discovered["conda_available"] is True
    assert discovered["tmux_available"] is True
    assert len(discovered["discovered_envs"]) == 3
    assert discovered["roles"]["lightning-pose"]["mapped"] is True
    assert discovered["roles"]["anipose"]["mapped"] is False
    assert discovered["gpus"][0]["name"] == "NVIDIA A100"

    saved_role = save_remote_conda_role(
        prof,
        "anipose",
        "/home/scientist/miniconda3/envs/bp_anipose/bin/python",
    )
    assert saved_role["ok"] is True
    assert saved_role["role"] == "anipose"
    assert saved_role["name"] == "bp_anipose"

    with pytest.raises(ValueError, match="Unsupported environment role"):
        save_remote_conda_role(prof, "invalid_role", "/usr/bin/python3")


def test_wsl2_dali_patch_state_machine(tmp_path: Path) -> None:
    registry_file = tmp_path / ".behavior_pipeline_envs.json"

    # 1. Unmapped state
    unmapped_status = get_wsl2_dali_status(registry_path=registry_file)
    assert unmapped_status["ok"] is False
    assert unmapped_status["state"] == "unmapped"

    # Create mock Conda lightning-pose layout with site-packages/lightning_pose/data/dali.py
    lp_env = tmp_path / "envs" / "bp_lightning-pose-eks"
    lp_py = lp_env / "bin" / "python"
    lp_py.parent.mkdir(parents=True)
    lp_py.write_text("#!/bin/sh\n", encoding="utf-8")
    dali_py = lp_env / "lib" / "python3.10" / "site-packages" / "lightning_pose" / "data" / "dali.py"
    dali_py.parent.mkdir(parents=True)

    header = "from nvidia.dali import fn, types\n\ndef build_pipe():\n    if True:\n"
    footer = "\n    return video\n"
    dali_py.write_text(header + ORIGINAL_DALI_BLOCK + footer, encoding="utf-8")

    map_environment("lightning-pose", str(lp_py), registry_path=registry_file)

    # 2. Original unpatched state
    st_orig = get_wsl2_dali_status(registry_path=registry_file)
    assert st_orig["ok"] is True
    assert st_orig["patched"] is False
    assert st_orig["state"] == "original"

    # 3. Apply WSL2 patch: original -> patched
    applied = set_wsl2_dali_patch(True, registry_path=registry_file)
    assert applied["ok"] is True
    assert applied["patched"] is True
    assert applied["state"] == "patched"
    assert applied["changed"] is True
    assert "fn.experimental.readers.video" in dali_py.read_text(encoding="utf-8")

    # 4. Idempotent re-apply: patched -> patched (changed=False)
    reapplied = set_wsl2_dali_patch(True, registry_path=registry_file)
    assert reapplied["ok"] is True
    assert reapplied["patched"] is True
    assert reapplied["changed"] is False

    # 5. Revert for native Linux / HPC: patched -> original
    reverted = set_wsl2_dali_patch(False, registry_path=registry_file)
    assert reverted["ok"] is True
    assert reverted["patched"] is False
    assert reverted["state"] == "original"
    assert reverted["changed"] is True
    assert dali_py.read_text(encoding="utf-8") == header + ORIGINAL_DALI_BLOCK + footer

    # 6. Upgrade legacy wrong patch -> correct experimental reader patch
    dali_py.write_text(header + WRONG_DALI_PATCH_BLOCK + footer, encoding="utf-8")
    st_wrong = get_wsl2_dali_status(registry_path=registry_file)
    assert st_wrong["state"] == "wrong_patch"
    assert st_wrong["patched"] is False

    upgraded = set_wsl2_dali_patch(True, registry_path=registry_file)
    assert upgraded["ok"] is True
    assert upgraded["previous_state"] == "wrong_patch"
    assert upgraded["state"] == "patched"
    assert upgraded["changed"] is True
    assert CORRECT_DALI_PATCH_BLOCK in dali_py.read_text(encoding="utf-8")

    # 7. Unknown file contents refused safely without modifying file
    unknown_content = "# custom modified dali file\n"
    dali_py.write_text(unknown_content, encoding="utf-8")
    refused = set_wsl2_dali_patch(True, registry_path=registry_file)
    assert refused["ok"] is False
    assert refused["state"] == "unknown"
    assert dali_py.read_text(encoding="utf-8") == unknown_content


def test_zero_emojis_and_pure_ascii_in_compute_subsystem() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    targets = list((repo_root / "src" / "behavior_pipeline" / "compute").glob("*.py")) + [
        repo_root / "tests" / "test_compute_profiles_and_slurm.py",
        repo_root / "tests" / "test_compute_sync_and_env.py",
    ]
    assert len(targets) == 7
    for file_path in targets:
        content = file_path.read_text(encoding="utf-8")
        non_ascii = [ch for ch in content if ord(ch) > 127]
        assert not non_ascii, f"Non-ASCII characters found in {file_path}: {non_ascii[:10]}"


def test_stage_remote_workspace_uses_active_config_and_external_project_roots(tmp_path, monkeypatch):
    from behavior_pipeline.compute import ssh_sync

    analysis = tmp_path / "run"
    trial = analysis / "day" / "trial"
    projects, calibration, models = [tmp_path / name for name in ("projects", "calibration", "weights")]
    for path in (trial, projects, calibration, models / "study_sv"):
        path.mkdir(parents=True)
    (calibration / "config.toml").write_text("[pipeline]\n", encoding="utf-8")
    paths = dict(analysis_root=analysis, projects_root=projects, calibration_root=calibration, model_dir=models)
    cfg = {"paths": {"analysis_roots": {"run": str(analysis)}, "active_analysis_root": "run"}}
    profile = ssh_sync.new_remote_workspace(_remote_profile())
    staged = {}
    transfers = []

    def fake_ssh(profile, command, *, stdin_text=None):
        staged.update(yaml.safe_load(stdin_text))
        return {"ok": True, "stderr": ""}

    def fake_trials(profile, local, trials, **kwargs):
        assert local == analysis and trials == [trial] and not kwargs["include_metadata"]
        return {"ok": True, "errors": []}

    def fake_rsync(command, **kwargs):
        transfers.append(command)
        return {"ok": True, "stderr": ""}

    monkeypatch.setattr(ssh_sync, "ssh_exec", fake_ssh)
    monkeypatch.setattr(ssh_sync, "sync_trials_to_remote", fake_trials)
    monkeypatch.setattr(ssh_sync, "_run_rsync_command", fake_rsync)
    ssh_sync.stage_remote_workspace(profile, paths, cfg, [trial], ["train", "triangulate"], "study_sv")

    assert staged["paths"]["analysis_root"] == profile.remote_data_root
    assert staged["paths"]["selected_trials"] == ["day/trial"]
    assert "analysis_roots" not in staged["paths"]
    assert [cmd[-1].split(profile.remote_data_root)[-1] for cmd in transfers] == [
        "/projects/", "/calibration/", "/models/study_sv/",
    ]
    assert all("--copy-links" in cmd for cmd in transfers)
    assert ssh_sync.new_remote_workspace(_remote_profile()).remote_data_root != profile.remote_data_root

    transfers.clear()
    result = ssh_sync.pull_workspace_results(profile, paths, "study_sv", ["train", "triangulate"])
    assert result["ok"]
    assert any("study_sv/" in cmd[-2] for cmd in transfers)
    assert all("pipeline_state.json" not in " ".join(cmd) for cmd in transfers)


def test_cleanup_requires_finite_points_and_an_unchanged_audit(tmp_path, monkeypatch):
    from behavior_pipeline.compute import ssh_sync
    from tests.pose_fixtures import record_pose3d

    def add_trial(name, csv_text, *, with_provenance=False):
        trial = tmp_path / name
        pose = trial / "pose-3d" / "study_sv"
        pose.mkdir(parents=True)
        (pose / "data.csv").write_text(csv_text, encoding="utf-8")
        (trial / "SideCam.mp4").write_bytes(b"sample")
        if with_provenance:
            record_pose3d(pose / "data.csv", trial / "SideCam.mp4", tag="study_sv")
        return trial / "SideCam.mp4"

    audited = add_trial("audited", "nose_x,nose_y,nose_z\n1,2,3\n2,3,4\n", with_provenance=True)
    no_provenance = add_trial("no_provenance", "nose_x,nose_y,nose_z\n1,2,3\n2,3,4\n", with_provenance=False)
    invalid = add_trial("invalid", "nose_x,nose_y,nose_z\n1,,3\n", with_provenance=False)

    def local_remote_script(profile, command, *, stdin_text):
        args = shlex.split(command)[3:]
        proc = subprocess.run([sys.executable, "-B", "-", str(tmp_path), *args],
                              input=stdin_text, text=True, capture_output=True, check=False)
        return {"ok": proc.returncode == 0, "stdout": proc.stdout, "stderr": proc.stderr}

    monkeypatch.setattr(ssh_sync, "ssh_exec", local_remote_script)
    profile = _remote_profile()
    preview = ssh_sync.cleanup_remote_tracked_videos(profile, "study_sv")
    assert preview["files"] == [str(audited)]
    new_trial = add_trial("new", "x,y,z\n1,2,3\n2,3,4\n", with_provenance=True)
    audited.write_bytes(b"modified")
    failed = ssh_sync.cleanup_remote_tracked_videos(
        profile, "study_sv", confirm_delete=True, approved_files=preview["file_details"],
        expected_outputs=preview["outputs"],
    )
    assert not failed["ok"]
    assert audited.exists() and new_trial.exists() and no_provenance.exists()
    refreshed = ssh_sync.cleanup_remote_tracked_videos(profile, "study_sv", trial_rel_paths=["audited"])
    verified = ssh_sync.cleanup_remote_tracked_videos(
        profile, "study_sv", confirm_delete=True, trial_rel_paths=["audited"],
        approved_files=refreshed["file_details"], expected_outputs=refreshed["outputs"],
    )
    assert '"event": "approved"' in Path(verified["log_file"]).read_text(encoding="utf-8")
    assert verified["ok"]
    assert not audited.exists() and new_trial.exists() and no_provenance.exists() and invalid.exists()


def test_cleanup_stops_on_denied_unlink_and_audits_each_outcome(tmp_path, monkeypatch):
    from behavior_pipeline.compute.ssh_sync import _cleanup_audit
    from tests.pose_fixtures import record_pose3d

    trial = tmp_path / "trial"
    pose3d = trial / "pose-3d" / "study_sv"
    pose3d.mkdir(parents=True)
    (pose3d / "result.csv").write_text("x,y,z\n1,2,3\n2,3,4\n", encoding="utf-8")
    videos = [trial / f"{camera}.mp4" for camera in ("A", "B", "C")]
    for video in videos:
        video.write_bytes(b"video")
    record_pose3d(pose3d / "result.csv", videos[0], tag="study_sv")
    preview = _cleanup_audit(tmp_path, "study_sv", None, None, {}, False)
    approved = {row["path"]: {key: value for key, value in row.items() if key != "deleted"}
                for row in preview["file_details"]}
    unlink = Path.unlink

    def deny_second(self, *args, **kwargs):
        if self == videos[1]:
            raise PermissionError("test denial")
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", deny_second)
    result = _cleanup_audit(tmp_path, "study_sv", None, approved, preview["outputs"], True)
    assert not result["ok"] and result["freed_bytes"] == 5
    assert [video.exists() for video in videos] == [False, True, True]
    events = [json.loads(line)["event"] for line in Path(result["log_file"]).read_text().splitlines()]
    assert events == ["approved", "attempt", "deleted", "attempt", "failed"]


def test_wsl_transport_keeps_posix_scripts_as_utf8_bytes(monkeypatch):
    from behavior_pipeline.compute import ssh_sync

    def fake_run(command, **kwargs):
        if os.name == "nt":
            assert command[:3] == ["wsl.exe", "--exec", "ssh"]
        assert kwargs["input"] == b"#!/usr/bin/env bash\necho ready\n"
        return subprocess.CompletedProcess(command, 0, stdout=b"ready\n", stderr=b"")

    monkeypatch.setattr(ssh_sync.subprocess, "run", fake_run)
    assert ssh_sync.ssh_exec(
        _remote_profile(), "bash -s", stdin_text="#!/usr/bin/env bash\necho ready\n",
    )["stdout"] == "ready\n"
