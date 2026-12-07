"""Regression coverage for remaining workflow durability and scope issues."""
import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from behavior_pipeline.compute import backlog_runner, ssh_sync
from behavior_pipeline.core.config import init_dynamic_steps
from behavior_pipeline.core.provenance import freshness, input_identity, record_workspace_locations
from behavior_pipeline.core.state import load_state, reconcile_hpc_state, record_steps
from behavior_pipeline.pipeline import batch_convert, orchestrator, preflight
from behavior_pipeline.pipeline.steps import anipose
from behavior_pipeline.utils import file_io
from behavior_pipeline.utils.file_io import atomic_destination, publish_files
from behavior_pipeline.utils.path_utils import get_configured_trial_dirs


def _trial(root, name):
    trial = root / name
    trial.mkdir(parents=True)
    (trial / "SideCam.mp4").write_bytes(b"video")
    return trial


def test_modern_trial_scope_overrides_legacy_and_done_state_tracks_scope(tmp_path, monkeypatch):
    first = _trial(tmp_path, "first")
    second = _trial(tmp_path, "second")
    config = {"annotation": {"labeling_trials": ["first"]},
              "paths": {"selected_trials": ["second"], "model_tag": "test"}}
    assert get_configured_trial_dirs(tmp_path, config) == [second]
    state = record_steps(tmp_path, scopes={"triangulate:test": ["first"]}, **{"triangulate:test": "done"})
    calls = []
    monkeypatch.setattr(orchestrator, "_dispatch", lambda *args, **kwargs: calls.append(args[0]) or True)
    paths = {key: tmp_path for key in ("analysis_root", "projects_root", "calibration_root")}
    assert orchestrator.run_step("triangulate", config, paths, state, tmp_path)
    assert orchestrator.run_step("triangulate", config, paths, state, tmp_path)
    assert calls == ["triangulate", "triangulate"]
    assert state["steps"]["triangulate:test"]["trial_scope"] == [second.name]


def test_prefixed_video_names_and_denied_preflight_marker(tmp_path, monkeypatch):
    (tmp_path / "capture_SideCam.mp4").touch()
    cfg = {"cameras": ["SideCam"], "reference_camera": "SideCam", "sync": {"mode": "video_only"}}
    import numpy as np

    monkeypatch.setattr(batch_convert, "probe_frames_fast", lambda video: 5)
    monkeypatch.setattr(batch_convert, "probe_video_timeline", lambda video: (np.arange(5) / 30, 30.0))
    preflight.verify_trial_sync(tmp_path, cfg)
    assert (tmp_path / ".preflight_ok").is_file()
    (tmp_path / ".preflight_failed").write_text("Previous failure")
    replace = file_io.replace_preserving_access

    def deny(self, target):
        if Path(target).name == ".preflight_ok":
            raise PermissionError("test marker denial")
        return replace(self, target)

    monkeypatch.setattr(file_io, "replace_preserving_access", deny)
    with pytest.raises(OSError, match="Could not record preflight"):
        preflight.verify_trial_sync(tmp_path, cfg)
    assert (tmp_path / ".preflight_failed").read_text() == "Previous failure"


def test_unwritable_ledger_keeps_conversion_results(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    trial = _trial(raw, "trial")
    source = trial / "SideCam.avi"
    (trial / "SideCam.mp4").rename(source)
    output = tmp_path / "analysis"
    monkeypatch.setattr(batch_convert, "_check_fftools", lambda: None)
    monkeypatch.setattr(batch_convert, "count_frames", lambda *args: 5)
    monkeypatch.setattr(batch_convert, "probe_frames_fast", lambda *args: 5)

    def convert(_source, target, *args, **kwargs):
        target.write_bytes(b"encode")

    def denied(self):
        raise PermissionError("test ledger denial")

    monkeypatch.setattr(batch_convert, "convert_avi_to_mp4", convert)
    monkeypatch.setattr(batch_convert.LedgerWriter, "start", denied)
    _, stats = batch_convert.run_batch_ingestion(raw, output, max_workers=1)
    assert stats["completed"] == 1
    assert "test ledger denial" in stats["audit_errors"][0]
    assert (output / "trial" / "SideCam.mp4").read_bytes() == b"encode"
    assert not (output / "outputs" / "hardware_analysis" / ".ingest_complete").exists()


def test_locked_config_reports_saved_run_and_failed_activation(tmp_path, monkeypatch, capsys):
    from behavior_pipeline import cli

    raw = tmp_path / "raw"
    raw.mkdir()
    output = tmp_path / "analysis"
    config = tmp_path / "config.yml"
    config.write_text("paths: {}\n")
    monkeypatch.setenv("BEHAVIOR_JOB_EVENTS", "1")
    monkeypatch.setattr(cli, "setup_logging", lambda: None)
    monkeypatch.setattr(orchestrator, "run_step", lambda *args, **kwargs: True)

    def convert(**kwargs):
        _trial(kwargs["analysis_root"], "trial")
        return [], {"total": 1, "completed": 1, "trial_paths": ["trial"]}

    def denied(*args, **kwargs):
        raise PermissionError("test config lock")

    monkeypatch.setattr(batch_convert, "run_batch_ingestion", convert)
    monkeypatch.setattr(cli, "edit_config", denied)
    monkeypatch.setattr(sys, "argv", ["behavior-pipeline", "ingest", "--output", str(output),
                                     "--dropzone", str(raw), "--config", str(config)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    encoded = capsys.readouterr().out.split("[INGEST_RESULT] ")[-1]
    result = json.loads(encoded)
    assert (result["conversion"], result["audit"], result["verification"], result["activation"]) == (
        "saved", "saved", "verified", "failed",
    )
    assert (Path(result["output_dir"]) / "trial" / "SideCam.mp4").exists()
    assert config.read_text() == "paths: {}\n"


def _cleanup_fixture(root):
    from tests.pose_fixtures import record_pose3d

    trial = _trial(root, "trial")
    sibling = trial / "TopCam.mp4"
    sibling.write_bytes(b"second")
    output = trial / "pose-3d" / "test"
    output.mkdir(parents=True)
    (output / "track.csv").write_text("x,y,z\n1,2,3\n2,3,4\n")
    record_pose3d(output / "track.csv", trial / "SideCam.mp4", tag="test")
    preview = ssh_sync._cleanup_audit(root, "test", None, None, {}, False)
    approved = {entry["path"]: {k: v for k, v in entry.items() if k != "deleted"}
                for entry in preview["file_details"]}
    assert len(approved) == 2
    return approved, preview["outputs"], trial / "SideCam.mp4", sibling


def test_cleanup_stops_if_journal_cannot_be_opened(tmp_path, monkeypatch):
    approved, outputs, first, second = _cleanup_fixture(tmp_path)
    original = Path.open

    def open_path(self, *args, **kwargs):
        if self.suffix == ".log":
            raise PermissionError("test journal denial")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)
    result = ssh_sync._cleanup_audit(tmp_path, "test", None, approved, outputs, True, "ab" * 8)
    assert not result["ok"] and result["freed_bytes"] == 0
    assert first.is_file() and second.is_file()


def test_cleanup_resumes_same_approval_from_journal(tmp_path, monkeypatch):
    approved, outputs, first, second = _cleanup_fixture(tmp_path)
    unlink = Path.unlink

    def deny_second(self, *args, **kwargs):
        if self == second:
            raise PermissionError("test denied unlink")
        return unlink(self, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "unlink", deny_second)
        result = ssh_sync._cleanup_audit(tmp_path, "test", None, approved, outputs, True, "bc" * 8)
    assert not result["ok"] and not first.exists() and second.exists()
    resumed = ssh_sync._cleanup_audit(tmp_path, "test", None, approved, outputs, True, "bc" * 8)
    assert resumed["ok"] and resumed["log_file"] == result["log_file"]
    assert resumed["freed_bytes"] == len(b"videosecond")
    assert not second.exists()


def test_enospc_keeps_existing_csv_and_provenance(tmp_path, monkeypatch):
    live = tmp_path / "live"
    live.mkdir()
    source = tmp_path / "new.csv"
    sidecar = tmp_path / "new.metadata.json"
    old = live / "track.csv"
    old_sidecar = live / "track.metadata.json"
    source.write_bytes(b"new")
    sidecar.write_bytes(b"new metadata")
    old.write_bytes(b"old")
    old_sidecar.write_bytes(b"old metadata")
    replace = file_io.replace_preserving_access

    def disk_full(self, target):
        if target == old:
            raise OSError(errno.ENOSPC, "test disk full")
        return replace(self, target)

    monkeypatch.setattr(file_io, "replace_preserving_access", disk_full)
    with pytest.raises(OSError, match="disk full"):
        publish_files({sidecar: old_sidecar, source: old}, live)
    assert old.read_bytes() == b"old"
    assert old_sidecar.read_bytes() == b"old metadata"


@pytest.mark.skipif(not hasattr(os, "getxattr") or not shutil.which("setfacl"),
                    reason="requires POSIX access ACLs and setfacl")
def test_atomic_replace_keeps_named_collaborator_acl(tmp_path):
    target = tmp_path / "pipeline_state.json"
    target.write_bytes(b"previous")
    collaborator = 65534 if os.getuid() != 65534 else 1
    subprocess.run(["setfacl", "-m", f"u:{collaborator}:rw", str(target)], check=True)
    expected = os.getxattr(target, "system.posix_acl_access")

    with atomic_destination(target) as staged:
        staged.write_bytes(b"next")
    assert target.read_bytes() == b"next"
    assert os.getxattr(target, "system.posix_acl_access") == expected

    with file_io.locked_path(target):
        assert os.getxattr(tmp_path / "pipeline_state.json.lock", "system.posix_acl_access") == expected


@pytest.mark.skipif(os.name != "nt", reason="requires Windows file sharing semantics")
def test_atomic_replace_keeps_previous_file_when_windows_denies_replacement(tmp_path):
    target = tmp_path / "pipeline_state.json"
    target.write_bytes(b"previous")
    with target.open("rb") as held:
        with pytest.raises(OSError):
            with atomic_destination(target) as staged:
                staged.write_bytes(b"blocked")
        assert held.read() == b"previous"
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.skipif(os.name != "nt", reason="requires Windows access ACLs")
@pytest.mark.parametrize("protected", [False, True])
def test_atomic_replace_preserves_explicit_windows_acl(tmp_path, protected):
    win32security = pytest.importorskip("win32security")
    import ntsecuritycon
    import win32api
    import win32con

    target = tmp_path / "pipeline_state.json"
    target.write_bytes(b"previous")
    access = win32security.DACL_SECURITY_INFORMATION
    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)
    sid, _ = win32security.GetTokenInformation(token, win32security.TokenUser)
    security = win32security.GetFileSecurity(str(target), access)
    acl = security.GetSecurityDescriptorDacl()
    acl.AddAccessAllowedAceEx(win32security.ACL_REVISION, 0, ntsecuritycon.FILE_GENERIC_READ, sid)
    flags = access | win32security.PROTECTED_DACL_SECURITY_INFORMATION if protected else access
    win32security.SetNamedSecurityInfo(str(target), win32security.SE_FILE_OBJECT, flags,
                                      None, None, acl, None)

    def dacl_as_sddl():
        security = win32security.GetFileSecurity(str(target), access)
        return win32security.ConvertSecurityDescriptorToStringSecurityDescriptor(security, 1, access)

    expected = dacl_as_sddl()
    with atomic_destination(target) as staged:
        staged.write_bytes(b"next")
    assert target.read_bytes() == b"next"
    assert dacl_as_sddl() == expected


def test_failed_calibration_reimport_keeps_previous_video_set(tmp_path, monkeypatch):
    src = tmp_path / "source"
    src.mkdir()
    dest = tmp_path / "calibration"
    videos = dest / "calibration"
    videos.mkdir(parents=True)
    for name in ("Left", "Right"):
        (src / f"{name}.avi").write_bytes(b"source")
        (videos / f"{name}.mp4").write_bytes(b"previous")
    board = dest / "config.toml"
    board.write_text("nesting = 0\n")

    def ffmpeg(args, **kwargs):
        target = Path(args[-1])
        if target.name == "Right.mp4":
            return subprocess.CompletedProcess(args, 1, "", "test encoder failure")
        target.write_bytes(b"new")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(anipose.subprocess, "run", ffmpeg)
    with pytest.raises(RuntimeError, match="test encoder failure"):
        anipose.run_ingest_calibration(src, tmp_path, ["Left", "Right"], force=True)
    assert all(video.read_bytes() == b"previous" for video in videos.glob("*.mp4"))
    assert board.read_text() == "nesting = 0\n"


def test_portable_freshness_detects_new_checkpoint_and_calibration_path(tmp_path):
    trial = tmp_path / "trial"
    trial.mkdir()
    model = tmp_path / "models" / "tb_logs" / "pose"
    chosen = model / "version_0" / "checkpoints" / "best.ckpt"
    chosen.parent.mkdir(parents=True)
    chosen.write_bytes(b"checkpoint")
    artifact = trial / "track.csv"
    artifact.write_text("x,y,z\n1,2,3\n")
    calibration = tmp_path / "calibration"
    paths = {"analysis_root": tmp_path, "projects_root": tmp_path / "projects",
             "model_dir": tmp_path / "models", "calibration_root": calibration}
    remote = "/scratch/test/.bp_runs/batch"
    record_workspace_locations(paths, remote)
    from behavior_pipeline.core.provenance import load_workspace_locations
    locations = load_workspace_locations(tmp_path)
    entry = input_identity(chosen)
    checkpoint = remote + "/models/" + chosen.relative_to(paths["model_dir"]).as_posix()
    entry.update(path=checkpoint, resolved_path=checkpoint)
    artifact.with_suffix(".metadata.json").write_text(json.dumps({
        "inputs": [entry], "workspace_inputs": {"calibration_root": remote + "/calibration"},
        "checkpoint_selection": {"checkpoint": checkpoint, "model_logs": remote + "/models/tb_logs/pose"},
    }))
    assert freshness(artifact, {}, locations=locations, workspace_paths=paths) == "current"
    assert freshness(artifact, {}, locations=locations,
                     workspace_paths={**paths, "calibration_root": tmp_path / "other"}) == "stale"
    newer = model / "version_1" / "checkpoints" / "best.ckpt"
    newer.parent.mkdir(parents=True)
    newer.write_bytes(b"newer checkpoint")
    assert freshness(artifact, {}, locations=locations, workspace_paths=paths) == "stale"


def test_reconcile_fills_only_pending_local_remote_steps(tmp_path):
    init_dynamic_steps()
    record_steps(tmp_path, predict="failed", preflight="done")
    (tmp_path / "pipeline_state.hpc.json").write_text(json.dumps({"version": 1, "steps": {
        "predict": {"status": "done"}, "eks": {"status": "done"}, "ingest": {"status": "done"},
    }}))
    assert reconcile_hpc_state(tmp_path) == ["eks"]
    state = load_state(tmp_path)["steps"]
    assert state["predict"]["status"] == "failed"
    assert state["preflight"]["status"] == "done"
    assert state["ingest"]["status"] == "pending"


def test_backlog_terminal_failure_releases_checkpoint_for_next_start(tmp_path, monkeypatch):
    from behavior_pipeline.compute.profiles import ComputeProfile

    _trial(tmp_path, "trial")
    profile = ComputeProfile(id="check", name="Check", kind="hpc", scheduler="slurm",
                             host="compute.example", remote_data_root="/scratch/lab/dataset")
    paths = {key: tmp_path for key in ("analysis_root", "calibration_root", "model_dir", "projects_root")}
    submissions = []

    def submit(profile, **kwargs):
        submissions.append((profile.remote_data_root, kwargs["submission_key"]))
        return {"ok": True, "job_id": str(len(submissions)), "mode": "slurm"}

    monkeypatch.setattr(backlog_runner, "ssh_exec", lambda *args, **kwargs: {
        "ok": True, "stdout": "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
                             "/dev/test 10000000 0 10000000 0% /scratch\n", "stderr": "",
    })
    monkeypatch.setattr(backlog_runner, "submit_remote_job", submit)
    monkeypatch.setattr(backlog_runner, "stage_remote_workspace", lambda *args, **kwargs: None)
    monkeypatch.setattr(backlog_runner, "poll_remote_job", lambda *args, **kwargs: {"state": "FAILED"})
    for job_id in (1, 2):
        result = backlog_runner.BacklogCoordinator(profile, tmp_path, workspace_paths=paths).run()
        assert f"Remote job {job_id} terminated" in result["error"]
    assert len(set(submissions)) == 2


def test_quota_reporting_distinguishes_filesystem_and_account_limits():
    report = ("Filesystem 1024-blocks Used Available Capacity Mounted on\n"
              "/dev/test 500000 0 500000 0% /scratch\n__BP_QUOTA__\n")
    assert backlog_runner._space_limits(report) == (500000 * 1024, None)
    assert backlog_runner._space_limits(report + "/dev/test 180 200 400 0\n") == (500000 * 1024, 20 * 1024)
    assert backlog_runner._space_limits(report + "/scratch 205* 200 400 0\n") == (500000 * 1024, 0)


def test_august_style_trial_selection_keeps_legacy_paths_and_empty_lists(tmp_path):
    trial = _trial(tmp_path, "2026-08-25/animal/09-00-00")
    second = _trial(tmp_path, "2026-08-25/animal/10-00-00")
    cfg = {"annotation": {"labeling_date": "2026-08-25", "labeling_experiment": "animal",
                          "labeling_trial": "09-00-00"}}
    assert get_configured_trial_dirs(tmp_path, cfg) == [trial]
    assert get_configured_trial_dirs(trial.parent, cfg) == [trial]
    assert get_configured_trial_dirs(tmp_path, {"paths": {"selected_trials": []}}) == [trial, second]
    assert get_configured_trial_dirs(tmp_path, {"paths": {"trial_scope": []}}) == []


@pytest.mark.parametrize(("scheduler", "search", "job_id"), [
    ("pbs", "qselect", "123.cluster"),
    ("sge", "qstat -xml", "124"),
    ("custom", "job-lookup", "125"),
])
def test_ambiguous_submission_reconciles_scheduler_without_resubmitting(monkeypatch, scheduler, search, job_id):
    from behavior_pipeline.compute.profiles import ComputeProfile

    profile = ComputeProfile(
        id="check", name="Check", kind="hpc", scheduler=scheduler, host="compute.example",
        remote_data_root="/scratch/lab/dataset",
        custom_submit_cmd="submit {script}", custom_find_job_cmd="job-lookup {job_name}",
    )
    commands = []

    def remote(_profile, command, **kwargs):
        commands.append(command)
        if kwargs.get("stdin_text"):
            return {"ok": True, "stdout": "", "stderr": ""}
        if ".submitting" in command:
            return {"ok": False, "stdout": "", "stderr": "Submission outcome is pending reconciliation."}
        assert search in command
        return {"ok": True, "stdout": job_id + "\n", "stderr": ""}

    monkeypatch.setattr(backlog_runner, "ssh_exec", remote)
    result = backlog_runner.submit_remote_job(
        profile, ["triangulate"], "/scratch/lab/dataset/config.yml",
        job_name="batch-a", submission_key="abc123abc123",
    )
    assert result["job_id"] == job_id
    assert sum(".submitting" in command for command in commands) == 1
