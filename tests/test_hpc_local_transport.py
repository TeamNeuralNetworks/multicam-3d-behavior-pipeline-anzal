import os
import subprocess

import pytest
import yaml

from behavior_pipeline.compute import backlog_runner, ssh_sync
from behavior_pipeline.compute.profiles import ComputeProfile


@pytest.mark.parametrize("exit_code", [0, 7])
def test_staged_batch_round_trip_with_real_shell_and_rsync(tmp_path, monkeypatch, exit_code):
    """Run the generated commands using local files and a simulated SSH server and queue."""
    transport = ssh_sync._posix_tool
    try:
        for binary in ("bash", "rsync"):
            subprocess.run(transport([binary, "--version"]), capture_output=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"Requires Bash and rsync on Linux or the default WSL distribution: {exc}")

    tools = tmp_path / "bin"
    tools.mkdir()
    posix_tools = ssh_sync._format_local_rsync_path(tools.resolve())
    posix_root = ssh_sync._format_local_rsync_path(tmp_path.resolve())

    def install_command(name, body):
        executable = tools / name
        executable.write_bytes(("#!/usr/bin/env bash\nset -euo pipefail\n" + body).encode("utf-8"))
        if os.name != "nt":
            executable.chmod(0o755)

    install_command("ssh", """
while [[ "$1" == -* ]]; do
    case "$1" in
        -p|-o|-i|-S|-l) shift 2 ;;
        --) shift; break ;;
        *) shift ;;
    esac
done
[[ "$1" == local.test ]]
shift
if [[ "$1" == rsync ]]; then
    exec "$@"
fi
exec bash -c "$1"
""")
    install_command("qsub", """
bash "$1" || true
printf 'Your job 42 ("bp_test") has been submitted\n'
""")
    install_command("behavior-pipeline", """
[[ "$1" == step && "$2" == predict && "$3" == --config && "$5" == --force ]]
root=$(dirname "$4")
[[ -f "$root/day/trial with spaces/SideCam.mp4" ]]
[[ -f "$root/models/study_sv/model.ckpt" ]]
[[ ! -e "$root/day/other trial" ]]
output="$root/day/trial with spaces/predictions/study_sv"
mkdir -p "$output"
printf 'frame,x,y,z\n0,1,2,3\n' > "$output/SideCam.csv"
""" + f"exit {exit_code}\n")
    monkeypatch.setattr(ssh_sync, "_posix_tool", lambda command: transport([
        "env", f"PATH={posix_tools}:/usr/local/bin:/usr/bin:/bin", *command,
    ]))

    dataset = tmp_path / "dataset"
    trial = dataset / "day" / "trial with spaces"
    other = dataset / "day" / "other trial"
    weights = tmp_path / "weights" / "study_sv"
    for folder in (trial, other, weights):
        folder.mkdir(parents=True)
    for folder in (trial, other):
        (folder / "SideCam.mp4").write_bytes(b"synthetic video")
    (weights / "model.ckpt").write_bytes(b"synthetic checkpoint")
    local_state = dataset / "pipeline_state.json"
    local_state.write_text('{"local": true}\n', encoding="utf-8")
    paths = {
        "analysis_root": dataset, "projects_root": tmp_path / "projects",
        "calibration_root": tmp_path / "calibration", "model_dir": weights.parent,
    }
    original_config = {"paths": {"analysis_root": str(dataset)}}
    profile = ComputeProfile(
        id="local-test", name="Local test queue", kind="hpc", scheduler="sge",
        host="local.test", remote_data_root=f"{posix_root}/cluster data", use_control_master=False,
    )
    (tmp_path / "cluster data").mkdir()
    workspace = ssh_sync.new_remote_workspace(profile)
    ssh_sync.stage_remote_workspace(workspace, paths, original_config, [trial], ["predict"], "study_sv")

    remote_root = tmp_path / "cluster data" / ".bp_runs" / workspace.remote_data_root.rsplit("/", 1)[-1]
    saved_config = yaml.safe_load((remote_root / "config.yml").read_text(encoding="utf-8"))
    assert saved_config["paths"]["selected_trials"] == ["day/trial with spaces"]
    assert not (remote_root / "pipeline_state.json").exists()
    session = backlog_runner.submit_remote_job(
        workspace, ["predict"], f"{workspace.remote_data_root}/config.yml", extra_cli_args=["--force"],
    )
    assert session["ok"], session["stderr"]
    status = backlog_runner.poll_remote_job(
        workspace, session["job_id"], mode=session["mode"], remote_exit_path=session["remote_exit_path"],
    )
    assert status["exit_code"] == str(exit_code)
    if exit_code:
        assert status["state"] == "FAILED"
        return
    assert status["state"] == "COMPLETED"
    pulled = ssh_sync.pull_workspace_results(workspace, paths, "study_sv", ["predict"])
    assert pulled["ok"], pulled["errors"]
    assert (trial / "predictions" / "study_sv" / "SideCam.csv").is_file()
    assert not (other / "predictions").exists()
    assert local_state.read_text(encoding="utf-8") == '{"local": true}\n'
