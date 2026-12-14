"""
Integration and contract tests for `behavior_pipeline.web` and `behavior-pipeline ui`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from behavior_pipeline.pipeline import format_utils, lp_builder
from behavior_pipeline.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]

# Match Unicode pictographic / symbol emoji ranges while allowing standard ASCII and box-drawing chars
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U00002600-\U000026FF"
    "]"
)


def _write_synthetic_mp4(path: Path, width: int = 320, height: int = 160, frames: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (width, height))
    assert writer.isOpened(), f"OpenCV VideoWriter failed to open {path}"
    try:
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            # Distinct intensity pattern across left/right halves and across time for KMeans diversity
            img[:, : width // 2] = [40 + (idx * 10) % 180, 80, 120]
            img[:, width // 2 :] = [180, 90, (idx * 14) % 200]
            cx = int((idx + 1) * width / (frames + 2))
            cy = int(height // 2 + ((idx % 5) - 2) * 10)
            cv2.circle(img, (cx, cy), 12, (255, 255, 255), -1)
            writer.write(img)
    finally:
        writer.release()


@pytest.fixture()
def web_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "state" / "web_test.db"
    profiles_file = tmp_path / "state" / "compute_profiles.json"
    registry_file = tmp_path / "state" / "envs.json"
    monkeypatch.setenv("BEHAVIOR_WEB_DB", str(db_file))
    monkeypatch.setenv("BEHAVIOR_COMPUTE_PROFILES", str(profiles_file))
    monkeypatch.setenv("BEHAVIOR_ENV_REGISTRY", str(registry_file))

    workspace = tmp_path / "workspace"
    trial_1 = workspace / "2026-04-01" / "exp_A" / "trial_01"
    trial_2 = workspace / "2026-04-01" / "exp_B" / "trial_02"
    for tdir in (trial_1, trial_2):
        _write_synthetic_mp4(tdir / "SideCam.mp4", width=320, height=160, frames=14)
        _write_synthetic_mp4(tdir / "FaceCam.mp4", width=160, height=160, frames=14)
        (tdir / "SideCam-relative times.txt").write_text("0\t0.0\t0.0\n1\t0.033\t0.033\n", encoding="utf-8")
        (tdir / "FaceCam-relative times.txt").write_text("0\t0.0\t0.0\n1\t0.033\t0.033\n", encoding="utf-8")

    cfg_path = workspace / "config.yml"
    cfg_data = {
        "paths": {
            "analysis_root": str(workspace),
            "raw_root": str(workspace),
            "projects_root": str(workspace / "projects"),
            "calibration_root": str(workspace / "calibration"),
            "active_model_tag": "default",
        },
        "cameras": ["SideCam", "MirrorSideCam", "FaceCam"],
        "reference_camera": "SideCam",
        "bodyparts": ["head_bar", "left_paw", "right_paw"],
        "skeleton": [["head_bar", "left_paw"], ["head_bar", "right_paw"]],
        "annotation": {"num_frames": 8, "scorer": "lab_user"},
        "lightning_pose": {
            "backbone": "resnet50_animal_ap10k",
            "max_epochs": 50,
            "image_height": 128,
            "image_width": 128,
            "multiview": True,
        },
        "preprocess": {
            "direct_crop": [0, 0, 160, 160],
            "mirror_crop": [160, 0, 320, 160],
            "mirror_flip": True,
        },
    }
    cfg_path.write_text(yaml.dump(cfg_data, sort_keys=False), encoding="utf-8")

    app = create_app(default_config=cfg_path, db_path=db_file)
    with TestClient(app) as client:
        yield {
            "client": client,
            "workspace": workspace,
            "cfg_path": cfg_path,
            "db_file": db_file,
            "trial_1": trial_1,
            "trial_2": trial_2,
            "registry_file": registry_file,
            "tmp_path": tmp_path,
        }


def test_cli_ui_help_and_pyproject_metadata():
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for dep in ("fastapi", "uvicorn", "python-multipart", "httpx"):
        assert dep in pyproject_text
    assert "web/static" in pyproject_text

    env = os.environ.copy()
    src_dir = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(
        [sys.executable, "-m", "behavior_pipeline.cli", "ui", "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--host", "--port", "--config", "--open-browser"):
        assert flag in proc.stdout

    jobs_source = (REPO_ROOT / "src" / "behavior_pipeline" / "web" / "jobs.py").read_text(encoding="utf-8")
    # Confirm jobs.py never invokes os.execve (comments mentioning os.execve are permitted)
    code_lines = [line for line in jobs_source.splitlines() if not line.lstrip().startswith("#")]
    assert not any("os.execve(" in line for line in code_lines)


def test_static_assets_and_zero_build_constraints(web_env):
    client: TestClient = web_env["client"]

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    html = index_resp.text
    for step_id in (
        "step-setup",
        "step-ingest",
        "step-label",
        "step-train",
        "step-track",
        "step-calibrate",
        "step-triangulate",
        "step-export",
    ):
        assert step_id in html
    for ui_id in (
        "pipeline-stepper",
        "stepper-progress-label",
        "stepper-progress-fill",
        "console-drawer",
        "inline-job-banner",
        "modal-system-envs",
        "modal-compute-profiles",
    ):
        assert ui_id in html
    assert "nav-rail" not in html
    assert "terminal-dock" not in html
    assert "<video" not in html.lower()

    assert 'rel="icon" type="image/svg+xml" href="/static/favicon.svg"' in html
    favicon = client.get("/static/favicon.svg")
    assert favicon.status_code == 200
    assert favicon.headers["content-type"] == "image/svg+xml"

    for asset in (
        "styles.css",
        "app.js",
        "rig_wizard.js",
        "crop_drawer.js",
        "annotator.js",
        "hpc_coordinator.js",
        "reports_envs.js",
    ):
        r = client.get(f"/static/{asset}")
        assert r.status_code == 200, f"Missing static asset {asset}"
        assert len(r.text) > 100
        assert "<video" not in r.text.lower()

    # Zero Node/npm/bundler or container artifacts
    assert not (REPO_ROOT / "package.json").exists()
    assert not (REPO_ROOT / "Dockerfile").exists()
    assert not (REPO_ROOT / "src" / "behavior_pipeline" / "web" / "package.json").exists()


def test_pipeline_run_sequence_and_step_status_summary(web_env):
    client: TestClient = web_env["client"]
    trial_1: Path = web_env["trial_1"]

    # Tampered .preflight_ok without backing TSV sidecar must report "unverified", not "ready"
    for tsv in trial_1.glob("*-relative times.txt"):
        tsv.unlink()
    (trial_1 / ".preflight_ok").write_text("ok\n", encoding="utf-8")

    status_resp = client.get("/api/pipeline/status")
    assert status_resp.status_code == 200
    sdata = status_resp.json()
    assert sdata["cameras_count"] == 3
    assert sdata["bodyparts_count"] == 3
    assert sdata["annotation_sessions_count"] == 0
    assert sdata["calibrated"] is False
    assert sdata["exported_csvs_count"] == 0
    t1_row = next(t for t in sdata["trials"] if t["name"] == "trial_01")
    assert t1_row["matrix"]["preflight"] == "unverified"

    # Writing valid 14-frame sidecars and running verify_trial_sync transitions preflight to "ready"
    from behavior_pipeline.pipeline import preflight as _preflight

    tsv_lines = "\n".join(f"{i} {i / 30.0:.6f} {100.0 + i / 30.0:.6f}" for i in range(14)) + "\n"
    for cam in ("SideCam", "FaceCam"):
        (trial_1 / f"{cam}-relative times.txt").write_text(tsv_lines, encoding="utf-8")
    _preflight.verify_trial_sync(trial_1, yaml.safe_load(web_env["cfg_path"].read_text(encoding="utf-8")))
    verified_status = client.get("/api/pipeline/status").json()
    t1_verified = next(t for t in verified_status["trials"] if t["name"] == "trial_01")
    assert t1_verified["matrix"]["preflight"] == "ready"

    # Reject empty sequence
    empty_seq = client.post(
        "/api/pipeline/run-sequence",
        json={"config_path": str(web_env["cfg_path"]), "steps": []},
    )
    assert empty_seq.status_code == 400

    # Run a fast two-step sequence (preflight -> repath-dlc) in isolated child processes
    seq_resp = client.post(
        "/api/pipeline/run-sequence",
        json={
            "config_path": str(web_env["cfg_path"]),
            "steps": ["repath-dlc"],
        },
    )
    assert seq_resp.status_code == 200
    job_id = seq_resp.json()["job"]["id"]
    assert seq_resp.json()["job"]["kind"] == "sequence:repath-dlc"

    deadline = time.monotonic() + 20.0
    final_job = None
    while time.monotonic() < deadline:
        j_resp = client.get(f"/api/jobs/{job_id}")
        assert j_resp.status_code == 200
        final_job = j_resp.json()["job"]
        if final_job["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.1)

    assert final_job is not None
    assert final_job["status"] == "completed"
    logs = client.get(f"/api/jobs/{job_id}/logs").json()["logs"]
    assert any("[sequence 1/1]" in entry["line"] for entry in logs)


def test_zero_emojis_across_web_and_tests():
    web_root = REPO_ROOT / "src" / "behavior_pipeline" / "web"
    files_to_scan = list(web_root.rglob("*")) + [Path(__file__).resolve()]
    offenders = []
    for path in files_to_scan:
        if not path.is_file() or path.suffix.lower() not in {".py", ".html", ".css", ".js"}:
            continue
        content = path.read_text(encoding="utf-8")
        match = EMOJI_PATTERN.search(content)
        if match:
            offenders.append(f"{path}: {match.group(0)!r}")
    assert not offenders, f"Prohibited emoji characters detected: {offenders}"


def test_project_open_config_crud_and_calibration_toml(web_env):
    client: TestClient = web_env["client"]
    tmp_path: Path = web_env["tmp_path"]

    browse_resp = client.get("/api/fs/browse", params={"path": str(web_env["workspace"])})
    assert browse_resp.status_code == 200
    assert browse_resp.json()["has_config_yml"] is True

    # Create a brand-new project workspace via /api/projects/open
    new_ws = tmp_path / "fresh_project"
    open_resp = client.post(
        "/api/projects/open",
        json={"config_path": str(new_ws / "config.yml"), "create_if_missing": True, "name": "FreshLab"},
    )
    assert open_resp.status_code == 200
    assert (new_ws / "config.yml").exists()

    # Switch back to main fixture workspace
    reopen = client.post(
        "/api/projects/open",
        json={"config_path": str(web_env["cfg_path"]), "create_if_missing": False},
    )
    assert reopen.status_code == 200

    # Update sync adapter and score_threshold
    put_resp = client.put(
        "/api/config",
        json={
            "config_path": str(web_env["cfg_path"]),
            "config": {
                "sync": {"mode": "generic_table", "delimiter": ",", "time_unit": "ms", "tolerance_ms": 2.0},
                "anipose": {"triangulation": {"score_threshold": 0.45}},
            },
        },
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["sync"]["mode"] == "generic_table"

    # Reject invalid reference_camera
    bad_resp = client.put(
        "/api/config",
        json={
            "config_path": str(web_env["cfg_path"]),
            "config": {"cameras": ["SideCam"], "reference_camera": "NonExistentCam"},
        },
    )
    assert bad_resp.status_code == 400

    # Generate ChArUco calibration/config.toml
    calib_resp = client.post(
        "/api/calibration/config",
        json={
            "config_path": str(web_env["cfg_path"]),
            "board_type": "charuco",
            "board_size": [5, 7],
            "board_square_side_length": 25.0,
            "board_marker_length": 18.0,
            "fisheye": True,
        },
    )
    assert calib_resp.status_code == 200
    toml_text = calib_resp.json()["content"]
    assert 'board_type = "charuco"' in toml_text
    assert "board_marker_length = 18.0" in toml_text
    assert "fisheye = true" in toml_text


def test_folder_browser_skips_protected_entries(web_env, monkeypatch):
    client = web_env["client"]
    drive = web_env["tmp_path"] / "drive"
    drive.mkdir()
    protected = drive / "pagefile.sys"
    protected.touch()
    users = drive / "Users"
    users.mkdir()
    (drive / "camera.mp4").touch()
    original_stat = Path.stat

    def stat_with_protected_file(path, *args, **kwargs):
        if path in {protected, users / "config.yml"}:
            raise PermissionError(path)
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_with_protected_file)
    response = client.get("/api/fs/browse", params={"path": str(drive)})
    assert response.status_code == 200
    data = response.json()
    assert data["video_count"] == 1
    assert [entry["name"] for entry in data["entries"]] == ["Users"]
    assert not data["entries"][0]["has_config_yml"]
    assert client.get("/api/fs/browse", params={"path": str(protected)}).status_code == 403


def test_virtual_camera_crop_preview_and_save(web_env):
    client: TestClient = web_env["client"]

    trials_resp = client.get("/api/trials")
    assert trials_resp.status_code == 200
    assert trials_resp.json()["configured_count"] == 2

    info_resp = client.get("/api/video/info", params={"camera": "SideCam"})
    assert info_resp.status_code == 200
    assert info_resp.json()["width"] == 320
    assert info_resp.json()["height"] == 160

    frame_resp = client.get(
        "/api/video/frame",
        params={"camera": "SideCam", "frame_index": 2, "crop": "160,0,320,160", "flip_h": "true"},
    )
    assert frame_resp.status_code == 200
    assert frame_resp.headers["content-type"] == "image/jpeg"
    arr = np.frombuffer(frame_resp.content, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (160, 160, 3)

    save_vc = client.post(
        "/api/virtual-cameras/save",
        json={
            "config_path": str(web_env["cfg_path"]),
            "virtual_cameras": {
                "SideCam": {"source_camera": "SideCam", "crop": [0, 0, 150, 160], "flip_horizontal": False},
                "MirrorSideCam": {"source_camera": "SideCam", "crop": [150, 0, 320, 160], "flip_horizontal": True},
                "TopMirrorCam": {"source_camera": "SideCam", "crop": [40, 20, 280, 140], "flip_vertical": True},
            },
        },
    )
    assert save_vc.status_code == 200
    vc_out = save_vc.json()["virtual_cameras"]
    assert vc_out["MirrorSideCam"]["crop"] == [150, 0, 320, 160]
    assert vc_out["TopMirrorCam"]["flip_vertical"] is True
    assert "TopMirrorCam" in save_vc.json()["config"]["cameras"]


def test_multicam_frame_extraction_and_dlc_lp_roundtrip(web_env):
    client: TestClient = web_env["client"]
    workspace: Path = web_env["workspace"]

    ext_resp = client.post(
        "/api/annotator/extract",
        json={
            "config_path": str(web_env["cfg_path"]),
            "frame_selection": "mixed",
            "num_frames": 8,
            "force": True,
        },
    )
    assert ext_resp.status_code == 200, ext_resp.text
    sessions = ext_resp.json()["sessions"]
    assert len(sessions) >= 1
    first_session = sessions[0]
    session_id = first_session["session_id"]
    frames = first_session["frames"]
    assert len(frames) >= 4

    # Verify PNG frame serving
    img_resp = client.get(
        "/api/annotator/image",
        params={"session_id": session_id, "frame_name": frames[0], "camera": "SideCam"},
    )
    assert img_resp.status_code == 200
    assert img_resp.content.startswith(b"\x89PNG")

    # Label 4 frames across all cameras (with occluded None keypoint on frame 3)
    for f_idx, fname in enumerate(frames[:4]):
        occluded_paw = None if f_idx == 3 else 75.5 + f_idx
        save_resp = client.post(
            "/api/annotator/frame",
            json={
                "config_path": str(web_env["cfg_path"]),
                "session_id": session_id,
                "frame_name": fname,
                "annotations_by_camera": {
                    "SideCam": {
                        "head_bar": {"x": 50.25 + f_idx, "y": 40.5},
                        "left_paw": {"x": occluded_paw, "y": occluded_paw},
                        "right_paw": {"x": 92.0, "y": 88.0},
                    },
                    "MirrorSideCam": {
                        "head_bar": {"x": 210.0 + f_idx, "y": 41.0},
                        "left_paw": {"x": 225.0, "y": 78.0},
                        "right_paw": {"x": 240.0, "y": 85.0},
                    },
                    "FaceCam": {
                        "head_bar": {"x": 64.0, "y": 32.0 + f_idx},
                        "left_paw": {"x": 48.0, "y": 96.0},
                        "right_paw": {"x": 84.0, "y": 96.0},
                    },
                },
            },
        )
        assert save_resp.status_code == 200

    # Round-trip GET verification including occluded None point
    get_f3 = client.get(
        "/api/annotator/frame",
        params={"session_id": session_id, "frame_name": frames[3]},
    )
    assert get_f3.status_code == 200
    side_kps = get_f3.json()["cameras"]["SideCam"]["keypoints"]
    assert side_kps["head_bar"]["x"] == pytest.approx(53.25)
    assert side_kps["left_paw"]["x"] is None
    assert side_kps["left_paw"]["y"] is None

    # End-to-end compatibility with format_utils._read_dlc_csv and lp_builder.build_lp_from_dlc
    projects_root = workspace / "projects"
    side_dlc_cfg = next(projects_root.glob("SideCam*/config.yaml"))
    side_csv = next(side_dlc_cfg.parent.rglob("CollectedData_*.csv"))
    parsed_df = format_utils._read_dlc_csv(side_csv)
    assert parsed_df.columns.nlevels == 3
    assert len(parsed_df) == 4

    lp_out_dir = workspace / "lp_build_test" / "LP_SideCam"
    lp_cfg_path = lp_builder.build_lp_from_dlc(
        dlc_config=side_dlc_cfg,
        output_lp_dir=lp_out_dir,
        video_dir=[web_env["trial_1"]],
        force=True,
    )
    assert lp_cfg_path.exists()
    assert (lp_out_dir / "CollectedData_SideCam.csv").exists()


def test_background_job_runner_logs_and_websocket(web_env):
    client: TestClient = web_env["client"]

    with client.websocket_connect("/ws/events") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"

        run_resp = client.post(
            "/api/pipeline/run",
            json={
                "config_path": str(web_env["cfg_path"]),
                "target_type": "status",
            },
        )
        assert run_resp.status_code == 200
        job_id = run_resp.json()["job"]["id"]

        seen_ws_types = set()
        for _ in range(10):
            ev = ws.receive_json()
            seen_ws_types.add(ev["type"])
            if ev.get("type") == "job_update" and ev.get("job", {}).get("status") == "completed":
                break

    # Poll REST endpoint to guarantee completion and inspect SQLite logs
    deadline = time.monotonic() + 15.0
    final_job = None
    while time.monotonic() < deadline:
        j_resp = client.get(f"/api/jobs/{job_id}")
        assert j_resp.status_code == 200
        final_job = j_resp.json()["job"]
        if final_job["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.1)

    assert final_job is not None
    assert final_job["status"] == "completed"
    logs_resp = client.get(f"/api/jobs/{job_id}/logs")
    assert logs_resp.status_code == 200
    assert any("Pipeline step status" in item["line"] or "phase" in item["line"].lower() for item in logs_resp.json()["logs"])
    assert "job_update" in seen_ws_types or "job_log" in seen_ws_types


def test_compute_profiles_slurm_preview_and_backlog_selection(web_env):
    client: TestClient = web_env["client"]

    slurm_profile = {
        "id": "uni-slurm",
        "name": "University A100 Cluster",
        "kind": "hpc",
        "host": "hpc.example.edu",
        "user": "scientist",
        "remote_data_root": "/scratch/scientist/data",
        "remote_pipeline_root": "/home/scientist/behavior_pipeline",
        "env_activate": "conda activate bp_lightning-pose-eks",
        "scheduler": "slurm",
        "partition": "gpu-a100",
        "account": "neuro_grant",
        "gpus": 2,
        "gpu_type": "a100",
        "cpus_per_task": 12,
        "mem_gb": 64,
        "walltime": "12:00:00",
        "module_loads": ["cuda/12.1"],
    }
    save_resp = client.post(
        "/api/compute/profiles",
        json={"config_path": str(web_env["cfg_path"]), "profile": slurm_profile},
    )
    assert save_resp.status_code == 200
    ids = [p["id"] for p in save_resp.json()["profiles"]]
    assert "local" in ids and "uni-slurm" in ids

    prev_resp = client.post(
        "/api/compute/preview-script",
        json={
            "profile": slurm_profile,
            "steps": ["train", "predict", "eks"],
            "remote_config_path": "/scratch/scientist/data/config.yml",
            "job_name": "bp_batch_01",
        },
    )
    assert prev_resp.status_code == 200
    script = prev_resp.json()["script"]
    assert "#SBATCH --job-name=bp_batch_01" in script
    assert "#SBATCH --gres=gpu:a100:2" in script
    assert "set -euo pipefail" in script
    assert "behavior-pipeline step train" in script

    # Quota-aware untracked trial preview
    bl_group = client.post(
        "/api/hpc/backlog/preview",
        json={"config_path": str(web_env["cfg_path"]), "per_group": 1},
    )
    assert bl_group.status_code == 200
    assert bl_group.json()["total_untracked"] == 2
    assert len(bl_group.json()["selected"]) == 2

    # Mutual exclusion check
    bl_bad = client.post(
        "/api/hpc/backlog/preview",
        json={"config_path": str(web_env["cfg_path"]), "budget_gb": 10.0, "per_group": 1},
    )
    assert bl_bad.status_code == 400

    # Dry-run backlog coordinator run
    bl_start = client.post(
        "/api/hpc/backlog/start",
        json={
            "config_path": str(web_env["cfg_path"]),
            "profile_id": "uni-slurm",
            "budget_gb": 5.0,
            "dry_run": True,
        },
    )
    assert bl_start.status_code == 200

    del_resp = client.delete(
        "/api/compute/profiles/uni-slurm",
        params={"config_path": str(web_env["cfg_path"])},
    )
    assert del_resp.status_code == 200
    assert all(p["id"] != "uni-slurm" for p in del_resp.json()["profiles"])


def test_diagnostics_metrics_avialsync_export_and_env_dali(web_env):
    client: TestClient = web_env["client"]
    workspace: Path = web_env["workspace"]
    trial_1: Path = web_env["trial_1"]
    tmp_path: Path = web_env["tmp_path"]

    # Synthetic training metrics.csv
    metrics_dir = workspace / "projects" / "outputs" / "model_0"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "metrics.csv").write_text(
        "epoch,train_supervised_loss,val_supervised_loss\n0,12.5,14.2\n1,8.1,9.4\n2,4.3,5.0\n",
        encoding="utf-8",
    )

    # Synthetic static plot PNG and SSIM report
    eval_dir = workspace / "outputs" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    plot_png = eval_dir / "camera_raincloud.png"
    dummy_img = np.full((64, 64, 3), 220, dtype=np.uint8)
    cv2.imwrite(str(plot_png), dummy_img)

    (workspace / "outputs" / "ssim_report.csv").write_text(
        "Source_AVI,Converted_MP4,Trial,Camera,SSIM,Status\na.avi,a.mp4,trial_01,SideCam,0.9961,OK\n",
        encoding="utf-8",
    )

    from tests.pose_fixtures import record_pose3d

    cfg_path = web_env["cfg_path"]
    settings = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    settings["paths"]["selected_trials"] = ["trial_01"]
    cfg_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    # Synthetic triangulated pose-3d CSV for trial_01
    pose3d_dir = trial_1 / "pose-3d" / "default_mv"
    pose3d_dir.mkdir(parents=True, exist_ok=True)
    (pose3d_dir / "trial_01.csv").write_text(
        "head_bar_x,head_bar_y,head_bar_z\n1.2,3.4,5.6\n1.3,3.5,5.7\n",
        encoding="utf-8",
    )

    record_pose3d(pose3d_dir / "trial_01.csv", trial_1 / "FaceCam.mp4")

    m_resp = client.get("/api/telemetry/metrics")
    assert m_resp.status_code == 200
    assert len(m_resp.json()["curves"]) == 1
    assert len(m_resp.json()["curves"][0]["points"]) == 3

    rep_resp = client.get("/api/reports/summary")
    assert rep_resp.status_code == 200
    rep = rep_resp.json()
    assert any(p["name"] == "camera_raincloud.png" for p in rep["plots"])
    assert rep["ssim_report"]["rows"][0]["SSIM"] == "0.9961"

    img_ok = client.get("/api/reports/image", params={"path": str(plot_png)})
    assert img_ok.status_code == 200

    outside_png = tmp_path / "secret.png"
    cv2.imwrite(str(outside_png), dummy_img)
    img_forbidden = client.get("/api/reports/image", params={"path": str(outside_png)})
    assert img_forbidden.status_code == 403

    # Export tracking CSVs for avialsync
    exp_resp = client.post("/api/reports/export-avialsync", json={"config_path": str(web_env["cfg_path"])})
    assert exp_resp.status_code == 200
    exp_data = exp_resp.json()
    assert exp_data["exported_count"] == 1
    export_dir = Path(exp_data["tracking_export_dir"])
    assert export_dir == (workspace / "tracking_export").resolve()
    assert Path(exp_data["manifest_path"]).exists()
    manifest = json.loads(Path(exp_data["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["application"] == "avialsync"
    assert Path(manifest["trials"][0]["exported_csv"]).exists()

    upstream_pose = tmp_path / "upstream_pose.h5"
    upstream_pose.write_bytes(b"pose2d-v1")
    another = pose3d_dir / "another.csv"
    another.write_text("x,y,z\n7,8,9\n8,9,10\n", encoding="utf-8")
    record_pose3d(another, upstream_pose)
    untagged = trial_1 / "pose-3d" / "historical.csv"
    untagged.write_text("x,y,z\n0,1,2\n1,2,3\n", encoding="utf-8")
    export = client.post("/api/reports/export-avialsync", json={})
    assert export.status_code == 200
    rows = export.json()["trials"]
    assert len({item["exported_csv"] for item in rows}) == len(rows) == 2
    assert {item["source_model_tag"] for item in rows} == {"default_mv"}
    assert all(item["freshness"] == "current" for item in rows)
    missing_tag = client.post("/api/reports/export-avialsync", json={"model_tag": "unknown"})
    assert missing_tag.status_code == 409
    upstream_pose.write_bytes(b"pose2d-v2-modified")
    stale = client.post("/api/reports/export-avialsync", json={})
    assert stale.status_code == 409
    assert "stale" in stale.json()["detail"]
    another.write_text("x,y,z\n1,2,3\n2,3,4\n", encoding="utf-8")
    tampered = client.post("/api/reports/export-avialsync", json={})
    assert tampered.status_code == 409
    assert "checksum" in tampered.json()["detail"]

    # Environment mapping & WSL2 DALI patch state machine on isolated fake env
    fake_env_root = tmp_path / "fake_lp_env"
    fake_py = fake_env_root / "bin" / "python"
    fake_py.parent.mkdir(parents=True, exist_ok=True)
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

    dali_py = fake_env_root / "lib" / "python3.10" / "site-packages" / "lightning_pose" / "data" / "dali.py"
    dali_py.parent.mkdir(parents=True, exist_ok=True)
    # Import canonical ORIGINAL_BLOCK from scripts/patch_dali_wsl2.py
    import importlib.util

    spec = importlib.util.spec_from_file_location("patch_dali_wsl2", REPO_ROOT / "scripts" / "patch_dali_wsl2.py")
    assert spec and spec.loader
    patch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch_mod)  # type: ignore[union-attr]
    dali_py.write_text("# header\n" + patch_mod.ORIGINAL_BLOCK + "\n", encoding="utf-8")

    map_resp = client.post(
        "/api/environments/map",
        json={"role_key": "lightning-pose", "python_path": str(fake_py), "env_name": "bp_lightning-pose-eks"},
    )
    assert map_resp.status_code == 200

    env_info = client.get("/api/environments")
    assert env_info.status_code == 200
    assert env_info.json()["wsl2_dali"]["patched"] is False

    apply_resp = client.post("/api/environments/dali", json={"enable": True})
    assert apply_resp.status_code == 200
    assert apply_resp.json()["patched"] is True

    revert_resp = client.post("/api/environments/dali", json={"enable": False})
    assert revert_resp.status_code == 200
    assert revert_resp.json()["patched"] is False


def test_peer_module_schemas_and_error_propagation(web_env, monkeypatch: pytest.MonkeyPatch):
    """Verify exact post-merge contracts with sibling compute, ingest_adapters, and virtual_cameras schemas."""
    import types

    client: TestClient = web_env["client"]
    workspace: Path = web_env["workspace"]
    trial_1: Path = web_env["trial_1"]

    # 1. Mock virtual_cameras.extract_preview_frame_jpeg with strict bounds assertions
    fake_vc = types.ModuleType("behavior_pipeline.core.virtual_cameras")
    captured_vc_calls = []

    def _strict_extract_jpeg(video_path, frame_index=0, crop=None, flip_horizontal=False, flip_vertical=False):
        captured_vc_calls.append((frame_index, crop))
        if frame_index >= 14:
            raise RuntimeError("frame_index out of bounds")
        if crop is not None and (crop[2] > 320 or crop[3] > 160):
            raise ValueError("crop exceeds video dimensions")
        return b"\xff\xd8\xff\xd9"

    fake_vc.get_virtual_cameras = lambda cfg: {}
    fake_vc.resolve_camera_video = lambda tdir, cam, cfg: Path(tdir) / f"{cam}.mp4"
    fake_vc.extract_preview_frame_jpeg = _strict_extract_jpeg
    monkeypatch.setitem(sys.modules, "behavior_pipeline.core.virtual_cameras", fake_vc)
    import behavior_pipeline.core as _core_pkg

    monkeypatch.setattr(_core_pkg, "virtual_cameras", fake_vc, raising=False)

    # Request out-of-bounds frame_index=999 and crop=100,0,999,999 -> must clamp before calling peer
    clamped_resp = client.get(
        "/api/video/frame",
        params={"camera": "SideCam", "frame_index": 999, "crop": "100,0,999,999"},
    )
    assert clamped_resp.status_code == 200
    assert captured_vc_calls[-1] == (13, (100, 0, 320, 160))

    # 2. Mock ingest_adapters.discover_flexible_trials returning `video_files` + Path `relative_path`
    fake_ia = types.ModuleType("behavior_pipeline.pipeline.ingest_adapters")
    fake_ia.discover_flexible_trials = lambda **kw: [
        {
            "trial_dir": trial_1,
            "relative_path": Path("2026-04-01/exp_A/trial_01"),
            "video_files": [trial_1 / "SideCam.mp4", trial_1 / "FaceCam.mp4"],
        }
    ]
    monkeypatch.setitem(sys.modules, "behavior_pipeline.pipeline.ingest_adapters", fake_ia)
    import behavior_pipeline.pipeline as _pipe_pkg

    monkeypatch.setattr(_pipe_pkg, "ingest_adapters", fake_ia, raising=False)

    src_trials = client.get("/api/trials", params={"source_root": str(workspace)})
    assert src_trials.status_code == 200
    t0 = src_trials.json()["trials"][0]
    assert t0["relative_path"] == "2026-04-01/exp_A/trial_01"
    assert len(t0["videos"]) == 2

    # 3. Mock `behavior_pipeline.compute` + submodules with exact peer schemas
    fake_compute = types.ModuleType("behavior_pipeline.compute")
    fake_profiles = types.ModuleType("behavior_pipeline.compute.profiles")
    fake_ssh_sync = types.ModuleType("behavior_pipeline.compute.ssh_sync")
    fake_backlog = types.ModuleType("behavior_pipeline.compute.backlog_runner")
    fake_env_mgr = types.ModuleType("behavior_pipeline.compute.env_manager")

    captured_store_paths = []
    captured_cfg_args = []
    captured_backlog_kwargs = {}

    def _peer_load_profiles(config_path=None, user_store_path=None):
        captured_store_paths.append(user_store_path)
        return [
            {"id": "local", "name": "Local", "kind": "local"},
            {"id": "peer-hpc", "name": "Peer Slurm", "kind": "hpc", "host": "hpc.test", "remote_data_root": "/scratch"},
        ]

    def _peer_save_profiles(profiles, config_path=None, user_store_path=None):
        captured_store_paths.append(user_store_path)

    def _peer_test_profile(profile):
        return {
            "ok": True,
            "ssh_reachable": True,
            "free_gb": 512.4,
            "gpus": ["NVIDIA A100"],
            "scheduler_available": True,
            "pipeline_available": True,
            "errors": [],
        }

    def _peer_select_untracked(local_data_root, model_tag, budget_gb=None, per_group=None, cfg=None):
        captured_cfg_args.append(cfg)
        return {"selected": [trial_1], "total_untracked": 1, "selected_bytes": 4096, "remaining": 0}

    def _peer_cleanup(profile, model_tag, confirm_delete=False, on_log=None):
        prof_kind = profile.get("kind") if isinstance(profile, dict) else getattr(profile, "kind", "")
        if prof_kind == "local":
            raise ValueError("cleanup requires a remote profile")
        return {
            "ok": True,
            "dry_run": not confirm_delete,
            "files": ["/scratch/trial_01/SideCam.mp4"],
            "would_free_bytes": 1048576,
            "freed_bytes": 1048576 if confirm_delete else 0,
        }

    class _PeerBacklogCoordinator:
        def __init__(
            self,
            profile,
            local_data_root,
            model_tag,
            budget_gb=None,
            per_group=None,
            dry_run=False,
            cleanup_remote_videos=False,
            cfg=None,
            workspace_paths=None,
            stop_event=None,
            on_log=None,
            on_progress=None,
        ):
            captured_backlog_kwargs["cleanup_remote_videos"] = cleanup_remote_videos
            captured_backlog_kwargs["has_cfg"] = isinstance(cfg, dict)
            captured_backlog_kwargs["analysis_root"] = workspace_paths["analysis_root"]

        def run(self):
            return {
                "ok": False,
                "stopped": False,
                "batches_completed": 0,
                "trials_completed": 0,
                "error": "Simulated Slurm sbatch failure",
            }

    fake_backlog.submit_remote_job = lambda **kw: {"ok": False, "stderr": "sbatch: allocation expired"}
    fake_env_mgr.inspect_environments = lambda registry_path=None: {
        "conda_envs": [{"name": "bp_anipose", "path": "/opt/conda/envs/bp_anipose"}],
        "mappings": {
            "lightning-pose": {
                "display_name": "Lightning Pose",
                "required": True,
                "name": "bp_lp",
                "path": "/opt/conda/envs/bp_lp/bin/python",
                "valid": True,
            }
        },
        "ffmpeg": {"available": True, "path": "/usr/bin/ffmpeg"},
        "ffprobe": {"available": True, "path": "/usr/bin/ffprobe"},
        "gpus": [{"index": 0, "name": "RTX 4090", "memory_total_mb": 24564, "memory_free_mb": 20000}],
        "is_wsl2": True,
    }
    fake_env_mgr.get_wsl2_dali_status = lambda registry_path=None: {
        "state": "correct",
        "patched": True,
        "dali_py_path": "/opt/conda/envs/bp_lp/lib/python3.10/site-packages/lightning_pose/data/dali.py",
    }
    fake_env_mgr.set_wsl2_dali_patch = lambda enable, registry_path=None: {
        "ok": False,
        "error": "Lightning Pose environment is not mapped",
    }
    fake_env_mgr.provision_environment = lambda role_key, on_log=None, registry_path=None: {
        "ok": False,
        "error": "conda create failed",
    }

    fake_compute.load_compute_profiles = _peer_load_profiles
    fake_compute.save_compute_profiles = _peer_save_profiles
    fake_compute.test_compute_profile = _peer_test_profile
    fake_compute.select_untracked_trials = _peer_select_untracked
    fake_compute.BacklogCoordinator = _PeerBacklogCoordinator
    fake_compute.profiles = fake_profiles
    fake_compute.ssh_sync = fake_ssh_sync
    fake_compute.backlog_runner = fake_backlog
    fake_compute.env_manager = fake_env_mgr
    fake_ssh_sync.cleanup_remote_tracked_videos = _peer_cleanup

    import behavior_pipeline as _bp_pkg

    monkeypatch.setitem(sys.modules, "behavior_pipeline.compute", fake_compute)
    monkeypatch.setattr(_bp_pkg, "compute", fake_compute, raising=False)
    monkeypatch.setitem(sys.modules, "behavior_pipeline.compute.profiles", fake_profiles)
    monkeypatch.setitem(sys.modules, "behavior_pipeline.compute.ssh_sync", fake_ssh_sync)
    monkeypatch.setitem(sys.modules, "behavior_pipeline.compute.backlog_runner", fake_backlog)
    monkeypatch.setitem(sys.modules, "behavior_pipeline.compute.env_manager", fake_env_mgr)

    # Verify user_store_path isolation
    profs = client.get("/api/compute/profiles")
    assert profs.status_code == 200
    assert captured_store_paths[-1] == Path(os.environ["BEHAVIOR_COMPUTE_PROFILES"])

    # Verify test_compute_profile message synthesis
    tp = client.post("/api/compute/test-profile", json={"profile": {"id": "peer-hpc", "kind": "hpc"}})
    assert tp.status_code == 200
    assert "SSH=OK" in tp.json()["message"]
    assert "512.4 GiB" in tp.json()["message"]

    # Verify select_untracked_trials forwards cfg
    bl_prev = client.post("/api/hpc/backlog/preview", json={"config_path": str(web_env["cfg_path"])})
    assert bl_prev.status_code == 200
    assert isinstance(captured_cfg_args[-1], dict)

    # Verify cleanup ValueError handling on local + would_free_bytes on remote
    cl_local = client.post("/api/hpc/cleanup", json={"profile_id": "local", "confirm_delete": False})
    assert cl_local.status_code == 200
    assert cl_local.json()["ok"] is False
    assert "remote profile" in cl_local.json()["error"]

    cl_remote = client.post("/api/hpc/cleanup", json={"profile_id": "peer-hpc", "confirm_delete": False})
    assert cl_remote.status_code == 200
    assert cl_remote.json()["would_free_bytes"] == 1048576

    # Verify BacklogCoordinator kwargs & ok=False failure status in both backlog_runs and jobs
    bl_run = client.post(
        "/api/hpc/backlog/start",
        json={"config_path": str(web_env["cfg_path"]), "profile_id": "peer-hpc", "auto_cleanup": True},
    )
    assert bl_run.status_code == 200
    run_id = bl_run.json()["run"]["id"]
    job_id = bl_run.json()["job"]["id"]
    for _ in range(30):
        j_state = client.get(f"/api/jobs/{job_id}").json()["job"]
        if j_state["status"] in ("failed", "completed", "cancelled"):
            break
        time.sleep(0.05)
    assert captured_backlog_kwargs == {"cleanup_remote_videos": True, "has_cfg": True, "analysis_root": workspace.resolve()}
    assert client.get(f"/api/jobs/{job_id}").json()["job"]["status"] == "failed"
    runs_list = client.get("/api/hpc/backlog").json()["runs"]
    matching_run = next(r for r in runs_list if r["id"] == run_id)
    assert matching_run["status"] == "failed"

    # Remote step submission reports the scheduler error through the session API.
    monkeypatch.setattr(
        "behavior_pipeline.web.adapters.launch_detached_remote_session",
        lambda *args, **kwargs: {"ok": False, "error": "sbatch: allocation expired"},
    )
    rem_job = client.post(
        "/api/pipeline/run",
        json={"config_path": str(web_env["cfg_path"]), "target_type": "step", "target_name": "train", "profile_id": "peer-hpc"},
    )
    assert rem_job.status_code == 400
    assert "allocation expired" in rem_job.json()["detail"]

    # Verify env_manager.inspect_environments + dali_py_path normalization + set_wsl2_dali_patch ok=False -> 400
    envs = client.get("/api/environments")
    assert envs.status_code == 200
    edata = envs.json()
    assert edata["ffmpeg_available"] is True
    assert edata["roles"]["lightning-pose"]["exists"] is True
    assert edata["roles"]["lightning-pose"]["python_path"] == "/opt/conda/envs/bp_lp/bin/python"
    assert edata["gpus"][0]["memory_total_mib"] == 24564
    assert edata["gpus"][0]["memory_used_mib"] == 4564
    assert edata["wsl2_dali"]["dali_path"].endswith("dali.py")
    assert edata["wsl2_dali"]["patched"] is True

    dali_err = client.post("/api/environments/dali", json={"enable": True})
    assert dali_err.status_code == 400
    assert "not mapped" in dali_err.json()["detail"]

    prov = client.post("/api/environments/provision", json={"role_key": "anipose"})
    assert prov.status_code == 200
    prov_jid = prov.json()["job"]["id"]
    for _ in range(30):
        pj = client.get(f"/api/jobs/{prov_jid}").json()["job"]
        if pj["status"] in ("failed", "completed"):
            break
        time.sleep(0.05)
    assert client.get(f"/api/jobs/{prov_jid}").json()["job"]["status"] == "failed"


def test_remote_environments_and_ssh_session_login_endpoints(web_env, monkeypatch: pytest.MonkeyPatch):
    """Verify remote HPC Conda discovery/mapping and SSH ControlMaster 2FA login routes."""
    from behavior_pipeline.web import adapters

    client: TestClient = web_env["client"]
    cfg_path: Path = web_env["cfg_path"]

    hpc_profile = {
        "id": "duo-hpc",
        "name": "Institutional Duo Slurm",
        "kind": "hpc",
        "host": "login.hpc.university.edu",
        "user": "researcher",
        "port": 22,
        "session_mode": "auto",
        "remote_data_root": "/scratch/researcher/data",
        "remote_pipeline_root": "/home/researcher/behavior_pipeline",
        "scheduler": "slurm",
    }
    save_prof = client.post(
        "/api/compute/profiles",
        json={"config_path": str(cfg_path), "profile": hpc_profile},
    )
    assert save_prof.status_code == 200

    mapped_calls = []

    def _fake_inspect_remote_envs(profile_dict):
        return {
            "ok": True,
            "profile_id": profile_dict["id"],
            "host": profile_dict["host"],
            "conda_available": True,
            "tmux_available": True,
            "discovered_envs": [
                {
                    "name": "bp_lightning-pose-eks",
                    "prefix": "/home/researcher/miniconda3/envs/bp_lightning-pose-eks",
                    "python_path": "/home/researcher/miniconda3/envs/bp_lightning-pose-eks/bin/python",
                },
                {
                    "name": "bp_anipose",
                    "prefix": "/home/researcher/miniconda3/envs/bp_anipose",
                    "python_path": "/home/researcher/miniconda3/envs/bp_anipose/bin/python",
                },
            ],
            "roles": {
                "lightning-pose": {
                    "role": "lightning-pose",
                    "label": "Lightning Pose + EKS",
                    "required": True,
                    "python_path": "",
                    "exists": False,
                },
                "anipose": {
                    "role": "anipose",
                    "label": "Anipose 3D",
                    "required": True,
                    "python_path": "",
                    "exists": False,
                },
            },
            "gpus": ["NVIDIA A100-SXM4-80GB"],
            "error": None,
        }

    def _fake_save_remote_env_map(profile_dict, role: str, python_path: str):
        if role not in {"lightning-pose", "anipose", "DEEPLABCUT"}:
            raise ValueError(f"Invalid role: {role}")
        mapped_calls.append((profile_dict["id"], role, python_path))
        return {
            "ok": True,
            "profile_id": profile_dict["id"],
            "role": role,
            "python_path": python_path,
        }

    login_cmd_expected = (
        "ssh -MNf -o ControlPersist=12h -S /tmp/bp_ctl_researcher -p 22 researcher@login.hpc.university.edu"
    )
    auth_completed = {"done": False}

    def _fake_session_status(profile_dict):
        return {
            "ok": True,
            "profile_id": profile_dict["id"],
            "kind": profile_dict["kind"],
            "connected": auth_completed["done"],
            "multiplex_active": auth_completed["done"],
            "socket_path": "/tmp/bp_ctl_researcher",
            "interactive_login_cmd": login_cmd_expected,
            "tmux_available": True,
            "scheduler_available": True,
            "message": "Multiplexed SSH active." if auth_completed["done"] else "Not authenticated.",
        }

    def _fake_connect_session(profile_dict):
        if not auth_completed["done"]:
            return {
                "ok": False,
                "connected": False,
                "multiplex_active": False,
                "auth_required": True,
                "socket_path": "/tmp/bp_ctl_researcher",
                "interactive_login_cmd": login_cmd_expected,
                "message": "Interactive 2FA / Duo prompt required in terminal.",
            }
        return {
            "ok": True,
            "connected": True,
            "multiplex_active": True,
            "auth_required": False,
            "socket_path": "/tmp/bp_ctl_researcher",
            "interactive_login_cmd": login_cmd_expected,
            "message": "Multiplexed SSH socket connected.",
        }

    def _fake_disconnect_session(_profile_dict):
        auth_completed["done"] = False
        return {
            "ok": True,
            "socket_path": "/tmp/bp_ctl_researcher",
            "message": "Closed ControlMaster socket.",
        }

    monkeypatch.setattr(adapters, "inspect_remote_environments", _fake_inspect_remote_envs, raising=False)
    monkeypatch.setattr(adapters, "save_remote_environment_mapping", _fake_save_remote_env_map, raising=False)
    monkeypatch.setattr(adapters, "check_profile_session_status", _fake_session_status, raising=False)
    monkeypatch.setattr(adapters, "connect_profile_session", _fake_connect_session, raising=False)
    monkeypatch.setattr(adapters, "disconnect_profile_session", _fake_disconnect_session, raising=False)

    # 1. Remote environment inspection & mapping
    missing_env = client.get("/api/compute/profiles/nonexistent-server/environments")
    assert missing_env.status_code == 404

    rem_envs = client.get("/api/compute/profiles/duo-hpc/environments")
    assert rem_envs.status_code == 200
    rdata = rem_envs.json()
    assert rdata["ok"] is True
    assert rdata["conda_available"] is True
    assert rdata["tmux_available"] is True
    assert len(rdata["discovered_envs"]) == 2

    map_ok = client.post(
        "/api/compute/profiles/duo-hpc/environments/map",
        json={
            "role": "lightning-pose",
            "python_path": "/home/researcher/miniconda3/envs/bp_lightning-pose-eks/bin/python",
        },
    )
    assert map_ok.status_code == 200
    assert mapped_calls[-1] == (
        "duo-hpc",
        "lightning-pose",
        "/home/researcher/miniconda3/envs/bp_lightning-pose-eks/bin/python",
    )

    map_bad = client.post(
        "/api/compute/profiles/duo-hpc/environments/map",
        json={"role": "invalid_role", "python_path": "/usr/bin/python3"},
    )
    assert map_bad.status_code == 400

    # 2. SSH ControlMaster status, 2FA auth_required flow, connect, and disconnect
    st_init = client.get("/api/compute/profiles/duo-hpc/session-status")
    assert st_init.status_code == 200
    assert st_init.json()["connected"] is False
    assert "ControlPersist=12h" in st_init.json()["interactive_login_cmd"]

    conn_2fa = client.post("/api/compute/profiles/duo-hpc/connect", json={})
    assert conn_2fa.status_code == 200
    assert conn_2fa.json()["auth_required"] is True
    assert conn_2fa.json()["interactive_login_cmd"] == login_cmd_expected

    # Simulate completing terminal 2FA login
    auth_completed["done"] = True
    conn_ok = client.post("/api/compute/profiles/duo-hpc/connect", json={})
    assert conn_ok.status_code == 200
    assert conn_ok.json()["connected"] is True
    assert conn_ok.json()["multiplex_active"] is True
    assert conn_ok.json()["auth_required"] is False

    disc_ok = client.post("/api/compute/profiles/duo-hpc/disconnect", json={})
    assert disc_ok.status_code == 200
    assert disc_ok.json()["ok"] is True
    assert client.get("/api/compute/profiles/duo-hpc/session-status").json()["connected"] is False


def test_detached_remote_sessions_restart_survival_reconnect_logs_pull_and_cancel(
    web_env,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify detached tmux/Slurm launch, SQLite survival across UI shutdown, discovery, logs, pull, and cancel."""
    from behavior_pipeline.web import adapters

    cfg_path: Path = web_env["cfg_path"]
    workspace: Path = web_env["workspace"]
    db_file: Path = web_env["db_file"]

    ssh_profile = {
        "id": "ssh-gpu-box",
        "name": "Lab SSH GPU Server",
        "kind": "ssh",
        "host": "gpu01.lab.org",
        "user": "neuro",
        "port": 2222,
        "session_mode": "auto",
        "remote_data_root": "/data/neuro/exp",
        "remote_pipeline_root": "/home/neuro/behavior_pipeline",
    }

    captured_launch_calls = []

    def _fake_launch_detached(
        profile_dict,
        *,
        steps,
        local_analysis_root=None,
        config_dict=None,
        paths=None,
        model_tag=None,
        extra_cli_args=None,
        step_cli_args=None,
        job_name="bp_run",
        sync_before_submit=True,
        trial_rel_paths=None,
    ):
        captured_launch_calls.append(
            {
                "profile_id": profile_dict["id"],
                "session_mode": profile_dict.get("session_mode"),
                "steps": list(steps),
                "local_analysis_root": local_analysis_root,
                "has_cfg": isinstance(config_dict, dict),
                "extra_cli_args": list(extra_cli_args or []),
                "job_name": job_name,
                "sync_before_submit": sync_before_submit,
                "trial_rel_paths": trial_rel_paths,
            }
        )
        return {
            "ok": True,
            "workspace_profile": {**profile_dict, "remote_data_root": "/data/neuro/exp/.bp_runs/test"},
            "session_id": "sess_detached_01",
            "profile_id": profile_dict["id"],
            "mode": "tmux",
            "remote_job_id": "bp_train_20261201T180000Z",
            "tmux_session": "bp_train_20261201T180000Z",
            "tmux_attach_cmd": 'ssh -t -p 2222 neuro@gpu01.lab.org "tmux attach -t bp_train_20261201T180000Z"',
            "remote_script_path": "/data/neuro/exp/.bp_jobs/bp_train_20261201T180000Z.sh",
            "remote_log_path": "/data/neuro/exp/.bp_jobs/bp_train_20261201T180000Z.out",
            "status": "RUNNING",
            "error": None,
        }

    monkeypatch.setattr(adapters, "launch_detached_remote_session", _fake_launch_detached, raising=False)

    client1: TestClient = web_env["client"]
    save_prof = client1.post(
        "/api/compute/profiles",
        json={"config_path": str(cfg_path), "profile": ssh_profile},
    )
    assert save_prof.status_code == 200

    # Reject local profile for detached remote session launch
    local_reject = client1.post(
        "/api/compute/sessions/launch",
        json={"profile_id": "local", "steps": ["train"], "config_path": str(cfg_path)},
    )
    assert local_reject.status_code == 400

    launch_resp = client1.post(
        "/api/compute/sessions/launch",
        json={
            "profile_id": "ssh-gpu-box",
            "steps": ["train"],
            "config_path": str(cfg_path),
            "session_mode": "tmux",
            "sync_before_submit": True,
            "extra_cli_args": ["--multiview", "--n", "3"],
            "job_name": "bp_train",
        },
    )
    assert launch_resp.status_code == 200, launch_resp.text
    launched_sess = launch_resp.json()["session"]
    assert launched_sess["session_id"] == "sess_detached_01"
    assert launched_sess["status"] == "RUNNING"
    assert launched_sess["mode"] == "tmux"
    assert "tmux attach -t bp_train_20261201T180000Z" in launched_sess["tmux_attach_cmd"]
    assert captured_launch_calls[-1]["session_mode"] == "tmux"
    assert captured_launch_calls[-1]["local_analysis_root"] == workspace.resolve()
    assert captured_launch_calls[-1]["extra_cli_args"] == ["--multiview", "--n", "3"]

    # Simulate closing the browser AND restarting `behavior-pipeline ui` on the same SQLite database
    app_restarted = create_app(default_config=cfg_path, db_path=db_file)
    with TestClient(app_restarted) as client2:
        persisted = client2.get("/api/compute/sessions")
        assert persisted.status_code == 200
        sessions_after_restart = persisted.json()["sessions"]
        matched = next(s for s in sessions_after_restart if s["session_id"] == "sess_detached_01")
        assert matched["status"] == "RUNNING"
        assert matched["remote_job_id"] == "bp_train_20261201T180000Z"

        # Mock live poll + discovery of an untracked Slurm batch session
        def _fake_poll_and_discover(profile_dict, tracked_sessions, *, discover=True):
            assert profile_dict["id"] == "ssh-gpu-box"
            updated = []
            for ts in tracked_sessions:
                if ts["session_id"] == "sess_detached_01":
                    updated.append({**ts, "status": "COMPLETED", "exit_code": "0"})
                else:
                    updated.append(ts)
            discovered = [
                {
                    "remote_job_id": "551902",
                    "name": "bp_track_batch",
                    "mode": "slurm",
                    "state": "RUNNING",
                    "elapsed": "00:42:19",
                    "tmux_attach_cmd": None,
                }
            ]
            return {
                "ok": True,
                "updated_sessions": updated,
                "discovered_untracked": discovered if discover else [],
                "error": None,
            }

        captured_log_calls = []
        captured_pull_calls = []
        captured_cancel_calls = []

        def _fake_read_logs(profile_dict, session_dict, tail_lines: int = 160):
            captured_log_calls.append((profile_dict["id"], session_dict["session_id"], tail_lines))
            return {
                "ok": True,
                "lines": "Epoch 299/300 - val_loss: 1.84\nTraining complete.",
                "remote_log_path": session_dict.get("remote_log_path") or "/data/neuro/exp/.bp_jobs/out.log",
                "tmux_attach_cmd": session_dict.get("tmux_attach_cmd"),
                "error": None,
            }

        def _fake_pull_results(profile_dict, paths, model_tag, steps):
            captured_pull_calls.append((profile_dict["id"], paths["analysis_root"], model_tag, steps))
            return {
                "ok": True,
                "stdout": "receiving incremental file list\ntrial_01/pose-3d/default_mv/trial_01.csv",
                "stderr": "",
                "error": None,
            }

        def _fake_cancel_session(profile_dict, session_dict):
            captured_cancel_calls.append((profile_dict["id"], session_dict["remote_job_id"]))
            return {
                "ok": True,
                "status": "CANCELLED",
                "message": f"Cancelled {session_dict['remote_job_id']}",
            }

        monkeypatch.setattr(adapters, "poll_and_discover_remote_sessions", _fake_poll_and_discover, raising=False)
        monkeypatch.setattr(adapters, "read_remote_session_logs", _fake_read_logs, raising=False)
        monkeypatch.setattr(adapters, "pull_remote_session_results", _fake_pull_results, raising=False)
        monkeypatch.setattr(adapters, "cancel_detached_remote_session", _fake_cancel_session, raising=False)

        refreshed = client2.get("/api/compute/sessions", params={"profile_id": "ssh-gpu-box", "refresh": "true"})
        assert refreshed.status_code == 200
        ref_list = refreshed.json()["sessions"]
        s_done = next(s for s in ref_list if s["session_id"] == "sess_detached_01")
        assert s_done["status"] == "COMPLETED"
        s_disc = next(s for s in ref_list if s["remote_job_id"] == "551902")
        assert s_disc["mode"] == "slurm"
        assert s_disc["status"] == "RUNNING"

        # Single-session poll endpoint
        poll_one = client2.post("/api/compute/sessions/sess_detached_01/poll", json={})
        assert poll_one.status_code == 200
        assert poll_one.json()["session"]["status"] == "COMPLETED"

        # Live remote log tailing + tmux attach command
        logs_resp = client2.get("/api/compute/sessions/sess_detached_01/logs", params={"tail_lines": 80})
        assert logs_resp.status_code == 200
        assert "Epoch 299/300" in logs_resp.json()["lines"]
        assert "tmux attach" in logs_resp.json()["tmux_attach_cmd"]
        assert captured_log_calls[-1] == ("ssh-gpu-box", "sess_detached_01", 80)

        # Pull results into the dataset captured at launch, even if the request points elsewhere.
        pull_resp = client2.post(
            "/api/compute/sessions/sess_detached_01/pull",
            json={"config_path": str(cfg_path.parent / "unrelated" / "config.yml")},
        )
        assert pull_resp.status_code == 200
        assert pull_resp.json()["ok"] is True
        assert captured_pull_calls[-1] == ("ssh-gpu-box", workspace.resolve(), "default_mv", ["train"])

        # Cancel discovered Slurm session and verify DB update
        disc_sid = s_disc["session_id"]
        cancel_resp = client2.post(f"/api/compute/sessions/{disc_sid}/cancel", json={})
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["session"]["status"] == "CANCELLED"
        assert captured_cancel_calls[-1] == ("ssh-gpu-box", "551902")

        del_sess = client2.delete(f"/api/compute/sessions/{disc_sid}")
        assert del_sess.status_code == 200
        remaining_ids = [s["session_id"] for s in client2.get("/api/compute/sessions").json()["sessions"]]
        assert disc_sid not in remaining_ids


def test_cleanup_confirmation_requires_a_current_matching_audit(web_env, monkeypatch):
    from behavior_pipeline.web import adapters

    client = web_env["client"]
    profile = {"id": "cluster", "name": "Cluster", "kind": "hpc", "host": "cluster.example",
               "remote_data_root": "/scratch/lab/dataset"}
    assert client.post("/api/compute/profiles", json={"profile": profile}).status_code == 200
    files = [{"path": "/scratch/lab/dataset/trial/SideCam.mp4", "size_bytes": 100}]
    from behavior_pipeline.compute.ssh_sync import _result_hashes
    from tests.pose_fixtures import record_pose3d

    source_vid = web_env["workspace"] / "trial" / "SideCam.mp4"
    source_vid.parent.mkdir(parents=True, exist_ok=True)
    source_vid.write_bytes(b"video")
    pose3d = web_env["workspace"] / "trial" / "pose-3d" / "study_sv" / "result.csv"
    pose3d.parent.mkdir(parents=True)
    pose3d.write_text("x,y,z\n1,2,3\n2,3,4\n", encoding="utf-8")
    record_pose3d(pose3d, source_vid, tag="study_sv")
    outputs = {"trial": _result_hashes(pose3d.parent, "study_sv")}
    confirmations = []

    def fake_cleanup(profile, tag, confirm_delete=False, *, approved_files=None, expected_outputs=None, journal_id=None):
        if confirm_delete:
            assert expected_outputs == outputs
            confirmations.append(approved_files)
        return {"ok": True, "files": [item["path"] for item in files], "file_details": files, "outputs": outputs}

    monkeypatch.setattr(adapters, "cleanup_remote_tracked_videos", fake_cleanup)
    endpoint = "/api/hpc/cleanup"
    payload = {"profile_id": "cluster", "model_tag": "study_sv"}
    assert client.post(endpoint, json={**payload, "confirm_delete": True}).status_code == 409
    audit = client.post(endpoint, json=payload).json()["audit_id"]
    assert client.post(endpoint, json={**payload, "model_tag": "new_sv", "audit_id": audit,
                                      "confirm_delete": True}).status_code == 409
    assert not confirmations
    audit = client.post(endpoint, json=payload).json()["audit_id"]
    confirm = {**payload, "confirm_delete": True, "audit_id": audit}
    assert client.post(endpoint, json=confirm).status_code == 200
    assert confirmations == [files]
    assert client.post(endpoint, json=confirm).status_code == 409


def test_stateless_sample_frame_preview_and_standalone_ingest_without_config(tmp_path: Path, monkeypatch):
    raw_dir = tmp_path / "unconfigured_raw" / "session_alpha"
    sample_mp4 = raw_dir / "SideCam.mp4"
    _write_synthetic_mp4(sample_mp4, width=320, height=160, frames=8)

    # Create an app instance with NO default_config and an empty database
    app = create_app(default_config=None, db_path=tmp_path / "stateless.db")
    captured_cli = {}

    def fake_start_cli_job(kind, cli_args, **kwargs):
        captured_cli["kind"] = kind
        captured_cli["cli_args"] = list(cli_args)
        captured_cli["config_path"] = kwargs.get("config_path")
        return {"id": "job_conv_01", "kind": kind, "status": "running", "command": " ".join(cli_args)}

    monkeypatch.setattr(app.state.jobs, "start_cli_job", fake_start_cli_job)

    with TestClient(app) as client:
        # 1. Default folder browse omits video files, while include_videos=true lists them as selectable
        default_browse = client.get("/api/fs/browse", params={"path": str(raw_dir)}).json()
        assert default_browse["video_count"] == 1
        assert default_browse["entries"] == []

        video_browse = client.get(
            "/api/fs/browse", params={"path": str(raw_dir), "include_videos": "true"}
        ).json()
        assert len(video_browse["entries"]) == 1
        assert video_browse["entries"][0]["name"] == "SideCam.mp4"
        assert video_browse["entries"][0]["file_type"] == "video"

        # 2. Sample frame info & JPEG decode work without any saved config.yml (for both file and folder paths)
        info_file = client.get("/api/video/info", params={"video_path": str(sample_mp4)})
        assert info_file.status_code == 200
        assert info_file.json()["width"] == 320

        info_dir = client.get("/api/video/info", params={"video_path": str(raw_dir), "camera": "SideCam"})
        assert info_dir.status_code == 200
        assert Path(info_dir.json()["video_path"]) == sample_mp4.resolve()

        frame_resp = client.get(
            "/api/video/frame",
            params={"video_path": str(sample_mp4), "frame_index": 1, "crop": "160,0,320,160", "flip_h": "true"},
        )
        assert frame_resp.status_code == 200
        decoded = cv2.imdecode(np.frombuffer(frame_resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (160, 160, 3)

        # 3. Source trial scan works without an active config.yml
        scan_resp = client.get("/api/trials", params={"source_root": str(raw_dir.parent)})
        assert scan_resp.status_code == 200
        assert scan_resp.json()["total_trials"] == 1

        # 4. Standalone conversion-only ingest triggers CLI --convert-only --flexible-layout without config.yml
        out_dir = tmp_path / "converted_out"
        ing_resp = client.post(
            "/api/ingest",
            json={
                "dropzones": [str(raw_dir.parent)],
                "output_dir": str(out_dir),
                "smart_sync": False,
                "flexible_layout": True,
                "convert_only": True,
            },
        )
        assert ing_resp.status_code == 200
        assert "--convert-only" in captured_cli["cli_args"]
        assert "--flexible-layout" in captured_cli["cli_args"]
        assert "--no-smart-sync" in captured_cli["cli_args"]
        assert captured_cli["config_path"] is None
        assert not (out_dir / "config.yml").exists()




def test_config_edits_merge_independent_fields_and_reject_same_field_conflict(web_env):
    client = web_env["client"]
    baseline = client.get("/api/config").json()["config"]
    first = {**baseline.get("lightning_pose", {}), "smooth_param": 17}
    second = {**baseline.get("lightning_pose", {}), "max_epochs": 123}
    assert client.put("/api/config", json={"baseline": baseline, "config": {"lightning_pose": first}}).status_code == 200
    updated = client.put("/api/config", json={"baseline": baseline, "config": {"lightning_pose": second}})
    assert updated.status_code == 200
    assert updated.json()["config"]["lightning_pose"]["smooth_param"] == 17
    assert updated.json()["config"]["lightning_pose"]["max_epochs"] == 123
    conflict = client.put("/api/config", json={"baseline": baseline, "config": {
        "lightning_pose": {**first, "smooth_param": 22},
    }})
    assert conflict.status_code == 409
    assert "lightning_pose.smooth_param" in conflict.json()["detail"]


def test_manual_cleanup_selects_isolated_session_and_resumes_after_restart(web_env, monkeypatch):
    from behavior_pipeline.utils.file_io import file_digest
    from behavior_pipeline.web import adapters
    from behavior_pipeline.web.app import create_app
    from behavior_pipeline.web.db import WebDatabase

    client = web_env["client"]
    cfg = web_env["cfg_path"]
    root = web_env["workspace"]
    profile = {"id": "cluster", "name": "Cluster", "kind": "hpc", "host": "cluster.example",
               "remote_data_root": "/scratch/lab/dataset"}
    assert client.post("/api/compute/profiles", json={"profile": profile}).status_code == 200
    isolated = {**profile, "remote_data_root": profile["remote_data_root"] + "/.bp_runs/batch"}
    db = WebDatabase(web_env["db_file"])
    db.upsert_remote_session(
        "cluster:batch", profile_id="cluster", remote_job_id="123", mode="slurm",
        config_path=str(cfg), model_tag="test_sv", steps=["triangulate"], status="COMPLETED",
        summary={"workspace_profile": isolated, "result_paths": {"analysis_root": str(root)}},
    )
    from behavior_pipeline.compute.ssh_sync import _result_hashes
    from tests.pose_fixtures import record_pose3d

    source_vid = root / "trial_01" / "SideCam.mp4"
    source_vid.parent.mkdir(parents=True, exist_ok=True)
    source_vid.write_bytes(b"video")
    pose = root / "trial_01" / "pose-3d" / "test_sv" / "track.csv"
    pose.parent.mkdir(parents=True)
    pose.write_text("x,y,z\n1,2,3\n2,3,4\n")
    record_pose3d(pose, source_vid, tag="test_sv")
    expected = {"trial_01": _result_hashes(pose.parent, "test_sv")}
    files = [{"path": isolated["remote_data_root"] + "/trial_01/SideCam.mp4", "size_bytes": 100}]
    journal_ids = []

    def cleanup(profile, tag, confirm_delete=False, **kwargs):
        assert profile["remote_data_root"] == isolated["remote_data_root"]
        assert tag == "test_sv"
        if confirm_delete:
            journal_ids.append(kwargs["journal_id"])
            assert kwargs["expected_outputs"] == expected
            return {"ok": len(journal_ids) > 1, "error": "SSH expired" if len(journal_ids) == 1 else None}
        return {"ok": True, "outputs": expected, "file_details": files, "files": [files[0]["path"]]}

    monkeypatch.setattr(adapters, "cleanup_remote_tracked_videos", cleanup)
    payload = {"profile_id": "cluster", "session_id": "cluster:batch"}
    initial = client.post("/api/hpc/cleanup", json=payload).json()
    failed = client.post("/api/hpc/cleanup", json={**payload, "confirm_delete": True,
                                                     "audit_id": initial["audit_id"]}).json()
    assert failed["pending_approval"]
    restarted = TestClient(create_app(default_config=cfg, db_path=web_env["db_file"]))
    recovered = restarted.post("/api/hpc/cleanup", json=payload).json()
    assert recovered["pending_approval"] and recovered["audit_id"] == initial["audit_id"]
    result = restarted.post("/api/hpc/cleanup", json={**payload, "confirm_delete": True,
                                                        "audit_id": recovered["audit_id"]}).json()
    assert result["ok"] and journal_ids == [initial["audit_id"]] * 2


def test_sync_inspect_api_and_separate_model_dir_resolution(web_env):
    client: TestClient = web_env["client"]
    tmp_path: Path = web_env["tmp_path"]
    cfg_path: Path = web_env["cfg_path"]

    # Set up an AOL-formatted raw trial directory alongside a non-camera log and outside file
    raw_src = tmp_path / "aol_raw"
    trial_dir = raw_src / "2026-05-08" / "exp_1" / "09-35-24"
    trial_dir.mkdir(parents=True)
    outside_secret = tmp_path / "outside_times.txt"
    outside_secret.write_text("1\t0.0\t08-05-2026;09:35:26.3120\n", encoding="utf-8")

    for cam in ("SideCam", "FaceCam"):
        _write_synthetic_mp4(trial_dir / f"{cam}.mp4", width=64, height=64, frames=4)
        (trial_dir / f"{cam}-relative times.txt").write_text(
            "1\t0.000\t08-05-2026;09:35:26.3120\n"
            "2\t4.346\t08-05-2026;09:35:26.3160\n"
            "3\t8.692\t08-05-2026;09:35:26.3200\n",
            encoding="utf-8",
        )
    (trial_dir / "encoder_log.txt").write_text("09:35:26:082 78602786502 46.29 -0.03\n", encoding="utf-8")

    resp = client.get("/api/sync/inspect", params={"source_root": str(raw_src), "config_path": str(cfg_path)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["selected_candidate"]["pattern"] == "{camera}-relative times.txt"
    assert any(c["pattern"] == "encoder_log.txt" and not c["is_camera_sidecar"] for c in body["candidates"])
    assert body["detection"]["recommended_mode"] == "aol_tsv"
    assert body["detection"]["frame_col_1based"] == 1
    assert body["detection"]["timestamp_col_1based"] == 3

    # Path outside source_root must not be opened as sample_file
    blocked = client.get(
        "/api/sync/inspect",
        params={"source_root": str(raw_src), "sample_file": str(outside_secret)},
    )
    assert blocked.status_code == 200
    assert blocked.json()["detection"]["file_path"] != str(outside_secret.resolve())

    # Separate model_dir outside workspace / run folder + aol_tsv persistence
    shared_models = tmp_path / "shared_lab_models"
    snap0 = client.get("/api/config", params={"config_path": str(cfg_path)}).json()
    base_cfg = snap0["config"]
    put_resp = client.put(
        "/api/config",
        json={
            "config_path": str(cfg_path),
            "baseline": base_cfg,
            "config": {
                "paths": {**base_cfg["paths"], "model_dir": str(shared_models)},
                "sync": {"mode": "aol_tsv", "frame_col": 0, "timestamp_col": 2, "tolerance_ms": 2.0},
            },
        },
    )
    assert put_resp.status_code == 200
    updated_snap = put_resp.json()
    assert Path(updated_snap["resolved_paths"]["model_dir"]).resolve() == shared_models.resolve()
    assert Path(updated_snap["resolved_paths"]["analysis_root"]).resolve() == web_env["workspace"].resolve()
    assert Path(updated_snap["resolved_paths"]["workspace_dir"]).resolve() == cfg_path.parent.resolve()
    assert updated_snap["sync"]["mode"] == "aol_tsv"
