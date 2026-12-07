import json
import shutil
from pathlib import Path

import pytest

from behavior_pipeline.pipeline import orchestrator
from behavior_pipeline.core import hardware, utils, state, env
from behavior_pipeline.core.provenance import input_identity
from tests.pose_fixtures import write_prediction


@pytest.fixture(autouse=True)
def mock_prediction_video_probe(request, monkeypatch):
    if request.node.name.startswith("test_predict"):
        monkeypatch.setattr("behavior_pipeline.pipeline.batch_convert.probe_frames_fast", lambda video: 2)


def _fake_prediction(output, video, stem=None):
    write_prediction(output / f"{stem or video.stem}.csv")
    (output / "prediction_inputs.json").write_text(json.dumps({"inputs": [input_identity(video)]}))


def test_run_step_passes_force_to_dispatch(monkeypatch, tmp_path: Path):
    seen = {}

    monkeypatch.setattr(orchestrator, "step_done", lambda state, step: False)
    monkeypatch.setattr(orchestrator, "_sentinel_exists", lambda step, paths, cfg: False)

    def fake_dispatch(step, cfg, paths, repo_root, force=False, train_n=None, frame_selection=None, add_frames=0, training_mode="parallel", visualize_3d_options=None, train_views=None, train_max_epochs=None):
        seen["force"] = force
        seen["train_n"] = train_n
        seen["frame_selection"] = frame_selection
        return True

    monkeypatch.setattr(orchestrator, "_dispatch", fake_dispatch)

    state = {"steps": {}}
    paths = {"analysis_root": tmp_path}

    assert orchestrator.run_step("train", {}, paths, state, tmp_path, force=True) is True
    assert seen["force"] is True
    assert seen["train_n"] is None
    assert seen["frame_selection"] is None


def test_train_is_repeatable_even_when_state_done(monkeypatch, tmp_path: Path):
    seen = {}

    monkeypatch.setattr(orchestrator, "step_done", lambda state, step: True)
    monkeypatch.setattr(orchestrator, "_sentinel_exists", lambda step, paths, cfg: False)

    def fake_dispatch(step, cfg, paths, repo_root, force=False, train_n=None, frame_selection=None, add_frames=0, training_mode="parallel", visualize_3d_options=None, train_views=None, train_max_epochs=None):
        seen["called"] = True
        return True

    monkeypatch.setattr(orchestrator, "_dispatch", fake_dispatch)

    state = {"steps": {"train": {"status": "done", "ts": None}}}
    paths = {"analysis_root": tmp_path}

    assert orchestrator.run_step("train", {}, paths, state, tmp_path, force=False) is True
    assert seen["called"] is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (False, None),
        (True, [0]),
        ([], [0]),
        ("0", [0]),
        ("0,2", [0, 2]),
        ("[0, 2]", [0, 2]),
        (["[1,", "2,", "4]"], [1, 2, 4]),
    ],
)
def test_parse_model_slots(raw, expected):
    assert hardware._parse_model_slots(raw, 5) == expected


def test_parse_model_slots_rejects_out_of_range():
    with pytest.raises(ValueError, match="outside the allowed range"):
        hardware._parse_model_slots("5", 5)


def test_tracking_mode_from_cfg_requires_explicit_multiview():
    assert utils._tracking_mode_from_cfg({"lightning_pose": {"multiview": True}}) == "multiview"
    assert utils._tracking_mode_from_cfg({"lightning_pose": {"multiview": False}}) == "singleview"
    assert utils._tracking_mode_from_cfg({}) == "singleview"


def test_run_step_passes_train_n_to_dispatch(monkeypatch, tmp_path: Path):
    seen = {}

    monkeypatch.setattr(orchestrator, "step_done", lambda state, step: False)
    monkeypatch.setattr(orchestrator, "_sentinel_exists", lambda step, paths, cfg: False)

    def fake_dispatch(step, cfg, paths, repo_root, force=False, train_n=None, frame_selection=None, add_frames=0, training_mode="parallel", visualize_3d_options=None, train_views=None, train_max_epochs=None):
        seen["train_n"] = train_n
        return True

    monkeypatch.setattr(orchestrator, "_dispatch", fake_dispatch)

    state = {"steps": {}}
    paths = {"analysis_root": tmp_path}

    assert orchestrator.run_step("train", {}, paths, state, tmp_path, train_n=3) is True
    assert seen["train_n"] == 3


def test_run_step_passes_frame_selection_to_dispatch(monkeypatch, tmp_path: Path):
    seen = {}

    monkeypatch.setattr(orchestrator, "step_done", lambda state, step: False)
    monkeypatch.setattr(orchestrator, "_sentinel_exists", lambda step, paths, cfg: False)

    def fake_dispatch(step, cfg, paths, repo_root, force=False, train_n=None, frame_selection=None, add_frames=0, training_mode="parallel", visualize_3d_options=None, train_views=None, train_max_epochs=None):
        seen["frame_selection"] = frame_selection
        return True

    monkeypatch.setattr(orchestrator, "_dispatch", fake_dispatch)

    state = {"steps": {}}
    paths = {"analysis_root": tmp_path}

    assert orchestrator.run_step("dlc-setup", {}, paths, state, tmp_path, frame_selection="mixed") is True
    assert seen["frame_selection"] == "mixed"


def test_dispatch_passes_force_to_non_slot_build_steps(monkeypatch, tmp_path: Path):
    from behavior_pipeline.pipeline import steps

    seen = {}

    def fake_dlc_setup(**kwargs):
        seen["dlc-setup"] = kwargs["force"]
        return True

    def fake_build_secondary(analysis_root, projects_root, paths, ref_cam, cfg=None, force=False):
        seen["build-secondary"] = force
        return True

    def fake_build_lp(cfg, paths, projects_root, cameras, ref_cam, lp_cfg, force=False):
        seen["build-lp"] = force
        return True

    monkeypatch.setattr(steps, "run_dlc_setup", fake_dlc_setup)
    monkeypatch.setattr(steps, "run_build_secondary", fake_build_secondary)
    monkeypatch.setattr(steps, "run_build_lp", fake_build_lp)

    cfg = {
        "cameras": ["FaceCam", "SideCam"],
        "reference_camera": "SideCam",
        "lightning_pose": {},
    }
    paths = {
        "analysis_root": tmp_path / "analysis",
        "projects_root": tmp_path / "projects",
        "raw_root": tmp_path / "raw",
        "calibration_root": tmp_path / "calibration",
    }

    assert orchestrator._dispatch("dlc-setup", cfg, paths, tmp_path, force=True) is True
    assert orchestrator._dispatch("build-secondary", cfg, paths, tmp_path, force=True) is True
    assert orchestrator._dispatch("build-lp", cfg, paths, tmp_path, force=True) is True
    assert seen == {
        "dlc-setup": True,
        "build-secondary": True,
        "build-lp": True,
    }


def test_dispatch_passes_force_to_ingest_and_calibrate(monkeypatch, tmp_path: Path):
    from behavior_pipeline.pipeline import batch_convert, steps

    seen = {}

    def fake_run_batch_ingestion(**kwargs):
        seen["ingest"] = kwargs["force"]
        trial = kwargs["analysis_root"] / "trial_01"
        trial.mkdir()
        (trial / "SideCam.mp4").touch()
        return [], {"total": 1}

    def fake_calibrate(cfg, calib_root, analysis_root=None, force=False):
        seen["calibrate"] = force
        return True

    monkeypatch.setattr(batch_convert, "run_batch_ingestion", fake_run_batch_ingestion)
    monkeypatch.setattr(steps, "run_calibrate", fake_calibrate)
    monkeypatch.setattr("behavior_pipeline.pipeline.preflight.verify_trial_sync", lambda **kwargs: None)
    monkeypatch.setattr(orchestrator, "run_step", lambda *args, **kwargs: True)

    cfg = {"cameras": ["SideCam"], "reference_camera": "SideCam", "conversion": {}}
    paths = {
        "analysis_root": tmp_path / "analysis",
        "projects_root": tmp_path / "projects",
        "raw_root": tmp_path / "raw",
        "calibration_root": tmp_path / "calibration",
    }

    assert orchestrator._dispatch("ingest", cfg, paths, tmp_path, force=True) is True
    assert orchestrator._dispatch("calibrate", cfg, paths, tmp_path, force=True) is True
    assert seen == {"ingest": True, "calibrate": True}


def test_select_training_slots_for_count_skips_complete_slots(monkeypatch, tmp_path: Path):
    bases = [(tmp_path / "outputs" / "default" / "single", "FaceCam"), (tmp_path / "outputs" / "default" / "single", "SideCam")]

    def fake_complete(path: Path) -> bool:
        return path.parent.name == "model_0"

    from behavior_pipeline.core import hardware
    monkeypatch.setattr(hardware, "_is_training_complete", fake_complete)
    monkeypatch.setattr(orchestrator, "_is_training_complete", fake_complete)

    assert hardware._select_training_slots_for_count(bases, 3, 5) == [1, 2]


def test_select_training_slots_for_count_fills_partial_slots(monkeypatch, tmp_path: Path):
    model_root = tmp_path / "outputs" / "default" / "single"
    face = (model_root, "FaceCam")
    side = (model_root, "SideCam")

    def fake_complete(path: Path) -> bool:
        return path.name == "FaceCam" and path.parent.name == "model_0"

    from behavior_pipeline.core import hardware
    monkeypatch.setattr(hardware, "_is_training_complete", fake_complete)
    monkeypatch.setattr(orchestrator, "_is_training_complete", fake_complete)

    assert hardware._select_training_slots_for_count([face, side], 1, 5) == [0]


def test_select_training_slots_for_count_rejects_out_of_range(tmp_path: Path):
    with pytest.raises(ValueError, match="--n must be between"):
        hardware._select_training_slots_for_count([tmp_path / "LP_FaceCam_default"], 6, 5)


def test_training_complete_accepts_checkpoint_without_status(tmp_path: Path):
    output_dir = tmp_path / "model_0" / "FaceCam"
    ckpt_dir = output_dir / "tb_logs" / "test" / "version_0" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (output_dir / "config.yaml").write_text("training:\n  max_epochs: 2\n", encoding="utf-8")
    (ckpt_dir / "epoch=1-step=2-best.ckpt").touch()
    
    metrics_csv = output_dir / "metrics.csv"
    metrics_csv.write_text("epoch\n0\n1\n", encoding="utf-8")

    assert hardware._is_training_complete(output_dir) is True


def test_training_seeds_are_distinct_persisted_and_reused(monkeypatch, tmp_path: Path):
    from behavior_pipeline.pipeline.steps import lp as lp_steps

    random_values = iter([10, 20, 30, 40])
    monkeypatch.setattr(lp_steps.secrets, "randbelow", lambda upper: next(random_values))

    model_root = tmp_path / "outputs" / "default" / "single"
    slot_0 = lp_steps._load_or_create_slot_training_seeds(model_root, 0)
    slot_1 = lp_steps._load_or_create_slot_training_seeds(model_root, 1)
    reused_slot_0 = lp_steps._load_or_create_slot_training_seeds(model_root, 0)

    assert slot_0 == {"rng_seed_data_pt": 11, "rng_seed_model_pt": 21}
    assert slot_1 == {"rng_seed_data_pt": 31, "rng_seed_model_pt": 41}
    assert reused_slot_0 == slot_0
    assert set(slot_0.values()).isdisjoint(slot_1.values())

    manifest = json.loads((model_root / "training_seeds.json").read_text(encoding="utf-8"))
    assert manifest == {
        "version": 1,
        "slots": {
            "model_0": slot_0,
            "model_1": slot_1,
        },
    }


def test_train_dispatch_resolves_litpose_without_shutil_scope_error(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    lp_project = projects_root / "LP_FaceCam_default"
    lp_project.mkdir(parents=True)
    lp_config = lp_project / "config.yaml"
    lp_config.write_text("training:\n  max_epochs: 1\n", encoding="utf-8")

    popen_calls = []

    class FakeProc:
        args = ["litpose", "train"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        popen_calls.append(cmd)
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator, "_is_training_complete", lambda path: False)
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
    }
    paths = {
        "analysis_root": tmp_path,
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("train", cfg, paths, tmp_path, force="0") is True
    assert popen_calls
    assert popen_calls[0][1:4] == [
        "-m",
        "behavior_pipeline.pipeline.lp_train_skip_eval",
        str(lp_config),
    ]
    assert str(lp_config) in popen_calls[0]
    assert "--overrides" in popen_calls[0]
    assert "eval.predict_vids_after_training=false" in popen_calls[0]
    assert "eval.save_vids_after_training=false" in popen_calls[0]
    seed_manifest = json.loads(
        (tmp_path / "outputs" / "default" / "single" / "training_seeds.json").read_text(
            encoding="utf-8"
        )
    )
    seeds = seed_manifest["slots"]["model_0"]
    assert f"training.rng_seed_data_pt={seeds['rng_seed_data_pt']}" in popen_calls[0]
    assert f"training.rng_seed_model_pt={seeds['rng_seed_model_pt']}" in popen_calls[0]


def test_train_multiview_uses_unified_project_and_model_root(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    mv_project = projects_root / "multiview" / "LP_Multiview_test1_mv"
    mv_project.mkdir(parents=True)
    lp_config = mv_project / "config.yaml"
    lp_config.write_text("training:\n  max_epochs: 1\n", encoding="utf-8")

    popen_calls = []

    class FakeProc:
        args = ["litpose", "train"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        popen_calls.append(cmd)
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator, "_is_training_complete", lambda path: False)
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    cfg = {
        "paths": {"model_tag": "test1_mv", "active_analysis_root": "default"},
        "lightning_pose": {"multiview": True},
        "cameras": ["FaceCam", "SideCam"],
        "reference_camera": "SideCam",
    }
    paths = {
        "analysis_root": tmp_path,
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("train", cfg, paths, tmp_path, force="0") is True
    assert len(popen_calls) == 1
    assert str(lp_config) in popen_calls[0]
    assert popen_calls[0][popen_calls[0].index("--output_dir") + 1] == str(
        tmp_path / "outputs" / "test1_mv" / "multiview" / "model_0"
    )


def test_predict_fails_when_no_completed_model_slots(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()

    trial_dir = tmp_path / "run" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    with pytest.raises(RuntimeError, match="No completed model slots"):
        orchestrator._dispatch("predict", cfg, paths, tmp_path)


def test_predict_bare_force_runs_all_completed_slots_with_internal_launcher(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    outputs_root = tmp_path / "outputs"

    for slot in (0, 1):
        model_dir = outputs_root / "default" / "single" / f"model_{slot}" / "FaceCam"
        model_dir.mkdir(parents=True)
        (model_dir / "config.yaml").write_text("data:\n  keypoint_names: [a, b]\n", encoding="utf-8")
        (model_dir / "train_status.json").write_text(
            '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
            encoding="utf-8",
        )
        (model_dir / "model.ckpt").touch()

    trial_dir = tmp_path / "run" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()

    popen_calls = []
    popen_envs = []
    output_dirs = []

    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        popen_calls.append(cmd)
        popen_envs.append(env)
        out_idx = cmd.index("--output_dirs")
        end_idx = cmd.index("--skip_viz") if "--skip_viz" in cmd else len(cmd)
        video_paths = [Path(p) for p in cmd[4:out_idx]]
        out_paths = [Path(p) for p in cmd[out_idx + 1 : end_idx]]
        for vp, od in zip(video_paths, out_paths):
            output_dirs.append(od)
            od.mkdir(parents=True, exist_ok=True)
            _fake_prediction(od, vp)
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("predict", cfg, paths, tmp_path, force=True) is True
    assert len(popen_calls) == 2
    assert any("model_0" in " ".join(cmd) for cmd in popen_calls)
    assert any("model_1" in " ".join(cmd) for cmd in popen_calls)
    assert all(env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1" for env in popen_envs)
    assert all("video_preds_trial_01_" in path.name for path in output_dirs)
    for cmd in popen_calls:
        assert cmd[1:3] == ["-m", "behavior_pipeline.pipeline.lp_predict_video"]
        assert "--skip_viz" in cmd
        assert "--output_dirs" in cmd
        assert "--overrides" not in cmd
        assert not any(part.startswith("+eval.predict_vids_dir=") for part in cmd)


def test_predict_multiview_uses_shared_model_root_for_all_cameras(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    outputs_root = tmp_path / "outputs"
    model_dir = outputs_root / "test1_mv" / "multiview" / "model_0"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("data:\n  keypoint_names: [a]\n", encoding="utf-8")
    (model_dir / "train_status.json").write_text(
        '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
        encoding="utf-8",
    )
    (model_dir / "model.ckpt").touch()

    trial_dir = tmp_path / "run" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    (trial_dir / "SideCam.mp4").touch()

    popen_calls = []

    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        popen_calls.append(cmd)
        out_idx = cmd.index("--output_dirs")
        end_idx = cmd.index("--skip_viz") if "--skip_viz" in cmd else len(cmd)
        views = cmd[cmd.index("--views") + 1:]
        assert len(views) == 2
        videos = [Path(path) for path in cmd[4:out_idx]]
        directories = [Path(path) for path in cmd[out_idx + 1:end_idx]]
        assert len(directories) == 1
        output = directories[0]
        output.mkdir(parents=True, exist_ok=True)
        for view, video in zip(views, videos):
            _fake_prediction(output, video, f"prediction_{view}")
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.preflight.verify_trial_sync",
                        lambda *args: ({"status": "timestamps_verified"}, None))

    cfg = {
        "paths": {"model_tag": "test1_mv", "active_analysis_root": "default"},
        "lightning_pose": {"multiview": True},
        "cameras": ["FaceCam", "SideCam"],
        "reference_camera": "SideCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("predict", cfg, paths, tmp_path, force=True) is True
    assert len(popen_calls) == 1
    assert all(cmd[3] == str(model_dir) for cmd in popen_calls)
    assert (trial_dir / "predictions" / "test1_mv" / "model_0" / "FaceCam.csv").exists()
    assert (trial_dir / "predictions" / "test1_mv" / "model_0" / "SideCam.csv").exists()


def test_predict_fails_when_subprocess_creates_no_csv(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    outputs_root = tmp_path / "outputs"
    model_dir = outputs_root / "default" / "single" / "model_0" / "FaceCam"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("data:\n  keypoint_names: [a]\n", encoding="utf-8")
    (model_dir / "train_status.json").write_text(
        '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
        encoding="utf-8",
    )
    (model_dir / "model.ckpt").touch()

    trial_dir = tmp_path / "run" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()

    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator.subprocess, "Popen", lambda *args, **kwargs: FakeProc())
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    with pytest.raises(RuntimeError, match="CSV not found:.*Log:"):
        orchestrator._dispatch("predict", cfg, paths, tmp_path, force=True)


def test_predict_logs_failed_subprocess_and_limits_concurrency(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    outputs_root = tmp_path / "outputs"
    model_dir = outputs_root / "default" / "single" / "model_0" / "FaceCam"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("data:\n  keypoint_names: [a]\n", encoding="utf-8")
    (model_dir / "train_status.json").write_text(
        '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
        encoding="utf-8",
    )
    (model_dir / "model.ckpt").touch()

    trial_dir = tmp_path / "run" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()

    active_counts = []

    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 1

        def __init__(self):
            active_counts.append(1)

        def poll(self):
            return 1

        def wait(self):
            return 1

        def terminate(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        stdout.write("lp failure details\n")
        stdout.flush()
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    with pytest.raises(RuntimeError, match="Log:"):
        orchestrator._dispatch("predict", cfg, paths, tmp_path, force=True)

    log_file = model_dir / "prediction_logs" / next((model_dir / "prediction_logs").iterdir()).name
    assert log_file.read_text(encoding="utf-8") == "lp failure details\n"
    assert max(active_counts) == 1


def test_predict_default_concurrency_waits_for_active_process(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    outputs_root = tmp_path / "outputs"
    model_dir = outputs_root / "default" / "single" / "model_0" / "FaceCam"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("data:\n  keypoint_names: [a]\n", encoding="utf-8")
    (model_dir / "train_status.json").write_text(
        '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
        encoding="utf-8",
    )
    (model_dir / "model.ckpt").touch()

    run_root = tmp_path / "run"
    for name in ("trial_01", "trial_02"):
        trial_dir = run_root / name
        trial_dir.mkdir(parents=True)
        (trial_dir / "FaceCam.mp4").touch()

    active = 0
    max_active = 0
    poll_events = []

    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 0

        def __init__(self):
            self._first_poll = True

        def poll(self):
            nonlocal active
            if self._first_poll:
                self._first_poll = False
                poll_events.append("active")
                return None
            if active:
                active -= 1
            poll_events.append("done")
            return 0

        def wait(self):
            nonlocal active
            if active:
                active -= 1
            return 0

        def terminate(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        nonlocal active, max_active
        out_idx = cmd.index("--output_dirs")
        end_idx = cmd.index("--skip_viz") if "--skip_viz" in cmd else len(cmd)
        for vp, od in zip([Path(p) for p in cmd[4:out_idx]], [Path(p) for p in cmd[out_idx + 1 : end_idx]]):
            od.mkdir(parents=True, exist_ok=True)
            _fake_prediction(od, vp)
        active += 1
        max_active = max(max_active, active)
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
    }
    paths = {
        "analysis_root": run_root,
        "projects_root": projects_root,
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("predict", cfg, paths, tmp_path, force=True) is True
    assert max_active == 1
    assert poll_events[:2] == ["active", "done"]


def test_predict_uses_relative_path_slug_for_duplicate_trial_names(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    outputs_root = tmp_path / "outputs"
    model_dir = outputs_root / "default" / "single" / "model_0" / "FaceCam"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("data:\n  keypoint_names: [a]\n", encoding="utf-8")
    (model_dir / "train_status.json").write_text(
        '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
        encoding="utf-8",
    )
    (model_dir / "model.ckpt").touch()

    run_root = tmp_path / "run"
    for parent in ("mouse_a", "mouse_b"):
        trial_dir = run_root / parent / "trial_01"
        trial_dir.mkdir(parents=True)
        (trial_dir / "FaceCam.mp4").touch()

    output_dirs = []

    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        out_idx = cmd.index("--output_dirs")
        end_idx = cmd.index("--skip_viz") if "--skip_viz" in cmd else len(cmd)
        for vp, od in zip([Path(p) for p in cmd[4:out_idx]], [Path(p) for p in cmd[out_idx + 1 : end_idx]]):
            output_dirs.append(od)
            od.mkdir(parents=True, exist_ok=True)
            _fake_prediction(od, vp)
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
    }
    paths = {
        "analysis_root": run_root,
        "projects_root": projects_root,
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("predict", cfg, paths, tmp_path, force=True) is True
    names = [path.name for path in output_dirs]
    assert len(names) == 2
    assert len(set(names)) == 2
    assert any("mouse_a__trial_01" in name for name in names)
    assert any("mouse_b__trial_01" in name for name in names)


def test_predict_respects_configured_trial_subset(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    outputs_root = tmp_path / "outputs"
    model_dir = outputs_root / "default" / "single" / "model_0" / "FaceCam"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("data:\n  keypoint_names: [a]\n", encoding="utf-8")
    (model_dir / "train_status.json").write_text(
        '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
        encoding="utf-8",
    )
    (model_dir / "model.ckpt").touch()

    run_root = tmp_path / "run"
    for trial_name in ("trial_01", "trial_02", "trial_03"):
        trial_dir = run_root / trial_name
        trial_dir.mkdir(parents=True)
        (trial_dir / "FaceCam.mp4").touch()

    predicted_videos = []

    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        out_idx = cmd.index("--output_dirs")
        end_idx = cmd.index("--skip_viz") if "--skip_viz" in cmd else len(cmd)
        for vp, od in zip([Path(p) for p in cmd[4:out_idx]], [Path(p) for p in cmd[out_idx + 1 : end_idx]]):
            predicted_videos.append(vp.parent.name)
            od.mkdir(parents=True, exist_ok=True)
            _fake_prediction(od, vp)
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    cfg = {
        "paths": {
            "active_analysis_root": "default",
            "selected_trials": ["trial_01", "trial_03"],
        },
        "cameras": ["FaceCam"],
        "reference_camera": "FaceCam",
    }
    paths = {
        "analysis_root": run_root,
        "projects_root": projects_root,
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("predict", cfg, paths, tmp_path, force=True) is True
    assert predicted_videos == ["trial_01", "trial_03"]
    assert not (run_root / "trial_02" / "predictions").exists()


def test_predict_mirrorside_fallback_saves_camera_named_csv(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    outputs_root = tmp_path / "outputs"
    model_dir = outputs_root / "default" / "single" / "model_0" / "MirrorSideCam"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("data:\n  keypoint_names: [a]\n", encoding="utf-8")
    (model_dir / "train_status.json").write_text(
        '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
        encoding="utf-8",
    )
    (model_dir / "model.ckpt").touch()

    trial_dir = tmp_path / "run" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "SideCam.mp4").touch()

    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        out_idx = cmd.index("--output_dirs")
        end_idx = cmd.index("--skip_viz") if "--skip_viz" in cmd else len(cmd)
        for vp, od in zip([Path(p) for p in cmd[4:out_idx]], [Path(p) for p in cmd[out_idx + 1 : end_idx]]):
            od.mkdir(parents=True, exist_ok=True)
            _fake_prediction(od, vp)
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["MirrorSideCam"],
        "reference_camera": "SideCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("predict", cfg, paths, tmp_path, force=True) is True
    assert (
        trial_dir
        / "predictions"
        / "default"
        / "model_0"
        / "MirrorSideCam.csv"
    ).exists()


def test_label_videos_dispatches_to_overlay_renderer(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    trial_dir = tmp_path / "run" / "trial_01"
    pred_dir = trial_dir / "predictions" / "default"
    pred_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    (pred_dir / "FaceCam.csv").write_text("predictions\n", encoding="utf-8")
    (pred_dir / "FaceCam_eks.csv").write_text("eks\n", encoding="utf-8")
    for slot in (0, 1):
        slot_dir = pred_dir / f"model_{slot}"
        slot_dir.mkdir()
        (slot_dir / "FaceCam.csv").write_text(f"slot-{slot}\n", encoding="utf-8")

    from behavior_pipeline.pipeline import postprocess

    calls = []

    def fake_overlay_label_layers(**kwargs):
        Path(kwargs["output_path"]).write_bytes(b"rendered-overlay")
        calls.append(kwargs)

    monkeypatch.setattr(postprocess, "overlay_label_layers", fake_overlay_label_layers)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "SideCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("label-videos", cfg, paths, tmp_path, force=True) is True
    assert len(calls) == 1
    assert calls[0]["video_path"] == trial_dir / "FaceCam.mp4"
    expected_out = trial_dir / "labeled_videos" / "FaceCam_eks_raw_models_labeled_default_singleview_ens2.mp4"
    assert Path(calls[0]["output_path"]).name == expected_out.name
    assert expected_out.read_bytes() == b"rendered-overlay"
    assert expected_out.with_suffix(".metadata.json").is_file()
    assert [layer["label"] for layer in calls[0]["layers"]] == ["EKS", "model_0", "model_1"]
    assert [layer["csv_path"] for layer in calls[0]["layers"]] == [
        pred_dir / "FaceCam_eks.csv",
        pred_dir / "model_0" / "FaceCam.csv",
        pred_dir / "model_1" / "FaceCam.csv",
    ]


def test_label_videos_uses_eks_provenance_slot_count(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    trial_dir = tmp_path / "run" / "trial_01"
    pred_dir = trial_dir / "predictions" / "tag with spaces"
    pred_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    (pred_dir / "FaceCam.csv").write_text("predictions\n", encoding="utf-8")
    (pred_dir / "FaceCam_eks.csv").write_text("eks\n", encoding="utf-8")
    for slot in (0, 2):
        slot_dir = pred_dir / f"model_{slot}"
        slot_dir.mkdir()
        (slot_dir / "FaceCam.csv").write_text(f"slot-{slot}\n", encoding="utf-8")
    (pred_dir / "FaceCam_eks_model_provenance.txt").write_text(
        "Model Tag: tag with spaces\n"
        "Camera: FaceCam\n"
        "Slots Used: model_0, model_2\n",
        encoding="utf-8",
    )

    from behavior_pipeline.pipeline import postprocess

    calls = []

    def fake_overlay_label_layers(**kwargs):
        Path(kwargs["output_path"]).write_bytes(b"rendered-overlay")
        calls.append(kwargs)

    monkeypatch.setattr(postprocess, "overlay_label_layers", fake_overlay_label_layers)

    cfg = {
        "paths": {"model_tag": "tag with spaces", "active_analysis_root": "default"},
        "lightning_pose": {"multiview": True},
        "cameras": ["FaceCam"],
        "reference_camera": "SideCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("label-videos", cfg, paths, tmp_path, force=True) is True
    assert len(calls) == 1
    expected_out = trial_dir / "labeled_videos" / "FaceCam_eks_raw_models_labeled_tag_with_spaces_multiview_ens2.mp4"
    assert Path(calls[0]["output_path"]).name == expected_out.name
    assert expected_out.read_bytes() == b"rendered-overlay"
    assert expected_out.with_suffix(".metadata.json").is_file()
    assert [layer["label"] for layer in calls[0]["layers"]] == ["EKS", "model_0", "model_2"]


def test_label_videos_legacy_eks_without_provenance_uses_ens1(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    trial_dir = tmp_path / "run" / "trial_01"
    pred_dir = trial_dir / "predictions" / "default"
    pred_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    (pred_dir / "FaceCam.csv").write_text("predictions\n", encoding="utf-8")
    (pred_dir / "FaceCam_eks.csv").write_text("eks\n", encoding="utf-8")

    from behavior_pipeline.pipeline import postprocess

    calls = []

    def fake_overlay_label_layers(**kwargs):
        Path(kwargs["output_path"]).write_bytes(b"rendered-overlay")
        calls.append(kwargs)

    monkeypatch.setattr(postprocess, "overlay_label_layers", fake_overlay_label_layers)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "SideCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("label-videos", cfg, paths, tmp_path, force=True) is True
    assert len(calls) == 1
    expected_out = trial_dir / "labeled_videos" / "FaceCam_eks_raw_models_labeled_default_singleview_ens1.mp4"
    assert Path(calls[0]["output_path"]).name == expected_out.name
    assert expected_out.read_bytes() == b"rendered-overlay"
    assert calls[0]["layers"] == [
        {"csv_path": pred_dir / "FaceCam_eks.csv", "label": "EKS", "kind": "eks"},
        {"csv_path": pred_dir / "FaceCam.csv", "label": "raw", "kind": "raw"},
    ]


def test_label_videos_fails_when_no_top_level_predictions(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    trial_dir = tmp_path / "run" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    (trial_dir / "FaceCam.csv").write_text("other-run\n", encoding="utf-8")
    (trial_dir / "FaceCam_eks.csv").write_text("other-run-eks\n", encoding="utf-8")

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "SideCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    with pytest.raises(FileNotFoundError, match="Run `behavior-pipeline step eks` first"):
        orchestrator._dispatch("label-videos", cfg, paths, tmp_path, force=True)


def test_eks_selected_slots_writes_sidecars_and_resolved_provenance(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    trial_dir = tmp_path / "run" / "trial_01"
    pred_dir = trial_dir / "predictions" / "default"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()

    for slot in (0, 1, 2):
        slot_dir = pred_dir / f"model_{slot}"
        slot_dir.mkdir(parents=True)
        write_prediction(slot_dir / "FaceCam.csv", values=[[slot, 2, 0.9], [slot, 3, 0.9]])

    calls = {}

    def fake_smooth_ensemble_pose_csvs(input_csvs, ensemble_raw_csv, output_csv, smooth_param):
        calls["input_csvs"] = [Path(path) for path in input_csvs]
        calls["ensemble_raw_csv"] = Path(ensemble_raw_csv)
        calls["output_csv"] = Path(output_csv)
        calls["smooth_param"] = smooth_param
        Path(ensemble_raw_csv).write_text("ensemble\n", encoding="utf-8")
        Path(output_csv).write_text("eks\n", encoding="utf-8")

    from behavior_pipeline.pipeline import eks_smoother

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(eks_smoother, "smooth_ensemble_pose_csvs", fake_smooth_ensemble_pose_csvs)
    monkeypatch.setattr(eks_smoother, "PANINSKI_EKS_FUNCTION", "eks.singlecam_smoother.ensemble_kalman_smoother_singlecam")

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "SideCam",
        "lightning_pose": {"smooth_param": 0.25, "eks_workers": 1},
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("eks", cfg, paths, tmp_path, force="0,2") is True

    assert [(path.parent.name, path.name) for path in calls["input_csvs"]] == [
        ("model_0", "FaceCam_eks_input.csv"), ("model_2", "FaceCam_eks_input.csv"),
    ]
    assert calls["ensemble_raw_csv"].name == "FaceCam.csv"
    assert calls["output_csv"].name == "FaceCam_eks.csv"
    assert calls["smooth_param"] == 0.25
    for slot in (0, 2):
        slot_dir = pred_dir / f"model_{slot}"
        assert (slot_dir / "FaceCam_eks_input.csv").read_bytes() == (slot_dir / "FaceCam.csv").read_bytes()
    assert not (pred_dir / "model_1" / "FaceCam_eks_input.csv").exists()

    provenance = (pred_dir / "FaceCam_eks_model_provenance.txt").read_text(encoding="utf-8")
    assert f"Trial: {trial_dir.resolve()}" in provenance
    assert "Model Tag: default" in provenance
    assert "Camera: FaceCam" in provenance
    assert "Selected Slots: model_0, model_2" in provenance
    assert "Slots Used: model_0, model_2" in provenance
    assert "Official EKS Function: eks.singlecam_smoother.ensemble_kalman_smoother_singlecam" in provenance
    assert "Smooth Param: 0.25" in provenance
    assert str((pred_dir / "model_0" / "FaceCam.csv").resolve()) in provenance
    assert str((pred_dir / "model_0" / "FaceCam_eks_input.csv").resolve()) in provenance
    assert str((pred_dir / "model_2" / "FaceCam.csv").resolve()) in provenance
    assert str((pred_dir / "model_2" / "FaceCam_eks_input.csv").resolve()) in provenance


def test_eks_fails_when_no_outputs_are_written(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    trial_dir = tmp_path / "run" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam"],
        "reference_camera": "SideCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    with pytest.raises(RuntimeError, match="No ensemble prediction slots"):
        orchestrator._dispatch("eks", cfg, paths, tmp_path, force=True)


def test_eks_rejects_missing_camera_without_publishing_partial_results(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    trial_dir = tmp_path / "run" / "trial_01"
    pred_dir = trial_dir / "predictions" / "default"
    slot_dir = pred_dir / "model_0"
    slot_dir.mkdir(parents=True)
    (slot_dir / "FaceCam.csv").write_text("predictions\n", encoding="utf-8")
    (trial_dir / "FaceCam.mp4").touch()

    def fake_smooth_ensemble_pose_csvs(input_csvs, ensemble_raw_csv, output_csv, smooth_param):
        Path(ensemble_raw_csv).write_text("ensemble\n", encoding="utf-8")
        Path(output_csv).write_text("eks\n", encoding="utf-8")

    from behavior_pipeline.pipeline import eks_smoother

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(eks_smoother, "smooth_ensemble_pose_csvs", fake_smooth_ensemble_pose_csvs)

    cfg = {
        "paths": {"active_analysis_root": "default"},
        "lightning_pose": {"eks_workers": 1},
        "cameras": ["FaceCam", "FrontCam"],
        "reference_camera": "SideCam",
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    with pytest.raises(RuntimeError, match="Missing or stale ensemble prediction"):
        orchestrator._dispatch("eks", cfg, paths, tmp_path, force=True)
    assert not (pred_dir / "FaceCam_eks.csv").exists()
    assert not (pred_dir / "FrontCam_eks.csv").exists()


def _write_pose2d_inputs(directory, indices=(0, 1)):
    import cv2
    import numpy as np
    import pandas as pd

    trial_dir = directory.parents[1]
    for camera in ("FaceCam", "SideCam"):
        video_path = trial_dir / f"{camera}.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))
        assert writer.isOpened()
        try:
            for idx in indices:
                writer.write(np.full((480, 640, 3), int(idx) * 10, dtype=np.uint8))
        finally:
            writer.release()

    columns = pd.MultiIndex.from_product(
        [["RAW"], ["head_bar"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    for camera in ("FaceCam", "SideCam"):
        pd.DataFrame([[float(index), 0.0, 0.99] for index in indices],
                     index=indices, columns=columns).to_hdf(directory / f"trial_01{camera}.h5", key="df_with_missing")


def _make_anipose_project(root: Path) -> Path:
    project_root = root / "AniposeProject"
    calibration_dir = project_root / "calibration"
    calibration_dir.mkdir(parents=True)
    (project_root / "config.toml").write_text(
        'project_name = "mouse_trial"\n'
        "nesting = 0\n\n"
        "[pipeline]\n"
        'videos = "videos"\n\n'
        "[triangulation]\n"
        'cam_regex = "(FaceCam|FrontCam|SideCam|MirrorSideCam)"\n'
        "score_threshold = 0.6\n",
        encoding="utf-8",
    )
    (calibration_dir / "calibration.toml").write_text(
        "".join(f'[cam_{index}]\nname = "{camera}"\nsize = [640, 480]\n'
                f'matrix = [[800,0,320],[0,800,240],[0,0,1]]\ndistortions = [0,0,0,0,0]\n'
                f'rotation = [0,0,0]\ntranslation = [{-100 * index},0,0]\n'
                for index, camera in enumerate(("FaceCam", "SideCam"))), encoding="utf-8",
    )
    return project_root


def _patch_anipose_cli(monkeypatch, anipose_handler):
    real_which = shutil.which
    real_run = orchestrator.subprocess.run

    def fake_which(name):
        if "anipose" in str(name).lower():
            return f"/fake/{name}"
        return real_which(name)

    def fake_subprocess_run(cmd, *args, **kwargs):
        if cmd and "anipose" in Path(str(cmd[0])).name.lower():
            return anipose_handler(cmd, kwargs.get("cwd"), kwargs.get("check"))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", fake_which)
    monkeypatch.setattr(orchestrator.subprocess, "run", fake_subprocess_run)


def _triangulate_cfg_and_paths(tmp_path: Path, calibration_root: Path) -> tuple[dict, dict]:
    projects_root = tmp_path / "projects"
    projects_root.mkdir(exist_ok=True)
    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["FaceCam", "SideCam"],
        "reference_camera": "SideCam",
        "sync": {"mode": "video_only", "externally_synchronized": True},
    }
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": calibration_root,
    }
    return cfg, paths


def test_triangulate_patches_config_and_accepts_per_trial_pose3d(monkeypatch, tmp_path: Path):
    anipose_project = _make_anipose_project(tmp_path)
    trial_dir = tmp_path / "run" / "trial_01"
    pose2d_dir = trial_dir / "pose-2d" / "default"
    pose2d_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    _write_pose2d_inputs(pose2d_dir)

    from behavior_pipeline.pipeline.steps import anipose

    staged = {}

    def fake_run(cmd, cwd, check):
        staged.update(anipose._load_toml_file(Path(cwd) / "config.toml"))
        assert (Path(cwd) / "calibration" / "calibration.toml").exists()

        assert cmd[-1] == "triangulate"
        pose3d_dir = Path(cwd) / "trial_01" / "pose-3d" / "default"
        pose3d_dir.mkdir(parents=True)
        (pose3d_dir / "trial_01.csv").write_text(
            "fnum,head_bar_x,head_bar_y,head_bar_z,head_bar_error,head_bar_ncams,head_bar_score\n"
            "0,1,2,3,0.4,2,0.98\n1,2,3,4,0.5,2,0.97\n",
            encoding="utf-8",
        )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    _patch_anipose_cli(monkeypatch, fake_run)

    cfg, paths = _triangulate_cfg_and_paths(tmp_path, anipose_project)

    assert orchestrator._dispatch("triangulate", cfg, paths, tmp_path, force=True) is True

    target_config = staged
    assert target_config["nesting"] == 1
    assert target_config["pipeline"]["pose_2d"] == "pose-2d/default"
    assert target_config["pipeline"]["pose_3d"] == "pose-3d/default"
    assert target_config["pipeline"]["calibration_results"] == "calibration"
    assert target_config["pipeline"]["videos_raw"] == "."
    assert target_config["triangulation"]["cam_regex"] == "(FaceCam|FrontCam|SideCam|MirrorSideCam)"
    assert not (paths["analysis_root"] / "config.toml").exists()
    assert (trial_dir / "pose-3d" / "default" / "trial_01.csv").is_file()


def test_triangulate_applies_configured_score_threshold(monkeypatch, tmp_path: Path):
    anipose_project = _make_anipose_project(tmp_path)
    trial_dir = tmp_path / "run" / "trial_01"
    pose2d_dir = trial_dir / "pose-2d" / "default"
    pose2d_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    _write_pose2d_inputs(pose2d_dir)

    from behavior_pipeline.pipeline.steps import anipose

    staged = {}

    def fake_run(cmd, cwd, check):
        staged.update(anipose._load_toml_file(Path(cwd) / "config.toml"))
        assert (Path(cwd) / "calibration" / "calibration.toml").exists()

        pose3d_dir = Path(cwd) / "trial_01" / "pose-3d" / "default"
        pose3d_dir.mkdir(parents=True)
        (pose3d_dir / "trial_01.csv").write_text(
            "fnum,head_bar_x,head_bar_y,head_bar_z,head_bar_error,head_bar_ncams,head_bar_score\n"
            "0,1,2,3,0.4,2,0.98\n1,2,3,4,0.5,2,0.97\n",
            encoding="utf-8",
        )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    _patch_anipose_cli(monkeypatch, fake_run)

    cfg, paths = _triangulate_cfg_and_paths(tmp_path, anipose_project)
    cfg["anipose"] = {"triangulation": {"score_threshold": 0.0001}}

    assert orchestrator._dispatch("triangulate", cfg, paths, tmp_path, force=True) is True

    target_config = staged
    assert target_config["triangulation"]["score_threshold"] == 0.0001


def test_triangulate_force_keeps_previous_results_during_anipose(monkeypatch, tmp_path: Path):
    anipose_project = _make_anipose_project(tmp_path)
    trial_dir = tmp_path / "run" / "trial_01"
    pose2d_dir = trial_dir / "pose-2d" / "default"
    pose3d_dir = trial_dir / "pose-3d" / "default"
    pose2d_dir.mkdir(parents=True)
    pose3d_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    _write_pose2d_inputs(pose2d_dir)
    stale_csv = pose3d_dir / "trial_01.csv"
    stale_csv.write_text("head_bar_x,head_bar_y,head_bar_z\n,,\n", encoding="utf-8")
    (pose3d_dir / "trial_01.metadata.json").write_text("{}", encoding="utf-8")

    def fake_run(cmd, cwd, check):
        fresh_csv = Path(cwd) / "trial_01" / "pose-3d" / "default" / "trial_01.csv"
        assert stale_csv.exists()
        assert not fresh_csv.exists()
        assert not fresh_csv.with_name("trial_01.metadata.json").exists()
        fresh_csv.parent.mkdir(parents=True, exist_ok=True)
        fresh_csv.write_text(
            "fnum,head_bar_x,head_bar_y,head_bar_z,head_bar_error,head_bar_ncams,head_bar_score\n"
            "0,1,2,3,0.4,2,0.98\n1,2,3,4,0.5,2,0.97\n",
            encoding="utf-8",
        )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    _patch_anipose_cli(monkeypatch, fake_run)

    cfg, paths = _triangulate_cfg_and_paths(tmp_path, anipose_project)

    assert orchestrator._dispatch("triangulate", cfg, paths, tmp_path, force=True) is True
    assert "1.0,2.0,3.0" in stale_csv.read_text(encoding="utf-8")
    assert (pose3d_dir / "trial_01.metadata.json").exists()


def test_triangulation_publication_restores_previous_sidecar_when_csv_is_locked(tmp_path, monkeypatch):
    from behavior_pipeline.utils import file_io

    trial = tmp_path / "pose-3d"
    trial.mkdir()
    live_csv = trial / "result.csv"
    live_sidecar = trial / "result.metadata.json"
    live_csv.write_bytes(b"previous coordinates")
    live_sidecar.write_bytes(b"previous provenance")
    new_csv = tmp_path / live_csv.name
    new_sidecar = tmp_path / live_sidecar.name
    new_csv.write_bytes(b"new coordinates")
    new_sidecar.write_bytes(b"new provenance")
    replace = file_io.replace_preserving_access

    def deny_csv_replacement(self, target):
        if target == live_csv:
            raise PermissionError("result is locked")
        return replace(self, target)

    monkeypatch.setattr(file_io, "replace_preserving_access", deny_csv_replacement)
    with pytest.raises(PermissionError, match="result is locked"):
        file_io.publish_files({new_sidecar: live_sidecar, new_csv: live_csv}, trial)
    assert live_csv.read_bytes() == b"previous coordinates"
    assert live_sidecar.read_bytes() == b"previous provenance"


def test_triangulate_fails_without_per_trial_pose2d(monkeypatch, tmp_path: Path):
    anipose_project = _make_anipose_project(tmp_path)
    trial_dir = tmp_path / "run" / "trial_01"
    trial_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)

    cfg, paths = _triangulate_cfg_and_paths(tmp_path, anipose_project)

    with pytest.raises(RuntimeError, match="Run `behavior-pipeline step eks2anipose`"):
        orchestrator._dispatch("triangulate", cfg, paths, tmp_path, force=True)


def test_triangulate_fails_when_anipose_writes_no_pose3d(monkeypatch, tmp_path: Path):
    anipose_project = _make_anipose_project(tmp_path)
    trial_dir = tmp_path / "run" / "trial_01"
    pose2d_dir = trial_dir / "pose-2d" / "default"
    pose2d_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    _write_pose2d_inputs(pose2d_dir)

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    _patch_anipose_cli(monkeypatch, lambda cmd, cwd, check: None)

    cfg, paths = _triangulate_cfg_and_paths(tmp_path, anipose_project)

    with pytest.raises(RuntimeError, match="produced no per-trial pose-3d CSV"):
        orchestrator._dispatch("triangulate", cfg, paths, tmp_path, force=True)


def test_triangulate_fails_when_pose3d_has_no_finite_bodyparts(monkeypatch, tmp_path: Path):
    import pandas as pd

    anipose_project = _make_anipose_project(tmp_path)
    trial_dir = tmp_path / "run" / "trial_01"
    pose2d_dir = trial_dir / "pose-2d" / "default"
    pose2d_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()

    _write_pose2d_inputs(pose2d_dir)

    def fake_run(cmd, cwd, check):
        pose3d_dir = Path(cwd) / "trial_01" / "pose-3d" / "default"
        pose3d_dir.mkdir(parents=True)
        (pose3d_dir / "trial_01.csv").write_text(
            "fnum,head_bar_x,head_bar_y,head_bar_z,head_bar_error,head_bar_ncams,head_bar_score\n"
            "0,,,,,,\n1,,,,,,\n",
            encoding="utf-8",
        )

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.dlc._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.eks._require_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.anipose._require_env", lambda *args, **kwargs: None)
    _patch_anipose_cli(monkeypatch, fake_run)

    cfg, paths = _triangulate_cfg_and_paths(tmp_path, anipose_project)

    with pytest.raises(RuntimeError, match="Insufficient finite XYZ coverage"):
        orchestrator._dispatch("triangulate", cfg, paths, tmp_path, force=True)


def test_visualize_3d_discovers_per_trial_pose3d(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    trial_dir = tmp_path / "run" / "trial_01"
    pose3d_dir = trial_dir / "pose-3d" / "default"
    pose3d_dir.mkdir(parents=True)
    (trial_dir / "FaceCam.mp4").touch()
    csv_path = pose3d_dir / "trial_01.csv"
    csv_path.write_text("x,y,z\n1,2,3\n", encoding="utf-8")

    from behavior_pipeline.analytics import kinematics

    calls = []

    def fake_plot_3d_trajectory(
        input_csv,
        out_dir,
        parallel,
        n_workers,
        trail_len,
        static_only=False,
        static_output_path=None,
        video_output_path=None,
    ):
        calls.append(
            (
                Path(input_csv),
                parallel,
                n_workers,
                trail_len,
                static_only,
                Path(static_output_path),
                Path(video_output_path),
            )
        )

    monkeypatch.setattr(kinematics, "plot_3d_trajectory", fake_plot_3d_trajectory)

    cfg = {"paths": {"active_analysis_root": "default"}, "cameras": ["FaceCam"]}
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("visualize-3d", cfg, paths, tmp_path, force=True) is True
    assert calls == [
        (
            csv_path,
            True,
            None,
            230,
            False,
            tmp_path / "run" / "outputs" / "3D_trajectory" / "static_plots" / "date-unknown-date__experiment-unknown-experiment__trial-trial_01__camera-3D__tag-default__filter-eks__source-trial_01__static.png",
            tmp_path / "run" / "outputs" / "3D_trajectory" / "videos" / "date-unknown-date__experiment-unknown-experiment__trial-trial_01__camera-3D__tag-default__filter-eks__source-trial_01__trajectory.mp4",
        )
    ]


def test_visualize_3d_keeps_legacy_root_pose3d(monkeypatch, tmp_path: Path):
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    pose3d_dir = tmp_path / "run" / "pose-3d"
    pose3d_dir.mkdir(parents=True)
    csv_path = pose3d_dir / "legacy.csv"
    csv_path.write_text("x,y,z\n1,2,3\n", encoding="utf-8")

    from behavior_pipeline.analytics import kinematics

    calls = []
    monkeypatch.setattr(
        kinematics,
        "plot_3d_trajectory",
        lambda input_csv, out_dir, parallel, n_workers, trail_len, static_only=False, static_output_path=None, video_output_path=None: calls.append(
            (
                Path(input_csv),
                parallel,
                n_workers,
                trail_len,
                static_only,
                Path(static_output_path),
                Path(video_output_path),
            )
        ),
    )

    cfg = {"paths": {"active_analysis_root": "default"}, "cameras": ["FaceCam"]}
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": projects_root,
        "model_dir": tmp_path / "outputs",
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("visualize-3d", cfg, paths, tmp_path, force=True) is True
    assert calls == [
        (
            csv_path,
            True,
            None,
            230,
            False,
            tmp_path / "run" / "outputs" / "3D_trajectory" / "static_plots" / "date-unknown-date__experiment-unknown-experiment__trial-legacy__camera-3D__tag-default__filter-eks__source-legacy__static.png",
            tmp_path / "run" / "outputs" / "3D_trajectory" / "videos" / "date-unknown-date__experiment-unknown-experiment__trial-legacy__camera-3D__tag-default__filter-eks__source-legacy__trajectory.mp4",
        )
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Row 1 fix: TAG_STEPS use tag-scoped state keys
# ─────────────────────────────────────────────────────────────────────────────

def test_tag_step_uses_tag_scoped_state_key(monkeypatch, tmp_path: Path):
    """eks2anipose is in TAG_STEPS — state key must be 'eks2anipose:<tag>'."""
    monkeypatch.setattr(orchestrator, "_dispatch", lambda *args, **kwargs: True)

    cfg = {"paths": {"active_analysis_root": "my_tag"}}
    paths = {"analysis_root": tmp_path}
    state = {"steps": {}}

    orchestrator.run_step("eks2anipose", cfg, paths, state, tmp_path, force=False)
    assert state["steps"]["eks2anipose:my_tag"]["status"] == "done"


def test_non_tag_step_uses_bare_state_key(monkeypatch, tmp_path: Path):
    """dlc-setup is NOT in TAG_STEPS — state key must be just 'dlc-setup'."""
    seen_key = {}

    def fake_step_done(state, key):
        seen_key["key"] = key
        return True

    monkeypatch.setattr(orchestrator, "step_done", fake_step_done)
    monkeypatch.setattr(orchestrator, "_sentinel_exists", lambda step, paths, cfg: False)

    cfg = {"paths": {"active_analysis_root": "my_tag"}}
    paths = {"analysis_root": tmp_path}
    state = {"steps": {}}

    orchestrator.run_step("dlc-setup", cfg, paths, state, tmp_path, force=False)
    assert seen_key["key"] == "dlc-setup"


def test_changing_tag_forces_rerun_of_tag_step(monkeypatch, tmp_path: Path):
    """Switching active_analysis_root must NOT skip a TAG_STEPS step already done under a different tag."""
    dispatched = []

    monkeypatch.setattr(orchestrator, "_sentinel_exists", lambda step, paths, cfg: False)

    def fake_dispatch(step, cfg, paths, repo_root, **kwargs):
        dispatched.append(step)
        return True

    monkeypatch.setattr(orchestrator, "_dispatch", fake_dispatch)

    paths = {"analysis_root": tmp_path}
    state = {"steps": {}}

    # First run under tag "tag_a"
    cfg_a = {"paths": {"active_analysis_root": "tag_a"}}
    orchestrator.run_step("eks2anipose", cfg_a, paths, state, tmp_path, force=False)
    assert len(dispatched) == 1

    # Second run under tag "tag_b" — "eks2anipose:tag_b" is not in state → must dispatch
    cfg_b = {"paths": {"active_analysis_root": "tag_b"}}
    orchestrator.run_step("eks2anipose", cfg_b, paths, state, tmp_path, force=False)
    assert len(dispatched) == 2


def test_same_tag_revalidates_outputs_on_repeat(monkeypatch, tmp_path: Path):
    """If the same tag is active, a completed TAG_STEPS step must be skipped."""
    dispatched = []

    monkeypatch.setattr(orchestrator, "_sentinel_exists", lambda step, paths, cfg: False)

    def fake_dispatch(step, cfg, paths, repo_root, **kwargs):
        dispatched.append(step)
        return True

    monkeypatch.setattr(orchestrator, "_dispatch", fake_dispatch)

    paths = {"analysis_root": tmp_path}
    state = {"steps": {}}
    cfg = {"paths": {"active_analysis_root": "tag_a"}}

    # First run — dispatches and marks done
    orchestrator.run_step("eks2anipose", cfg, paths, state, tmp_path, force=False)
    assert len(dispatched) == 1

    # Second run with same tag — state says done → must skip
    orchestrator.run_step("eks2anipose", cfg, paths, state, tmp_path, force=False)
    assert len(dispatched) == 2


def test_orchestrator_exposes_phase_and_repeatable_steps():
    from behavior_pipeline.core import config as core_config

    assert set(orchestrator.PHASE_STEPS.keys()) == {"local", "hpc", "3d"}
    assert orchestrator.PHASE_STEPS is core_config.PHASE_STEPS
    assert orchestrator.ALL_STEPS is core_config.ALL_STEPS
    assert len(orchestrator.ALL_STEPS) > 0
    assert "repath-dlc" in orchestrator.REPEATABLE_STEPS


def test_run_phase_executes_steps_and_stops_at_interactive(monkeypatch, tmp_path: Path):
    executed = []

    def fake_run_step(step, cfg, paths, state, repo_root, **kwargs):
        if orchestrator.step_done(state, step):
            return True
        executed.append(step)
        orchestrator.mark_step(state, step, "done")
        return True

    monkeypatch.setattr(orchestrator, "run_step", fake_run_step)

    cfg = {"cameras": ["SideCam", "FaceCam"], "reference_camera": "SideCam"}
    orchestrator.init_dynamic_steps(cfg)
    paths = {"analysis_root": tmp_path, "calibration_root": tmp_path}
    state_data = {"steps": {}}

    with pytest.raises(SystemExit) as excinfo:
        orchestrator.run_phase("local", cfg, paths, state_data, tmp_path)
    assert excinfo.value.code == 0
    assert executed == ["ingest", "preflight", "dlc-setup"]

    # Once dlc-label is marked done, resuming phase local runs build-secondary and pauses at label-face
    orchestrator.mark_step(state_data, "dlc-label", "done")
    executed.clear()
    with pytest.raises(SystemExit) as excinfo2:
        orchestrator.run_phase("local", cfg, paths, state_data, tmp_path)
    assert excinfo2.value.code == 0
    assert executed == ["build-secondary"]

    # Marking one camera alias done skips all aliases for that camera and finishes build-lp
    orchestrator.mark_step(state_data, "label-face", "done")
    executed.clear()
    orchestrator.run_phase("local", cfg, paths, state_data, tmp_path)
    assert executed == ["build-lp"]


def test_train_skips_cleanly_when_requested_slots_complete(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *args, **kwargs: None)
    projects_root = tmp_path / "projects"
    lp_dir = projects_root / "LP_FaceCam_default"
    lp_dir.mkdir(parents=True)
    (lp_dir / "config.yaml").write_text("training:\n  max_epochs: 1\n", encoding="utf-8")

    outputs_root = tmp_path / "outputs"
    slot0_dir = outputs_root / "default" / "single" / "model_0" / "FaceCam"
    slot0_dir.mkdir(parents=True)
    (slot0_dir / "config.yaml").write_text("training:\n  max_epochs: 1\n", encoding="utf-8")
    (slot0_dir / "train_status.json").write_text(
        '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
        encoding="utf-8",
    )
    (slot0_dir / "model.ckpt").touch()

    cfg = {
        "cameras": ["FaceCam"],
        "paths": {"active_analysis_root": "default"},
    }
    paths = {
        "analysis_root": tmp_path,
        "projects_root": projects_root,
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": tmp_path,
    }

    assert orchestrator._dispatch("train", cfg, paths, tmp_path, force=False, train_n=1) is True

