import sys
from pathlib import Path

import yaml

from behavior_pipeline import cli


def _patch_step_runtime(monkeypatch, seen: dict) -> None:
    monkeypatch.setattr(cli, "setup_logging", lambda: None)
    monkeypatch.setattr(cli._orch, "load_config", lambda path: {"paths": {}})
    monkeypatch.setattr(cli._orch, "resolve_paths", lambda cfg: {"analysis_root": Path("/tmp")})
    monkeypatch.setattr(cli._orch, "load_state", lambda root: {"steps": {}})

    def fake_run_step(
        step,
        cfg,
        paths,
        state,
        repo_root,
        force=False,
        train_n=None,
        frame_selection=None, add_frames=0,
        training_mode="parallel",
        visualize_3d_options=None,
        train_views=None,
        train_max_epochs=None,
    ):
        seen["step"] = step
        seen["cfg"] = cfg
        seen["frame_selection"] = frame_selection
        return True

    monkeypatch.setattr(cli._orch, "run_step", fake_run_step)


def test_step_accepts_frame_selection_dash(monkeypatch):
    seen = {}
    _patch_step_runtime(monkeypatch, seen)
    monkeypatch.setattr(
        sys,
        "argv",
        ["behavior-pipeline", "step", "dlc-setup", "--frame-selection", "mixed"],
    )

    cli.main()

    assert seen["step"] == "dlc-setup"
    assert seen["frame_selection"] == "mixed"


def test_step_accepts_frame_selection_kmean(monkeypatch):
    seen = {}
    _patch_step_runtime(monkeypatch, seen)
    monkeypatch.setattr(
        sys,
        "argv",
        ["behavior-pipeline", "step", "dlc-setup", "--frame-selection", "kmean"],
    )

    cli.main()

    assert seen["step"] == "dlc-setup"
    assert seen["frame_selection"] == "kmean"


def test_step_defaults_to_singleview_when_config_does_not_set_multiview(monkeypatch):
    seen = {}
    _patch_step_runtime(monkeypatch, seen)
    monkeypatch.setattr(
        sys,
        "argv",
        ["behavior-pipeline", "step", "build-lp"],
    )

    cli.main()

    assert seen["cfg"]["lightning_pose"]["multiview"] is False
    assert seen["cfg"]["paths"]["model_tag"] == "default_sv"


def test_step_triangulate_accepts_and_persists_score_threshold(monkeypatch, tmp_path: Path):
    seen = {}
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump({"paths": {}}), encoding="utf-8")
    _patch_step_runtime(monkeypatch, seen)
    monkeypatch.setattr(
        cli._orch,
        "load_config",
        lambda path: yaml.safe_load(config_path.read_text(encoding="utf-8")),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "behavior-pipeline",
            "step",
            "triangulate",
            "--config",
            str(config_path),
            "--score-threshold",
            "0.0001",
        ],
    )

    cli.main()

    assert seen["step"] == "triangulate"
    assert seen["cfg"]["anipose"]["triangulation"]["score_threshold"] == 0.0001
    persisted = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert persisted["anipose"]["triangulation"]["score_threshold"] == 0.0001


def test_step_accepts_configured_custom_camera_label_alias(monkeypatch, tmp_path: Path):
    seen = {}
    config_path = tmp_path / "config.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "cameras": ["SideCam", "Top View Cam"],
                "reference_camera": "SideCam",
                "paths": {},
            }
        ),
        encoding="utf-8",
    )
    _patch_step_runtime(monkeypatch, seen)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "behavior-pipeline",
            "step",
            "label-top-view-cam",
            "--config",
            str(config_path),
        ],
    )

    cli.main()

    assert seen["step"] == "label-top-view-cam"


def test_ingest_accepts_multiple_dropzones(monkeypatch, tmp_path: Path):
    seen = {}
    source_a = tmp_path / "raw_a"
    source_b = tmp_path / "raw_b"
    output = tmp_path / "processed"
    source_a.mkdir()
    source_b.mkdir()

    monkeypatch.setattr(cli, "setup_logging", lambda: None)

    def fake_run_batch_ingestion(source_root, analysis_root, **kwargs):
        seen["source_root"] = source_root
        seen["analysis_root"] = analysis_root
        analysis_root.mkdir(parents=True, exist_ok=True)
        return [], {}

    monkeypatch.setattr(cli._bc, "run_batch_ingestion", fake_run_batch_ingestion)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "behavior-pipeline",
            "ingest",
            "--dropzone",
            str(source_a),
            str(source_b),
            "--output",
            str(output),
        ],
    )

    cli.main()

    assert seen["source_root"] == [source_a, source_b]
    assert seen["analysis_root"].parent == output
