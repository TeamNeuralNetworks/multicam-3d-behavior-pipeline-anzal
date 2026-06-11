import sys
from pathlib import Path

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
    ):
        seen["step"] = step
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

    assert seen == {"step": "dlc-setup", "frame_selection": "mixed"}


def test_step_accepts_frame_selection_kmean(monkeypatch):
    seen = {}
    _patch_step_runtime(monkeypatch, seen)
    monkeypatch.setattr(
        sys,
        "argv",
        ["behavior-pipeline", "step", "dlc-setup", "--frame-selection", "kmean"],
    )

    cli.main()

    assert seen == {"step": "dlc-setup", "frame_selection": "kmean"}
