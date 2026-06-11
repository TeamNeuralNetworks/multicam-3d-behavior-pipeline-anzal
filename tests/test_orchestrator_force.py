from pathlib import Path

import pytest

from behavior_pipeline.pipeline import orchestrator


def test_run_step_passes_force_to_dispatch(monkeypatch, tmp_path: Path):
    seen = {}

    monkeypatch.setattr(orchestrator, "step_done", lambda state, step: False)
    monkeypatch.setattr(orchestrator, "_sentinel_exists", lambda step, paths, cfg: False)

    def fake_dispatch(step, cfg, paths, repo_root, force=False, train_n=None, frame_selection=None, add_frames=0, training_mode="parallel"):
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

    def fake_dispatch(step, cfg, paths, repo_root, force=False, train_n=None, frame_selection=None, add_frames=0, training_mode="parallel"):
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
    assert orchestrator._parse_model_slots(raw, 5) == expected


def test_parse_model_slots_rejects_out_of_range():
    with pytest.raises(ValueError, match="outside the allowed range"):
        orchestrator._parse_model_slots("5", 5)


def test_run_step_passes_train_n_to_dispatch(monkeypatch, tmp_path: Path):
    seen = {}

    monkeypatch.setattr(orchestrator, "step_done", lambda state, step: False)
    monkeypatch.setattr(orchestrator, "_sentinel_exists", lambda step, paths, cfg: False)

    def fake_dispatch(step, cfg, paths, repo_root, force=False, train_n=None, frame_selection=None, add_frames=0, training_mode="parallel"):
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

    def fake_dispatch(step, cfg, paths, repo_root, force=False, train_n=None, frame_selection=None, add_frames=0, training_mode="parallel"):
        seen["frame_selection"] = frame_selection
        return True

    monkeypatch.setattr(orchestrator, "_dispatch", fake_dispatch)

    state = {"steps": {}}
    paths = {"analysis_root": tmp_path}

    assert orchestrator.run_step("dlc-setup", {}, paths, state, tmp_path, frame_selection="mixed") is True
    assert seen["frame_selection"] == "mixed"


def test_select_training_slots_for_count_skips_complete_slots(monkeypatch, tmp_path: Path):
    bases = [(tmp_path / "outputs" / "default" / "single", "FaceCam"), (tmp_path / "outputs" / "default" / "single", "SideCam")]

    def fake_complete(path: Path) -> bool:
        return path.parent.name == "model_0"

    monkeypatch.setattr(orchestrator, "_is_training_complete", fake_complete)

    assert orchestrator._select_training_slots_for_count(bases, 3, 5) == [1, 2]


def test_select_training_slots_for_count_fills_partial_slots(monkeypatch, tmp_path: Path):
    model_root = tmp_path / "outputs" / "default" / "single"
    face = (model_root, "FaceCam")
    side = (model_root, "SideCam")

    def fake_complete(path: Path) -> bool:
        return path.name == "FaceCam" and path.parent.name == "model_0"

    monkeypatch.setattr(orchestrator, "_is_training_complete", fake_complete)

    assert orchestrator._select_training_slots_for_count([face, side], 1, 5) == [0]


def test_select_training_slots_for_count_rejects_out_of_range(tmp_path: Path):
    with pytest.raises(ValueError, match="--n must be between"):
        orchestrator._select_training_slots_for_count([tmp_path / "LP_FaceCam_default"], 6, 5)
