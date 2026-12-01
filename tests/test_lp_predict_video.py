import os
import sys
import types
from pathlib import Path

from behavior_pipeline.pipeline import lp_predict_video


def test_lp_predict_video_uses_explicit_output_dir(monkeypatch, tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    video_file = tmp_path / "FaceCam.mp4"
    video_file.touch()
    output_dir = tmp_path / "preds"
    calls = {}

    class FakeModelInstance:
        def predict_on_video_file(
            self,
            video_file,
            output_dir,
            compute_metrics,
            generate_labeled_video,
        ):
            calls["video_file"] = video_file
            calls["output_dir"] = output_dir
            calls["compute_metrics"] = compute_metrics
            calls["generate_labeled_video"] = generate_labeled_video

    class FakeModel:
        @staticmethod
        def from_dir2(model_dir_arg, hydra_overrides=None):
            calls["model_dir"] = model_dir_arg
            calls["hydra_overrides"] = hydra_overrides
            return FakeModelInstance()

    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.setitem(sys.modules, "lightning_pose", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "lightning_pose.api", types.SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "lightning_pose.api.model",
        types.SimpleNamespace(Model=FakeModel),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lp_predict_video",
            str(model_dir),
            str(video_file),
            "--output_dirs",
            str(output_dir),
            "--overrides",
            "data.csv_file=/tmp/dummy.csv",
            "--skip_viz",
        ],
    )

    assert lp_predict_video.main() == 0
    assert calls["model_dir"] == model_dir.resolve()
    assert calls["hydra_overrides"] == ["data.csv_file=/tmp/dummy.csv"]
    assert calls["video_file"] == video_file.resolve()
    assert calls["output_dir"] == output_dir.resolve()
    assert calls["compute_metrics"] is False
    assert calls["generate_labeled_video"] is False
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
