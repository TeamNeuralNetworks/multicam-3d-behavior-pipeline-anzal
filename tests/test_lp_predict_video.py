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


def test_lp_predict_video_passes_synchronized_views_together(monkeypatch, tmp_path: Path):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()
    (tmp_path / "config.yaml").touch()
    recording = tmp_path / "Combined.mp4"
    recording.write_bytes(b"fixture")
    outputs = [tmp_path / "a", tmp_path / "b"]
    calls = []

    class Model:
        cfg = types.SimpleNamespace(
            data=types.SimpleNamespace(view_names=["Left", "Right"]),
            model=types.SimpleNamespace(model_name="demo"),
        )

        @classmethod
        def from_dir2(cls, model_dir, hydra_overrides):
            return cls()

        def predict_on_video_file_multiview(self, video_file_per_view, output_dir, **kwargs):
            calls.append((video_file_per_view, output_dir))
            assert [path.stem for path in video_file_per_view] == ["prediction_Left", "prediction_Right"]
            assert all(path.read_bytes() == b"fixture" for path in video_file_per_view)

    monkeypatch.setitem(sys.modules, "lightning_pose.api.model", types.SimpleNamespace(Model=Model))
    monkeypatch.setitem(sys.modules, "lightning_pose.utils.io",
                        types.SimpleNamespace(ckpt_path_from_base_path=lambda *args, **kwargs: str(checkpoint)))
    monkeypatch.setattr(sys, "argv", [
        "lp_predict_video", str(tmp_path), *[str(recording)] * 4,
        "--output_dirs", *map(str, outputs), "--skip_viz", "--views", "Left", "Right",
    ])
    assert lp_predict_video.main() == 0
    assert [directory for _, directory in calls] == outputs
    assert all((directory / "prediction_inputs.json").is_file() for directory in outputs)
