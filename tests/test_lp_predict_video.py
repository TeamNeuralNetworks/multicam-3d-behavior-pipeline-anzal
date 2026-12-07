import os
import sys
import types
from pathlib import Path

from behavior_pipeline.pipeline import lp_predict_video


def test_lp_predict_video_uses_explicit_output_dir(monkeypatch, tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text("model:\n  model_name: demo\n", encoding="utf-8")
    ckpt = model_dir / "tb_logs" / "demo" / "version_0" / "checkpoints" / "best.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")
    video_file = tmp_path / "FaceCam.mp4"
    video_file.touch()
    output_dir = tmp_path / "preds"
    calls = {}

    class FakeModelInstance:
        cfg = types.SimpleNamespace(model=types.SimpleNamespace(model_name="demo"))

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
        types.SimpleNamespace(
            Model=FakeModel,
            load_model_from_checkpoint=lambda **kw: calls.setdefault("ckpt_file", kw["ckpt_file"]),
        ),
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
    assert calls["ckpt_file"] == str(ckpt.resolve())
    assert calls["video_file"] == video_file.resolve()
    assert calls["output_dir"] == output_dir.resolve()
    assert calls["compute_metrics"] is False
    assert calls["generate_labeled_video"] is False
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"


def test_lp_predict_video_passes_synchronized_views_together(monkeypatch, tmp_path: Path):
    checkpoint = tmp_path / "tb_logs" / "demo" / "version_0" / "checkpoints" / "model.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"ckpt")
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

    monkeypatch.setitem(
        sys.modules,
        "lightning_pose.api.model",
        types.SimpleNamespace(Model=Model, load_model_from_checkpoint=lambda **kw: kw["ckpt_file"]),
    )
    monkeypatch.setattr(sys, "argv", [
        "lp_predict_video", str(tmp_path), *[str(recording)] * 4,
        "--output_dirs", *map(str, outputs), "--skip_viz", "--views", "Left", "Right",
    ])
    assert lp_predict_video.main() == 0
    assert [directory for _, directory in calls] == outputs
    assert all((directory / "prediction_inputs.json").is_file() for directory in outputs)


def test_load_prediction_model_selects_multi_digit_version_10(monkeypatch, tmp_path: Path):
    from behavior_pipeline.pipeline.lp_checkpoint import load_prediction_model

    for ver in (0, 1, 2, 10):
        ckpt = tmp_path / "tb_logs" / "demo" / f"version_{ver}" / "checkpoints" / f"epoch={ver}.ckpt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(f"v{ver}".encode("utf-8"))

    class FakeModel:
        cfg = types.SimpleNamespace(model=types.SimpleNamespace(model_name="demo"))

        @classmethod
        def from_dir2(cls, model_dir, hydra_overrides=None):
            return cls()

    loaded = {}
    monkeypatch.setitem(
        sys.modules,
        "lightning_pose.api.model",
        types.SimpleNamespace(
            Model=FakeModel,
            load_model_from_checkpoint=lambda **kw: loaded.setdefault("ckpt", kw["ckpt_file"]),
        ),
    )

    model, selected_ckpt, selection = load_prediction_model(tmp_path)
    expected = tmp_path / "tb_logs" / "demo" / "version_10" / "checkpoints" / "epoch=10.ckpt"
    assert selected_ckpt == expected
    assert loaded["ckpt"] == str(expected)
    assert model.model == str(expected)
    assert selection["checkpoint"] == str(expected.absolute())
