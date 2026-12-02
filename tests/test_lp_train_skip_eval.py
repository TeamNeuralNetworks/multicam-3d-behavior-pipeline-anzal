import sys
import types
import json
import hashlib
from pathlib import Path

from behavior_pipeline.pipeline import lp_train_skip_eval


def test_training_rebases_windows_project_paths_in_a_staged_workspace(tmp_path):
    class Config(types.SimpleNamespace):
        def get(self, key, default=None):
            return getattr(self, key, default)

    project = tmp_path / "projects" / "LP_Multiview_study_mv"
    model_root = tmp_path / "models"
    saved_root = r"C:\workspace\projects\LP_Multiview_study_mv"
    old_checkpoint = r"D:\previous_model\best.ckpt"
    key = hashlib.sha256(old_checkpoint.encode("utf-8")).hexdigest()
    staged_checkpoint = model_root / ".checkpoints" / f"{key}.ckpt"
    staged_checkpoint.parent.mkdir(parents=True)
    staged_checkpoint.touch()
    cfg = Config(
        data=Config(
            data_dir=saved_root,
            video_dir=saved_root + r"\videos",
            csv_file=[saved_root + r"\labels.csv", "other.csv"],
        ),
        model={"checkpoint": old_checkpoint},
        eval={"test_videos_directory": "videos"},
    )
    lp_train_skip_eval._rebase_project_paths(cfg, project, model_root)
    assert cfg.data.data_dir == str(project)
    assert cfg.data.video_dir == str(project / "videos")
    assert cfg.data.csv_file == [str(project / "labels.csv"), str(project / "other.csv")]
    assert cfg.model["checkpoint"] == str(staged_checkpoint)


def test_lp_train_launcher_skips_evaluation(monkeypatch, tmp_path: Path):
    config_dir = tmp_path / "project"
    config_dir.mkdir()
    config_path = config_dir / "config.yaml"
    config_path.write_text("training:\n  max_epochs: 1\n", encoding="utf-8")
    output_dir = tmp_path / "outputs" / "FaceCam"

    calls = {}

    class FakeHydraContext:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_hydra = types.SimpleNamespace(
        initialize_config_dir=lambda version_base, config_dir: FakeHydraContext(),
        compose=lambda config_name, overrides: {
            "config_name": config_name,
            "overrides": overrides,
            "training": {
                "max_epochs": 1,
                "rng_seed_data_pt": 123,
                "rng_seed_model_pt": 456,
            },
        },
    )

    def fake_train(cfg, model_dir, skip_evaluation):
        calls["cfg"] = cfg
        calls["model_dir"] = model_dir
        calls["skip_evaluation"] = skip_evaluation

    fake_train_module = types.SimpleNamespace(train=fake_train)

    monkeypatch.setitem(sys.modules, "hydra", fake_hydra)
    monkeypatch.setitem(sys.modules, "lightning_pose", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "lightning_pose.train", fake_train_module)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lp_train_skip_eval",
            str(config_path),
            "--output_dir",
            str(output_dir),
            "--overrides",
            "eval.predict_vids_after_training=false",
        ],
    )

    assert lp_train_skip_eval.main() == 0
    assert output_dir.exists()
    assert calls["model_dir"] == output_dir.resolve()
    assert calls["skip_evaluation"] is True
    assert calls["cfg"]["overrides"] == ["eval.predict_vids_after_training=false"]
    status = json.loads((output_dir / "train_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "COMPLETED"
    assert status["skip_evaluation"] is True
    assert status["training_seeds"] == {
        "rng_seed_data_pt": 123,
        "rng_seed_model_pt": 456,
    }
