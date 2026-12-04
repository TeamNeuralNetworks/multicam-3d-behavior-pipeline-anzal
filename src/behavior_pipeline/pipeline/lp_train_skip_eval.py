"""
Lightning Pose training launcher that skips post-training evaluation.

The Lightning Pose CLI always calls ``train(cfg)`` with post-training
train/val/test prediction enabled.  Under PyTorch 2.6 this can fail while
reloading a freshly written checkpoint, even though model training itself
finished successfully.  The behavior pipeline runs inference in its own
``predict`` step, so this launcher calls the same public API with
``skip_evaluation=True``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath


def _rebase_project_paths(cfg, project_dir: Path, model_root: Path) -> None:
    def parts(value):
        return PurePosixPath(str(value).replace("\\", "/")).parts

    original_root = parts(cfg.data.data_dir)

    def project_path(value):
        old = parts(value)
        if original_root and old[:len(original_root)] == original_root:
            return str(project_dir.joinpath(*old[len(original_root):]))
        if not PurePosixPath(str(value).replace("\\", "/")).is_absolute() and not (
            old and old[0].endswith(":")
        ):
            return str(project_dir.joinpath(*old))
        return str(project_dir / old[-1])

    cfg.data.data_dir = str(project_dir)
    cfg.data.video_dir = project_path(cfg.data.video_dir)
    csv_files = cfg.data.csv_file
    cfg.data.csv_file = project_path(csv_files) if isinstance(csv_files, str) else [
        project_path(value) for value in csv_files
    ]
    eval_cfg = cfg.get("eval", {})
    if eval_cfg.get("test_videos_directory"):
        eval_cfg["test_videos_directory"] = project_path(eval_cfg["test_videos_directory"])
    model_cfg = cfg.get("model", {})
    checkpoint = model_cfg.get("checkpoint")
    if checkpoint:
        key = hashlib.sha256(str(checkpoint).encode("utf-8")).hexdigest()
        resolved = model_root / ".checkpoints" / f"{key}.ckpt"
        if not resolved.is_file():
            resolved = Path(project_path(checkpoint))
        if not resolved.is_file() and Path(checkpoint).is_absolute():
            resolved = Path(checkpoint)
        if not resolved.is_file():
            raise FileNotFoundError(f"Transfer-learning checkpoint was not staged: {resolved}")
        model_cfg["checkpoint"] = str(resolved)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Lightning Pose without post-training evaluation.")
    parser.add_argument("config_file", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--portable-model-root", type=Path)
    args = parser.parse_args()

    import hydra

    from lightning_pose.train import train

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")
    if args.overrides:
        print(f"Overrides: {args.overrides}")
    print("Skipping Lightning Pose post-training evaluation; use behavior-pipeline step predict.")

    with hydra.initialize_config_dir(
        version_base="1.1",
        config_dir=str(args.config_file.parent.resolve()),
    ):
        cfg = hydra.compose(config_name=args.config_file.stem, overrides=args.overrides)
    if args.portable_model_root is not None:
        _rebase_project_paths(cfg, args.config_file.resolve().parent, args.portable_model_root.resolve())

    from behavior_pipeline.core.provenance import input_identity
    from behavior_pipeline.core.utils import _write_metadata_sidecar

    sources = [args.config_file.resolve()]
    data = cfg.get("data") or {}
    project = Path(data.get("data_dir") or args.config_file.resolve().parent)
    csv_paths = data.get("csv_file") or []
    if isinstance(csv_paths, str):
        csv_paths = [csv_paths]
    sources.extend(project / name for name in csv_paths)
    if data.get("video_dir"):
        sources.extend(sorted((project / data["video_dir"]).glob("*.mp4")))
    checkpoint = (cfg.get("model") or {}).get("checkpoint")
    if checkpoint:
        sources.append(project / checkpoint)
    inputs = [input_identity(path) for path in sources if path.is_file()]

    previous = {path: path.stat().st_mtime_ns for path in output_dir.rglob("*.ckpt")}
    os.chdir(output_dir)
    train(cfg, model_dir=output_dir, skip_evaluation=True)
    for checkpoint in output_dir.rglob("*.ckpt"):
        if previous.get(checkpoint) == checkpoint.stat().st_mtime_ns:
            continue
        _write_metadata_sidecar(checkpoint, {
            "pipeline_step": "train", "environment_role": "lightning-pose", "inputs": inputs,
        })
    status_file = output_dir / "train_status.json"
    training_cfg = cfg.get("training", {})
    max_epochs = int(training_cfg.get("max_epochs", 0))
    status = {
        "status": "COMPLETED",
        "progress": {"completed": max_epochs, "total": max_epochs},
        "skip_evaluation": True,
    }
    if all(
        training_cfg.get(key) is not None
        for key in ("rng_seed_data_pt", "rng_seed_model_pt")
    ):
        status["training_seeds"] = {
            "rng_seed_data_pt": int(training_cfg["rng_seed_data_pt"]),
            "rng_seed_model_pt": int(training_cfg["rng_seed_model_pt"]),
        }
    status_file.write_text(
        json.dumps(status, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
