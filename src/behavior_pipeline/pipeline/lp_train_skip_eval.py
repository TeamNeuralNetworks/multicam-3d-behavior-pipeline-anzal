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
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Lightning Pose without post-training evaluation.")
    parser.add_argument("config_file", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--overrides", nargs="*", default=[])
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

    os.chdir(output_dir)
    train(cfg, model_dir=output_dir, skip_evaluation=True)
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
