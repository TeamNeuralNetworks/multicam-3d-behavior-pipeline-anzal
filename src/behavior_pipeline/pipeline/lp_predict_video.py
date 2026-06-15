"""
Lightning Pose video prediction launcher with explicit output control.

The Lightning Pose CLI's video prediction path writes to ``video_preds`` under
the model directory, regardless of pipeline-specific output folder overrides.
This launcher uses the public API directly so each pipeline prediction task can
write into its own per-trial folder before the orchestrator moves the CSV into
the run's prediction namespace.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict one video with Lightning Pose.")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("video_file", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--skip_viz", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    from lightning_pose.api.model import Model

    model_dir = args.model_dir.resolve()
    video_file = args.video_file.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model directory: {model_dir}")
    print(f"Video file: {video_file}")
    print(f"Output directory: {output_dir}")
    if args.overrides:
        print(f"Overrides: {args.overrides}")

    model = Model.from_dir2(model_dir, hydra_overrides=args.overrides or None)
    model.predict_on_video_file(
        video_file=video_file,
        output_dir=output_dir,
        compute_metrics=False,
        generate_labeled_video=not args.skip_viz,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
