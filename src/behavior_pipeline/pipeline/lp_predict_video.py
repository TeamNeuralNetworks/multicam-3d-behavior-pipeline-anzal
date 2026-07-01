"""
Lightning Pose video prediction launcher with explicit output control.

Accepts multiple video files and output directories in a single invocation so
the model checkpoint is loaded once and reused across all videos.  This
eliminates per-trial model-load overhead when predicting many trials that share
the same checkpoint.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict one or more videos with Lightning Pose.")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("video_files", nargs="+", type=Path)
    parser.add_argument("--output_dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--skip_viz", action="store_true")
    args = parser.parse_args()

    if len(args.video_files) != len(args.output_dirs):
        raise ValueError(
            f"video_files ({len(args.video_files)}) and --output_dirs "
            f"({len(args.output_dirs)}) must have the same length"
        )

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    from lightning_pose.api.model import Model

    model_dir = args.model_dir.resolve()
    print(f"Model directory: {model_dir}")
    if args.overrides:
        print(f"Overrides: {args.overrides}")
    print(f"Videos to predict: {len(args.video_files)}")

    model = Model.from_dir2(model_dir, hydra_overrides=args.overrides or None)

    for video_file, output_dir in zip(args.video_files, args.output_dirs):
        video_file = video_file.resolve()
        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Predicting {video_file.name} -> {output_dir}")
        model.predict_on_video_file(
            video_file=video_file,
            output_dir=output_dir,
            compute_metrics=False,
            generate_labeled_video=not args.skip_viz,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
