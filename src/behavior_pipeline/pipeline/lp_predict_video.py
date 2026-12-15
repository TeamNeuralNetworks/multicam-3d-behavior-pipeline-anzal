"""
Lightning Pose video prediction launcher with explicit output control.

Accepts multiple video files and output directories in a single invocation so
the model checkpoint is loaded once and reused across all videos.  This
eliminates per-trial model-load overhead when predicting many trials that share
the same checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict one or more videos with Lightning Pose.")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("video_files", nargs="+", type=Path)
    parser.add_argument("--output_dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--skip_viz", action="store_true")
    parser.add_argument("--views", nargs="+", help="View names in configured order, repeated once per trial.")
    args = parser.parse_args()

    views_per_trial = len(args.views) if args.views else 1
    if len(args.video_files) != len(args.output_dirs) * views_per_trial:
        raise ValueError(
            f"video_files ({len(args.video_files)}) and --output_dirs "
            f"({len(args.output_dirs)}) must match at {views_per_trial} view(s) per trial"
        )

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    from behavior_pipeline.pipeline.lp_checkpoint import load_prediction_model
    from behavior_pipeline.core.provenance import input_identity

    model_dir = args.model_dir.resolve()
    print(f"Model directory: {model_dir}")
    if args.overrides:
        print(f"Overrides: {args.overrides}")
    print(f"Videos to predict: {len(args.video_files)}")

    model, checkpoint, selection = load_prediction_model(model_dir, args.overrides or None)
    model_inputs = [input_identity(checkpoint), input_identity(model_dir / "config.yaml")]

    if args.views and list(model.cfg.data.view_names) != args.views:
        raise ValueError(f"Model view order {list(model.cfg.data.view_names)} differs from requested views {args.views}.")

    for index, output_dir in enumerate(args.output_dirs):
        video_files = args.video_files[index * views_per_trial:(index + 1) * views_per_trial]
        inputs = [*(input_identity(video) for video in video_files), *model_inputs]
        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.views:
            aliases = []
            for view, video in zip(args.views, video_files):
                alias = output_dir / f"prediction_{view}.mp4"
                if alias.exists() or alias.is_symlink():
                    alias.unlink()
                try:
                    alias.symlink_to(video.resolve())
                except OSError:
                    import shutil
                    shutil.copyfile(video, alias)
                aliases.append(alias)
            model.predict_on_video_file_multiview(
                video_file_per_view=aliases, output_dir=output_dir, compute_metrics=False,
                generate_labeled_video=not args.skip_viz,
            )
        else:
            video_file = video_files[0].resolve()
            print(f"Predicting {video_file.name} -> {output_dir}")
            model.predict_on_video_file(
                video_file=video_file, output_dir=output_dir, compute_metrics=False,
                generate_labeled_video=not args.skip_viz,
            )
        (output_dir / "prediction_inputs.json").write_text(
            json.dumps({"inputs": inputs, "checkpoint_selection": selection}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
