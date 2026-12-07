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

    from lightning_pose.api.model import Model

    model_dir = args.model_dir.resolve()
    print(f"Model directory: {model_dir}")
    if args.overrides:
        print(f"Overrides: {args.overrides}")
    print(f"Videos to predict: {len(args.video_files)}")

    model = Model.from_dir2(model_dir, hydra_overrides=args.overrides or None)

    from behavior_pipeline.core.provenance import input_identity

    model_inputs = []
    selection = None
    if getattr(model, "cfg", None) is not None:
        from lightning_pose.utils.io import ckpt_path_from_base_path

        checkpoint = ckpt_path_from_base_path(str(model_dir), model_name=model.cfg.model.model_name)
        if checkpoint:
            ckpt = Path(checkpoint)
            model_inputs = [input_identity(ckpt), input_identity(model_dir / "config.yaml")]
            if ckpt.parent.name == "checkpoints" and ckpt.parent.parent.name.startswith("version_"):
                logs = ckpt.parent.parent.parent
                versions = {}
                for candidate in logs.glob("version_*/checkpoints/*.ckpt"):
                    version = candidate.parent.parent.name.removeprefix("version_")
                    if version.isdecimal():
                        versions.setdefault(int(version), []).append(str(candidate.absolute()))
                selection = {"model_logs": str(logs.absolute()), "checkpoint": str(ckpt.absolute()),
                             "latest_at_prediction": sorted(versions[max(versions)]) if versions else []}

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
        if model_inputs:
            (output_dir / "prediction_inputs.json").write_text(
                json.dumps({"inputs": inputs, "checkpoint_selection": selection}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
