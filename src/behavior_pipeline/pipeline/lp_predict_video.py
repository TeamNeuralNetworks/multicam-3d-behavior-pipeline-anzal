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
import time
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

    from behavior_pipeline.pipeline.wsl2_dali_guard import (
        clamp_dali_sequence_lengths,
        ensure_wsl2_dali_compatible,
        probe_min_video_frames,
    )

    ensure_wsl2_dali_compatible()

    from behavior_pipeline.pipeline.lp_checkpoint import load_prediction_model
    from behavior_pipeline.core.provenance import input_identity

    model_dir = args.model_dir.resolve()
    print(f"Model directory: {model_dir}", flush=True)
    if args.overrides:
        print(f"Overrides: {args.overrides}", flush=True)
    print(f"Videos to predict: {len(args.video_files)}", flush=True)

    model, checkpoint, selection = load_prediction_model(model_dir, args.overrides or None)
    model_inputs = [input_identity(checkpoint), input_identity(model_dir / "config.yaml")]

    # Clamp DALI prediction sequence lengths when short test clips (<96 frames) are predicted.
    dali_cfg = (
        model.cfg.get("dali")
        if hasattr(model.cfg, "get")
        else getattr(model.cfg, "dali", None)
    )
    if dali_cfg is not None:
        min_frames = probe_min_video_frames(args.video_files)
        try:
            from omegaconf import OmegaConf, open_dict

            if OmegaConf.is_config(dali_cfg):
                with open_dict(dali_cfg):
                    clamp_dali_sequence_lengths(dali_cfg, min_frames, stage="predict")
            else:
                clamp_dali_sequence_lengths(dali_cfg, min_frames, stage="predict")
        except ImportError:
            clamp_dali_sequence_lengths(dali_cfg, min_frames, stage="predict")

    # Upstream Lightning Pose 2.0.0 calls `_build_datamodule_pred(self.cfg)` unconditionally
    # inside `predict_on_video_file_multiview` even when `compute_metrics=False`, rebuilding
    # the full training DataModule on every trial (which wastes GPU/DALI memory and fails if
    # the model was trained on another machine/HPC). Since we always pass compute_metrics=False,
    # replace `_build_datamodule_pred` with a lightweight no-op for this inference subprocess.
    try:
        import importlib

        _lp_api_model = importlib.import_module("lightning_pose.api.model")
        if hasattr(_lp_api_model, "_build_datamodule_pred"):
            _lp_api_model._build_datamodule_pred = lambda *_a, **_kw: None
    except Exception:
        pass

    if args.views and list(model.cfg.data.view_names) != args.views:
        raise ValueError(f"Model view order {list(model.cfg.data.view_names)} differs from requested views {args.views}.")

    total_trials = len(args.output_dirs)
    for index, output_dir in enumerate(args.output_dirs):
        trial_t0 = time.monotonic()
        video_files = args.video_files[index * views_per_trial:(index + 1) * views_per_trial]
        inputs = [*(input_identity(video) for video in video_files), *model_inputs]
        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        trial_label = video_files[0].parent.name if video_files else output_dir.name
        if args.views:
            print(
                f"[{index + 1}/{total_trials}] Predicting multiview trial '{trial_label}' "
                f"({len(video_files)} views) -> {output_dir.name}",
                flush=True,
            )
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
            print(
                f"[{index + 1}/{total_trials}] Predicting {trial_label}/{video_file.name} -> {output_dir}",
                flush=True,
            )
            model.predict_on_video_file(
                video_file=video_file, output_dir=output_dir, compute_metrics=False,
                generate_labeled_video=not args.skip_viz,
            )
        print(
            f"[{index + 1}/{total_trials}] Completed '{trial_label}' in {time.monotonic() - trial_t0:.1f}s.",
            flush=True,
        )
        (output_dir / "prediction_inputs.json").write_text(
            json.dumps({"inputs": inputs, "checkpoint_selection": selection}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
