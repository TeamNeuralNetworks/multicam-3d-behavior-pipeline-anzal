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
import math
import os
from pathlib import Path
from pathlib import PurePosixPath


def _cfg_set(section, key: str, value) -> None:
    """Assign *key* = *value* on either a plain dict or an OmegaConf DictConfig."""
    try:
        from omegaconf import OmegaConf, open_dict

        if OmegaConf.is_config(section):
            with open_dict(section):
                section[key] = value
            return
    except ImportError:
        pass
    if isinstance(section, dict):
        section[key] = value
    else:
        setattr(section, key, value)


def _estimate_train_split_size(total_rows: int, train_prob: float, val_prob: float) -> int:
    """Match Lightning Pose's ``split_sizes_from_probabilities`` training split count."""
    if total_rows <= 0:
        return 0
    n_train = int(math.floor(train_prob * total_rows))
    n_val = int(math.floor(val_prob * total_rows))
    leftover = total_rows - n_train - n_val
    if leftover < 5:
        n_train += leftover
    if n_val == 0 and n_train >= 1:
        n_train -= 1
    return max(0, n_train)


def _sanitize_training_cfg(cfg, project: Path) -> None:
    """Adjust epoch bounds, DALI sequence lengths, and PCA losses so valid runs do not crash."""
    from behavior_pipeline.pipeline.wsl2_dali_guard import (
        clamp_dali_sequence_lengths,
        probe_min_video_frames,
    )

    training_cfg = cfg.get("training") if hasattr(cfg, "get") else None
    if training_cfg:
        max_ep = int(training_cfg.get("max_epochs") or 0)
        if max_ep > 0:
            min_ep = int(training_cfg.get("min_epochs") or 0)
            if min_ep > max_ep:
                _cfg_set(training_cfg, "min_epochs", max_ep)
                print(
                    f"[lp-train] Clamped training.min_epochs from {min_ep} to {max_ep} "
                    f"to match max_epochs={max_ep}.",
                    flush=True,
                )
            val_every = int(training_cfg.get("check_val_every_n_epoch") or 1)
            if val_every > max_ep:
                _cfg_set(training_cfg, "check_val_every_n_epoch", max(1, max_ep))
                print(
                    f"[lp-train] Clamped training.check_val_every_n_epoch from {val_every} to {max(1, max_ep)} "
                    "so validation checkpointing runs before training ends.",
                    flush=True,
                )

    data_cfg = cfg.get("data") if hasattr(cfg, "get") else None
    model_cfg = cfg.get("model") if hasattr(cfg, "get") else None
    if not data_cfg or not model_cfg:
        return

    raw_losses = model_cfg.get("losses_to_use") if hasattr(model_cfg, "get") else None
    losses = list(raw_losses) if raw_losses else []
    if not losses:
        return

    video_dir_val = data_cfg.get("video_dir") if hasattr(data_cfg, "get") else None
    mp4_files: list[Path] = []
    if video_dir_val:
        vid_dir = Path(str(video_dir_val))
        if not vid_dir.is_absolute():
            vid_dir = project / vid_dir
        if vid_dir.is_dir():
            mp4_files = sorted(vid_dir.glob("*.mp4"))

    if not mp4_files:
        print(
            f"[lp-train] No unlabeled .mp4 files found for semi-supervised losses {losses}; "
            "falling back to supervised HeatmapTracker (losses_to_use=[]).",
            flush=True,
        )
        _cfg_set(model_cfg, "losses_to_use", [])
        return

    dali_cfg = cfg.get("dali") if hasattr(cfg, "get") else None
    if dali_cfg:
        min_frames = probe_min_video_frames(mp4_files)
        clamp_dali_sequence_lengths(dali_cfg, min_frames, stage="train")

    csv_raw = data_cfg.get("csv_file") if hasattr(data_cfg, "get") else None
    if not csv_raw:
        return
    csv_list = [csv_raw] if isinstance(csv_raw, str) else list(csv_raw)
    resolved_csvs = [
        Path(str(item)) if Path(str(item)).is_absolute() else (project / str(item))
        for item in csv_list
    ]
    if not all(p.is_file() for p in resolved_csvs):
        return

    try:
        import numpy as np
        import pandas as pd

        frames = [pd.read_csv(p, header=[0, 1, 2], index_col=0) for p in resolved_csvs]
    except Exception:
        return
    if not frames:
        return

    total_rows = len(frames[0])
    train_prob = float((training_cfg or {}).get("train_prob", 0.95))
    val_prob = float((training_cfg or {}).get("val_prob", (1.0 - train_prob) / 2.0))
    n_train = _estimate_train_split_size(total_rows, train_prob, val_prob)

    if "pca_singleview" in losses:
        sv_cols = data_cfg.get("columns_for_singleview_pca")
        num_kps = int(data_cfg.get("num_keypoints") or (frames[0].shape[1] // 2))
        n_sv_kps = len(sv_cols) if sv_cols is not None else num_kps
        pca_dims = 2 * n_sv_kps
        if n_sv_kps < 2 or n_train < pca_dims:
            losses = [loss for loss in losses if loss != "pca_singleview"]
            _cfg_set(model_cfg, "losses_to_use", losses)
            print(
                f"[lp-train] Disabled pca_singleview because training split has {n_train} labeled "
                f"frame(s) < {pca_dims} PCA dimensions (2 * {n_sv_kps} keypoints). "
                f"Label at least {pca_dims + 2} frames to enable pca_singleview.",
                flush=True,
            )

    if "pca_multiview" in losses and len(frames) >= 2:
        num_views = len(frames)
        mv_dims = 2 * num_views
        match_cols = data_cfg.get("mirrored_column_matches")
        num_kps = int(data_cfg.get("num_keypoints") or (frames[0].shape[1] // 2))
        bp_indices = list(match_cols) if match_cols is not None else list(range(num_kps))
        numeric_views = [df.apply(pd.to_numeric, errors="coerce") for df in frames]
        co_obs_per_row = np.zeros(total_rows, dtype=int)
        for bp_idx in bp_indices:
            if 2 * bp_idx + 1 >= numeric_views[0].shape[1]:
                continue
            valid_across_views = np.logical_and.reduce(
                [
                    nv.iloc[:, [2 * bp_idx, 2 * bp_idx + 1]].notna().all(axis=1).to_numpy(dtype=bool)
                    for nv in numeric_views
                ]
            )
            co_obs_per_row += valid_across_views.astype(int)
        # Conservative lower bound of co-observed (frame, keypoint) pairs remaining in train split
        sorted_counts = np.sort(co_obs_per_row)
        min_train_co_obs = int(sorted_counts[:n_train].sum()) if n_train <= len(sorted_counts) else int(sorted_counts.sum())
        if min_train_co_obs < max(4, mv_dims):
            losses = [loss for loss in losses if loss != "pca_multiview"]
            _cfg_set(model_cfg, "losses_to_use", losses)
            print(
                f"[lp-train] Disabled pca_multiview because training split guarantees at most "
                f"{min_train_co_obs} cross-view co-observed keypoint pair(s) (need >= {max(4, mv_dims)}).",
                flush=True,
            )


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


def _prepare_holdout(cfg, output_dir: Path, sessions: set[str]) -> list[Path]:
    """Partition each view by trial session before any model fitting."""
    import pandas as pd

    scalar = isinstance(cfg.data.csv_file, str)
    source_files = [cfg.data.csv_file] if scalar else list(cfg.data.csv_file)
    data_root = Path(cfg.data.data_dir)
    staging = output_dir / "label_splits"
    staging.mkdir(parents=True, exist_ok=True)
    training_paths, holdout_paths = [], []
    expected_split = None
    for name in source_files:
        source = data_root / name
        frame = pd.read_csv(source, header=[0, 1, 2], index_col=0)
        mask = [PurePosixPath(str(index).replace("\\", "/")).parent.name in sessions for index in frame.index]
        train = frame.loc[[not held_out for held_out in mask]]
        holdout = frame.loc[mask]
        if train.empty or holdout.empty:
            raise ValueError(f"{source} must have labels for both training and held-out trials.")
        if expected_split is not None and mask != expected_split:
            raise ValueError("Held-out frame order differs between Lightning Pose views.")
        expected_split = mask
        train_path = staging / f"training_{source.name}"
        holdout_path = staging / f"holdout_{source.name}"
        train.to_csv(train_path)
        holdout.to_csv(holdout_path)
        training_paths.append(str(train_path))
        holdout_paths.append(holdout_path)
    cfg.data.csv_file = training_paths[0] if scalar else training_paths
    return holdout_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Lightning Pose without post-training evaluation.")
    parser.add_argument("config_file", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--portable-model-root", type=Path)
    args = parser.parse_args()

    from behavior_pipeline.pipeline.wsl2_dali_guard import ensure_wsl2_dali_compatible

    ensure_wsl2_dali_compatible()

    import hydra

    from lightning_pose.train import train

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}", flush=True)
    if args.overrides:
        print(f"Overrides: {args.overrides}", flush=True)


    with hydra.initialize_config_dir(
        version_base="1.1",
        config_dir=str(args.config_file.parent.resolve()),
    ):
        cfg = hydra.compose(config_name=args.config_file.stem, overrides=args.overrides)
    if args.portable_model_root is not None:
        _rebase_project_paths(cfg, args.config_file.resolve().parent, args.portable_model_root.resolve())

    from behavior_pipeline.core.provenance import input_identity
    from behavior_pipeline.core.utils import _write_metadata_sidecar

    data = cfg.get("data") or {}
    holdout_sessions = set(data.get("holdout_sessions") or [])
    if holdout_sessions:
        from omegaconf import open_dict

        with open_dict(data):
            del data["holdout_sessions"]
    original_csvs = data.get("csv_file") or []
    if isinstance(original_csvs, str):
        original_csvs = [original_csvs]
    holdout_csvs = []
    if holdout_sessions:
        holdout_csvs = _prepare_holdout(cfg, output_dir, holdout_sessions)

    sources = [args.config_file.resolve()]
    data = cfg.get("data") or {}
    project = Path(data.get("data_dir") or args.config_file.resolve().parent)
    csv_paths = data.get("csv_file") or []
    if isinstance(csv_paths, str):
        csv_paths = [csv_paths]
    sources.extend(project / name for name in csv_paths)
    if holdout_csvs:
        sources.extend(holdout_csvs)
        sources.extend(project / name for name in original_csvs)
    if data.get("video_dir"):
        sources.extend(sorted((project / data["video_dir"]).glob("*.mp4")))
    checkpoint = (cfg.get("model") or {}).get("checkpoint")
    if checkpoint:
        sources.append(project / checkpoint)
    inputs = [input_identity(path) for path in sources if path.is_file()]

    _sanitize_training_cfg(cfg, project)
    previous = {path: path.stat().st_mtime_ns for path in output_dir.rglob("*.ckpt")}
    os.chdir(output_dir)
    train(cfg, model_dir=output_dir, skip_evaluation=True)
    for checkpoint in output_dir.rglob("*.ckpt"):
        if previous.get(checkpoint) == checkpoint.stat().st_mtime_ns:
            continue
        _write_metadata_sidecar(checkpoint, {
            "pipeline_step": "train", "environment_role": "lightning-pose", "inputs": inputs,
        })
    if holdout_csvs:
        from behavior_pipeline.pipeline.lp_checkpoint import load_prediction_model

        model, _, _ = load_prediction_model(output_dir)
        if isinstance(cfg.data.csv_file, str):
            model.predict_on_label_csv(holdout_csvs[0], data_dir=project, compute_metrics=True)
        else:
            model.predict_on_label_csv_multiview(holdout_csvs, data_dir=project, compute_metrics=True)
    status_file = output_dir / "train_status.json"
    training_cfg = cfg.get("training", {})
    max_epochs = int(training_cfg.get("max_epochs", 0))
    status = {
        "status": "COMPLETED",
        "progress": {"completed": max_epochs, "total": max_epochs},
        "skip_evaluation": not bool(holdout_csvs),
        "held_out_trial_sessions": sorted(holdout_sessions),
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
