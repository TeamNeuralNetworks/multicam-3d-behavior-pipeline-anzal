import logging
from behavior_pipeline.core.utils import _prediction_dir_name_from_cfg, _filename_token, _tracking_mode_from_cfg
from behavior_pipeline.utils.path_utils import trial_pred_dir
from behavior_pipeline.pipeline.steps.eks import _eks_ensemble_count, _eks_used_slot_labels
from behavior_pipeline.utils.log_utils import run_summary

logger = logging.getLogger(__name__)

def run_label_videos(cfg, analysis_root, cameras):
    from behavior_pipeline.pipeline import postprocess as _post
    pred_dir_name = _prediction_dir_name_from_cfg(cfg)
    model_token = _filename_token(pred_dir_name, fallback="generic")
    model_type_token = _tracking_mode_from_cfg(cfg)

    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
    trial_dirs = sorted(get_configured_trial_dirs(analysis_root, cfg))
    total_trials = len(trial_dirs)
    rendered_count = 0
    skipped_no_video = 0
    skipped_no_eks = 0
    trials_with_video: set = set()

    for i, trial_dir in enumerate(trial_dirs, 1):
        logger.info("Labeling trial %d/%d: %s", i, total_trials, trial_dir.name)
        out_dir = trial_dir / "labeled_videos"
        out_dir.mkdir(exist_ok=True)
        pred_dir = trial_pred_dir(trial_dir, pred_dir_name)
        for cam in cameras:
            video_src = trial_dir / f"{cam}.mp4"
            if not video_src.exists():
                if cam == "MirrorSideCam" and (trial_dir / "SideCam.mp4").exists():
                    logger.info("MirrorSideCam.mp4 not found for labeling. Falling back to SideCam.mp4")
                    video_src = trial_dir / "SideCam.mp4"
                else:
                    logger.warning(
                        "[label-videos] No video found for camera '%s' in trial '%s' — skipping.",
                        cam, trial_dir.name,
                    )
                    skipped_no_video += 1
                    continue

            raw_csv = pred_dir / f"{cam}.csv"
            if not raw_csv.exists() and (trial_dir / f"{cam}.csv").exists():
                logger.warning(
                    "[label-videos] Raw CSV for '%s' not in predictions dir — "
                    "falling back to trial root, which may be from a different model run.",
                    cam,
                )
                raw_csv = trial_dir / f"{cam}.csv"

            eks_csv = pred_dir / f"{cam}_eks.csv"
            if not eks_csv.exists() and (trial_dir / f"{cam}_eks.csv").exists():
                logger.warning(
                    "[label-videos] EKS CSV for '%s' not in predictions dir — "
                    "falling back to trial root, which may be from a different model run.",
                    cam,
                )
                eks_csv = trial_dir / f"{cam}_eks.csv"
            if not eks_csv.exists():
                logger.warning(
                    "[label-videos] No EKS CSV for camera '%s' in trial '%s' — skipping.",
                    cam, trial_dir.name,
                )
                skipped_no_eks += 1
                continue

            ensemble_count = _eks_ensemble_count(pred_dir, cam)
            layers = [{"csv_path": eks_csv, "label": "EKS", "kind": "eks"}]
            raw_slot_count = 0
            for slot_label in _eks_used_slot_labels(pred_dir, cam):
                slot_raw_csv = pred_dir / slot_label / f"{cam}.csv"
                if slot_raw_csv.exists():
                    layers.append(
                        {
                            "csv_path": slot_raw_csv,
                            "label": slot_label,
                            "kind": "raw",
                        }
                    )
                    raw_slot_count += 1

            if raw_slot_count == 0 and raw_csv.exists():
                layers.append({"csv_path": raw_csv, "label": "raw", "kind": "raw"})

            out_path = out_dir / f"{cam}_eks_raw_models_labeled_{model_token}_{model_type_token}_ens{ensemble_count}.mp4"
            _post.overlay_label_layers(
                video_path=video_src,
                layers=layers,
                output_path=out_path,
                likelihood_threshold=0.6,
                dot_radius=6,
                show_labels=True,
            )
            rendered_count += 1
            trials_with_video.add(trial_dir.name)
            logger.info("Combined EKS/raw model labeled video: %s", out_path)

    total_skipped = skipped_no_video + skipped_no_eks
    if total_skipped:
        logger.warning(
            "[label-videos] Skipped %d camera/trial combination(s) "
            "(%d missing video, %d missing EKS CSV).",
            total_skipped, skipped_no_video, skipped_no_eks,
        )
    if rendered_count == 0:
        raise FileNotFoundError(
            "No top-level prediction CSVs were found for label-videos. "
            "Run `behavior-pipeline step eks` first so the ensemble mean "
            "`<camera>.csv` and smoothed `<camera>_eks.csv` files are written."
        )
    run_summary.add_custom_metric(
        "Trials with videos",
        f"{len(trials_with_video)}/{total_trials}",
    )
    run_summary.add_custom_metric("Videos rendered", str(rendered_count))
    if total_skipped:
        run_summary.add_custom_metric("Camera/trial skips", str(total_skipped))
    return True
