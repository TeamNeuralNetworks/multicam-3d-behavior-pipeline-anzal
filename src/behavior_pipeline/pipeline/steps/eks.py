from behavior_pipeline.pipeline import orchestrator
import logging
from typing import Optional, List, Dict
import re
from pathlib import Path
import shutil
from pathlib import Path

from behavior_pipeline.core.utils import _tracking_mode_from_cfg, _prediction_dir_name_from_cfg
from behavior_pipeline.utils.path_utils import trial_pred_dir
from behavior_pipeline.core.env import _require_env
from behavior_pipeline.core.hardware import (
    _parse_model_slots,
    _model_slot_label,
)
from behavior_pipeline.core.utils import _write_metadata_sidecar
from behavior_pipeline.utils.log_utils import run_summary

logger = logging.getLogger(__name__)

def run_eks(cfg, paths, analysis_root, cameras, force, lp_cfg):
    _require_env("lightning_pose", "eks", "lightning-pose")
    from behavior_pipeline.pipeline import eks_smoother as _eks
    smooth_param = lp_cfg.get("smooth_param", 10.0)
    pred_dir_name = _prediction_dir_name_from_cfg(cfg)
    tracking_mode = _tracking_mode_from_cfg(cfg)
    selected_slots = None if force is True or force == [] else _parse_model_slots(force, cfg.get("ensemble_size", 5))

    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, get_trial_dirs
    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
    if not trial_dirs:
        trial_dirs = get_trial_dirs(analysis_root)
        if trial_dirs:
            logger.warning(
                "[eks] Configured trial selectors did not match any trial under %s "
                "— falling back to all %d discovered trial(s). "
                "Set annotation.labeling_trials in config.yml to pin specific trials.",
                analysis_root, len(trial_dirs),
            )
    trial_dirs = sorted(trial_dirs)
    total_trials = len(trial_dirs)
    eks_outputs_written = 0
    skipped_cam_trials = 0
    cameras_smoothed: set = set()
    trials_with_output: set = set()
    for i, trial_dir in enumerate(trial_dirs, 1):
        logger.info("Smoothing trial %d/%d: %s", i, total_trials, trial_dir.name)
        pred_dir = trial_pred_dir(trial_dir, pred_dir_name)
        for cam in cameras:
            slot_dirs = sorted(
                d for d in pred_dir.glob("model_*")
                if d.is_dir() and d.name.split("_")[-1].isdigit()
            )
            if selected_slots is not None:
                slot_dirs = [
                    pred_dir / _model_slot_label(slot)
                    for slot in selected_slots
                ]

            raw_sources = [
                slot_dir / f"{cam}.csv"
                for slot_dir in slot_dirs
                if (slot_dir / f"{cam}.csv").exists()
            ]

            if not raw_sources:
                legacy_csv = pred_dir / f"{cam}.csv"
                if not legacy_csv.exists() and (trial_dir / f"{cam}.csv").exists():
                    logger.warning(
                        "[eks] No per-slot prediction CSVs found for camera '%s' in '%s' — "
                        "falling back to CSV in trial root, which may be from a different model run.",
                        cam, trial_dir.name,
                    )
                    legacy_csv = trial_dir / f"{cam}.csv"
                if legacy_csv.exists():
                    raw_sources = [legacy_csv]

            if not raw_sources:
                logger.warning(
                    "[eks] No prediction CSVs for camera '%s' in trial '%s' — skipping.",
                    cam, trial_dir.name,
                )
                skipped_cam_trials += 1
                continue

            raw_csv = pred_dir / f"{cam}.csv"
            eks_csv = raw_csv.parent / f"{cam}_eks.csv"
            source_records = []
            for raw_source in raw_sources:
                slot_label = raw_source.parent.name if raw_source.parent.name.startswith("model_") else "legacy"
                sidecar_path = None
                if slot_label.startswith("model_"):
                    sidecar_path = raw_source.with_name(f"{cam}_eks_input.csv")
                    shutil.copyfile(raw_source, sidecar_path)
                source_records.append(
                    {
                        "slot": slot_label,
                        "source": raw_source.resolve(),
                        "sidecar": sidecar_path.resolve() if sidecar_path is not None else None,
                    }
                )

            if len(raw_sources) > 1:
                import pandas as pd
                base_columns = None
                for src in raw_sources:
                    try:
                        df_cols = tuple(pd.read_csv(src, header=[0, 1, 2], nrows=0).columns)
                        if base_columns is None:
                            base_columns = df_cols
                        elif df_cols != base_columns:
                            raise ValueError(
                                f"\nCRITICAL ERROR: {raw_sources[0].parent.name} and {src.parent.name} have different body parts or structures! "
                                f"You likely changed config.yml or added a model after modifying body parts. "
                                f"EKS cannot ensemble them. Please verify your model training configurations.\n"
                            )
                    except Exception as e:
                        if isinstance(e, ValueError) and "CRITICAL ERROR" in str(e):
                            raise e

            _eks.smooth_ensemble_pose_csvs(
                input_csvs=raw_sources,
                ensemble_raw_csv=raw_csv,
                output_csv=eks_csv,
                smooth_param=smooth_param,
            )
            
            # Write sidecar for eks_csv and raw_csv (ensemble mean)
            import datetime
            for csv_output in [eks_csv, raw_csv]:
                _write_metadata_sidecar(
                    target_filepath=csv_output,
                    metadata={
                        "model_tag": pred_dir_name,
                        "mode": tracking_mode,
                        "ensemble_slots": [record["slot"] for record in source_records],
                        "pipeline_step": "eks",
                        "smooth_param": smooth_param,
                        "timestamp": datetime.datetime.now().isoformat() + "Z"
                    }
                )

            provenance_file = raw_csv.parent / f"{cam}_eks_model_provenance.txt"
            selected_slot_text = (
                ", ".join(_model_slot_label(slot) for slot in selected_slots)
                if selected_slots is not None
                else "all discovered model slots"
            )
            slots_used = ", ".join(record["slot"] for record in source_records)
            source_lines = "\n".join(
                f"  - Slot: {record['slot']}\n"
                f"    Source CSV: {record['source']}\n"
                f"    EKS input sidecar: {record['sidecar'] if record['sidecar'] is not None else 'n/a'}"
                for record in source_records
            )
            try:
                provenance_file.write_text(
                    f"Trial: {trial_dir.resolve()}\n"
                    f"Model Tag: {pred_dir_name}\n"
                    f"Camera: {cam}\n"
                    f"Selected Slots: {selected_slot_text}\n"
                    f"Slots Used: {slots_used}\n"
                    f"Official EKS Function: {_eks.PANINSKI_EKS_FUNCTION}\n"
                    f"Smooth Param: {smooth_param}\n"
                    "EKS input model predictions:\n"
                    f"{source_lines}\n"
                )
            except OSError as _prov_err:
                logger.warning("[eks] Could not write provenance file %s: %s", provenance_file, _prov_err)
            logger.info("EKS written: %s (%d model prediction(s))", eks_csv, len(raw_sources))
            eks_outputs_written += 1
            cameras_smoothed.add(cam)
            trials_with_output.add(trial_dir.name)
    trials_dropped = [d.name for d in trial_dirs if d.name not in trials_with_output]
    if trials_dropped:
        logger.warning(
            "[eks] %d/%d trial(s) produced no EKS output: %s",
            len(trials_dropped), total_trials, trials_dropped,
        )
    if skipped_cam_trials:
        logger.warning(
            "[eks] Skipped %d camera/trial combination(s) with no prediction CSVs.",
            skipped_cam_trials,
        )
    if eks_outputs_written == 0:
        raise RuntimeError(
            "EKS did not produce any smoothed outputs. Run `behavior-pipeline step predict` "
            "first and verify per-slot prediction CSVs exist under "
            f"trial/predictions/{pred_dir_name}/model_<slot>/<camera>.csv."
        )
    run_summary.add_custom_metric(
        "Trials producing output",
        f"{len(trials_with_output)}/{total_trials}",
    )
    run_summary.add_custom_metric(
        "Cameras smoothed",
        f"{len(cameras_smoothed)}  ({', '.join(sorted(cameras_smoothed))})" if cameras_smoothed else "0",
    )
    run_summary.add_custom_metric("EKS outputs written", str(eks_outputs_written))
    if skipped_cam_trials:
        run_summary.add_custom_metric("Camera/trial skips", str(skipped_cam_trials))
    if trials_dropped:
        run_summary.add_custom_metric(
            "Trials with no output",
            f"{len(trials_dropped)}: {', '.join(trials_dropped)}",
        )
    return True

def _eks_ensemble_count(pred_dir: Path, cam: str) -> int:
    provenance_file = pred_dir / f"{cam}_eks_model_provenance.txt"
    if provenance_file.exists():
        try:
            text = provenance_file.read_text(encoding="utf-8")
        except OSError:
            text = ""
        match = re.search(r"^Slots Used:\s*(.+)$", text, flags=re.MULTILINE)
        if match:
            slots = set(re.findall(r"\bmodel_\d+\b", match.group(1)))
            if slots:
                return len(slots)

    slot_sources = [
        slot_dir / f"{cam}.csv"
        for slot_dir in pred_dir.glob("model_*")
        if slot_dir.is_dir() and (slot_dir / f"{cam}.csv").exists()
    ]
    if slot_sources:
        return len(slot_sources)

    return 1

def _eks_used_slot_labels(pred_dir: Path, cam: str) -> List[str]:
    provenance_file = pred_dir / f"{cam}_eks_model_provenance.txt"
    if provenance_file.exists():
        try:
            text = provenance_file.read_text(encoding="utf-8")
        except OSError:
            text = ""
        match = re.search(r"^Slots Used:\s*(.+)$", text, flags=re.MULTILINE)
        if match:
            slots = set(re.findall(r"\bmodel_\d+\b", match.group(1)))
            if slots:
                return sorted(slots, key=lambda label: int(label.rsplit("_", 1)[1]))

    return sorted(
        (
            slot_dir.name
            for slot_dir in pred_dir.glob("model_*")
            if slot_dir.is_dir()
            and slot_dir.name.rsplit("_", 1)[-1].isdigit()
            and (slot_dir / f"{cam}.csv").exists()
        ),
        key=lambda label: int(label.rsplit("_", 1)[1]),
    )
