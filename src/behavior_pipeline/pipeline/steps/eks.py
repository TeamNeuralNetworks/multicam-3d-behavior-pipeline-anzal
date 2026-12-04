from behavior_pipeline.pipeline import orchestrator
import logging
import os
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


def _eks_one_job(args: tuple) -> dict:
    """Process one (trial, cam) EKS job in a worker process.

    Top-level function so it is picklable by ProcessPoolExecutor.
    Returns a result dict consumed by run_eks to aggregate metrics.
    """
    (
        trial_dir_str, cam, pred_dir_name, smooth_param,
        tracking_mode, selected_slot_labels,
    ) = args

    trial_dir = Path(trial_dir_str)
    pred_dir = trial_dir / "predictions" / pred_dir_name

    result = {
        "ok": False, "wrote": False,
        "cam": cam, "trial": trial_dir.name,
        "error": None,
    }

    try:
        from behavior_pipeline.pipeline import eks_smoother as _eks
        from behavior_pipeline.core.utils import _write_metadata_sidecar
        from behavior_pipeline.core.provenance import input_identity
        from behavior_pipeline.utils.file_io import file_digest
        from behavior_pipeline.core.hardware import _model_slot_label
        import datetime, shutil

        slot_dirs = sorted(
            d for d in pred_dir.glob("model_*")
            if d.is_dir() and d.name.split("_")[-1].isdigit()
        )
        if selected_slot_labels is not None:
            slot_dirs = [pred_dir / lbl for lbl in selected_slot_labels]

        raw_sources = [
            slot_dir / f"{cam}.csv"
            for slot_dir in slot_dirs
            if (slot_dir / f"{cam}.csv").exists()
        ]

        if not raw_sources:
            legacy_csv = pred_dir / f"{cam}.csv"
            if not legacy_csv.exists() and (trial_dir / f"{cam}.csv").exists():
                legacy_csv = trial_dir / f"{cam}.csv"
            if legacy_csv.exists():
                raw_sources = [legacy_csv]

        if not raw_sources:
            result["error"] = "no_csvs"
            result["ok"] = True
            return result

        if len(raw_sources) > 1:
            import pandas as pd
            base_columns = None
            for src in raw_sources:
                try:
                    df_cols = tuple(pd.read_csv(src, header=[0, 1, 2], nrows=0).columns)
                except Exception:
                    continue
                if base_columns is None:
                    base_columns = df_cols
                elif df_cols != base_columns:
                    raise ValueError(
                        f"Column mismatch between {raw_sources[0].parent.name} and "
                        f"{src.parent.name} for {cam} in {trial_dir.name}. "
                        "EKS cannot ensemble them — bodyparts or model structures differ."
                    )

        source_records = []
        for raw_source in raw_sources:
            slot_label = raw_source.parent.name if raw_source.parent.name.startswith("model_") else "legacy"
            sidecar_path = None
            if slot_label.startswith("model_"):
                sidecar_path = raw_source.with_name(f"{cam}_eks_input.csv")
                shutil.copyfile(raw_source, sidecar_path)
            source_records.append({
                "slot": slot_label,
                "source": raw_source.resolve(),
                "sidecar": sidecar_path.resolve() if sidecar_path is not None else None,
            })

        raw_csv = pred_dir / f"{cam}.csv"
        eks_csv = raw_csv.parent / f"{cam}_eks.csv"

        inputs = [input_identity(source) for source in raw_sources if source.resolve() != raw_csv.resolve()]
        _eks.smooth_ensemble_pose_csvs(
            input_csvs=raw_sources,
            ensemble_raw_csv=raw_csv,
            output_csv=eks_csv,
            smooth_param=smooth_param,
        )

        now_ts = datetime.datetime.now().isoformat() + "Z"
        for csv_output in [eks_csv, raw_csv]:
            _write_metadata_sidecar(
                target_filepath=csv_output,
                metadata={
                    "model_tag": pred_dir_name,
                    "mode": tracking_mode,
                    "ensemble_slots": [r["slot"] for r in source_records],
                    "pipeline_step": "eks",
                    "environment_role": "lightning-pose",
                    "inputs": inputs,
                    "output_sha256": file_digest(csv_output),
                    "smooth_param": smooth_param,
                    "config_inputs": {"lightning_pose.smooth_param": smooth_param},
                    "config_defaults": {"lightning_pose.smooth_param": 10.0},
                    "timestamp": now_ts,
                },
            )

        slots_used = ", ".join(r["slot"] for r in source_records)
        source_lines = "\n".join(
            f"  - Slot: {r['slot']}\n"
            f"    Source CSV: {r['source']}\n"
            f"    EKS input sidecar: {r['sidecar'] if r['sidecar'] is not None else 'n/a'}"
            for r in source_records
        )
        selected_text = (
            ", ".join(selected_slot_labels) if selected_slot_labels is not None
            else "all discovered model slots"
        )
        provenance_file = raw_csv.parent / f"{cam}_eks_model_provenance.txt"
        try:
            provenance_file.write_text(
                f"Trial: {trial_dir.resolve()}\n"
                f"Model Tag: {pred_dir_name}\n"
                f"Camera: {cam}\n"
                f"Selected Slots: {selected_text}\n"
                f"Slots Used: {slots_used}\n"
                f"Official EKS Function: {_eks.PANINSKI_EKS_FUNCTION}\n"
                f"Smooth Param: {smooth_param}\n"
                "EKS input model predictions:\n"
                f"{source_lines}\n"
            )
        except OSError:
            pass

        result["ok"] = True
        result["wrote"] = True
        result["n_sources"] = len(raw_sources)
        result["eks_csv"] = str(eks_csv)

    except Exception as exc:
        result["ok"] = False
        result["error"] = str(exc)

    return result


def run_eks(cfg, paths, analysis_root, cameras, force, lp_cfg):
    _require_env("lightning_pose", "eks", "lightning-pose")
    smooth_param = lp_cfg.get("smooth_param", 10.0)
    pred_dir_name = _prediction_dir_name_from_cfg(cfg)
    tracking_mode = _tracking_mode_from_cfg(cfg)
    selected_slots = None if force is True or force == [] else _parse_model_slots(force, cfg.get("ensemble_size", 5))
    selected_slot_labels = (
        [_model_slot_label(s) for s in selected_slots]
        if selected_slots is not None else None
    )

    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
    trial_dirs = sorted(trial_dirs)
    total_trials = len(trial_dirs)

    # Build flat job list: one entry per (trial, camera)
    jobs = [
        (str(trial_dir), cam, pred_dir_name, smooth_param, tracking_mode, selected_slot_labels)
        for trial_dir in trial_dirs
        for cam in cameras
    ]
    n_jobs = len(jobs)

    n_workers = min(n_jobs, int(lp_cfg.get("eks_workers", os.cpu_count() or 4)))
    logger.info(
        "[eks] Smoothing %d trial(s) × %d camera(s) = %d jobs across %d worker(s).",
        total_trials, len(cameras), n_jobs, n_workers,
    )

    import concurrent.futures
    eks_outputs_written = 0
    skipped_cam_trials = 0
    cameras_smoothed: set = set()
    trials_with_output: set = set()
    failures: list = []

    def _record_eks_result(done_count: int, job: tuple, res: dict) -> None:
        nonlocal eks_outputs_written, skipped_cam_trials
        trial_dir_str, cam = job[0], job[1]
        trial_name = Path(trial_dir_str).name
        if not res["ok"]:
            logger.error("[eks] Failed %s / %s: %s", trial_name, cam, res.get("error"))
            failures.append((trial_name, cam, res.get("error", "unknown")))
        elif res.get("error") == "no_csvs":
            logger.warning("[eks] No prediction CSVs for camera '%s' in trial '%s' — skipping.", cam, trial_name)
            skipped_cam_trials += 1
        elif res.get("wrote"):
            logger.info(
                "[eks] %d/%d  %s / %s → %s",
                done_count, n_jobs, trial_name, cam, res.get("eks_csv", ""),
            )
            eks_outputs_written += 1
            cameras_smoothed.add(cam)
            trials_with_output.add(trial_name)

    if n_workers <= 1:
        for done_count, job in enumerate(jobs, 1):
            trial_name, cam = Path(job[0]).name, job[1]
            try:
                res = _eks_one_job(job)
            except Exception as exc:
                logger.error("[eks] Unexpected worker crash for %s / %s: %s", trial_name, cam, exc)
                failures.append((trial_name, cam, str(exc)))
                continue
            _record_eks_result(done_count, job, res)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            future_to_job = {pool.submit(_eks_one_job, job): job for job in jobs}
            done_count = 0
            for future in concurrent.futures.as_completed(future_to_job):
                done_count += 1
                job = future_to_job[future]
                trial_name, cam = Path(job[0]).name, job[1]
                try:
                    res = future.result()
                except Exception as exc:
                    logger.error("[eks] Unexpected worker crash for %s / %s: %s", trial_name, cam, exc)
                    failures.append((trial_name, cam, str(exc)))
                    continue
                _record_eks_result(done_count, job, res)

    if failures:
        fail_lines = "\n".join(f"  {t}/{c}: {e}" for t, c, e in failures)
        logger.error("[eks] %d job(s) failed:\n%s", len(failures), fail_lines)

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
    if failures:
        run_summary.add_custom_metric("EKS failures", str(len(failures)))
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
