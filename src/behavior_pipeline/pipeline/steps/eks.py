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
        tracking_mode, selected_slot_labels, staging_root,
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
        from behavior_pipeline.core.provenance import input_identity
        from behavior_pipeline.pipeline.format_utils import validate_pose_frames
        from behavior_pipeline.utils.file_io import file_digest
        from behavior_pipeline.core.hardware import _model_slot_label
        import datetime, shutil

        raw_sources = [pred_dir / slot / f"{cam}.csv" for slot in selected_slot_labels]
        missing = [source for source in raw_sources if not source.is_file()]
        if missing:
            raise ValueError(f"Missing ensemble predictions: {missing}. Run predict for all selected slots and cameras.")
        for source in raw_sources:
            frame, _ = _eks._load_prediction_csv(source)
            validate_pose_frames(frame, source)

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
                source_directory = Path(staging_root) / slot_label
                source_directory.mkdir(parents=True, exist_ok=True)
                sidecar_path = source_directory / f"{cam}_eks_input.csv"
                shutil.copyfile(raw_source, sidecar_path)
            source_records.append({
                "slot": slot_label,
                "source": raw_source.resolve(),
                "sidecar": sidecar_path.resolve() if sidecar_path is not None else None,
            })

        raw_csv = Path(staging_root) / f"{cam}.csv"
        eks_csv = raw_csv.parent / f"{cam}_eks.csv"

        inputs = [input_identity(record["source"], snapshot=record["sidecar"]) for record in source_records]
        _eks.smooth_ensemble_pose_csvs(
            input_csvs=[record["sidecar"] for record in source_records],
            ensemble_raw_csv=raw_csv,
            output_csv=eks_csv,
            smooth_param=smooth_param,
        )

        import json

        for csv_output in (eks_csv, raw_csv):
            csv_output.with_suffix(".metadata.json").write_text(json.dumps({
                "model_tag": pred_dir_name, "mode": tracking_mode,
                "ensemble_slots": selected_slot_labels,
                "pipeline_step": "eks", "environment_role": "lightning-pose",
                "inputs": inputs, "output_sha256": file_digest(csv_output),
                "required_input_sidecars": [entry["path"] for entry in inputs],
                "smooth_param": smooth_param,
                "config_inputs": {"lightning_pose.smooth_param": smooth_param},
                "config_defaults": {"lightning_pose.smooth_param": 10.0},
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }, indent=2), encoding="utf-8")

        slots_used = ", ".join(r["slot"] for r in source_records)
        source_lines = "\n".join(
            f"  - Slot: {r['slot']}\n"
            f"    Source CSV: {r['source']}\n"
            f"    EKS input sidecar: {pred_dir / r['sidecar'].relative_to(staging_root)}"
            for r in source_records
        )
        selected_text = ", ".join(selected_slot_labels)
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
    _require_env("lightning_pose", "eks", "lightning-pose", extra_modules=("eks",))
    import concurrent.futures
    import tempfile

    from behavior_pipeline.core.provenance import freshness, load_workspace_locations
    from behavior_pipeline.utils.file_io import publish_files
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs

    smooth_param = lp_cfg.get("smooth_param", 10.0)
    tag = _prediction_dir_name_from_cfg(cfg)
    mode = _tracking_mode_from_cfg(cfg)
    trials = sorted(get_configured_trial_dirs(analysis_root, cfg))
    if not trials or not cameras:
        raise RuntimeError("No eligible trials or configured cameras for EKS.")
    max_slots = max(int(getattr(orchestrator, "MAX_MODEL_SLOTS", 5)), int(cfg.get("ensemble_size", 5) or 5))
    selected = None if force is True or force == [] else _parse_model_slots(force, max_slots)
    slots = [_model_slot_label(slot) for slot in selected] if selected is not None else sorted({
        directory.name for trial in trials for directory in (trial / "predictions" / tag).glob("model_*")
        if directory.is_dir() and directory.name.removeprefix("model_").isdecimal()
    })
    if not slots:
        raise RuntimeError(f"No ensemble prediction slots found for {tag}. Run predict first.")
    locations = load_workspace_locations(analysis_root)
    for trial in trials:
        for slot in slots:
            for camera in cameras:
                source = trial / "predictions" / tag / slot / f"{camera}.csv"
                if not source.is_file():
                    raise RuntimeError(
                        f"Missing or stale ensemble prediction (file not found): {source}. "
                        "Run predict for every view and slot."
                    )
                if freshness(source, cfg, locations=locations, workspace_paths=paths) == "stale":
                    raise RuntimeError(
                        f"Missing or stale ensemble prediction (inputs changed since predict ran): {source}. "
                        "Run predict for every view and slot."
                    )

    with tempfile.TemporaryDirectory(prefix="bp-eks-") as workdir:
        staging = {trial: Path(workdir) / str(index) for index, trial in enumerate(trials)}
        jobs = [(str(trial), camera, tag, smooth_param, mode, slots, str(staging[trial]))
                for trial in trials for camera in cameras]
        workers = max(1, min(len(jobs), int(lp_cfg.get("eks_workers", os.cpu_count() or 4))))
        if workers == 1:
            results = [_eks_one_job(job) for job in jobs]
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_eks_one_job, jobs))
        failures = [f"{result['trial']}/{result['cam']}: {result['error']}"
                    for result in results if not result["ok"] or not result["wrote"]]
        if failures:
            raise RuntimeError("EKS failed: " + "; ".join(failures))
        for trial, directory in staging.items():
            destination = trial / "predictions" / tag
            publish_files({source: destination / source.relative_to(directory)
                           for source in directory.rglob("*") if source.is_file()}, destination)
    run_summary.add_custom_metric("Trials producing output", f"{len(trials)}/{len(trials)}")
    run_summary.add_custom_metric("Cameras smoothed", ", ".join(cameras))
    run_summary.add_custom_metric("EKS outputs written", str(len(jobs)))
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
