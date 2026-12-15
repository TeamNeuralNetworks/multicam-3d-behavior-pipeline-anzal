"""
scaffold.py — Side-file creation for the adopt step.

Writes the files that ingest normally produces so every downstream step finds
the analysis root in the expected state:

  • outputs/hardware_analysis/conversion_ledger.csv  (synthetic, from ffprobe data)
  • outputs/hardware_analysis/.ingest_complete
  • config.yml                                       (bootstrapped from template)
  • pipeline_state.json                              (ingest marked done)
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_ADOPTED_SOURCE = "(adopted)"
_ADOPTED_CRF    = "(unknown)"


def build_ledger_rows(
    trials_probe: List[Tuple[Path, Dict[str, Path], Dict[str, Tuple[int, float]]]],
    ref_cam: str,
) -> List[dict]:
    """
    Convert probe results into a list of dicts matching LEDGER_COLUMNS.

    Parameters
    ----------
    trials_probe:
        List of (trial_dir, cam_mp4s, probe_results) tuples.
    ref_cam:
        Reference camera name used to compute Trial_Cam_Mismatch values.
    """
    from behavior_pipeline.pipeline.batch_convert import LEDGER_COLUMNS  # noqa: F401 — validates schema
    rows = []
    for trial_dir, cam_mp4s, probe_results in trials_probe:
        valid = {c: f for c, (f, _s) in probe_results.items() if f > 0}
        ref_frames = valid.get(ref_cam) or (next(iter(valid.values())) if valid else 0)
        for cam, mp4 in cam_mp4s.items():
            frames, size_mb = probe_results.get(cam, (-1, 0.0))
            safe = max(frames, 0)
            rows.append({
                "Source_AVI":                _ADOPTED_SOURCE,
                "Converted_MP4":             str(mp4),
                "Camera_Name":               cam,
                "AVI_Frames":                safe,
                "MP4_Frames":                safe,
                "Frame_Mismatch":            0,
                "Trial_Cam_Mismatch":        (safe - ref_frames) if (safe > 0 and ref_frames > 0) else 0,
                "AVI_Size_MB":               0.0,
                "MP4_Size_MB":               round(size_mb, 3),
                "Total_Process_Time_Seconds": 0.0,
                "CRF":                       _ADOPTED_CRF,
            })
    return rows


def write_ledger(ledger_dir: Path, rows: List[dict], force: bool = False) -> bool:
    """
    Write the synthetic conversion_ledger.csv.

    Returns True if the file was written, False if it already existed and
    *force* was not set.
    """
    from behavior_pipeline.pipeline.batch_convert import LEDGER_COLUMNS, LEDGER_FILENAME
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = ledger_dir / LEDGER_FILENAME
    from behavior_pipeline.utils.file_io import atomic_destination, locked_path

    with locked_path(ledger_path):
        if ledger_path.exists() and not force:
            return False
        with atomic_destination(ledger_path) as staged:
            with staged.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
    logger.info("[adopt] Wrote synthetic ledger to %s", ledger_path)
    return True


def write_ingest_sentinel(ledger_dir: Path, force: bool = False) -> None:
    """Write the .ingest_complete sentinel that marks ingest as finished."""
    ledger_dir.mkdir(parents=True, exist_ok=True)
    sentinel = ledger_dir / ".ingest_complete"
    if sentinel.exists() and not force:
        return
    from behavior_pipeline.utils.file_io import atomic_destination

    with atomic_destination(sentinel) as staged:
        staged.write_text("adopted\n", encoding="utf-8")


def bootstrap_config(
    input_root: Path,
    repo_root: Path,
    cameras: List[str],
    ref_cam: str,
    force: bool = False,
) -> bool:
    """
    Create config.yml at *input_root* if it does not already exist.

    Copies config_template.yml from *repo_root*, then overwrites cameras,
    reference_camera, and paths.analysis_root with the detected/provided values.

    Returns True if the file was written.
    """
    from behavior_pipeline.core.config import edit_config, load_config_template

    config_path = input_root / "config.yml"
    if config_path.exists() and not force:
        logger.info("[adopt] Preserving existing config.yml at %s.", config_path)
        return False

    has_any_tsv = any(input_root.rglob("*-relative times.txt"))
    with edit_config(config_path, initial=load_config_template(repo_root)) as cfg_data:
        cfg_data["cameras"] = cameras
        cfg_data["reference_camera"] = ref_cam
        if "MirrorSideCam" not in cameras:
            cfg_data["preprocess"] = {}
            cfg_data.pop("virtual_cameras", None)
        if not has_any_tsv:
            cfg_data.setdefault("sync", {})["mode"] = "video_only"
        paths_block = cfg_data.setdefault("paths", {})
        paths_block["analysis_root"] = str(input_root)
        paths_block.pop("active_analysis_root", None)
        paths_block["config_path"] = str(config_path)

    logger.info("[adopt] Wrote config.yml → %s", config_path)
    return True


def mark_ingest_done(analysis_root: Path) -> None:
    """
    Mark both 'ingest' and 'adopt' as done in pipeline_state.json.

    Marking 'ingest' done means downstream steps that check step_done('ingest')
    will see the analysis root as correctly initialised.
    """
    from behavior_pipeline.core.state import record_steps

    record_steps(analysis_root, ingest="done", adopt="done")
    logger.info("[adopt] Marked ingest + adopt → done in pipeline_state.json")
