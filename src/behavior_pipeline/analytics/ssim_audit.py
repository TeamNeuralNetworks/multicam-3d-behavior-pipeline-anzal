"""
behavior_pipeline.analytics.ssim_audit
=======================================
Standalone SSIM quality audit for converted MP4 recordings.

Accepts a raw-AVI dropzone and a converted-MP4 root, pairs every .avi to
its corresponding .mp4 by relative path, computes structural similarity
(SSIM) via FFmpeg's built-in ssim lavfi filter, and writes a CSV report.

Both video streams are converted to grayscale before comparison so that
chroma differences between the source colour space (e.g. yuvj420p) and
the H.264 output do not inflate the error.

CLI
---
    behavior-pipeline ssim-audit \\
        --raw       /mnt/c/.../raw_recordings \\
        --converted /mnt/c/.../analysis       \\
        --output    /mnt/c/.../ssim_report.csv \\
        --workers   2

Public API
----------
    run_ssim_audit(raw_root, analysis_root, output_csv, max_workers)
        Pair, compute, and write the report.  Returns the output_csv path.
"""

from __future__ import annotations

import csv
import logging
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

SSIM_REPORT_COLUMNS: list[str] = [
    "Source_AVI",
    "Converted_MP4",
    "Trial",
    "Camera",
    "SSIM",
    "Status",
]


def _ffmpeg() -> str:
    from behavior_pipeline.pipeline.batch_convert import FFMPEG
    return FFMPEG


def _popen_flags() -> dict:
    from behavior_pipeline.pipeline.batch_convert import _POPEN_FLAGS
    return _POPEN_FLAGS


def _certified_raw_slice(
    mp4_path: Path,
    n_raw: int,
    n_conv: int,
) -> Tuple[Tuple[int, int] | None, str | None]:
    """Return ``((start, end), None)`` for certified sync slices or ``(None, status)``."""
    import json

    marker = mp4_path.parent / ".smart_sync_applied"
    if marker.is_file():
        try:
            record = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        for entry in (record.get("cameras") or {}).values():
            if not isinstance(entry, dict) or entry.get("video") != mp4_path.name:
                continue
            mapping = entry.get("frame_mapping")
            if isinstance(mapping, list):
                if len(mapping) != n_conv:
                    return None, "FRAME_COUNT_MISMATCH"
                start = int(mapping[0]) if mapping else 0
                if (
                    0 <= start
                    and start + n_conv <= n_raw
                    and [int(x) for x in mapping] == list(range(start, start + n_conv))
                ):
                    return (start, start + n_conv), None
                return None, "REMAPPED_FRAMES"

    if n_raw == n_conv:
        return (0, n_raw), None

    if n_conv > n_raw:
        return None, "FRAME_COUNT_MISMATCH"

    preflight_marker = mp4_path.parent / ".preflight_ok"
    if preflight_marker.is_file():
        try:
            pf_record = json.loads(preflight_marker.read_text(encoding="utf-8"))
            if int(pf_record.get("frames") or -1) == n_conv:
                return (0, n_conv), None
        except (OSError, ValueError, TypeError):
            pass

    anc = mp4_path.parent
    for _ in range(5):
        for rel_ledger in (
            Path("outputs") / "hardware_analysis" / "conversion_ledger.csv",
            Path("conversion_ledger.csv"),
        ):
            ledger = anc / rel_ledger
            if not ledger.is_file():
                continue
            try:
                with ledger.open("r", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        row_mp4 = str(row.get("MP4_Path") or row.get("Destination_MP4") or "")
                        if row_mp4 and Path(row_mp4).resolve() == mp4_path.resolve():
                            cropped = int(float(row.get("Cropped_Frames") or 0))
                            if cropped == (n_raw - n_conv):
                                return (0, n_conv), None
            except (OSError, ValueError, TypeError):
                pass
        if anc.parent == anc:
            break
        anc = anc.parent

    return None, "FRAME_COUNT_MISMATCH"


def compute_ssim(avi_path: Path, mp4_path: Path) -> Tuple[float, str]:
    """
    Compute SSIM between *avi_path* (source) and *mp4_path* (converted).

    Uses FFmpeg's ssim lavfi filter with both streams forced to grayscale.
    """
    import numpy as np
    from behavior_pipeline.pipeline.batch_convert import probe_video_timeline

    try:
        raw_times, _ = probe_video_timeline(avi_path)
        converted_times, _ = probe_video_timeline(mp4_path)
        if len(raw_times) == 0 or len(converted_times) == 0:
            return -1.0, "ERROR"
        raw_slice, reject_status = _certified_raw_slice(
            mp4_path,
            len(raw_times),
            len(converted_times),
        )
        if raw_slice is None:
            return -1.0, str(reject_status or "FRAME_COUNT_MISMATCH")

        start_idx, end_idx = raw_slice
        raw_win = raw_times[start_idx:end_idx]
        if len(raw_win) != len(converted_times) or not np.allclose(
            raw_win - raw_win[0],
            converted_times - converted_times[0],
            rtol=0,
            atol=0.002,
        ):
            return -1.0, "PRESENTATION_TIMING_MISMATCH"

        if (start_idx, end_idx) == (0, len(raw_times)):
            ref_filter = "[0:v]format=gray,setpts=PTS-STARTPTS[ref]"
        else:
            ref_filter = (
                f"[0:v]trim=start_frame={start_idx}:end_frame={end_idx},"
                "setpts=PTS-STARTPTS,format=gray[ref]"
            )
        cmd = [
            _ffmpeg(), "-y",
            "-i", str(avi_path),
            "-i", str(mp4_path),
            "-lavfi", f"{ref_filter};"
                      "[1:v]format=gray,setpts=PTS-STARTPTS[dist];"
                      "[ref][dist]ssim=shortest=1:repeatlast=0",
            "-f", "null", "-",
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=7200,
            **_popen_flags(),
        )
        match = re.search(r"All:([0-9.]+)", result.stderr)
        if result.returncode == 0 and match:
            return float(match.group(1)), "OK"
        logger.warning("[SSIM] No 'All:' value in FFmpeg output for %s", avi_path.name)
        return -1.0, "ERROR"
    except subprocess.TimeoutExpired:
        logger.warning("[SSIM] Timed out (7200 s) for %s", avi_path.name)
        return -1.0, "TIMEOUT"
    except Exception as exc:
        logger.warning("[SSIM] Failed for %s: %s", avi_path.name, exc)
        return -1.0, "ERROR"


def _active_run_root_from_config(analysis_root: Path) -> Path | None:
    cfg_file = analysis_root / "config.yml"
    if not cfg_file.is_file():
        return None
    try:
        import yaml
        from behavior_pipeline.utils.path_utils import robust_resolve

        cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        paths_cfg = cfg.get("paths") or {}
        active_key = paths_cfg.get("active_analysis_root")
        roots_map = paths_cfg.get("analysis_roots") or {}
        if active_key and active_key in roots_map:
            return robust_resolve(str(roots_map[active_key]), config_dir=analysis_root)
        if active_key and (analysis_root / str(active_key)).is_dir():
            return (analysis_root / str(active_key)).resolve()
    except Exception:
        return None
    return None


def _find_pairs(raw_root: Path, analysis_root: Path):
    """
    Walk *raw_root* for .avi files and match each to a .mp4 in *analysis_root*
    at the same relative path with the extension swapped.

    Unmatched AVIs are warned about but do not abort the audit.
    """
    pairs: List[Tuple[Path, Path]] = []
    missing = []
    roots = [analysis_root, *sorted(path for path in analysis_root.glob("run_*") if path.is_dir())]
    active_run_dir = _active_run_root_from_config(analysis_root)

    for avi in sorted(raw_root.rglob("*.avi")):
        try:
            rel = avi.relative_to(raw_root)
        except ValueError:
            continue
        relative = rel.with_suffix(".mp4")
        candidates = [root / relative for root in roots]
        candidates.extend(root / raw_root.name / relative for root in roots)
        matches = [path for path in dict.fromkeys(candidates) if path.is_file()]
        if len(matches) > 1 and active_run_dir is not None:
            active_matches = []
            for cand in matches:
                try:
                    cand.resolve().relative_to(active_run_dir.resolve())
                    active_matches.append(cand)
                except ValueError:
                    continue
            if len(active_matches) == 1:
                matches = active_matches
        if len(matches) == 1:
            pairs.append((avi, matches[0]))
        else:
            trial, camera = _trial_and_camera(avi, raw_root)
            missing.append({"Source_AVI": str(avi), "Converted_MP4": "", "Trial": trial,
                            "Camera": camera, "SSIM": "",
                            "Status": "AMBIGUOUS_CONVERSION" if matches else "MISSING_CONVERSION"})

    return pairs, missing


def _trial_and_camera(avi_path: Path, raw_root: Path) -> Tuple[str, str]:
    """Return (trial_name, camera_stem) from the AVI's position under raw_root."""
    try:
        parts = avi_path.relative_to(raw_root).parts
        trial = parts[-2] if len(parts) >= 2 else "unknown"
    except ValueError:
        trial = "unknown"
    return trial, avi_path.stem


def _audit_one(avi: Path, mp4: Path, raw_root: Path) -> dict:
    trial, camera = _trial_and_camera(avi, raw_root)
    logger.info("[SSIM] Computing  %s / %s …", trial, camera)
    ssim_val, status = compute_ssim(avi, mp4)
    ssim_str = f"{ssim_val:.6f}" if status == "OK" else status
    logger.info("[SSIM] Done       %s / %s  →  %s", trial, camera, ssim_str)
    return {
        "Source_AVI":    str(avi),
        "Converted_MP4": str(mp4),
        "Trial":         trial,
        "Camera":        camera,
        "SSIM":          ssim_str,
        "Status":        status,
    }


def run_ssim_audit(
    raw_root: Path,
    analysis_root: Path,
    output_csv: Path,
    max_workers: int = 2,
) -> Path:
    """
    Pair every .avi in *raw_root* with its converted .mp4 in *analysis_root*,
    compute SSIM for each pair in parallel, and write a CSV report.

    Parameters
    ----------
    raw_root : Path
        Directory containing original .avi recordings (the raw dropzone).
    analysis_root : Path
        Directory containing converted .mp4 files.  Must mirror the
        subdirectory structure of *raw_root*.
    output_csv : Path
        Destination for the SSIM report CSV.
    max_workers : int
        Parallel FFmpeg processes.  Keep at 2–3; each is heavily CPU-bound.

    Returns
    -------
    Path
        The written *output_csv* path.
    """
    raw_root      = Path(raw_root).resolve()
    analysis_root = Path(analysis_root).resolve()
    output_csv    = Path(output_csv)

    from behavior_pipeline.utils.file_io import atomic_destination

    pairs, rows = _find_pairs(raw_root, analysis_root)
    if not pairs:
        logger.error(
            "[SSIM] No AVI↔MP4 pairs found. "
            "Verify --raw (%s) and --converted (%s) point to matching directory trees.",
            raw_root, analysis_root,
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    logger.info("[SSIM] Starting audit: %d pair(s), %d worker(s).", len(pairs), max_workers)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_audit_one, avi, mp4, raw_root): (avi, mp4)
            for avi, mp4 in pairs
        }
        total = len(futures)
        for done, fut in enumerate(as_completed(futures), 1):
            avi, mp4 = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:
                logger.error("[SSIM] Worker crashed for %s: %s", avi.name, exc)
                trial, camera = _trial_and_camera(avi, raw_root)
                row = {
                    "Source_AVI":    str(avi),
                    "Converted_MP4": str(mp4),
                    "Trial":         trial,
                    "Camera":        camera,
                    "SSIM":          "ERROR",
                    "Status":        "WORKER_CRASH",
                }
            rows.append(row)
            logger.info("[SSIM] Progress: %d / %d", done, total)

    with atomic_destination(output_csv) as staged:
        with staged.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=SSIM_REPORT_COLUMNS)
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: row["Source_AVI"]))

    ok     = [r for r in rows if r["Status"] == "OK"]
    failed = [r for r in rows if r["Status"] != "OK"]
    logger.info(
        "[SSIM] Audit complete — %d OK  |  %d failed/timed-out.  Report → %s",
        len(ok), len(failed), output_csv,
    )
    if ok:
        vals = [float(r["SSIM"]) for r in ok]
        logger.info(
            "[SSIM] Score summary — min=%.4f  mean=%.4f  max=%.4f  (≥0.98 = excellent)",
            min(vals), sum(vals) / len(vals), max(vals),
        )
    if failed:
        for r in failed:
            logger.warning(
                "[SSIM] %s — %s / %s", r["Status"], r["Trial"], r["Camera"]
            )
    return output_csv
