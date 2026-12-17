from behavior_pipeline.pipeline import orchestrator
from behavior_pipeline.core import utils
from behavior_pipeline.core.utils import _prediction_dir_name_from_cfg
from behavior_pipeline.core.env import _require_env
from behavior_pipeline.utils.path_utils import trial_slot_pred_dir
import logging
import os
import secrets
import sys
import time
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional
import yaml

from behavior_pipeline.utils.log_utils import run_summary

logger = logging.getLogger(__name__)

_TRAINING_SEED_MANIFEST = "training_seeds.json"
_MAX_TORCH_SEED = 2**31 - 1


def _load_or_create_slot_training_seeds(model_root: Path, slot: int) -> dict[str, int]:
    """Return a persistent, distinct random seed pair for a model slot."""
    model_root = Path(model_root)
    model_root.mkdir(parents=True, exist_ok=True)
    manifest_path = model_root / _TRAINING_SEED_MANIFEST

    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid training seed manifest: {manifest_path}") from exc
    else:
        manifest = {"version": 1, "slots": {}}

    slots = manifest.get("slots")
    if not isinstance(slots, dict):
        raise ValueError(
            f"Invalid training seed manifest (missing slots mapping): {manifest_path}"
        )

    slot_label = orchestrator._model_slot_label(slot)
    existing = slots.get(slot_label)
    required_keys = ("rng_seed_data_pt", "rng_seed_model_pt")
    if existing is not None:
        if not isinstance(existing, dict) or any(
            not isinstance(existing.get(key), int)
            or not 0 < existing[key] <= _MAX_TORCH_SEED
            for key in required_keys
        ):
            raise ValueError(
                f"Invalid persisted seeds for {slot_label} in {manifest_path}"
            )
        logger.info(
            "Reusing persisted training seeds for %s: data=%d, model=%d",
            slot_label,
            existing["rng_seed_data_pt"],
            existing["rng_seed_model_pt"],
        )
        return {key: existing[key] for key in required_keys}

    used_seeds = {
        value
        for seed_pair in slots.values()
        if isinstance(seed_pair, dict)
        for key in required_keys
        if isinstance((value := seed_pair.get(key)), int)
    }

    def new_seed() -> int:
        while True:
            candidate = secrets.randbelow(_MAX_TORCH_SEED) + 1
            if candidate not in used_seeds:
                used_seeds.add(candidate)
                return candidate

    seed_pair = {
        "rng_seed_data_pt": new_seed(),
        "rng_seed_model_pt": new_seed(),
    }
    slots[slot_label] = seed_pair
    manifest["version"] = 1

    temp_path = manifest_path.with_suffix(".json.tmp")
    temp_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(manifest_path)
    logger.info(
        "Generated and persisted training seeds for %s: data=%d, model=%d (%s)",
        slot_label,
        seed_pair["rng_seed_data_pt"],
        seed_pair["rng_seed_model_pt"],
        manifest_path,
    )
    return seed_pair


def _configured_bodyparts(cfg: dict) -> List[str]:
    bodyparts = cfg.get("bodyparts")
    if bodyparts is None:
        bodyparts = cfg.get("annotation", {}).get("bodyparts", [])
    return list(bodyparts or [])


def run_build_lp(cfg, paths, projects_root, cameras, ref_cam, lp_cfg, force=False):
    from behavior_pipeline.pipeline import lp_builder as _lp
    from behavior_pipeline.utils.path_utils import configured_trial_selectors, get_configured_trial_dirs
    trial_dirs = get_configured_trial_dirs(paths["analysis_root"], cfg)
    ann_labeling_trials = (cfg.get("annotation") or {}).get("labeling_trials")
    has_labeling_subset = isinstance(ann_labeling_trials, list) and len(ann_labeling_trials) > 0
    if has_labeling_subset:
        lp_scope_cfg = {
            **cfg,
            "paths": {
                **(cfg.get("paths") or {}),
                "selected_trials": list(ann_labeling_trials),
            },
        }
        subset_trial_dirs = get_configured_trial_dirs(paths["analysis_root"], lp_scope_cfg)
        if subset_trial_dirs:
            trial_dirs = subset_trial_dirs
    if not trial_dirs:
        raise RuntimeError("No eligible trials for building LP projects.")
    # Always pass the full list so build_lp_from_dlc handles single- and multi-trial setups uniformly.
    dlc_root = paths.get("dlc_projects_root", projects_root)
    active_root = cfg.get("paths", {}).get("active_analysis_root", "")
    model_tag = cfg.get("paths", {}).get("model_tag", None)
    root_to_use = model_tag if model_tag is not None else active_root
    tracking_mode = utils._tracking_mode_from_cfg(cfg)

    # ── Resolve active bodyparts once for all generated LP projects ──────────
    canonical_bodyparts = _configured_bodyparts(cfg)
    holdout_selectors = lp_cfg.get("holdout_trials") or []
    held_out = set()
    if holdout_selectors:
        selection = {"paths": {"selected_trials": holdout_selectors}}
        held_out = set(get_configured_trial_dirs(paths["analysis_root"], selection))
        if not held_out or not held_out < set(trial_dirs):
            raise ValueError("holdout_trials must select a nonempty proper subset of the training project trials.")
    training_trials = [trial for trial in trial_dirs if trial not in held_out]
    from behavior_pipeline.pipeline.annotation_store import (
        _select_collected_csv,
        list_annotation_sessions,
    )
    from behavior_pipeline.pipeline.native_extractor import _find_camera_dlc_config

    try:
        heal_cfg = {
            **cfg,
            "paths": {
                **(cfg.get("paths") or {}),
                "analysis_root": str(paths["analysis_root"]),
            },
        }
        list_annotation_sessions(dlc_root, heal_cfg)
    except Exception as exc:
        logger.debug("Pre-build frame materialization check skipped: %s", exc)

    holdout_folders = {}
    camera_labels = {}
    recorded_source_trials: dict[str, Path] = {}
    explicit = (
        bool(has_labeling_subset)
        or bool(configured_trial_selectors(cfg))
        or (cfg.get("paths") or {}).get("trial_scope") is not None
    )
    for cam in cameras:
        dlc_cfg_path = _find_camera_dlc_config(dlc_root, cam)
        if dlc_cfg_path:
            folders = _lp.dlc_label_folders(dlc_cfg_path, trial_dirs, paths["analysis_root"], explicit=explicit)
            camera_labels[cam] = (dlc_cfg_path, folders)
            for folder in folders:
                tjson = folder / "trial.json"
                if tjson.is_file():
                    try:
                        tpayload = json.loads(tjson.read_text(encoding="utf-8"))
                        raw_src = tpayload.get("source_trial_dir")
                        raw_rel = tpayload.get("trial") or tpayload.get("trial_dir")
                        if raw_src:
                            src_p = Path(str(raw_src))
                            if src_p.is_dir() and not (src_p / ".preflight_failed").exists():
                                key = str(raw_rel or src_p.name).strip("/")
                                recorded_source_trials.setdefault(key, src_p.resolve())
                    except (OSError, ValueError):
                        pass
            if held_out:
                holdout_folders[cam] = _lp.dlc_label_folders(
                    dlc_cfg_path,
                    sorted(held_out),
                    paths["analysis_root"],
                    explicit=True,
                    strict_only=True,
                )
                if not holdout_folders[cam] or not (set(folders) - set(holdout_folders[cam])):
                    raise ValueError(f"{cam} needs labels in both training and held-out trials.")

    if recorded_source_trials:
        held_resolved = {h.resolve() for h in held_out}
        reanchored: list[Path] = []
        seen_resolved: set[Path] = set()
        for td in training_trials:
            rel_key = td.relative_to(paths["analysis_root"]).as_posix() if td.is_relative_to(paths["analysis_root"]) else td.name
            preferred = recorded_source_trials.get(rel_key) or recorded_source_trials.get(td.name) or td
            pref_res = preferred.resolve()
            if pref_res not in seen_resolved and pref_res not in held_resolved:
                seen_resolved.add(pref_res)
                reanchored.append(preferred)
        for src_td in recorded_source_trials.values():
            src_res = src_td.resolve()
            if src_res not in seen_resolved and src_res not in held_resolved:
                seen_resolved.add(src_res)
                reanchored.append(src_td)
        training_trials = reanchored

    if not canonical_bodyparts:
        ordered_lookup = ([ref_cam] if ref_cam in camera_labels else []) + [
            c for c in cameras if c in camera_labels and c != ref_cam
        ]
        for cam in ordered_lookup:
            cand_cfg_path = camera_labels[cam][0]
            try:
                with cand_cfg_path.open("r", encoding="utf-8") as fh:
                    dlc_parsed = yaml.safe_load(fh) or {}
                if dlc_parsed.get("bodyparts"):
                    canonical_bodyparts = [str(bp) for bp in dlc_parsed["bodyparts"]]
                    break
            except Exception:
                continue

    all_label_csvs = [
        selected_csv
        for _, folders in camera_labels.values()
        for folder in folders
        if (selected_csv := _select_collected_csv(folder, None)) is not None
    ]
    active_bodyparts_list = None
    dropped_bodyparts: set = set()
    if canonical_bodyparts:
        try:
            active_bodyparts_list, bodypart_counts = _lp.resolve_active_bodyparts_from_dlc_csvs(
                list(all_label_csvs),
                canonical_bodyparts,
            )
        except Exception as e:
            raise ValueError(
                "\nCRITICAL ERROR: Could not resolve active bodyparts from DLC labels. "
                "Check for corrupted CollectedData CSV files before rebuilding LP.\n"
                f"Underlying error: {e}"
            ) from e
        if not active_bodyparts_list:
            raise ValueError(
                "No active bodyparts have at least 3 complete x/y labels across all cameras. "
                f"Counts: {bodypart_counts}. LP project generation aborted."
            )
        if len(active_bodyparts_list) < len(canonical_bodyparts):
            dropped_bodyparts = set(canonical_bodyparts) - set(active_bodyparts_list)
            logger.warning(
                "Auto-cleanup dropped bodyparts with fewer than 3 complete global labels: %s",
                dropped_bodyparts,
            )

    # Accept image_resize as [h, w] list OR as image_height / image_width keys.
    _ir = lp_cfg.get("image_resize")
    if isinstance(_ir, (list, tuple)) and len(_ir) >= 2:
        image_resize = (int(_ir[0]), int(_ir[1]))
    else:
        image_resize = (int(lp_cfg.get("image_height", 256)), int(lp_cfg.get("image_width", 256)))

    suffix = f"_{root_to_use}" if root_to_use else ""
    lp_projects_built = 0
    skipped_cams: list = []
    cam_label_counts: dict = {}
    for cam in cameras:
        dlc_cfg_path, folders = camera_labels.get(cam, (None, []))
        if dlc_cfg_path is None:
            logger.warning("No DLC project for %s – skipping.", cam)
            skipped_cams.append(f"{cam} (no DLC project)")
            continue
        if not folders:
            logger.warning("No labeled data for %s – skipping.", cam)
            skipped_cams.append(f"{cam} (no labeled data)")
            continue
        cam_label_counts[cam] = len(folders)
        # Include analysis root in the LP project name so each quality
        # set gets its own directory (LP_FaceCam_cfr_15_GOP_30, etc.)
        lp_out = projects_root / f"LP_{cam}{suffix}"
        logger.info("Building LP project for %s → %s", cam, lp_out)
        _lp.build_lp_from_dlc(
            dlc_config    = dlc_cfg_path,
            output_lp_dir = lp_out,
            video_dir     = training_trials,
            trial_scope_root = paths["analysis_root"],
            label_folders = folders,
            explicit_label_scope = explicit,
            max_epochs    = lp_cfg.get("max_epochs",   750),
            backbone      = lp_cfg.get("backbone",     "resnet50_animal_ap10k"),
            image_resize  = image_resize,
            train_prob    = lp_cfg.get("train_prob",   0.8),
            multiview_training = False,
            training_overrides = lp_cfg.get("singleview_overrides", {}),
            active_bodyparts   = active_bodyparts_list,
            force              = force,
            holdout_sessions   = [folder.name for folder in holdout_folders.get(cam, ())],
            camera_name        = cam,
            cfg                = cfg,
        )
        lp_projects_built += 1
    if held_out and lp_projects_built != len(cameras):
        raise RuntimeError(f"Every camera needs training and holdout labels. Missing projects: {skipped_cams}")
    if lp_projects_built == 0:
        raise RuntimeError(
            "No LP projects were built — every camera either lacked a DLC project "
            "or had no labeled data. Label frames with dlc-label / label-{camera} "
            "before running build-lp."
        )
    built_cams = [cam for cam in cameras if (projects_root / f"LP_{cam}{suffix}").exists()]
    run_summary.add_custom_metric("LP projects built", str(lp_projects_built))
    if built_cams:
        run_summary.add_custom_metric(
            "Cameras",
            f"{len(built_cams)}  ({', '.join(built_cams)})",
        )
    if active_bodyparts_list:
        run_summary.add_custom_metric(
            "Bodyparts active",
            f"{len(active_bodyparts_list)}  ({', '.join(active_bodyparts_list)})",
        )
    if dropped_bodyparts:
        run_summary.add_custom_metric(
            "Bodyparts dropped",
            f"{len(dropped_bodyparts)}  ({', '.join(sorted(dropped_bodyparts))})",
        )
    if skipped_cams:
        run_summary.add_custom_metric(
            "Cameras skipped",
            f"{len(skipped_cams)}  ({', '.join(skipped_cams)})",
        )
    if cam_label_counts:
        total_expected = len(trial_dirs) if trial_dirs else 0
        counts_str = ",  ".join(f"{c}: {n}" for c, n in sorted(cam_label_counts.items()))
        run_summary.add_custom_metric(
            "Labeled trials per cam",
            f"(of {total_expected} total)\n  {counts_str}",
        )

    # Per-bodypart, per-camera labeled frame counts from the built LP CSVs
    if active_bodyparts_list and built_cams:
        import pandas as pd
        cam_bp_counts: Dict[str, Dict[str, int]] = {}
        for cam in built_cams:
            lp_csv = projects_root / f"LP_{cam}{suffix}" / f"CollectedData_{cam}.csv"
            if not lp_csv.exists():
                continue
            try:
                df = pd.read_csv(lp_csv, header=[0, 1, 2], index_col=0)
                bp_counts: Dict[str, int] = {}
                for bp in active_bodyparts_list:
                    bp_cols = [c for c in df.columns if c[1] == bp]
                    if not bp_cols:
                        bp_counts[bp] = 0
                        continue
                    bp_counts[bp] = int(
                        df[bp_cols].apply(pd.to_numeric, errors="coerce")
                        .notna().all(axis=1).sum()
                    )
                cam_bp_counts[cam] = bp_counts
            except Exception:
                pass
        if cam_bp_counts:
            lines = [f"(frames with complete x/y per bodypart, total in LP CSV)"]
            for bp in active_bodyparts_list:
                per_cam = "  ".join(
                    f"{cam}: {cam_bp_counts[cam].get(bp, 0)}"
                    for cam in sorted(cam_bp_counts)
                )
                lines.append(f"  {bp:<20} {per_cam}")
            run_summary.add_custom_metric(
                "Labeled frames per bodypart",
                "\n".join(lines),
            )
    if tracking_mode == "multiview":
        # All cameras must have LP projects for a valid multiview scaffold.
        missing_for_mv = [
            cam for cam in cameras
            if not (projects_root / f"LP_{cam}{suffix}").exists()
        ]
        if missing_for_mv:
            raise RuntimeError(
                f"Multiview scaffold failed — LP projects are missing for: {missing_for_mv}.\n"
                "All cameras need labeled data before multiview training can be scaffolded.\n"
                "Options:\n"
                f"  1. Label the missing cameras and re-run build-lp.\n"
                f"  2. Set lightning_pose.multiview: false in config.yml to train singleview "
                f"instead (the {lp_projects_built} singleview LP project(s) already built are ready to use)."
            )
        else:
            _lp.scaffold_multiview_from_single_projects(
                cameras=cameras,
                tag=root_to_use if root_to_use else "default",
                projects_root=projects_root,
                ref_camera=ref_cam,
                training_overrides = lp_cfg.get("multiview_overrides", {}),
                force=force,
                cfg=cfg,
            )
    return True


def _query_gpu_vram(gpu_idx: str) -> tuple[int, int]:
    """Return (used_mib, total_mib) for a specific GPU index via nvidia-smi."""
    import subprocess as _sp
    from behavior_pipeline.core.hardware import find_nvidia_smi

    smi_bin = find_nvidia_smi() or "nvidia-smi"
    try:
        out = _sp.check_output(
            [smi_bin, f"--id={gpu_idx}",
             "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        parts = out.strip().splitlines()[0].split(",")
        return int(parts[0].strip()), int(parts[1].strip())
    except Exception:
        return 0, 0


def _query_all_gpus() -> list:
    """Return [(idx, free_mib, total_mib)] for every GPU visible to nvidia-smi."""
    import subprocess as _sp
    from behavior_pipeline.core.hardware import find_nvidia_smi

    smi_bin = find_nvidia_smi() or "nvidia-smi"
    try:
        out = _sp.check_output(
            [smi_bin, "--query-gpu=index,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = line.split(",")
            if len(parts) != 3:
                continue
            try:
                gpus.append((parts[0].strip(), int(parts[1].strip()), int(parts[2].strip())))
            except ValueError:
                continue
        return gpus
    except Exception:
        return []


def _query_process_vram() -> dict:
    """Return {pid: used_mib} for every compute process across all GPUs."""
    import subprocess as _sp
    from behavior_pipeline.core.hardware import find_nvidia_smi

    smi_bin = find_nvidia_smi() or "nvidia-smi"
    try:
        out = _sp.check_output(
            [smi_bin, "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        result: dict = {}
        for line in out.strip().splitlines():
            parts = line.split(",")
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0].strip())
                mib = int(parts[1].strip())
                result[pid] = result.get(pid, 0) + mib
            except ValueError:
                continue
        return result
    except Exception:
        return {}


_INTERESTING_SUBPROC_LOG_TOKENS = (
    "[wsl2]",
    "[dali]",
    "[lp-train]",
    "[1/",
    "[2/",
    "[3/",
    "[4/",
    "[5/",
    "[6/",
    "[7/",
    "[8/",
    "[9/",
    "predicting ",
    "completed ",
    "model directory:",
    "output directory:",
    "videos to predict:",
    "gpu available:",
    "epoch ",
    "val_supervised_loss",
    "earlystopping",
    "unfreezing",
    "warning",
    "error",
    "exception",
    "traceback",
    "cannot fit pca",
    "outofmemory",
    "out of memory",
)


def _emit_new_log_lines(prefix: str, log_path: Path, offsets: dict[Path, int], *, flush_partial: bool = False) -> None:
    """Stream newly appended milestone lines from a subprocess log file into the main logger."""
    if not log_path.is_file():
        return
    try:
        data = log_path.read_bytes()
    except OSError:
        return
    start = offsets.get(log_path, 0)
    if start > len(data):
        start = 0
    chunk = data[start:]
    if not chunk:
        return
    if not flush_partial:
        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return
        chunk = chunk[: last_nl + 1]
    offsets[log_path] = start + len(chunk)
    text = chunk.decode("utf-8", errors="replace")
    for raw_line in text.splitlines():
        segments = [seg.strip() for seg in raw_line.split("\r") if seg.strip()]
        if not segments:
            continue
        clean = segments[-1]
        lower = clean.lower()
        # Filter noisy intermediate tqdm redraw bars while keeping summary/milestone lines
        if "%|" in clean and "100%|" not in clean:
            continue
        if any(tok in lower for tok in _INTERESTING_SUBPROC_LOG_TOKENS):
            logger.info("[%s] %s", prefix, clean)


def _log_subprocess_failure_tail(step_name: str, label: str, log_path: Path, max_lines: int = 40) -> None:
    """Emit the trailing lines of a failed subprocess log plus actionable remediation hints."""
    if not log_path.is_file():
        return
    try:
        raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    cleaned: list[str] = []
    for raw_line in raw_lines:
        segs = [s.strip() for s in raw_line.split("\r") if s.strip()]
        if segs:
            cleaned.append(segs[-1])
    tail = cleaned[-max_lines:]
    if not tail:
        return
    joined = "\n  ".join(tail)
    logger.error("[%s] Last %d line(s) from %s (%s):\n  %s", step_name, len(tail), label, log_path, joined)

    lower_blob = "\n".join(tail).lower()
    if any(tok in lower_blob for tok in ("cuvid", "nvdec", "nvcuvid", "dali")) and (
        "video" in lower_blob or "decoder" in lower_blob or "device" in lower_blob
    ):
        logger.error(
            "[%s] Hint: NVIDIA DALI GPU hardware video decoding (NVDEC) failed. "
            "On WSL2, open System & Environments in the UI (or run scripts/patch_dali_wsl2.py) "
            "to enable the WSL2 DALI CPU video reader patch.",
            step_name,
        )
    elif "out of memory" in lower_blob or "outofmemoryerror" in lower_blob:
        logger.error(
            "[%s] Hint: GPU ran out of VRAM. Lower lightning_pose.train_batch_size or "
            "image_resize_dims in config.yml, or close other GPU applications.",
            step_name,
        )
    elif "cannot fit pca" in lower_blob:
        logger.error(
            "[%s] Hint: Too few labeled frames to fit semi-supervised PCA keypoint constraints. "
            "Label additional frames or disable pca losses in config.yml.",
            step_name,
        )
    elif "must have at least two labeled frames" in lower_blob:
        logger.error(
            "[%s] Hint: At least 2 labeled frames (1 train + 1 validation) are required per camera.",
            step_name,
        )


def _wait_for_vram_settle(
    orchestrator,
    gpu_idx: str,
    poll_interval: int = 5,
    timeout: int = 180,
    proc: subprocess.Popen | None = None,
    log_path: Path | None = None,
    log_offsets: dict[Path, int] | None = None,
    log_prefix: str = "train",
) -> None:
    """Block until a newly launched training process has claimed and stabilized its GPU memory."""
    used_before, total_vram = _query_gpu_vram(gpu_idx)
    if total_vram < 6000:
        return
    claim_target = min(5000, max(1800, total_vram // 4))
    prev_used = used_before
    low_delta_streak = 0
    start_time = time.time()
    deadline = start_time + timeout
    while time.time() < deadline:
        if log_path is not None and log_offsets is not None:
            _emit_new_log_lines(log_prefix, log_path, log_offsets)
        if proc is not None and proc.poll() is not None:
            logger.debug("[train] Training subprocess exited before VRAM settle completed.")
            return
        time.sleep(poll_interval)
        used_now, _ = _query_gpu_vram(gpu_idx)
        claimed   = used_now - used_before
        delta     = abs(used_now - prev_used)
        prev_used = used_now
        if claimed >= claim_target and delta < 1000:
            logger.info("[train] VRAM plateaued at ~%d MiB claimed — handing off to VRAM gate.", claimed)
            return
        elapsed = time.time() - start_time
        if elapsed >= 25 and delta < 250:
            low_delta_streak += 1
            if low_delta_streak >= 2:
                logger.debug("[train] VRAM stabilized (delta=%d MiB) after %.0f s — handing off.", delta, elapsed)
                return
        else:
            low_delta_streak = 0
        logger.debug("[train] VRAM settle: claimed=%d MiB, delta=%d MiB, elapsed=%.0f s", claimed, delta, elapsed)
    logger.info("[train] VRAM settle timeout (%.0f s) — handing off to VRAM gate.", timeout)


def run_train(cfg, paths, projects_root, cameras, force, train_n, training_mode,
              views: str | None = None, max_epochs: int | None = None):
    _require_env("lightning_pose", "train", "lightning-pose")
    active_root = cfg.get("paths", {}).get("active_analysis_root", "")
    model_tag = cfg.get("paths", {}).get("model_tag", None)
    root_to_use = model_tag if model_tag is not None else active_root
    tag = root_to_use if root_to_use else "default"
    tracking_mode = utils._tracking_mode_from_cfg(cfg)
    logger.info("Training mode resolved to %s for tag '%s'.", tracking_mode, tag)

    views_filter: set | None = {v.strip() for v in views.split(",")} if views else None

    if tracking_mode == "multiview":
        lp_projects = [projects_root / "multiview" / f"LP_Multiview_{tag}" / "config.yaml"]
        model_root = paths.get("model_dir", projects_root.parent / "outputs") / tag / "multiview"
        base_model_dirs: List[tuple[Path, Optional[str]]] = [(model_root, None)]
        for cam in cameras:
            run_summary.cameras.add(cam)
    else:
        lp_pattern  = f"LP_*_{root_to_use}/config.yaml" if root_to_use else "LP_*/config.yaml"
        all_found = sorted(projects_root.glob(lp_pattern))
        if not root_to_use:
            expected_untagged = {f"LP_{c}" for c in cameras}
            all_found = [
                p for p in all_found
                if (p.parent.name in expected_untagged if expected_untagged else len(p.parent.name.split("_")) == 2)
            ]
        model_root = paths.get("model_dir", projects_root.parent / "outputs") / tag / "single"
        lp_projects = []
        base_model_dirs = []
        suffix_str = f"_{root_to_use}" if root_to_use else ""
        for lp_cfg_path in all_found:
            dir_name = lp_cfg_path.parent.name
            matched_cam = next(
                (c for c in sorted(cameras, key=len, reverse=True) if dir_name == f"LP_{c}{suffix_str}"),
                None,
            )
            cam = matched_cam or dir_name.removeprefix("LP_").removesuffix(suffix_str).rstrip("_")
            if views_filter and cam not in views_filter:
                logger.info("[train] Skipping camera '%s' (not in --views filter).", cam)
                continue
            lp_projects.append(lp_cfg_path)
            base_model_dirs.append((model_root, cam))
            run_summary.cameras.add(cam)
        
    if not lp_projects or not all(Path(p).exists() for p in lp_projects):
        raise FileNotFoundError(
            f"No {tracking_mode} LP project configs found for '{tag}'. Run build-lp first."
        )
    for lp_cfg_path in lp_projects:
        if run_summary.epochs == 0:
            try:
                with open(lp_cfg_path, 'r') as f:
                    run_summary.epochs = yaml.safe_load(f).get("training", {}).get("max_epochs", 0)
            except Exception:
                pass

    lp_cfg = cfg.get("lightning_pose", {})
    max_vram_wait_s = lp_cfg.get("max_vram_wait_minutes", 30) * 60
    max_slots = max(int(getattr(orchestrator, "MAX_MODEL_SLOTS", 5)), int(cfg.get("ensemble_size", 5) or 5))

    if force is True or force == []:
        explicit_slot_selection = True
        if train_n is not None:
            if train_n < 1 or train_n > max_slots:
                raise ValueError(f"--n must be between 1 and {max_slots}.")
            selected_slots = list(range(train_n))
        else:
            existing_slots = sorted({
                slot
                for base in base_model_dirs
                for slot in range(max_slots)
                if orchestrator._model_slot_dir(base, slot).exists()
            })
            selected_slots = existing_slots or [0]
    else:
        selected_slots = orchestrator._parse_model_slots(force, max_slots)
        explicit_slot_selection = selected_slots is not None

    if selected_slots is None:
        target_count = train_n if train_n is not None else 1
        selected_slots = orchestrator._select_training_slots_for_count(base_model_dirs, target_count, max_slots)
        if not selected_slots:
            completed_count = len(
                orchestrator._complete_training_slots(base_model_dirs, max_slots)
            )
            if completed_count >= target_count:
                logger.info(
                    "[SKIP] train — %d/%d requested model slot(s) are already complete.",
                    completed_count,
                    target_count,
                )
                return True
            logger.info(
                "[SKIP] train — all %d model slots are complete. "
                "Use --force <slot-list> to retrain selected slots.",
                max_slots,
            )
            return True

    procs = []
    for slot in selected_slots:
        logger.info("Training model slot %s", orchestrator._model_slot_label(slot))
    
    run_summary.models_used = len(selected_slots)

    tasks = []
    if training_mode == "serial-slots":
        for slot in selected_slots:
            for lp_cfg_path, base_model_dir in zip(lp_projects, base_model_dirs):
                tasks.append((slot, lp_cfg_path, base_model_dir))
    else:
        for lp_cfg_path, base_model_dir in zip(lp_projects, base_model_dirs):
            for slot in selected_slots:
                tasks.append((slot, lp_cfg_path, base_model_dir))

    from behavior_pipeline.compute.env_manager import _detect_wsl2

    _is_wsl2 = _detect_wsl2()
    _visible_gpus = _query_all_gpus()
    log_offsets: dict[Path, int] = {}

    current_slot_for_barrier = None

    def _wait_and_drain_train_procs(target_procs: list) -> None:
        pending = list(target_procs)
        while pending:
            still_running = []
            for c, p, log_fh, out_dir, g_idx in pending:
                t_log = out_dir / "train.log"
                _emit_new_log_lines(f"train:{c}", t_log, log_offsets)
                if p.poll() is None:
                    still_running.append((c, p, log_fh, out_dir, g_idx))
                else:
                    if not log_fh.closed:
                        log_fh.close()
                    _emit_new_log_lines(f"train:{c}", t_log, log_offsets, flush_partial=True)
                    if p.returncode != 0:
                        logger.error("Training failed for %s. Check %s", c, t_log)
                        _log_subprocess_failure_tail("train", c, t_log)
                        raise subprocess.CalledProcessError(p.returncode, p.args)
            pending = still_running
            if pending:
                time.sleep(2)

    try:
        for task_idx, (slot, lp_cfg_path, base_model_dir) in enumerate(tasks):
            cam = base_model_dir[1] or "Multiview"
            
            if training_mode == "serial-slots":
                if current_slot_for_barrier is not None and slot != current_slot_for_barrier:
                    # Enforce hard barrier: wait for all cameras in the previous slot to finish
                    logger.info("--- Waiting for all %s models to finish before starting %s ---", orchestrator._model_slot_label(current_slot_for_barrier), orchestrator._model_slot_label(slot))
                    _wait_and_drain_train_procs(procs)
                    procs = []
                current_slot_for_barrier = slot

            # Decoupled output directory with bounded repeat-training slots:
            # outputs/LP_SideCam_default/model_0, ..., model_4
            output_dir = orchestrator._model_slot_dir(base_model_dir, slot)
            output_dir.mkdir(parents=True, exist_ok=True)

            # ── Skip cameras whose selected slot already completed ────────
            if not explicit_slot_selection and orchestrator._is_training_complete(output_dir):
                logger.info(
                    "[SKIP] train | camera: %s | %s already COMPLETED.",
                    cam,
                    orchestrator._model_slot_label(slot),
                )
                continue

            # Wait for available VRAM
            batch_size_divisor = 1
            prompted_for_squeeze = False
            vram_wait_start = time.time()
            vram_wait_logged = False
            allow_multi_train_on_gpu = False

            while True:
                # Clean up finished processes, stream live logs, and check for failures!
                active_procs = []
                for c, p, fh, out, g_idx in procs:
                    t_log = out / "train.log"
                    _emit_new_log_lines(f"train:{c}", t_log, log_offsets)
                    if p.poll() is None:
                        active_procs.append((c, p, fh, out, g_idx))
                    else:
                        if not fh.closed:
                            fh.close()
                        _emit_new_log_lines(f"train:{c}", t_log, log_offsets, flush_partial=True)
                        if p.returncode != 0:
                            logger.error("Training failed for %s. Check %s", c, t_log)
                            _log_subprocess_failure_tail("train", c, t_log)
                            raise subprocess.CalledProcessError(p.returncode, p.args)
                procs = active_procs

                gpu_idx, free_vram, total_vram = orchestrator._select_free_gpu()

                if total_vram == 0:
                    raise RuntimeError("No GPU detected or nvidia-smi failed. Lightning Pose training requires a GPU.")

                # Only pack >1 concurrent training process onto the same GPU when it has
                # >=20 GiB total VRAM (and >=24 GiB on WSL2 where WDDM shares host display
                # memory and nvidia-smi under-reports per-process Linux CUDA allocations).
                # On 6-16 GiB GPUs, run strictly 1 training process per GPU at a time
                # while still utilizing other idle GPUs on multi-GPU workstations.
                allow_multi_train_on_gpu = (total_vram >= 20000) and not (_is_wsl2 and total_vram < 24000)
                active_on_selected = sum(1 for *_, g in procs if g == gpu_idx)
                if active_on_selected >= 1 and not allow_multi_train_on_gpu:
                    alt_found = None
                    for alt_idx, alt_free, alt_total in _query_all_gpus():
                        if sum(1 for *_, g in procs if g == alt_idx) == 0 and alt_free >= max(6000, alt_total // 2):
                            alt_found = (alt_idx, alt_free, alt_total)
                            break
                    if alt_found is not None:
                        gpu_idx, free_vram, total_vram = alt_found
                        allow_multi_train_on_gpu = (total_vram >= 20000) and not (_is_wsl2 and total_vram < 24000)
                        break
                    if not vram_wait_logged:
                        logger.info(
                            "[train] GPU %s (%d MiB total) has %d active training job — "
                            "serializing next camera/slot to prevent GPU memory contention.",
                            gpu_idx, total_vram, active_on_selected,
                        )
                        vram_wait_logged = True
                    time.sleep(4)
                    continue

                train_vram_threshold = max(6000, total_vram // 2)
                if free_vram >= train_vram_threshold:
                    if vram_wait_logged:
                        logger.info("[train] VRAM free (%d MiB) — launching next camera.", free_vram)
                    break

                # If hardware is physically incapable of 6000 MiB and we haven't asked yet
                if 0 < total_vram < 6000 and not prompted_for_squeeze and active_on_selected == 0:
                    if sys.stdin.isatty():
                        print(f"\n[WARNING] GPU {gpu_idx} only has {total_vram} MiB total VRAM (Need ~6000 MiB).")
                        choice = input("Do you want to halve the training batch size to try squeezing into this GPU? (y/n): ").strip().lower()
                        if choice == 'y':
                            batch_size_divisor = 2
                            break
                        else:
                            raise RuntimeError(f"Cannot train: GPU {gpu_idx} only has {total_vram} MiB total VRAM and batch size reduction was rejected.")
                    else:
                        logger.warning("GPU %s only has %s MiB total VRAM. Automatically halving batch size.", gpu_idx, total_vram)
                        batch_size_divisor = 2
                        break

                if not vram_wait_logged:
                    logger.info(
                        "[train] Waiting for GPU — %d training(s) running, %d MiB free. "
                        "Next camera will start automatically when VRAM is available.",
                        len(procs), free_vram,
                    )
                    vram_wait_logged = True

                time.sleep(5)

                elapsed = time.time() - vram_wait_start
                if elapsed > max_vram_wait_s:
                    if procs:
                        logger.info(
                            "[train] Still waiting for VRAM after %.0f min — %d active training(s) still running.",
                            elapsed / 60, len(procs),
                        )
                        vram_wait_start = time.time()
                    else:
                        raise RuntimeError(
                            f"Timed out waiting for >{train_vram_threshold} MiB free VRAM after "
                            f"{max_vram_wait_s / 60:.0f} minutes with no active training jobs. "
                            "An external process may be holding the GPU. "
                            "Set lightning_pose.max_vram_wait_minutes in config.yml to change the limit."
                        )

            train_env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": gpu_idx,
                "PYTHONUNBUFFERED": "1",
            }
            training_seeds = _load_or_create_slot_training_seeds(base_model_dir[0], slot)

            logger.info("=" * 60)
            logger.info(
                "  Training LP  |  camera: %s  |  slot: %s  |  GPU: %s (Free VRAM: %s MiB)",
                cam,
                orchestrator._model_slot_label(slot),
                gpu_idx,
                free_vram,
            )
            logger.info("  config : %s", lp_cfg_path)
            logger.info("  output : %s", output_dir)
            logger.info("  logs   : %s/train.log", output_dir)
            logger.info("=" * 60)

            cmd = [
                sys.executable,
                "-m",
                "behavior_pipeline.pipeline.lp_train_skip_eval",
                str(lp_cfg_path),
                "--output_dir",
                str(output_dir),
                "--overrides",
                "eval.predict_vids_after_training=false",
                "eval.save_vids_after_training=false",
                f"training.rng_seed_data_pt={training_seeds['rng_seed_data_pt']}",
                f"training.rng_seed_model_pt={training_seeds['rng_seed_model_pt']}",
            ]
            parsed_lp_training: dict = {}
            if batch_size_divisor > 1 or max_epochs is not None:
                try:
                    with open(lp_cfg_path, "r", encoding="utf-8") as _lp_fh:
                        parsed_lp_training = dict((yaml.safe_load(_lp_fh) or {}).get("training") or {})
                except Exception:
                    parsed_lp_training = {}
            if batch_size_divisor > 1:
                configured_bs = int(parsed_lp_training.get("train_batch_size", 4) or 4)
                cmd.append(f"training.train_batch_size={max(1, configured_bs // batch_size_divisor)}")
            if max_epochs is not None:
                cmd.append(f"training.max_epochs={max_epochs}")
                cfg_min_ep = int(parsed_lp_training.get("min_epochs", max_epochs) or max_epochs)
                if cfg_min_ep > max_epochs:
                    cmd.append(f"training.min_epochs={max_epochs}")
                cfg_val_every = int(parsed_lp_training.get("check_val_every_n_epoch", 1) or 1)
                if cfg_val_every > max_epochs:
                    cmd.append(f"training.check_val_every_n_epoch={max(1, max_epochs)}")
                logger.info("  max_epochs overridden to %d for this run.", max_epochs)
            if cfg.get("paths", {}).get("portable_workspace"):
                cmd.extend(["--portable-model-root", str(paths["model_dir"])])
                
            # Redirect stdout/stderr so parallel logs don't scramble the console
            train_log_path = output_dir / "train.log"
            log_offsets[train_log_path] = 0
            log_fh = open(train_log_path, "w", encoding="utf-8")
            p = subprocess.Popen(
                cmd,
                env=train_env,
                stdout=log_fh,
                stderr=subprocess.STDOUT
            )
            procs.append((cam, p, log_fh, output_dir, gpu_idx))

            # Only run post-launch VRAM settle when more tasks remain AND another job
            # could potentially co-schedule onto this GPU (>=20 GiB) or a multi-GPU host.
            has_more_tasks = task_idx < len(tasks) - 1
            if has_more_tasks and (allow_multi_train_on_gpu or len(_visible_gpus) > 1) and total_vram >= 6000:
                _wait_for_vram_settle(
                    orchestrator,
                    gpu_idx,
                    proc=p,
                    log_path=train_log_path,
                    log_offsets=log_offsets,
                    log_prefix=f"train:{cam}",
                )

        # Wait for all remaining processes to finish while streaming live milestones
        _wait_and_drain_train_procs(procs)
        procs = []
                
        for slot, lp_cfg_path, base_model_dir in tasks:
            output_dir = orchestrator._model_slot_dir(base_model_dir, slot)
            cam = base_model_dir[1] or "Multiview"
            label = f"{cam} ({orchestrator._model_slot_label(slot)})"
            status_file = output_dir / "train_status.json"
            if status_file.exists():
                try:
                    with status_file.open("r", encoding="utf-8") as fh:
                        data = json.load(fh)
                        completed = data.get("progress", {}).get("completed", 0)
                        run_summary.model_epochs_completed[label] = completed
                except Exception:
                    pass

        run_summary.model_tag = tag
        run_summary.slots_trained = [orchestrator._model_slot_label(s) for s in selected_slots]
        run_summary.mark_populated()

    finally:
        # Prevent zombie PyTorch processes! If the orchestrator crashes (e.g. from a CalledProcessError),
        # forcefully terminate any background models that are still running.
        for c, p, log_fh, out, *_ in procs:
            if p.poll() is None:
                logger.warning("Forcefully terminating background PyTorch process for %s to prevent VRAM leak.", c)
                p.kill()  # SIGKILL — SIGTERM is ignored by CUDA processes during cleanup
            if not log_fh.closed:
                log_fh.close()

    return True


def run_predict(cfg, paths, projects_root, analysis_root, cameras_list, force, lp_cfg):
    _require_env("lightning_pose", "predict", "lightning-pose")
    import shutil
    from behavior_pipeline.core.utils import _relative_path_slug

    max_slots = max(int(getattr(orchestrator, "MAX_MODEL_SLOTS", 5)), int(cfg.get("ensemble_size", 5) or 5))
    pred_dir_name = _prediction_dir_name_from_cfg(cfg)
    # root_to_use drives model-directory lookup (falls back to "" not "generic")
    root_to_use = cfg.get("paths", {}).get("model_tag") or cfg.get("paths", {}).get("active_analysis_root", "")

    outputs_base = paths.get("model_dir", projects_root.parent / "outputs")
    tag = root_to_use if root_to_use else "default"
    tracking_mode = utils._tracking_mode_from_cfg(cfg)
    model_kind = "multiview" if tracking_mode == "multiview" else "single"
    model_root = outputs_base / tag / model_kind
    logger.info("Prediction mode resolved to %s for tag '%s'.", tracking_mode, tag)

    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)

    if not trial_dirs or not cameras_list:
        raise RuntimeError("No eligible trials or configured cameras for prediction.")

    from behavior_pipeline.core.virtual_cameras import resolve_camera_video
    from behavior_pipeline.pipeline.batch_convert import probe_frames_fast
    from behavior_pipeline.pipeline.format_utils import validate_pose_frames
    from behavior_pipeline.pipeline.eks_smoother import _load_prediction_csv
    from behavior_pipeline.pipeline.lp_builder import _multiview_view_names_map
    from behavior_pipeline.utils.file_io import file_digest, publish_files

    multiview = tracking_mode == "multiview"
    check_sync = multiview or cfg.get("sync") or (cfg.get("conversion") or {}).get("sync")
    if check_sync:
        from behavior_pipeline.pipeline.preflight import verify_trial_sync

    trial_videos = {}
    trial_counts = {}
    for trial in sorted(trial_dirs):
        if check_sync:
            verification, _ = verify_trial_sync(trial, cfg)
            if verification["status"] == "drift_override":
                raise RuntimeError(f"{trial} exceeds timestamp tolerance.")
        videos = {camera: resolve_camera_video(trial, camera, cfg) for camera in cameras_list}
        missing = [camera for camera, video in videos.items() if video is None]
        if missing:
            raise RuntimeError(f"Missing video for {missing} in {trial}.")
        trial_videos[trial] = videos
        counts = {video: probe_frames_fast(video) for video in set(videos.values())}
        if len(set(counts.values())) != 1 or min(counts.values()) <= 0:
            raise RuntimeError(f"Unreadable or frame-count-mismatched videos in {trial}: {counts}")
        trial_counts[trial] = next(iter(counts.values()))

    selected_slots = None if force is True or force == [] else orchestrator._parse_model_slots(force, max_slots)
    base_model_dirs = [(model_root, None)] if multiview else [(model_root, cam) for cam in cameras_list]
    if selected_slots is not None:
        slots = selected_slots
    else:
        slots = orchestrator._complete_training_slots(base_model_dirs, max_slots)
        union_slots = sorted({
            slot for model_dir in base_model_dirs for slot in orchestrator._available_model_slots(model_dir, max_slots)
        })
        extra_unshared = sorted(set(union_slots) - set(slots))
        if extra_unshared:
            logger.warning(
                "[predict] Skipping unshared ensemble slot(s) %s not yet completed across all cameras.",
                [orchestrator._model_slot_label(s) for s in extra_unshared],
            )
    if not slots:
        raise RuntimeError(f"No completed model slots for {tag} in {model_root}. Run train first.")

    view_name_map = _multiview_view_names_map(cameras_list) if multiview else {}
    ordered_mv_cameras = list(cameras_list)
    if multiview and slots:
        first_mv_cfg_path = orchestrator._model_slot_dir(base_model_dirs[0], slots[0]) / "config.yaml"
        if first_mv_cfg_path.is_file():
            try:
                trained_mv_cfg = yaml.safe_load(first_mv_cfg_path.read_text(encoding="utf-8")) or {}
                trained_views = list((trained_mv_cfg.get("data") or {}).get("view_names") or [])
                if trained_views and set(trained_views) == set(view_name_map.values()):
                    inv_view_map = {v: c for c, v in view_name_map.items()}
                    ordered_mv_cameras = [inv_view_map[v] for v in trained_views]
            except Exception:
                pass
    view_names = [view_name_map[camera] for camera in ordered_mv_cameras] if multiview else []
    if len(set(view_names)) != len(view_names):
        raise ValueError("Camera names map to duplicate Lightning Pose view names.")
    tasks = []
    for model_dir in base_model_dirs:
        camera = model_dir[1]
        for slot in slots:
            outputs_root = orchestrator._model_slot_dir(model_dir, slot)
            if (not orchestrator._is_training_complete(outputs_root) or not any(outputs_root.rglob("*.ckpt"))
                    or not (outputs_root / "config.yaml").is_file()):
                raise RuntimeError(f"Incomplete model for {camera or 'multiview'} slot {slot}: {outputs_root}")
            for trial, videos in trial_videos.items():
                ordered_videos = {c: videos[c] for c in ordered_mv_cameras} if multiview else {camera: videos[camera]}
                tasks.append((camera, slot, trial, ordered_videos, outputs_root))

    from behavior_pipeline.compute.env_manager import _detect_wsl2

    _is_wsl2 = _detect_wsl2()
    _all_gpus = _query_all_gpus()
    _single_gpu_mode = len(_all_gpus) <= 1
    _primary_total_vram = max((t for _, _, t in _all_gpus), default=0)

    explicit_concurrency = lp_cfg.get("max_concurrent_predictions")
    if explicit_concurrency is not None:
        try:
            max_concurrent_predictions = int(explicit_concurrency)
        except (TypeError, ValueError):
            max_concurrent_predictions = 1
    elif _single_gpu_mode and (_is_wsl2 or (0 < _primary_total_vram < 16000)):
        # Single-GPU WSL2 and 6-12 GiB workstation GPUs share VRAM between DALI,
        # PyTorch, and host display drivers (and WSL2 WDDM hides per-PID VRAM in
        # nvidia-smi). One subprocess already batches all trials for a model slot
        # without reloading weights, so serializing groups avoids OOM and settle stalls.
        max_concurrent_predictions = 1
    else:
        max_concurrent_predictions = 16
    max_concurrent_predictions = max(1, max_concurrent_predictions)

    import datetime
    import uuid
    from itertools import groupby

    publication_files = {trial: {} for trial in trial_videos}
    scratch_dirs = []
    pred_log_offsets: dict[Path, int] = {}

    def _finish_prediction_group(
        cam: str,
        proc_slot: int,
        proc: subprocess.Popen,
        outputs_root: Path,
        trial_infos: list,
        log_handle,
        log_path: Path,
    ) -> None:
        if not log_handle.closed:
            log_handle.close()
        slot_label = orchestrator._model_slot_label(proc_slot)
        cam_label = cam or "multiview"
        _emit_new_log_lines(f"predict:{cam_label}:{slot_label}", log_path, pred_log_offsets, flush_partial=True)
        if proc.returncode != 0:
            oom = False
            try:
                tail = log_path.read_text(errors="replace").splitlines()[-80:]
                oom = any(
                    "cuda out of memory" in ln.lower() or "outofmemoryerror" in ln.lower()
                    for ln in tail
                )
            except OSError:
                pass
            _log_subprocess_failure_tail("predict", f"{cam_label} {slot_label}", log_path)
            if oom:
                logger.error(
                    "[OOM] predict %s %s: GPU ran out of memory (exit %s). "
                    "Reduce max_concurrent_predictions in config.yml or reduce image size. Log: %s",
                    cam_label, slot_label, proc.returncode, log_path,
                )
                raise RuntimeError(
                    f"CUDA out-of-memory in prediction for {cam_label} {slot_label}. "
                    f"Reduce max_concurrent_predictions or image size. Log: {log_path}"
                )
            logger.error(
                "[FAIL] predict %s %s: exit %s (log: %s)",
                cam_label, slot_label, proc.returncode, log_path,
            )
            raise RuntimeError(
                f"Prediction subprocess for {cam_label} {slot_label} "
                f"failed with exit {proc.returncode}. Log: {log_path}"
            )

        slot_label = orchestrator._model_slot_label(proc_slot)
        for trial_dir, v_preds, results in trial_infos:
            observed_inputs = v_preds / "prediction_inputs.json"
            observed = json.loads(observed_inputs.read_text(encoding="utf-8")) if observed_inputs.exists() else {}
            pred_dir = trial_slot_pred_dir(trial_dir, pred_dir_name, slot_label)
            for camera, source_stem in results.items():
                raw_csv = v_preds / f"{source_stem}.csv"
                if not raw_csv.is_file():
                    raise RuntimeError(f"Prediction exited OK but CSV not found: {raw_csv}. Log: {log_path}")
                frame, _ = _load_prediction_csv(raw_csv)
                validate_pose_frames(frame, raw_csv, trial_counts[trial_dir])
                if not observed.get("inputs"):
                    raise RuntimeError(f"Prediction did not record its video and checkpoint inputs: {raw_csv}.")
                metadata = v_preds / f"{source_stem}.metadata.json"
                metadata.write_text(json.dumps({
                    "model_tag": pred_dir_name, "mode": tracking_mode, "ensemble_slots": [slot_label],
                    "pipeline_step": "predict", "environment_role": "lightning-pose",
                    **observed, "output_sha256": file_digest(raw_csv),
                    "config_inputs": {
                        "virtual_cameras": cfg.get("virtual_cameras"), "preprocess": cfg.get("preprocess"),
                    },
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }, indent=2), encoding="utf-8")
                publication_files[trial_dir].update({
                    raw_csv: pred_dir / f"{camera}.csv",
                    metadata: pred_dir / f"{camera}.metadata.json",
                })

    max_vram_wait_s = lp_cfg.get("max_vram_wait_minutes", 30) * 60

    # Group consecutive tasks that share the same model (cam + slot + outputs_root)
    # so the model is loaded once per group rather than once per trial.
    task_groups = [
        (key, list(grp))
        for key, grp in groupby(tasks, key=lambda task: (task[0], task[1], task[4]))
    ]

    settle_timeout_s = lp_cfg.get("predict_settle_timeout_s", 90)
    # Two-level VRAM footprint calibration:
    #   _observed_model_vram — from the post-launch settle (weights landing, ~6 GB for LP)
    #   _peak_model_vram     — polled from running PIDs; reflects true inference peak (~10 GB)
    # Launch decisions use _peak_model_vram when available, falling back to
    # _observed_model_vram × 2 in the calibration window before inference peaks are seen.
    _observed_model_vram: int = 0
    _peak_model_vram: int = 0
    _pid_peak_vram: dict = {}  # {pid: max_mib_seen_so_far}

    procs: list = []
    try:
        for group_idx, ((cam, slot, outputs_root), group_tasks) in enumerate(task_groups):
            slot_label = orchestrator._model_slot_label(slot)
            cam_label = cam or "multiview"
            n_trials = len(group_tasks)
            logger.info(
                "Predicting %s %s — %d trial(s) in one subprocess",
                cam_label, slot_label, n_trials,
            )

            trial_infos = []
            video_files = []
            output_dirs = []
            for _, _, trial_dir, videos, _ in group_tasks:
                trial_slug = _relative_path_slug(trial_dir, analysis_root)
                unique_vid_preds = outputs_root / f"video_preds_{trial_slug}_{cam}_{uuid.uuid4().hex[:8]}"
                scratch_dirs.append(unique_vid_preds)
                results = {camera: f"prediction_{view_name_map[camera]}" if multiview else video.stem
                           for camera, video in videos.items()}
                trial_infos.append((trial_dir, unique_vid_preds, results))
                video_files.extend(videos.values())
                output_dirs.append(unique_vid_preds)

            vram_wait_start = time.time()
            _last_concurrency_log = 0.0
            _last_vram_log = 0.0
            while True:
                # --- Reap finished processes; stream live logs; harvest peak VRAM ---
                active_procs = []
                for entry in procs:
                    c_, slot_, p_, out_root, t_infos, log_fh_, log_path_, gpu_ = entry
                    _emit_new_log_lines(
                        f"predict:{c_ or 'multiview'}:{orchestrator._model_slot_label(slot_)}",
                        log_path_,
                        pred_log_offsets,
                    )
                    if p_.poll() is None:
                        active_procs.append(entry)
                    else:
                        pid_ = getattr(p_, "pid", None)
                        peak = _pid_peak_vram.pop(pid_, 0) if pid_ is not None else 0
                        if peak:
                            _peak_model_vram = max(_peak_model_vram, peak)
                        _finish_prediction_group(c_, slot_, p_, out_root, t_infos, log_fh_, log_path_)
                procs = active_procs

                # --- Hard safety cap (user-configured or hardware-safe ceiling) ---
                if len(procs) >= max_concurrent_predictions:
                    _now = time.time()
                    if _now - _last_concurrency_log >= 60:
                        for c_, slot_, p_, out_root, t_infos, log_fh_, log_path_, gpu_ in procs:
                            logger.info(
                                "Predicting %s %s — %d trial(s) in progress (log: %s)",
                                c_ or "multiview", orchestrator._model_slot_label(slot_),
                                len(t_infos), log_path_,
                            )
                        _last_concurrency_log = _now
                    time.sleep(2)
                    continue

                # --- Poll running PIDs to track inference-peak VRAM ---
                proc_vrams = _query_process_vram()
                for entry in procs:
                    _, _, p_, *_ = entry
                    pid_ = getattr(p_, "pid", None)
                    cur = proc_vrams.get(pid_, 0) if pid_ is not None else 0
                    if cur and pid_ is not None:
                        _pid_peak_vram[pid_] = max(_pid_peak_vram.get(pid_, 0), cur)
                        _peak_model_vram = max(_peak_model_vram, _pid_peak_vram[pid_])

                # --- Pre-calibration gate: hold to one process until footprint is known ---
                if _peak_model_vram == 0 and _observed_model_vram == 0 and procs:
                    time.sleep(5)
                    continue

                # --- VRAM gate: find best GPU and verify it has enough room ---
                gpu_idx, free_vram, total_vram = orchestrator._select_free_gpu()
                if total_vram == 0:
                    raise RuntimeError(
                        "No GPU detected or nvidia-smi failed. Lightning Pose prediction requires a GPU."
                    )

                base_threshold = min(3000, max(1500, total_vram - 1500))
                # 1.3× on multi-GPU, 1.5× on single-GPU / WSL (tighter because all
                # models compete for the same pool and peaks overlap).
                multiplier = 1.5 if _single_gpu_mode else 1.3
                if _peak_model_vram:
                    # Best estimate: measured from actual inference, already at peak
                    required_free = max(base_threshold, int(_peak_model_vram * multiplier))
                elif _observed_model_vram:
                    # Settle-based estimate: fires when weights land (~6 GB), but
                    # inference peaks later (~10 GB). Use 2× as a conservative proxy
                    # until _peak_model_vram calibrates from PID polling.
                    required_free = max(base_threshold, int(_observed_model_vram * 2))
                else:
                    required_free = base_threshold

                if free_vram >= required_free:
                    break

                elapsed = time.time() - vram_wait_start
                if elapsed > max_vram_wait_s:
                    raise RuntimeError(
                        f"Timed out waiting for >{required_free} MiB free VRAM after "
                        f"{max_vram_wait_s / 60:.0f} minutes. "
                        "Other processes may still be holding the GPU. "
                        "Set lightning_pose.max_vram_wait_minutes in config.yml to change the limit."
                    )
                _now = time.time()
                if _now - _last_vram_log >= 60:
                    logger.info(
                        "[predict] Waiting for >%d MiB free VRAM on best GPU. "
                        "Active: %d/%d. Free now: %d MiB. "
                        "Peak calibration: %d MiB (settle: %d MiB)",
                        required_free, len(procs), max_concurrent_predictions,
                        free_vram, _peak_model_vram, _observed_model_vram,
                    )
                    _last_vram_log = _now
                time.sleep(15)

            pred_env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": gpu_idx,
                "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
                "PYTHONUNBUFFERED": "1",
            }
            cmd = [
                sys.executable,
                "-m", "behavior_pipeline.pipeline.lp_predict_video",
                str(outputs_root),
                *[str(v) for v in video_files],
                "--output_dirs", *[str(d) for d in output_dirs],
                "--skip_viz",
            ]

            if multiview:
                cmd.extend(["--views", *view_names])
            log_path = outputs_root / "prediction_logs" / f"predict_{cam_label}_{slot_label}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            pred_log_offsets[log_path] = 0
            log_fh = log_path.open("w", encoding="utf-8")
            pre_launch_used, _ = _query_gpu_vram(gpu_idx)
            try:
                p = subprocess.Popen(cmd, env=pred_env, stdout=log_fh, stderr=subprocess.STDOUT)
            except Exception:
                log_fh.close()
                raise
            # Tuple: (cam, slot, proc, outputs_root, trial_infos, log_fh, log_path, gpu_idx)
            procs.append((cam, slot, p, outputs_root, trial_infos, log_fh, log_path, gpu_idx))

            # Settle: only needed when concurrent prediction groups (>1) may co-schedule
            # and there is still another group left to launch.
            is_last_group = (group_idx == len(task_groups) - 1)
            if not is_last_group and max_concurrent_predictions > 1:
                settle_rise = min(5000, max(1500, total_vram // 5))
                _settle_deadline = time.time() + settle_timeout_s
                _settle_last = pre_launch_used
                _settle_unchanged = 0
                _settle_start = time.time()
                logger.info("[predict] Waiting for %s %s to claim VRAM on GPU %s...", cam_label, slot_label, gpu_idx)
                while time.time() < _settle_deadline:
                    _emit_new_log_lines(f"predict:{cam_label}:{slot_label}", log_path, pred_log_offsets)
                    if p.poll() is not None:
                        logger.debug("[predict] %s %s exited before VRAM settle completed.", cam_label, slot_label)
                        break
                    time.sleep(4)
                    _settle_now, _ = _query_gpu_vram(gpu_idx)
                    _rise = max(0, _settle_now - pre_launch_used)
                    if _rise > 0:
                        _observed_model_vram = max(_observed_model_vram, _rise)
                    _elapsed = time.time() - _settle_start
                    if _rise >= settle_rise and _elapsed >= 12:
                        logger.info(
                            "[predict] GPU %s VRAM settled: +%d MiB claimed by %s %s",
                            gpu_idx, _rise, cam_label, slot_label,
                        )
                        break
                    if abs(_settle_now - _settle_last) < 150:
                        _settle_unchanged += 1
                        if _settle_unchanged >= 2 and _elapsed >= 25:
                            logger.info(
                                "[predict] GPU %s VRAM plateau after %.0fs (+%d MiB)",
                                gpu_idx, _elapsed, _rise,
                            )
                            if _observed_model_vram == 0:
                                _observed_model_vram = max(base_threshold, total_vram // 3)
                            break
                    else:
                        _settle_unchanged = 0
                    _settle_last = _settle_now
                else:
                    if _observed_model_vram == 0:
                        _observed_model_vram = max(base_threshold, total_vram // 3)
                    logger.warning(
                        "[predict] VRAM settle timeout after %ds on GPU %s — proceeding anyway",
                        settle_timeout_s, gpu_idx,
                    )

        # --- Drain remaining processes ---
        if procs:
            still = [
                f"{c or 'multiview'} {orchestrator._model_slot_label(sl_)}"
                for c, sl_, *_ in procs
            ]
            logger.info(
                "[predict] All tasks launched — nothing left to schedule. "
                "Waiting for %d process(es) to finish: %s",
                len(procs), ", ".join(still),
            )
        _drain_last_log = time.time()
        while procs:
            active = []
            for entry in procs:
                c_, slot_, p_, out_root, t_infos, log_fh_, log_path_, gpu_ = entry
                _emit_new_log_lines(
                    f"predict:{c_ or 'multiview'}:{orchestrator._model_slot_label(slot_)}",
                    log_path_,
                    pred_log_offsets,
                )
                if p_.poll() is None:
                    active.append(entry)
                else:
                    pid_ = getattr(p_, "pid", None)
                    peak = _pid_peak_vram.pop(pid_, 0) if pid_ is not None else 0
                    if peak:
                        _peak_model_vram = max(_peak_model_vram, peak)
                    _finish_prediction_group(c_, slot_, p_, out_root, t_infos, log_fh_, log_path_)
            procs = active
            if procs:
                _now = time.time()
                if _now - _drain_last_log >= 60:
                    still = [
                        f"{c_ or 'multiview'} {orchestrator._model_slot_label(sl_)}"
                        for c_, sl_, *_ in procs
                    ]
                    logger.info(
                        "[predict] Still finishing: %s — no new work to schedule.",
                        ", ".join(still),
                    )
                    _drain_last_log = _now
                time.sleep(2)

        for trial, files in publication_files.items():
            publish_files(files, trial / "predictions" / pred_dir_name)
        run_summary.add_custom_metric("Tasks completed", str(len(tasks)))
        run_summary.add_custom_metric("Trials predicted", str(len(trial_videos)))
        run_summary.add_custom_metric("Cameras", ", ".join(cameras_list))

    finally:
        for c, slot, p, out_dir, t_infos, log_fh, log_path, _gpu in procs:
            if p.poll() is None:
                logger.warning("Forcefully terminating background inference process for %s to prevent VRAM leak.", c)
                p.kill()  # SIGKILL — SIGTERM is ignored by CUDA processes during cleanup
                p.wait()
            if not log_fh.closed:
                log_fh.close()
        for directory in scratch_dirs:
            if directory.is_dir():
                shutil.rmtree(directory)

    return True
