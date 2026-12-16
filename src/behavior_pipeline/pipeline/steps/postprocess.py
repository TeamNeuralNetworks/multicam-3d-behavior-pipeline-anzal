import json
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from behavior_pipeline.core.utils import _prediction_dir_name_from_cfg, _filename_token, _tracking_mode_from_cfg
from behavior_pipeline.core.provenance import freshness, input_identity, load_workspace_locations, metadata_path
from behavior_pipeline.utils.path_utils import trial_pred_dir
from behavior_pipeline.pipeline.steps.eks import _eks_ensemble_count, _eks_used_slot_labels
from behavior_pipeline.utils.log_utils import run_summary
from behavior_pipeline.utils.file_io import file_digest, publish_files

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Worker — runs inside a ThreadPoolExecutor thread
#
# ThreadPoolExecutor (not ProcessPoolExecutor) is used deliberately:
#   • Threads share the parent process address space so monkeypatching in
#     tests works without spawning fresh subprocesses.
#   • FFmpeg runs as separate OS processes, so H.264 encoding is truly
#     parallel regardless of the GIL.
#   • cv2 / numpy drawing calls are C extensions that release the GIL,
#     giving meaningful concurrency for the frame-draw portion as well.
#   • No pickling overhead and lower per-worker memory cost.
# ---------------------------------------------------------------------------

def _render_worker(job: dict) -> dict:
    """Render one camera/trial video in a thread worker.

    Returns a result dict with ``success`` bool and diagnostic fields so
    the caller can aggregate counts without touching shared singletons.
    """
    from behavior_pipeline.pipeline import postprocess as _post

    layers = [
        {
            "csv_path": Path(lyr["csv_path"]),
            "label": lyr["label"],
            "kind": lyr["kind"],
        }
        for lyr in job["layers"]
    ]
    try:
        video, destination = Path(job["video_src"]), Path(job["out_path"])
        settings = {key: job[key] for key in ("likelihood_threshold", "dot_radius", "show_labels")}
        if job.get("fps_override"):
            settings["fps_override"] = float(job["fps_override"])
        with tempfile.TemporaryDirectory(prefix="bp-overlay-") as directory:
            output = Path(directory) / destination.name
            _post.overlay_label_layers(video_path=video, layers=layers, output_path=output, **settings)
            paths = [video, *(layer["csv_path"] for layer in layers)]
            if [input_identity(path) for path in paths] != job["inputs"]:
                raise ValueError(f"Overlay inputs changed while rendering {destination.name}.")
            receipt = metadata_path(output)
            receipt.write_text(json.dumps({
                "inputs": job["inputs"], "render_options": job["render_options"],
                "output_sha256": file_digest(output),
            }, indent=2), encoding="utf-8")
            publish_files({output: destination, receipt: metadata_path(destination)}, destination.parent)
        return {"success": True, "trial": job["trial"], "cam": job["cam"]}
    except Exception as exc:
        return {
            "success": False,
            "trial": job["trial"],
            "cam": job["cam"],
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Job builder — resolves all filesystem state in the parent process
# ---------------------------------------------------------------------------

def _build_render_jobs(
    trial_dirs,
    cameras,
    pred_dir_name: str,
    model_token: str,
    model_type_token: str,
    force: bool,
    cfg: dict | None = None,
    locations: dict | None = None,
) -> tuple:
    """Return (jobs, skipped_no_video, skipped_no_eks, skipped_existing, trials_with_existing).

    All filesystem path checks and virtual camera video fallback resolution
    happen here in the parent so worker processes receive resolved string paths.
    """
    from behavior_pipeline.core.virtual_cameras import resolve_camera_video

    effective_cfg = cfg if cfg is not None else {"cameras": list(cameras)}
    jobs: list = []
    skipped_no_video = 0
    skipped_no_eks = 0
    skipped_existing = 0
    trials_with_existing: set = set()

    for trial_dir in trial_dirs:
        out_dir = trial_dir / "labeled_videos"
        out_dir.mkdir(exist_ok=True)
        pred_dir = trial_pred_dir(trial_dir, pred_dir_name)
        verified_fps = None
        preflight_marker = trial_dir / ".preflight_ok"
        if preflight_marker.is_file():
            try:
                pf_data = json.loads(preflight_marker.read_text(encoding="utf-8"))
                raw_fps = float(pf_data.get("fps") or 0.0)
                if 0.0 < raw_fps <= 1000.0:
                    verified_fps = raw_fps
            except (OSError, ValueError, TypeError):
                verified_fps = None

        slot_dirs = sorted(
            d for d in pred_dir.glob("model_*")
            if d.is_dir() and d.name.rsplit("_", 1)[-1].isdigit()
        ) if pred_dir.is_dir() else []

        for cam in cameras:
            # ── Video source — resolve virtual camera fallback here ──────────
            video_src = resolve_camera_video(trial_dir, cam, effective_cfg)
            if video_src is None:
                logger.warning(
                    "[label-videos] No video for camera '%s' in '%s' -- skipping.",
                    cam,
                    trial_dir.name,
                )
                skipped_no_video += 1
                continue
            if video_src.stem != cam:
                logger.info(
                    "[label-videos] %s.mp4 not found in '%s' -- falling back to %s",
                    cam,
                    trial_dir.name,
                    video_src.name,
                )

            raw_csv = pred_dir / f"{cam}.csv"
            eks_csv = pred_dir / f"{cam}_eks.csv"
            single_slot_csv = (
                slot_dirs[0] / f"{cam}.csv"
                if len(slot_dirs) == 1 and (slot_dirs[0] / f"{cam}.csv").exists()
                else None
            )
            if eks_csv.exists():
                ensemble_count = _eks_ensemble_count(pred_dir, cam)
                layers: list = [{"csv_path": str(eks_csv), "label": "EKS", "kind": "eks"}]
                raw_slot_count = 0
                for slot_label in _eks_used_slot_labels(pred_dir, cam):
                    slot_raw_csv = pred_dir / slot_label / f"{cam}.csv"
                    if slot_raw_csv.exists():
                        layers.append(
                            {"csv_path": str(slot_raw_csv), "label": slot_label, "kind": "raw"}
                        )
                        raw_slot_count += 1
                if raw_slot_count == 0 and raw_csv.exists():
                    layers.append({"csv_path": str(raw_csv), "label": "raw", "kind": "raw"})
            elif raw_csv.exists():
                ensemble_count = 1
                layers = [{"csv_path": str(raw_csv), "label": "raw", "kind": "raw"}]
            elif single_slot_csv is not None:
                ensemble_count = 1
                layers = [{"csv_path": str(single_slot_csv), "label": slot_dirs[0].name, "kind": "raw"}]
            else:
                logger.warning(
                    "[label-videos] No EKS or single-slot prediction CSV for camera '%s' in '%s' -- skipping.",
                    cam, trial_dir.name,
                )
                skipped_no_eks += 1
                continue

            # ── Output path ──────────────────────────────────────────────────
            out_path = (
                out_dir
                / f"{cam}_eks_raw_models_labeled_{model_token}_{model_type_token}_ens{ensemble_count}.mp4"
            )

            # ── Skip-if-exists ───────────────────────────────────────────────
            sources = [Path(layer["csv_path"]) for layer in layers]
            if any(freshness(path, effective_cfg, locations=locations) == "stale" for path in sources):
                raise ValueError(f"Stale pose predictions for {trial_dir}/{cam}. Re-run tracking first.")
            inputs = [input_identity(path) for path in [video_src, *sources]]
            settings = {"likelihood_threshold": 0.6, "dot_radius": 6, "show_labels": True}
            render_options = {"layers": layers, **settings}
            if out_path.is_file() and not force:
                try:
                    prior = json.loads(metadata_path(out_path).read_text(encoding="utf-8"))
                    if (prior.get("inputs") == inputs and prior.get("render_options") == render_options
                            and prior.get("output_sha256") == file_digest(out_path)):
                        skipped_existing += 1
                        trials_with_existing.add(trial_dir.name)
                        continue
                except (OSError, ValueError, AttributeError):
                    pass

            job_entry = {
                "video_src": str(video_src),
                "layers": layers,
                "out_path": str(out_path),
                "trial": trial_dir.name,
                "cam": cam,
                "inputs": inputs,
                "render_options": render_options,
                **settings,
            }
            if verified_fps is not None:
                job_entry["fps_override"] = verified_fps
            jobs.append(job_entry)

    return jobs, skipped_no_video, skipped_no_eks, skipped_existing, trials_with_existing


# ---------------------------------------------------------------------------
# Public step entry point
# ---------------------------------------------------------------------------

def run_label_videos(cfg, analysis_root, cameras, force: bool = False, n_workers: int | None = None):
    pred_dir_name = _prediction_dir_name_from_cfg(cfg)
    model_token = _filename_token(pred_dir_name, fallback="generic")
    model_type_token = _tracking_mode_from_cfg(cfg)

    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, strict=False)
    trial_dirs = sorted(trial_dirs)
    total_trials = len(trial_dirs)

    # ── Phase 1: resolve all jobs in the parent process ─────────────────────
    jobs, skipped_no_video, skipped_no_eks, skipped_existing, trials_with_existing = (
        _build_render_jobs(
            trial_dirs,
            cameras,
            pred_dir_name,
            model_token,
            model_type_token,
            force,
            cfg=cfg,
            locations=load_workspace_locations(analysis_root),
        )
    )

    total_input_skips = skipped_no_video + skipped_no_eks

    if not jobs:
        if total_input_skips > 0 and skipped_existing == 0:
            raise FileNotFoundError(
                "No prediction CSVs were found for label-videos. "
                "Run `behavior-pipeline step eks` first so the ensemble mean "
                "`<camera>.csv` and smoothed `<camera>_eks.csv` files are written."
            )
        # Everything already rendered
        logger.info(
            "[label-videos] All %d video(s) already rendered — use --force to re-render.",
            skipped_existing,
        )
        _write_summary(
            rendered_count=0,
            skipped_existing=skipped_existing,
            trials_with_video=trials_with_existing,
            total_trials=total_trials,
            total_input_skips=total_input_skips,
            failure_count=0,
        )
        return bool(skipped_existing) and not total_input_skips

    # ── Phase 2: parallel render ─────────────────────────────────────────────
    max_workers = n_workers or min(4, os.cpu_count() or 1)
    logger.info(
        "[label-videos] Rendering %d video(s) across %d worker(s).",
        len(jobs), max_workers,
    )

    rendered_count = 0
    failures: list = []
    trials_with_video: set = set(trials_with_existing)  # seed with already-existing

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_job = {executor.submit(_render_worker, job): job for job in jobs}
        try:
            for future in as_completed(future_to_job):
                result = future.result()
                if result["success"]:
                    rendered_count += 1
                    trials_with_video.add(result["trial"])
                    logger.info(
                        "[label-videos] Rendered %s / %s",
                        result["trial"], result["cam"],
                    )
                else:
                    failures.append(result)
                    logger.error(
                        "[label-videos] FAILED %s / %s: %s",
                        result["trial"], result["cam"], result["error"],
                    )
        except KeyboardInterrupt:
            executor.shutdown(wait=False, cancel_futures=True)
            raise

    # ── Phase 3: reporting ───────────────────────────────────────────────────
    if total_input_skips:
        logger.warning(
            "[label-videos] Skipped %d camera/trial combination(s) "
            "(%d missing video, %d missing EKS CSV).",
            total_input_skips, skipped_no_video, skipped_no_eks,
        )

    if failures:
        logger.warning("[label-videos] %d render(s) failed:", len(failures))
        for f in failures:
            logger.warning("  %s / %s: %s", f["trial"], f["cam"], f["error"])

    total_done = rendered_count + skipped_existing
    if total_done == 0:
        if failures:
            first = failures[0]
            raise RuntimeError(
                f"All {len(failures)} label-video render(s) failed "
                f"(first error: {first['trial']} / {first['cam']}: {first['error']})."
            )
        raise FileNotFoundError(
            "No label videos were produced and no existing outputs found. "
            "Run `behavior-pipeline step eks` first."
        )

    _write_summary(
        rendered_count=rendered_count,
        skipped_existing=skipped_existing,
        trials_with_video=trials_with_video,
        total_trials=total_trials,
        total_input_skips=total_input_skips,
        failure_count=len(failures),
    )

    return not failures and not total_input_skips


def _write_summary(
    rendered_count: int,
    skipped_existing: int,
    trials_with_video: set,
    total_trials: int,
    total_input_skips: int,
    failure_count: int,
) -> None:
    run_summary.add_custom_metric(
        "Trials with videos",
        f"{len(trials_with_video)}/{total_trials}",
    )
    run_summary.add_custom_metric("Videos rendered", str(rendered_count))
    if skipped_existing:
        run_summary.add_custom_metric("Videos skipped (existing)", str(skipped_existing))
    if total_input_skips:
        run_summary.add_custom_metric("Camera/trial skips", str(total_input_skips))
    if failure_count:
        run_summary.add_custom_metric("Render failures", str(failure_count))
