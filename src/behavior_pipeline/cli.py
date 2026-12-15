"""
behavior_pipeline.cli
=====================

Primary entry point for the Behavior Pipeline CLI.

This module exposes the `behavior-pipeline` commands, including the core pipeline execution logic (`phase` and `step`). 

Important CLI Overrides:
  --data-root: Dynamically overrides the `paths.analysis_root` in config.yml, allowing you to quickly hot-swap video quality datasets for inference or training without touching configuration files.
  --projects-root: Dynamically overrides the location where Lightning Pose reads/writes model projects and weights, critical for decoupled training environments.
  --multiview / --singleview: Dynamically forces 3D PCA constraints (or pure 2D) on the active model_tag, permanently saving the tracking paradigm to your sidecars and config.
"""
import argparse
import sys
import os
from pathlib import Path

# Force the non-interactive Agg backend before any matplotlib import happens.
# Must be set as an env var here so it takes effect even if a transitive import
# (DLC, LP, scipy) pulls in matplotlib.pyplot before our own modules do.
# In WSL without $DISPLAY this prevents TclError / Qt xcb platform failures.
os.environ.setdefault("MPLBACKEND", "Agg")
from behavior_pipeline.utils.log_utils import setup_logging, redirect_log_to
import logging

from behavior_pipeline.pipeline import batch_convert as _bc
from behavior_pipeline.utils import setup_envs as _se
from behavior_pipeline.pipeline import orchestrator as _orch
from behavior_pipeline.utils.log_utils import run_summary
from behavior_pipeline.core.config import edit_config, load_config_template

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# ANSI colour helpers (TTY-aware — no escape codes in piped/log output)
# ─────────────────────────────────────────────────────────────────────────────

def _ansi(code: str, text: str) -> str:
    """Wrap *text* in an ANSI escape code only when stdout is a real TTY."""
    if sys.stdout.isatty():
        return f"\033[{code}m{text}\033[0m"
    return text


def _warn_block(lines: list[str]) -> None:
    """Print a prominent, bordered warning block to stdout."""
    border = _ansi("1;33", "!" * 72)   # bold yellow
    tag    = _ansi("1;31", "  ⚠  WARNING")  # bold red
    print(f"\n{border}")
    print(tag)
    for line in lines:
        print(_ansi("33", f"  {line}"))  # yellow
    print(f"{border}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Bodypart taxonomy enforcement
# ─────────────────────────────────────────────────────────────────────────────

def validate_bodypart_taxonomy(template_path: Path) -> list[str]:
    """Load the master bodyparts list from the YAML template.

    Returns the canonical list of body-part strings.  Raises ``SystemExit``
    with a descriptive message if the template is missing or has no
    ``bodyparts`` key — because proceeding without a canonical vocabulary
    will silently corrupt Lightning Pose's multiview PCA mapping.

    Call this at the start of *every* DLC project creation step so that
    naming divergence (e.g. "nose" vs. "Snout") is caught before any
    labels are written to disk.
    """
    import yaml

    if not template_path.exists():
        _warn_block([
            f"Master template not found: {template_path}",
            "Cannot enforce a canonical bodypart taxonomy.",
            "Create the template before running dlc-setup.",
        ])
        sys.exit(1)

    with template_path.open("r", encoding="utf-8") as fh:
        tmpl = yaml.safe_load(fh) or {}

    bodyparts: list[str] | None = tmpl.get("bodyparts")
    if not bodyparts:
        _warn_block([
            f"Template '{template_path}' has no 'bodyparts' key.",
            "Add a canonical bodyparts list to the template before",
            "running dlc-setup. Example:",
            "",
            "  bodyparts:",
            "    - head_bar",
            "    - left_paw",
            "    - right_paw",
            "",
            "This list MUST be identical across all camera DLC configs.",
            "Mismatches break Lightning Pose multiview PCA silently.",
        ])
        sys.exit(1)

    logger.info(
        "Bodypart taxonomy loaded from template: %s",
        ", ".join(bodyparts),
    )
    return bodyparts


def check_dlc_config_taxonomy(
    dlc_config_path: Path,
    canonical: list[str],
    camera_label: str = "unknown",
) -> None:
    """Compare a DLC project's bodyparts against the canonical list.

    Emits a ``SystemExit`` on any mismatch so the user is forced to fix
    the discrepancy before labels are written.  String comparison is
    *case-sensitive* and *order-insensitive* — Lightning Pose requires
    exact string equality, not just set equality, because the PCA
    covariance matrix columns are matched by name.
    """
    import yaml

    if not dlc_config_path.exists():
        # Config not yet created — nothing to validate yet.
        return

    with dlc_config_path.open("r", encoding="utf-8") as fh:
        dlc_cfg = yaml.safe_load(fh) or {}

    project_bps: list[str] = dlc_cfg.get("bodyparts", [])
    canonical_set = set(canonical)
    project_set   = set(project_bps)

    extra   = project_set - canonical_set
    missing = canonical_set - project_set

    if extra or missing:
        lines = [
            f"BODYPART MISMATCH detected in camera '{camera_label}'.",
            f"  Config:   {dlc_config_path}",
            "",
        ]
        if extra:
            lines.append(f"  Labels in project but NOT in master template: {sorted(extra)}")
        if missing:
            lines.append(f"  Labels in master template but NOT in project:  {sorted(missing)}")
        lines += [
            "",
            "Lightning Pose's multiview PCA requires IDENTICAL bodypart",
            "strings across all camera views.  Even a case difference",
            "('Nose' vs 'nose') will produce a silent coordinate mapping",
            "failure that corrupts the entire 3-D reconstruction.",
            "",
            "Fix: edit the DLC config.yaml so that 'bodyparts' exactly",
            "matches the master template list, then re-run dlc-setup.",
        ]
        _warn_block(lines)
        sys.exit(1)
    else:
        logger.info(
            "Taxonomy OK for camera '%s': %d body parts match master template.",
            camera_label, len(canonical),
        )


def prompt_checkpoint_resume() -> bool:
    """Safely prompt the user for checkpoint resumption cross-platform."""
    if not sys.stdin.isatty():
        logger.info("Non-interactive terminal detected. Defaulting to resuming from checkpoint.")
        return True

    print("\n[Lightning Pose] Existing training state detected.")
    while True:
        choice = input(
            "Do you want to [R]esume from the last checkpoint or [C]lear and restart? (R/C): "
        ).strip().lower()
        if choice == "r":
            return True
        elif choice == "c":
            return False
        else:
            print("Invalid choice. Please enter 'R' or 'C'.")


def _cleanup_terminal():
    """Aggressively restore terminal state to ensure no ghost cursor or muted keyboard."""
    if sys.stdout.isatty():
        sys.stdout.write("\033[?25h")  # Un-hide cursor
        sys.stdout.flush()
        os.system("stty sane 2>/dev/null")

def main():
    import atexit
    atexit.register(_cleanup_terminal)
    
    setup_logging()

    # --- Dynamic Configuration Peek ---
    # Pre-parse the config file so we can dynamically construct the `label-*` step choices 
    # for the argparse menus.
    import yaml
    config_path = Path("config.yml")
    if "--config" in sys.argv:
        try:
            idx = sys.argv.index("--config")
            config_path = Path(sys.argv[idx + 1])
        except IndexError:
            pass
            
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                _orch.init_dynamic_steps(yaml.safe_load(f))
        except Exception as e:
            logger.debug("Failed to dynamically load config for CLI steps: %s", e)

    parser = argparse.ArgumentParser(
        description="Multicam Behavior Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    # --- Parent Parsers for code reuse ---
    base_p = argparse.ArgumentParser(add_help=False)
    base_p.add_argument("--config", type=Path, default=Path("config.yml"), help="Path to project config.yml. Default: config.yml")
    base_p.add_argument("--projects-root", type=str, default=None, help="Override projects root directory.")
    base_p.add_argument("--analysis-root", type=str, default=None, help="Override active_analysis_root.")

    model_p = argparse.ArgumentParser(add_help=False)
    model_p.add_argument("--model-dir", type=str, default=None, help="Override and auto-save model_dir.")
    model_p.add_argument("--model-tag", type=str, default=None, help="Override model suffix.")
    model_p.add_argument("--multiview", dest="multiview", action="store_true", default=None, help="Enable 3D PCA multiview constraints")
    model_p.add_argument("--singleview", dest="multiview", action="store_false", help="Disable multiview constraints (train purely 2D)")
    model_p.add_argument("--use-temporal", dest="use_temporal", action="store_true", help="Enable temporal video decoding during training (slower, but provides temporal smoothing)")

    viz_p = argparse.ArgumentParser(add_help=False)
    viz_p.add_argument("--parallel", action="store_true", default=None, help="[visualize-3d] Use multiprocessing rendering")
    viz_p.add_argument("--no-parallel", dest="parallel", action="store_false", help="[visualize-3d] Disable parallel rendering")
    viz_p.add_argument("--n-workers", type=int, default=None, help="[visualize-3d] Number of worker processes")
    viz_p.add_argument("--fps", type=float, help="Acquisition frame rate when the pose CSV has no FPS metadata.")
    viz_p.add_argument("--trail-len", type=int, default=230, help="[visualize-3d] Trail length in frames")
    viz_p.add_argument("--static-only", dest="static_only", action="store_true", default=False, help="[visualize-3d] Skip video render — produce static PNG plots only")

    subparsers = parser.add_subparsers(dest="command", required=True)
    reconcile_p = subparsers.add_parser("reconcile-hpc-state", help="Merge completed legacy HPC records into local pending steps.")
    reconcile_p.add_argument("--analysis-root", type=Path, default=None)
    reconcile_p.add_argument("--config", type=Path, default=None, help="Optional config.yml to resolve analysis_root.")


    # ── Ingest (Powered by orchestrator's batch_convert) ──────────────────────
    ingest_p = subparsers.add_parser(
        "ingest",
        help="Convert raw AVIs -> analysis-root/ (H.264 MP4) via FFmpeg.",
        description=(
            "Walks one or more --dropzone roots for *.avi files\n"
            "and converts every .avi directly to H.264 MP4 (CRF 15, GOP 1).\n"
        )
    )
    ingest_p.add_argument("--dropzone", required=False, default=None, type=Path, nargs="+", help="One or more root directories of raw .avi recordings (required unless --calibration-source is used).")
    ingest_p.add_argument("--output", required=False, default=None, type=Path, help="Output root for converted MP4s / analysis root (required).")
    ingest_p.add_argument("--calibration-source", default=None, type=Path, metavar="DIR", dest="calibration_source", help="Directory containing per-camera calibration videos. Converts them to H.264 and sets up the anipose calibration project under <output>/calibration/ without touching trial data.")
    ingest_p.add_argument("--workers", type=int, default=3, help="Concurrent FFmpeg workers (default: 3).")
    ingest_p.add_argument("--crf", type=int, default=15, help="H.264 CRF (default: 15).")
    ingest_p.add_argument("--gop", type=int, default=1, help="H.264 GOP (default: 1).")
    ingest_p.add_argument("--preset", type=str, default="slow", help="H.264 encoder preset.")
    ingest_p.add_argument("--calibration-dir", type=Path, help="Calibration project destination for --calibration-source.")
    ingest_p.add_argument("--reset-board-config", action="store_true", help="Replace the calibration board TOML with the starter template.")
    ingest_p.add_argument("--force", action="store_true", help="Force re-encode even if MP4 exists.")
    
    ingest_p.add_argument("--config", type=Path, default=None, help="Optional path to config.yml (defaults to <output>/config.yml when present).")
    ingest_p.add_argument("--flexible-layout", action=argparse.BooleanOptionalAction, default=None, help="Discover .avi, .mp4, .mkv, and .mov files at arbitrary folder depths without requiring YYYY-MM-DD directories.")
    ingest_p.add_argument("--convert-only", action="store_true", help="Convert videos and write conversion_ledger.csv without bootstrapping config.yml or running preflight.")
    ingest_p.add_argument("--smart-sync", action=argparse.BooleanOptionalAction, default=True, help="Use hardware TSVs to exactly duplicate dropped frames during ingest (defaults to True).")

    # ── Render ────────────────────────────────────────────────────────────────
    render_p = subparsers.add_parser(
        "render",
        parents=[base_p, model_p],
        help="Render overlay-labeled videos from LP prediction CSVs.",
        description=(
            "Generate overlay videos for completed Lightning Pose projects.\n"
            "Quality set is auto-discovered; if only one is present it is used silently.\n"
            "Default output encoding: CRF 15, GOP 1 (all-keyframe, near-lossless)."
        ),
    )
    render_p.add_argument(
        "--quality", type=str, default=None,
        help=(
            "Quality set name (e.g. cfr_15_GOP_30). "
            "Optional — auto-discovers all available quality sets if omitted."
        ),
    )
    render_p.add_argument(
        "--mode", choices=["singleview", "multiview"], default="singleview",
        help="singleview: LP_{cam}_{quality} projects.  multiview: LP_Multiview_{quality}.",
    )
    render_p.add_argument(
        "--filter", choices=["raw", "eks", "both"], default="both",
        help="Render raw predictions, EKS-smoothed predictions, or both (default: both).",
    )
    render_p.add_argument(
        "--quality-markers", action="store_true",
        help=(
            "Render multi-quality marker overlay videos (overlay_quality_markers mode). "
            "Composites all available quality sets onto background videos with "
            "per-quality alpha blending."
        ),
    )
    render_p.add_argument(
        "--crf", type=int, default=15,
        help="H.264 CRF for output video encoding. Default: 15 (near-lossless).",
    )
    render_p.add_argument(
        "--gop", type=int, default=1,
        help="GOP (keyframe interval) for output video encoding. Default: 1 (all-keyframe).",
    )
    render_p.add_argument(
        "--output-fps", type=int, default=30,
        help="Frame rate of rendered output videos. Default: 30.",
    )
    render_p.add_argument(
        "--likelihood-threshold", type=float, default=0.6,
        help="Minimum prediction likelihood to draw a keypoint. Default: 0.6.",
    )
    render_p.add_argument(
        "--dry-run", action="store_true",
        help="[--quality-markers only] Discover and print jobs without rendering.",
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    evaluate_p = subparsers.add_parser(
        "evaluate",
        parents=[base_p, model_p],
        help="Evaluate tracking quality metrics and generate diagnostic plots.",
        description=(
            "Generate compression-error plots comparing quality sets against a baseline.\n"
            "Default metric: compression (Euclidean pixel error, NOT SSIM).\n"
            "Produces: per-camera raincloud figures, camera-comparison summary, "
            "model-comparison summary."
        ),
    )
    evaluate_p.add_argument(
        "--metric", choices=["compression", "gradient"], default="compression",
        help=(
            "compression: Euclidean pixel error vs. baseline (all comparison plots). "
            "gradient:    Static 3D time-gradient scatter plot from pose-3d CSV."
        ),
    )
    evaluate_p.add_argument(
        "--mode", choices=["singleview", "multiview"], default="singleview",
        help="Model type to evaluate. Default: singleview.",
    )
    evaluate_p.add_argument(
        "--baseline", type=str, default="test_raw",
        help="Quality key to use as zero-error reference. Default: test_raw.",
    )
    evaluate_p.add_argument(
        "--outdir", type=Path, default=Path("outputs/evaluation"),
        help="Output directory for plots. Default: outputs/evaluation.",
    )
    evaluate_p.add_argument(
        "--camera-comparison", action="store_true",
        help="Plot camera-colour summary (mean ± SEM per quality).",
    )
    evaluate_p.add_argument(
        "--model-comparison", action="store_true",
        help="Plot model-colour comparison (colour=quality, shape=camera).",
    )
    evaluate_p.add_argument(
        "--slot-comparison", action="store_true",
        help="Plot per-slot vs ensemble-mean error raincloud for each camera.",
    )
    evaluate_p.add_argument(
        "--compare-mode", choices=["singleview", "multiview"], default=None,
        help="Overlay predictions from a second model type on all plots (e.g. 'multiview' when --mode singleview).",
    )
    evaluate_p.add_argument(
        "--export-errors-csv", action="store_true",
        help="Save the full per-trial error table to <outdir>/<cam>_<mode>_errors.csv.",
    )
    # For --metric gradient
    evaluate_p.add_argument(
        "--input-csv", type=Path, default=Path("pose-3d/trial_.csv"),
        help="[--metric gradient] Pose-3D CSV path. Default: pose-3d/trial_.csv.",
    )

    # ── Visualize 3D ─────────────────────────────────────────────────────────
    viz3d_p = subparsers.add_parser(
        "visualize-3d",
        parents=[base_p, model_p, viz_p],
        help="Generate 3D trajectory animation from Anipose pose-3d CSV.",
        description=(
            "Three execution modes:\n"
            "  default      Serial matplotlib FuncAnimation render\n"
            "  --parallel   Multiprocessing frame-chunk render (faster for long recordings)\n"
            "  --anipose-viz  Delegate to `anipose run-viz` (native label-2d/3d/combined)"
        ),
    )
    viz3d_p.add_argument(
        "--input", type=Path, required=True,
        help="Path to Anipose 3D output CSV (e.g. pose-3d/trial_.csv).",
    )
    viz3d_p.add_argument(
        "--outdir", type=Path, default=Path("outputs/3d_triangulation"),
        help="Output directory. Default: outputs/3d_triangulation.",
    )
    viz3d_p.add_argument(
        "--anipose-viz", action="store_true",
        help=(
            "Delegate to `anipose run-viz` (label-2d + label-3d + label-combined). "
            "Uses Anipose's calibrated camera context. Requires --anipose-dir."
        ),
    )
    viz3d_p.add_argument(
        "--anipose-dir", type=Path, default=None,
        help="[--anipose-viz] Path to Anipose project directory (must contain config.toml).",
    )

    # ── Environment Setup ─────────────────────────────────────────────────────
    setup_p = subparsers.add_parser("setup-envs", help="Map or create Conda environments for DLC/LP/Anipose.")

    # -- Web Interface -------------------------------------------------------
    ui_p = subparsers.add_parser(
        "ui",
        help="Launch the browser-based Behavior Pipeline management interface.",
        description=(
            "Start the local FastAPI + Uvicorn management server providing rig setup,\n"
            "virtual camera configuration, synchronized multi-camera keypoint annotation,\n"
            "pipeline execution monitoring, HPC backlog coordination, and static diagnostics."
        ),
    )
    ui_p.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind address for the HTTP server (default: 127.0.0.1).",
    )
    ui_p.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port for the HTTP server (default: 8765).",
    )
    ui_p.add_argument(
        "--config",
        type=Path,
        default=Path("config.yml"),
        help="Default project config.yml path (default: config.yml).",
    )
    browser_group = ui_p.add_mutually_exclusive_group()
    browser_group.add_argument(
        "--open-browser",
        action="store_true",
        default=None,
        help="Open the system web browser after startup (default for loopback addresses).",
    )
    browser_group.add_argument(
        "--no-browser",
        action="store_false",
        dest="open_browser",
        help="Run as a persistent server without opening a browser, for example over SSH.",
    )
    ui_p.add_argument(
        "--keep-alive",
        action="store_true",
        help="Keep the server running after the browser is closed.",
    )

    # ── Orchestrator (Phase & Step) ───────────────────────────────────────────
    phase_p = subparsers.add_parser("phase", parents=[base_p, model_p, viz_p], help="Run an entire pipeline phase (local / hpc / 3d).")
    phase_p.add_argument("phase", choices=list(_orch.PHASE_STEPS), help="Phase to run.")
    phase_p.add_argument(
        "--force",
        nargs="*",
        default=False,
        help="Re-run steps even if done. For train/predict/eks, optionally pass model slot(s), e.g. --force 0,2 or --force [0, 2].",
    )
    phase_p.add_argument("--model-ensemble-size", type=int, default=None, help="Override config.yml ensemble_size")
    phase_p.add_argument("--calibration-dir", type=str, default=None, help="Override and auto-save calibration_root in config.yml")
    phase_p.add_argument("--score-threshold", type=float, default=None, help="Override and auto-save Anipose triangulation score_threshold")

    step_p = subparsers.add_parser("step", parents=[base_p, model_p, viz_p], help="Run a single orchestrator step.")
    step_p.add_argument("step_name", help="Step to run.")
    step_p.add_argument(
        "--force",
        nargs="*",
        default=False,
        help="Re-run even if done. For train/predict/eks, optionally pass model slot(s), e.g. --force 0,2 or --force [0, 2].",
    )
    step_p.add_argument("--model-ensemble-size", type=int, default=None, help="Override config.yml ensemble_size")
    step_p.add_argument("--calibration-dir", type=str, default=None, help="Override and auto-save calibration_root in config.yml")
    step_p.add_argument("--score-threshold", type=float, default=None, help="For 'step triangulate': override and auto-save Anipose triangulation score_threshold")
    step_p.add_argument("--n", type=int, default=None, help="For 'step train': train until this many model slots exist, up to 5.")
    step_p.add_argument("--views", type=str, default=None, help="For 'step train': comma-separated camera names to train (e.g. FaceCam,FrontCam). Trains all cameras if omitted.")
    step_p.add_argument("--max-epochs", type=int, default=None, dest="max_epochs", help="For 'step train': override max_epochs for this run (useful for quick pipeline tests).")
    step_p.add_argument(
        "--training-mode",
        choices=["parallel", "serial-slots"],
        default="parallel",
        help="For 'step train': 'parallel' (default) queues all models across all cameras concurrently. 'serial-slots' enforces a hard wait after each slot.",
    )
    step_p.add_argument(
        "--frame-selection",
        dest="frame_selection",
        choices=["uniform", "kmean", "mixed"],
        default=None,
        help="For 'step dlc-setup': select initial frames with uniform, kmean, or mixed sampling.",
    )
    step_p.add_argument("--add-frames", type=int, default=0, help="Add N additional frames to an existing DLC project.")
    step_p.add_argument("--threshold", type=float, default=0.6, help="Confidence threshold for outlier extraction (default 0.6)")
    step_p.add_argument("--max-frames", type=int, default=50, help="Max outlier frames to extract per camera (default 50)")
    step_p.add_argument("--jump-threshold", type=float, default=50.0, help="Pixel jump threshold for high-confidence errors (default 50.0)")

    status_p = subparsers.add_parser("status", parents=[base_p], help="Print current pipeline step states.")

    # ── SSIM Audit ───────────────────────────────────────────────────────────
    ssim_p = subparsers.add_parser(
        "ssim-audit",
        help="Compute SSIM quality scores between original AVIs and converted MP4s.",
        description=(
            "Pair every .avi in --raw with its matching .mp4 in --converted "
            "(same relative path, extension swapped), compute FFmpeg SSIM for each "
            "pair in parallel, and write a CSV report.\n\n"
            "Run this separately after ingest — SSIM is not computed during conversion."
        ),
    )
    ssim_p.add_argument(
        "--raw", type=Path, required=True, metavar="DIR",
        help="Root directory containing original .avi recordings (the raw dropzone).",
    )
    ssim_p.add_argument(
        "--converted", type=Path, required=True, metavar="DIR",
        help="Root directory containing converted .mp4 files (the analysis root).",
    )
    ssim_p.add_argument(
        "--output", type=Path, default=None, metavar="CSV",
        help=(
            "Path for the output CSV report.  "
            "Defaults to <converted>/outputs/ssim_report.csv."
        ),
    )
    ssim_p.add_argument(
        "--workers", type=int, default=2, metavar="N",
        help="Parallel FFmpeg workers (default: 2).  Each is CPU-bound — keep low.",
    )

    # ── Dispatch ──────────────────────────────────────────────────────────────
    args = parser.parse_args()
    from behavior_pipeline.core.env import enforce_supported_platform

    enforce_supported_platform()
    REPO_ROOT = Path(__file__).resolve().parents[2]

    if args.command == "setup-envs":
        _se.main()

    elif args.command == "reconcile-hpc-state":
        from behavior_pipeline.core.state import reconcile_hpc_state

        if args.analysis_root is not None:
            reconcile_root = args.analysis_root.resolve()
        elif args.config is not None and args.config.exists():
            rec_cfg = _orch.load_config(args.config)
            rec_cfg.setdefault("paths", {})["config_path"] = str(args.config.resolve())
            reconcile_root = _orch.resolve_paths(rec_cfg)["analysis_root"]
        else:
            reconcile_root = Path.cwd().resolve()

        try:
            imported = reconcile_hpc_state(reconcile_root)
        except (OSError, ValueError) as exc:
            logger.error("Could not reconcile HPC state: %s", exc)
            raise SystemExit(1) from exc
        logger.info("Imported HPC step records: %s", ", ".join(imported) or "none")

    elif args.command == "ui":
        _handle_ui(args)

    elif args.command == "ssim-audit":
        from behavior_pipeline.analytics.ssim_audit import run_ssim_audit
        raw       = args.raw.resolve()
        converted = args.converted.resolve()
        output    = args.output or converted / "outputs" / "ssim_report.csv"
        run_ssim_audit(
            raw_root=raw,
            analysis_root=converted,
            output_csv=output,
            max_workers=args.workers,
        )

    elif args.command == "ingest":
        import datetime
        import re

        # ── Calibration-source mode ───────────────────────────────────────────
        if getattr(args, "calibration_source", None) is not None:
            if args.output is None and args.calibration_dir is None:
                parser.error("--calibration-source requires --output or --calibration-dir")
            calib_source = args.calibration_source.resolve()
            if not calib_source.exists():
                raise FileNotFoundError(f"--calibration-source path not found: {calib_source}")
            analysis_root_cs = args.output.resolve() if args.output else args.calibration_dir.resolve().parent
            config_path_cs = args.config.resolve() if args.config else analysis_root_cs / "config.yml"
            cfg_cs = _orch.load_config(config_path_cs) if config_path_cs.is_file() else {}
            cameras_cs = cfg_cs.get("cameras", ["FaceCam", "FrontCam", "SideCam", "MirrorSideCam"])
            from behavior_pipeline.pipeline.steps.anipose import run_ingest_calibration
            from behavior_pipeline.utils.path_utils import robust_resolve

            destination = args.calibration_dir
            configured = (cfg_cs.get("paths") or {}).get("calibration_root")
            if destination is None and configured:
                destination = robust_resolve(str(configured), config_dir=config_path_cs.parent)
            calib_root_cs = run_ingest_calibration(
                source_path=calib_source, analysis_root=analysis_root_cs, cameras=cameras_cs,
                force=args.force, cfg=cfg_cs, destination=destination,
                reset_board_config=args.reset_board_config,
            )
            if config_path_cs.exists():
                try:
                    with edit_config(config_path_cs) as current:
                        current.setdefault("paths", {})["calibration_root"] = str(calib_root_cs)
                except (OSError, ValueError) as exc:
                    logger.error("Calibration videos saved at %s. Could not update %s: %s",
                                 calib_root_cs, config_path_cs, exc)
                    raise SystemExit(1) from exc
            else:
                logger.info("Calibration videos saved at %s. Set paths.calibration_root in %s to use them.",
                            calib_root_cs, config_path_cs)
            return

        # ── Normal ingest mode ────────────────────────────────────────────────
        if not args.dropzone:
            parser.error("--dropzone is required (or use --calibration-source to ingest calibration videos)")
        if args.output is None:
            parser.error("--output is required")
        args.output.mkdir(parents=True, exist_ok=True)
        # With --force, re-use the most recent existing run_* folder that has
        # real data rather than creating a new timestamp directory.
        run_output = None
        if args.force:
            run_output = _find_run_folder_with_data(args.output)
            if run_output:
                logger.info("[ingest --force] Re-using existing run folder: %s", run_output)
        if run_output is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_output = args.output / f"run_{timestamp}"

        outcome = {"output_dir": str(run_output.resolve()), "conversion": "pending", "audit": "pending",
                   "verification": "skipped" if args.convert_only else "pending",
                   "activation": "skipped" if args.convert_only else "pending"}
        try:
            import yaml
            config_path = args.config.resolve() if getattr(args, "config", None) else (args.output / "config.yml")
            existing_cfg: dict = {}
            if config_path.exists():
                with open(config_path, "r", encoding="utf-8") as _cf:
                    existing_cfg = yaml.safe_load(_cf) or {}

            conv_block = (existing_cfg.get("conversion") or {}) if isinstance(existing_cfg, dict) else {}
            if args.flexible_layout is not None:
                eff_flexible = bool(args.flexible_layout)
            elif args.convert_only:
                eff_flexible = True
            else:
                eff_flexible = bool(conv_block.get("flexible_layout", False))

            template_cfg = load_config_template(REPO_ROOT) if not existing_cfg else {}
            ingest_kwargs: dict = {}
            if eff_flexible or args.flexible_layout is not None:
                ingest_kwargs["flexible_layout"] = eff_flexible
            if not args.convert_only:
                if existing_cfg:
                    ingest_kwargs["cfg"] = existing_cfg
                    if existing_cfg.get("reference_camera"):
                        ingest_kwargs["ref_cam"] = existing_cfg["reference_camera"]
                else:
                    if template_cfg.get("reference_camera"):
                        ingest_kwargs["ref_cam"] = template_cfg["reference_camera"]
                    if isinstance(template_cfg.get("sync"), dict):
                        ingest_kwargs["sync_spec"] = template_cfg["sync"]

            import behavior_pipeline.pipeline.batch_convert as _bc
            outcome["conversion"] = "failed"
            crop_data, ingest_stats = _bc.run_batch_ingestion(
                source_root=args.dropzone,
                analysis_root=run_output,
                max_workers=args.workers,
                crf=args.crf,
                gop=args.gop,
                preset=args.preset,
                force=args.force,
                smart_sync=args.smart_sync,
                **ingest_kwargs,
            )

            if crop_data:
                from behavior_pipeline.analytics.metrics import plot_crop_statistics
                summary_dir = run_output / "outputs" / "hardware_analysis"
                try:
                    summary_dir.mkdir(parents=True, exist_ok=True)
                    plot_crop_statistics(crop_data, summary_dir)
                except OSError as exc:
                    logger.warning("Could not write frame-loss diagnostics at %s: %s", summary_dir, exc)

            # Print ingest summary box now; preflight will print its own box after.
            run_summary.reset("ingest")
            _orch._add_ingest_metrics(run_summary, ingest_stats, crop_data)
            run_summary.print_summary()

            outcome.update(published=ingest_stats.get("completed", 0), failed=ingest_stats.get("failed", 0),
                           audit="failed" if ingest_stats.get("audit_errors") else "saved",
                           audit_errors=ingest_stats.get("audit_errors", []))
            if ("total" in ingest_stats or "completed" in ingest_stats) and (
                ingest_stats.get("total", 0) == 0 or ingest_stats.get("completed", 0) == 0
            ):
                logger.error("Ingest did not publish any videos. Inspect available outputs at %s.", run_output)
                raise SystemExit(1)
            if ingest_stats.get("failed") and args.convert_only:
                outcome["conversion"] = "partial"
                logger.error("Ingest did not publish every video. Inspect available outputs at %s.", run_output)
                raise SystemExit(1)
            outcome["conversion"] = "partial" if ingest_stats.get("failed") else "saved"
            logger.info("Converted videos saved at %s.", run_output)
            audit_errors = ingest_stats.get("audit_errors", [])
            for error in audit_errors:
                logger.error("%s", error)
            if args.convert_only:
                if audit_errors:
                    raise SystemExit(1)
                return

            from copy import deepcopy
            from behavior_pipeline.core.state import load_state
            from behavior_pipeline.utils.path_utils import get_trial_dirs

            discovered_cams = sorted(
                cam
                for cam, count in (ingest_stats.get("per_cam_files") or {}).items()
                if cam and cam != "unknown" and count > 0
            )
            initial = deepcopy(existing_cfg) if existing_cfg else deepcopy(template_cfg)
            if not existing_cfg and discovered_cams:
                initial["cameras"] = discovered_cams
                if initial.get("reference_camera") not in discovered_cams:
                    initial["reference_camera"] = (
                        "SideCam" if "SideCam" in discovered_cams else discovered_cams[0]
                    )
                if "MirrorSideCam" not in discovered_cams:
                    initial["preprocess"] = {}
                    initial.pop("virtual_cameras", None)
                logger.info(
                    "[ingest] Auto-configured workspace cameras from discovered video streams: %s (reference: %s).",
                    ", ".join(discovered_cams),
                    initial["reference_camera"],
                )
                orphan_sidecar_cams = sorted(
                    {
                        _bc.derive_camera_name(sidecar.name.replace("-relative times.txt", ""))
                        for sidecar in run_output.rglob("*-relative times.txt")
                    }
                    - set(discovered_cams)
                )
                if orphan_sidecar_cams:
                    logger.warning(
                        "[ingest] Found timestamp sidecar file(s) without matching video streams (%s); "
                        "excluded from active cameras list.",
                        ", ".join(orphan_sidecar_cams),
                    )

            verify_cfg = deepcopy(initial)
            verify_paths = verify_cfg.setdefault("paths", {})
            verify_paths["analysis_root"] = str(run_output.resolve())
            verify_paths.pop("active_analysis_root", None)
            if "trial_paths" in ingest_stats:
                verify_paths["trial_scope"] = ingest_stats["trial_paths"]
            paths_dict = _orch.resolve_paths(verify_cfg)
            paths_dict["analysis_root"] = run_output.resolve()
            paths_dict["config_path"] = config_path.resolve()
            outcome["verification"] = "failed"
            preflight_all_ok = _orch.run_step(
                "preflight", verify_cfg, paths_dict, load_state(run_output), REPO_ROOT, force=True
            )
            if preflight_all_ok and not ingest_stats.get("failed"):
                outcome["verification"] = "verified"
            else:
                all_run_trials = get_trial_dirs(run_output)
                verified_trials = [td for td in all_run_trials if (td / ".preflight_ok").is_file()]
                quarantined_trials = [td for td in all_run_trials if (td / ".preflight_failed").is_file()]
                if verified_trials:
                    outcome["verification"] = "partial"
                    outcome["verified_trials"] = len(verified_trials)
                    outcome["quarantined_trials"] = len(quarantined_trials)
                    logger.warning(
                        "[ingest] Verified %d/%d trial(s) in %s; %d trial(s) failed sync or conversion checks "
                        "(.preflight_failed) and were quarantined from downstream steps.",
                        len(verified_trials),
                        len(all_run_trials),
                        run_output,
                        len(quarantined_trials),
                    )
                else:
                    if existing_cfg and discovered_cams:
                        configured_cams = list(existing_cfg.get("cameras") or [])
                        missing_cams = [
                            c for c in configured_cams
                            if c not in discovered_cams and c != "MirrorSideCam"
                        ]
                        if missing_cams:
                            logger.error(
                                "[ingest] Camera(s) %s configured in %s have no video files in %s "
                                "(discovered video cameras: %s). Update cameras in Step 1 (Rig) or %s and run Verify Sync.",
                                missing_cams,
                                config_path,
                                run_output,
                                discovered_cams,
                                config_path.name,
                            )
                    logger.error("The run at %s could not be verified and was not activated.", run_output)
                    raise SystemExit(1)
            if audit_errors:
                logger.error("The run at %s was verified but has incomplete conversion records.", run_output)
                raise SystemExit(1)

            outcome["activation"] = "failed"
            try:
                with edit_config(config_path, initial=initial) as cfg_data:
                    config_paths = cfg_data.setdefault("paths", {})
                    config_paths.setdefault("analysis_roots", {})[run_output.name] = str(run_output.resolve())
                    if config_paths.get("active_analysis_root") != run_output.name:
                        for stale_key in ("selected_trials", "trial_scope", "trial_names", "active_trials"):
                            config_paths.pop(stale_key, None)
                        cfg_data.pop("trial_names", None)
                        cfg_data.pop("active_trials", None)
                        ann_block = cfg_data.get("annotation")
                        if isinstance(ann_block, dict):
                            for stale_ann_key in ("labeling_trials", "labeling_trial", "labeling_experiment", "labeling_date"):
                                ann_block.pop(stale_ann_key, None)
                    config_paths["active_analysis_root"] = run_output.name
            except (OSError, ValueError, yaml.YAMLError) as exc:
                logger.error("Verified run saved at %s. Could not activate it in %s: %s",
                             run_output, config_path, exc)
                raise SystemExit(1) from exc
            outcome["activation"] = "activated"
            logger.info("Activated %s in %s.", run_output, config_path)
        finally:
            if os.environ.get("BEHAVIOR_JOB_EVENTS"):
                import json
                outcome = {name: "not run" if status == "pending" else status
                           for name, status in outcome.items()}
                print("[INGEST_RESULT] " + json.dumps(outcome), flush=True)

    elif args.command in ["phase", "step", "status", "render", "evaluate", "visualize-3d"]:
        # --- Auto-Context Resolution ---
        cwd = Path.cwd()
        auto_trial = None
        if hasattr(args, "config") and args.config == Path("config.yml"):  # If user didn't explicitly override
            # 1. Are we inside a trial folder? (contains .mp4s but no config.yml)
            if list(cwd.glob("*.mp4")) and not (cwd / "config.yml").exists():
                if (cwd.parent / "config.yml").exists():
                    args.config = cwd.parent / "config.yml"
                    if hasattr(args, "analysis_root"): args.analysis_root = str(cwd.parent.resolve())
                    auto_trial = cwd.name
                    logger.info("[Auto-CD] Detected trial directory. Scoped processing to: %s", cwd.name)
            
            # 2. Are we inside the data dropzone parent? (Exp1/)
            elif not (cwd / "config.yml").exists():
                # Try to find a config.yml one level down (e.g. in Predictions/)
                candidates = list(cwd.glob("*/config.yml"))
                if len(candidates) == 1:
                    args.config = candidates[0]
                    if hasattr(args, "analysis_root"): args.analysis_root = str(candidates[0].parent.resolve())
                    logger.info("[Auto-CD] Found config at %s", candidates[0])

        # adopt is a bootstrap step — allow it to run even when config.yml does
        # not yet exist.  analysis_root comes from --analysis-root or CWD.
        _is_adopt = (args.command == "step" and getattr(args, "step_name", None) == "adopt")
        _config_missing = hasattr(args, "config") and not Path(args.config).exists()
        if _is_adopt and _config_missing:
            _ar = getattr(args, "analysis_root", None) or str(Path.cwd().resolve())
            cfg = {"paths": {"analysis_root": _ar, "config_path": str(Path(_ar) / "config.yml")}}
            logger.info("[adopt] No config.yml found — bootstrapping from analysis root: %s", _ar)
        else:
            cfg = _orch.load_config(getattr(args, "config", Path("config.yml"))) if hasattr(args, "config") else {}
        if hasattr(args, "config") and not _is_adopt:
            if "paths" not in cfg: cfg["paths"] = {}
            cfg["paths"]["config_path"] = str(Path(args.config).resolve())
        _orch.init_dynamic_steps(cfg)
        
        # Apply CLI overrides if provided
        if getattr(args, "analysis_root", None):
            if "paths" not in cfg: cfg["paths"] = {}
            cfg["paths"]["analysis_root"] = str(Path(args.analysis_root).resolve())
            cfg["paths"].pop("active_analysis_root", None)
            
        if auto_trial is not None:
            cfg.setdefault("paths", {})["trial_scope"] = [auto_trial]
        elif os.environ.get("BEHAVIOR_ACTIVE_ROOT") and not getattr(args, "analysis_root", None):
            env_active = os.environ["BEHAVIOR_ACTIVE_ROOT"]
            if env_active in (cfg.get("paths", {}).get("analysis_roots") or {}):
                cfg.setdefault("paths", {})["active_analysis_root"] = env_active
            
        if getattr(args, "projects_root", None):
            if "paths" not in cfg: cfg["paths"] = {}
            cfg["paths"]["projects_root"] = str(Path(args.projects_root).resolve())
            
        if getattr(args, "model_ensemble_size", None):
            cfg["ensemble_size"] = int(args.model_ensemble_size)

        # --- Smart Model Tag Resolution ---
        # Only run for commands/steps that actually use the model tag.
        from behavior_pipeline.core.config import MODEL_TAG_STEPS
        _needs_tag = (
            args.command in ("phase", "render", "evaluate", "visualize-3d")
            or (args.command == "step" and getattr(args, "step_name", None) in MODEL_TAG_STEPS)
        )

        if _needs_tag:
            if "paths" not in cfg: cfg["paths"] = {}

            provided_multiview = getattr(args, "multiview", None)
            eff_multiview = provided_multiview if provided_multiview is not None else cfg.get("lightning_pose", {}).get("multiview", False)
            if "lightning_pose" not in cfg:
                cfg["lightning_pose"] = {}
            cfg["lightning_pose"]["multiview"] = eff_multiview
            view_suffix = "_mv" if eff_multiview else "_sv"

            def _strip_view_suffix(tag: str) -> str:
                for sfx in ("_mv", "_sv"):
                    if tag.endswith(sfx):
                        return tag[: -len(sfx)]
                return tag

            _persist_cli_edits = args.command in ("phase", "step")
            provided_tag = getattr(args, "model_tag", None)
            if provided_tag is not None:
                base_tag = _strip_view_suffix(provided_tag)
                full_tag = f"{base_tag}{view_suffix}"
                cfg["paths"]["model_tag"] = full_tag
                # Save the BASE tag (no suffix) so switching multiview re-derives the suffix correctly
                if _persist_cli_edits and hasattr(args, "config") and Path(args.config).exists():
                    with edit_config(args.config) as raw_cfg:
                        if "paths" not in raw_cfg: raw_cfg["paths"] = {}
                        raw_cfg["paths"]["active_model_tag"] = base_tag
                    logger.info("Automatically updated config.yml active_model_tag to -> %s", base_tag)
            elif cfg["paths"].get("portable_workspace") and cfg["paths"].get("model_tag") and provided_multiview is None:
                logger.info("[Auto-Tag] Using staged model tag: %s", cfg["paths"]["model_tag"])
            else:
                # Fetch last used base tag from config (strip suffix for backward compat with old configs
                # that had the suffix baked in), then re-derive the correct suffix from current multiview flag.
                saved_tag = cfg.get("paths", {}).get("active_model_tag", "default")
                saved_tag = f"{_strip_view_suffix(saved_tag)}{view_suffix}"
                cfg["paths"]["model_tag"] = saved_tag
                logger.info("[Auto-Tag] Using active_model_tag: %s", saved_tag)
            
        _persist_cli_edits = args.command in ("phase", "step")
        provided_model = getattr(args, "model_dir", None)
        if provided_model is not None:
            resolved_model_str = str(Path(provided_model).resolve())
            cfg.setdefault("paths", {})["model_dir"] = resolved_model_str
            if _persist_cli_edits and hasattr(args, "config") and Path(args.config).exists():
                with edit_config(args.config) as raw_cfg:
                    if "paths" not in raw_cfg: raw_cfg["paths"] = {}
                    raw_cfg["paths"]["model_dir"] = resolved_model_str
                logger.info("Automatically updated config.yml model_dir to -> %s", resolved_model_str)
                
        provided_calib = getattr(args, "calibration_dir", None)
        if provided_calib is not None:
            resolved_calib_str = str(Path(provided_calib).resolve())
            cfg.setdefault("paths", {})["calibration_root"] = resolved_calib_str
            # Auto-save it to config.yml for downstream steps
            if _persist_cli_edits and hasattr(args, "config") and Path(args.config).exists():
                with edit_config(args.config) as raw_cfg:
                    if "paths" not in raw_cfg: raw_cfg["paths"] = {}
                    raw_cfg["paths"]["calibration_root"] = resolved_calib_str
                logger.info("Automatically updated config.yml calibration_root to -> %s", resolved_calib_str)

        provided_score_threshold = getattr(args, "score_threshold", None)
        if provided_score_threshold is not None:
            if not 0.0 <= float(provided_score_threshold) <= 1.0:
                raise ValueError("--score-threshold must be between 0 and 1.")
            cfg.setdefault("anipose", {}).setdefault("triangulation", {})["score_threshold"] = float(provided_score_threshold)
            if _persist_cli_edits and hasattr(args, "config") and Path(args.config).exists():
                with edit_config(args.config) as raw_cfg:
                    raw_cfg.setdefault("anipose", {}).setdefault("triangulation", {})["score_threshold"] = float(provided_score_threshold)
                logger.info(
                    "Automatically updated config.yml anipose.triangulation.score_threshold to -> %s",
                    provided_score_threshold,
                )
                
        provided_multiview = getattr(args, "multiview", None)
        if provided_multiview is not None:
            if "lightning_pose" not in cfg: cfg["lightning_pose"] = {}
            cfg["lightning_pose"]["multiview"] = provided_multiview
            # Auto-save it to config.yml for downstream steps
            if _persist_cli_edits and hasattr(args, "config") and Path(args.config).exists():
                with edit_config(args.config) as raw_cfg:
                    if "lightning_pose" not in raw_cfg: raw_cfg["lightning_pose"] = {}
                    raw_cfg["lightning_pose"]["multiview"] = provided_multiview
                mode_str = "multiview (3D PCA)" if provided_multiview else "singleview (2D only)"
                logger.info("Automatically updated config.yml lightning_pose.multiview to -> %s", mode_str)
                
        provided_use_temporal = getattr(args, "use_temporal", False)
        if provided_use_temporal:
            if "lightning_pose" not in cfg: cfg["lightning_pose"] = {}
            if "multiview_overrides" not in cfg["lightning_pose"]: cfg["lightning_pose"]["multiview_overrides"] = {}
            cfg["lightning_pose"]["multiview_overrides"]["losses_to_use"] = ["pca_multiview", "temporal"]
            
            if _persist_cli_edits and hasattr(args, "config") and Path(args.config).exists():
                with edit_config(args.config) as raw_cfg:
                    if "lightning_pose" not in raw_cfg: raw_cfg["lightning_pose"] = {}
                    if "multiview_overrides" not in raw_cfg["lightning_pose"]: raw_cfg["lightning_pose"]["multiview_overrides"] = {}
                    raw_cfg["lightning_pose"]["multiview_overrides"]["losses_to_use"] = ["pca_multiview", "temporal"]
                logger.info("Automatically updated config.yml multiview_overrides to enable temporal loss")
            
        paths = _orch.resolve_paths(cfg)
        if hasattr(args, "config"): paths["config_path"] = Path(args.config).resolve()

        # Move the log file into the data directory now that we know where it is.
        _analysis_root = paths.get("analysis_root")
        if _analysis_root:
            redirect_log_to(Path(_analysis_root))

        # Scope state to the specific experiment folder, not the global repo
        target_root = paths.get("analysis_root", REPO_ROOT)
        state = _orch.load_state(target_root)
        force_arg = getattr(args, "force", False)
        if force_arg == []:
            force_arg = True

        viz_opts = {
            "parallel": getattr(args, "parallel", None),
            "n_workers": getattr(args, "n_workers", None),
            "trail_len": getattr(args, "trail_len", 230),
            "static_only": getattr(args, "static_only", False),
            "fps": getattr(args, "fps", None),
        }
        
        if args.command == "phase":
            try:
                run_summary.step_name = f"phase: {args.phase}"
                _orch.run_phase(args.phase, cfg, paths, state, REPO_ROOT, force_arg, visualize_3d_options=viz_opts)
            finally:
                run_summary.print_summary()
        elif args.command == "step":
            if args.step_name == "extract-outliers":
                cfg["outlier_threshold"] = getattr(args, "threshold", 0.6)
                cfg["outlier_max_frames"] = getattr(args, "max_frames", 50)
                cfg["outlier_jump_threshold"] = getattr(args, "jump_threshold", 50.0)
                
            if args.step_name != "train" and getattr(args, "n", None) is not None:
                logger.warning("--n is only used by 'behavior-pipeline step train'; ignoring it for '%s'.", args.step_name)
            if args.step_name != "dlc-setup" and getattr(args, "frame_selection", None) is not None:
                logger.warning(
                    "--frame-selection is only used by 'behavior-pipeline step dlc-setup'; ignoring it for '%s'.",
                    args.step_name,
                )

            try:
                run_summary.step_name = f"step: {args.step_name}"
                ok = _orch.run_step(
                    args.step_name,
                    cfg,
                    paths,
                    state,
                    REPO_ROOT,
                    force=force_arg,
                    train_n=getattr(args, "n", None),
                    frame_selection=getattr(args, "frame_selection", None),
                    add_frames=getattr(args, "add_frames", 0),
                    training_mode=getattr(args, "training_mode", "parallel"),
                    visualize_3d_options=viz_opts,
                    train_views=getattr(args, "views", None),
                    train_max_epochs=getattr(args, "max_epochs", None),
                )
            finally:
                run_summary.print_summary()
            if not ok:
                sys.exit(1)
        elif args.command == "status":
            target_root = paths.get("analysis_root", REPO_ROOT)
            state = _orch.load_state(target_root)
            _orch.print_state(state)
        elif args.command == "render":
            _handle_render(args, cfg)
        elif args.command == "evaluate":
            _handle_evaluate(args, cfg)
        elif args.command == "visualize-3d":
            _handle_visualize_3d(args, cfg)


# ─────────────────────────────────────────────────────────────────────────────
# Subcommand handlers
# ─────────────────────────────────────────────────────────────────────────────

def _has_run_data(run_dir: Path) -> bool:
    """Return True if *run_dir* contains real ingested data."""
    if (run_dir / "outputs" / "hardware_analysis" / ".ingest_complete").exists():
        return True
    return any(run_dir.rglob("*.mp4"))


def _find_run_folder_with_data(output_dir: Path) -> "Path | None":
    """Return the most-recently-modified run_* folder that contains data."""
    candidates = sorted(
        (p for p in output_dir.glob("run_*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if _has_run_data(candidate):
            return candidate
    return None


def _resolve_projects_root(args, cfg: dict | None = None) -> Path:
    """Resolve projects_root from CLI arg, resolved cfg paths, or config.yml."""
    if getattr(args, "projects_root", None):
        return Path(args.projects_root)
    if cfg and (cfg.get("paths") or {}).get("projects_root"):
        return _orch.resolve_paths(cfg)["projects_root"]
    config_path = Path(args.config) if getattr(args, "config", None) else Path("config.yml")
    if config_path.exists():
        import yaml
        with open(config_path, encoding="utf-8") as fh:
            disk_cfg = yaml.safe_load(fh) or {}
        disk_cfg.setdefault("paths", {})["config_path"] = str(config_path.resolve())
        if (disk_cfg.get("paths") or {}).get("projects_root"):
            return _orch.resolve_paths(disk_cfg)["projects_root"]
    if cfg:
        return _orch.resolve_paths(cfg)["projects_root"]
    return Path("projects")


def _resolve_command_analysis_root(cfg: dict | None, *, required: bool = False) -> Path | None:
    """Resolve analysis_root across active_analysis_root or single-root analysis_root configs."""
    p_cfg = (cfg or {}).get("paths") or {}
    has_active = bool(p_cfg.get("active_analysis_root") and p_cfg["active_analysis_root"] in (p_cfg.get("analysis_roots") or {}))
    has_single = bool(p_cfg.get("analysis_root"))
    if not has_active and not has_single:
        if required:
            raise ValueError("No active_analysis_root or analysis_root set in config.")
        return None
    return _orch.resolve_paths(cfg or {})["analysis_root"]


def _handle_render(args, cfg) -> None:
    from behavior_pipeline.render.overlays import OverlayRenderer

    projects_root = _resolve_projects_root(args, cfg)
    analysis_root = _resolve_command_analysis_root(cfg, required=True)

    renderer = OverlayRenderer(
        projects_root=projects_root,
        analysis_root=analysis_root,
        cfg=cfg,
        quality_set=args.quality,
        likelihood_threshold=args.likelihood_threshold,
        output_fps=args.output_fps,
        crf=args.crf,
        gop=args.gop,
    )

    if args.quality_markers:
        renderer.render_quality_markers(
            config_path=args.config,
            mode=args.mode,
            dry_run=args.dry_run,
        )
    elif args.mode == "singleview":
        renderer.render_single_view(mode=args.filter)
    else:
        renderer.render_multiview(mode=args.filter)


def _handle_evaluate(args, cfg) -> None:
    if args.metric == "gradient":
        from behavior_pipeline.analytics.metrics import generate_static_gradient_plot
        from behavior_pipeline.utils.path_utils import get_configured_trial_dirs
        input_csv = args.input_csv
        analysis_root = _resolve_command_analysis_root(cfg, required=False)
        if not input_csv.is_absolute() and analysis_root is not None:
            if not (analysis_root / input_csv).exists():
                trial_dirs = get_configured_trial_dirs(analysis_root, cfg)
                candidates = [
                    p
                    for td in trial_dirs
                    for p in td.rglob(input_csv.name)
                ]
                if candidates:
                    input_csv = candidates[0]
                else:
                    raise FileNotFoundError(f"Could not resolve dynamic path for {input_csv.name} in {analysis_root}")
            else:
                input_csv = analysis_root / input_csv
        cfg_bps = (cfg or {}).get("bodyparts") or ((cfg or {}).get("annotation") or {}).get("bodyparts")
        plot_kwargs = {"input_csv": input_csv, "out_dir": args.outdir}
        if cfg_bps:
            plot_kwargs["bodyparts"] = list(cfg_bps)
        generate_static_gradient_plot(**plot_kwargs)
    else:
        # compression (default)
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        eval_kwargs = {
            "config_path": args.config,
            "mode": args.mode,
            "baseline": args.baseline,
            "outdir": args.outdir,
        }
        if cfg:
            eval_kwargs["cfg_override"] = cfg
        evaluator = CompressionEvaluator(**eval_kwargs)
        evaluator.run(
            camera_comparison=args.camera_comparison,
            model_comparison=args.model_comparison,
            slot_comparison=args.slot_comparison,
            export_errors_csv=args.export_errors_csv,
            compare_mode=args.compare_mode,
        )


def _handle_visualize_3d(args, cfg) -> None:
    from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
    from behavior_pipeline.utils.path_utils import get_configured_trial_dirs

    if args.anipose_viz and args.anipose_dir is None:
        logger.error(
            "--anipose-dir is required when --anipose-viz is set. "
            "Provide the path to your Anipose project directory."
        )
        sys.exit(1)

    input_csv = args.input
    analysis_root = _resolve_command_analysis_root(cfg, required=False)
    if not input_csv.is_absolute() and analysis_root is not None:
        if not (analysis_root / input_csv).exists():
            trial_dirs = get_configured_trial_dirs(analysis_root, cfg)
            candidates = [p for td in trial_dirs for p in td.rglob(input_csv.name)]
            if candidates:
                input_csv = candidates[0]
        else:
            input_csv = analysis_root / input_csv

    plot_3d_trajectory(
        input_csv=input_csv,
        out_dir=args.outdir,
        trail_len=args.trail_len,
        fps=args.fps,
        parallel=args.parallel,
        n_workers=args.n_workers,
        anipose_viz=args.anipose_viz,
        anipose_project_dir=args.anipose_dir,
    )


def _handle_ui(args) -> None:
    """Launch the FastAPI + Uvicorn web management server."""
    from behavior_pipeline.web.server import run_ui

    default_cfg = Path(args.config) if getattr(args, "config", None) else None
    if default_cfg is not None and default_cfg.exists():
        default_cfg = default_cfg.resolve()

    run_ui(default_cfg, args.host, args.port, args.open_browser, args.keep_alive)


if __name__ == "__main__":
    main()
