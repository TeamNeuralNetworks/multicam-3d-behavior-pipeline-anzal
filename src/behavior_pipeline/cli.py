import argparse
import sys
from pathlib import Path
from behavior_pipeline.core.ingest import discover_and_ingest
from behavior_pipeline.core.state import PipelineState
from behavior_pipeline.utils.log_utils import setup_logging
import logging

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


def main():
    setup_logging()

    parser = argparse.ArgumentParser(
        description="Multicam Behavior Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── Ingest ────────────────────────────────────────────────────────────────
    ingest_p = subparsers.add_parser("ingest", help="Ingest raw dropzone files.")
    ingest_p.add_argument("--dropzone", type=Path, required=True, help="Path to raw dropzone")
    ingest_p.add_argument("--output",   type=Path, required=True, help="Path to structured output root")
    ingest_p.add_argument(
        "--template", type=Path, default=Path("config_template.yml"),
        help="Path to config template",
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    train_p = subparsers.add_parser("train", help="Run Lightning Pose training.")
    train_p.add_argument("--project",    type=str,  required=True,  help="Lightning Pose project name")
    train_p.add_argument(
        "--state-file", type=Path, default=Path("pipeline_state.json"),
        help="Path to state file",
    )
    train_p.add_argument("--force", action="store_true",
                         help="Force restart from scratch (clears checkpoints).")

    # ── DLC GUI ───────────────────────────────────────────────────────────────
    dlc_setup_p = subparsers.add_parser(
        "dlc-setup",
        help="[Local only] Setup DeepLabCut project (requires X11/GUI).",
    )
    dlc_setup_p.add_argument("--project", type=str, required=True, help="Project name")

    dlc_label_p = subparsers.add_parser(
        "dlc-label",
        help="[Local only] Launch DeepLabCut labeling GUI.",
    )
    dlc_label_p.add_argument("--project", type=str, required=True, help="Project name")

    # ── Render ────────────────────────────────────────────────────────────────
    render_p = subparsers.add_parser(
        "render",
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
        "--mode", choices=["single", "multiview"], default="single",
        help="single: LP_{cam}_{quality} projects.  multiview: LP_Multiview_{quality}.",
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
        "--config", type=Path, default=Path("config.yml"),
        help="Path to project config.yml (required for --quality-markers). Default: config.yml",
    )
    render_p.add_argument(
        "--projects-root", type=Path, default=None,
        help="Override projects root directory (default: read from config or ./projects).",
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
        "--config", type=Path, default=Path("config.yml"),
        help="Path to project config.yml. Default: config.yml",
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
    # For --metric gradient
    evaluate_p.add_argument(
        "--input-csv", type=Path, default=Path("pose-3d/trial_.csv"),
        help="[--metric gradient] Pose-3D CSV path. Default: pose-3d/trial_.csv.",
    )

    # ── Visualize 3D ─────────────────────────────────────────────────────────
    viz3d_p = subparsers.add_parser(
        "visualize-3d",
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
        "--parallel", action="store_true",
        help="Use multiprocessing frame-chunk rendering (faster for long recordings).",
    )
    viz3d_p.add_argument(
        "--n-workers", type=int, default=None,
        help="[--parallel] Number of worker processes. Default: cpu_count - 2.",
    )
    viz3d_p.add_argument(
        "--trail-len", type=int, default=230,
        help="Trail length in frames for paw trajectories. Default: 230 (≈1s at 230fps).",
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

    # ── Dispatch ──────────────────────────────────────────────────────────────
    args = parser.parse_args()

    if args.command == "ingest":
        discover_and_ingest(args.dropzone, args.output, args.template)

    elif args.command == "train":
        state = PipelineState(args.state_file)
        training_info = state.get_training_info(args.project)

        resume = False
        if training_info.get("status") in ["in_progress", "completed"] and not args.force:
            resume = prompt_checkpoint_resume()

        if not resume or args.force:
            logger.info(f"Starting clean training for {args.project}...")
            state.update_training_status(args.project, "in_progress", 0)
        else:
            logger.info(f"Resuming training for {args.project} from checkpoint...")

    elif args.command == "dlc-setup":
        # ── Taxonomy enforcement ──────────────────────────────────────────────
        canonical_bodyparts = validate_bodypart_taxonomy(
            Path("config_template.yml")
        )
        # If a DLC config already exists for this project, validate it now.
        # Covers the case where the user re-runs dlc-setup after manual edits.
        candidate_cfg = Path(f"projects/{args.project}/config.yaml")
        check_dlc_config_taxonomy(candidate_cfg, canonical_bodyparts, args.project)

        # ── Frame-extraction warning ──────────────────────────────────────────
        _warn_block([
            "FRAME EXTRACTION — MANDATORY QUALITY CHECK",
            "",
            "Before you confirm frame extraction in the DLC GUI:",
            "  1. Preview your video. Manually verify that selected frames",
            "     include HIGH-VELOCITY behavioral bouts (running, rearing,",
            "     grooming, reaching).  Do NOT rely on uniform temporal sampling.",
            "",
            "  2. REJECT all frames where the animal is sleeping, motionless,",
            "     or pressed against a wall.  A network trained only on static",
            "     postures will FAIL during rapid ballistic movements and will",
            "     invalidate any trial synchronized with ephys or optogenetics.",
            "",
            "  3. Aim for ≥ 200 frames that span the full kinematic diversity",
            "     of your experimental protocol before proceeding.",
        ])
        logger.info(
            f"Launching DLC setup for {args.project}. Ensure X11/GUI forwarding is active."
        )

    elif args.command == "dlc-label":
        # ── Frame-extraction warning (also shown at label step) ───────────────
        _warn_block([
            "LABELING REMINDER — HIGH-VELOCITY FRAMES REQUIRED",
            "",
            "You are about to label frames in the DLC GUI.",
            "  • Check that your frame set contains rapid movements",
            "    (running, reaching, rearing) — not just rest postures.",
            "  • If frames appear static or low-diversity, close the GUI now,",
            "    re-extract with manual frame curation, and re-run dlc-setup.",
            "",
            "Labeling static frames = overfitting to rest = bad 3-D tracking.",
        ])
        logger.info(
            f"Launching DLC labeling GUI for {args.project}. Ensure X11/GUI forwarding is active."
        )

    elif args.command == "render":
        _handle_render(args)

    elif args.command == "evaluate":
        _handle_evaluate(args)

    elif args.command == "visualize-3d":
        _handle_visualize_3d(args)


# ─────────────────────────────────────────────────────────────────────────────
# Subcommand handlers
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_projects_root(args) -> Path:
    """Resolve projects_root from CLI arg or from config.yml."""
    if getattr(args, "projects_root", None):
        return Path(args.projects_root)
    config_path = Path(args.config)
    if config_path.exists():
        import yaml
        with open(config_path) as fh:
            cfg = yaml.safe_load(fh)
        proj = cfg.get("paths", {}).get("projects_root")
        if proj:
            return Path(proj)
    return Path("projects")


def _handle_render(args) -> None:
    from behavior_pipeline.render.overlays import OverlayRenderer

    projects_root = _resolve_projects_root(args)

    renderer = OverlayRenderer(
        projects_root=projects_root,
        quality_set=args.quality,
        likelihood_threshold=args.likelihood_threshold,
        output_fps=args.output_fps,
        crf=args.crf,
        gop=args.gop,
    )

    if args.quality_markers:
        renderer.render_quality_markers(
            config_path=args.config,
            mode="singleview" if args.mode == "single" else "multiview",
            dry_run=args.dry_run,
        )
    elif args.mode == "single":
        renderer.render_single_view(mode=args.filter)
    else:
        renderer.render_multiview(mode=args.filter)


def _handle_evaluate(args) -> None:
    if args.metric == "gradient":
        from behavior_pipeline.analytics.metrics import generate_static_gradient_plot
        generate_static_gradient_plot(
            input_csv=args.input_csv,
            out_dir=args.outdir,
        )
    else:
        # compression (default)
        from behavior_pipeline.analytics.metrics import CompressionEvaluator
        evaluator = CompressionEvaluator(
            config_path=args.config,
            mode=args.mode,
            baseline=args.baseline,
            outdir=args.outdir,
        )
        evaluator.run(
            camera_comparison=args.camera_comparison,
            model_comparison=args.model_comparison,
        )


def _handle_visualize_3d(args) -> None:
    from behavior_pipeline.analytics.kinematics import plot_3d_trajectory

    if args.anipose_viz and args.anipose_dir is None:
        logger.error(
            "--anipose-dir is required when --anipose-viz is set. "
            "Provide the path to your Anipose project directory."
        )
        sys.exit(1)

    plot_3d_trajectory(
        input_csv=args.input,
        out_dir=args.outdir,
        trail_len=args.trail_len,
        parallel=args.parallel,
        n_workers=args.n_workers,
        anipose_viz=args.anipose_viz,
        anipose_project_dir=args.anipose_dir,
    )


if __name__ == "__main__":
    main()
