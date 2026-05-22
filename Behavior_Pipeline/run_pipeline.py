#!/usr/bin/env python3
"""
run_pipeline.py
===============
Master CLI orchestrator for the multicam 3D animal-behavior tracking pipeline.

Subcommands
-----------
  batch-ingest   Batch-convert raw .avi recordings to MKV + MP4 using the
                 two-stage FFmpeg pipeline (AVI → FFV1 MKV → H.264 MP4).
  preprocess     Standardize, concatenate, or split (crop-mirror) videos.
  convert        Convert pose prediction CSVs / directories between formats.
  visualize      Generate diagnostic plots and annotated overlay videos.

Usage
-----
  python run_pipeline.py <subcommand> [options]
  python run_pipeline.py --help
  python run_pipeline.py batch-ingest --help

Each subcommand delegates to the appropriate function in the ``modules/``
package.  Functions that require external tools (DLC, Lightning Pose, EKS,
Anipose) must be run manually — see docs/README.md for the manual execution
workflow.

Environment isolation
---------------------
  Use ``run_in_env(env_name, command)`` to execute any shell command inside
  the named conda environment.  This wraps ``conda run -n <env_name>``.

Cross-platform path safety
--------------------------
  All paths accepted via the CLI are immediately resolved with
  ``pathlib.Path.resolve()`` before being passed to module functions.
  This ensures consistent absolute paths regardless of the current working
  directory or platform (Windows / macOS / Linux).
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

# ---------------------------------------------------------------------------
# Path setup — ensure the package root is importable regardless of CWD.
# ---------------------------------------------------------------------------
PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from modules import preprocess as _pre
from modules import format_utils as _fmt
from modules import postprocess as _post
from modules import batch_convert as _bc

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_pipeline")


# ---------------------------------------------------------------------------
# Conda environment helper
# ---------------------------------------------------------------------------

def run_in_env(
    env_name: str,
    command: str,
    capture_output: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """Execute *command* inside a named conda environment.

    Wraps the command with ``conda run -n {env_name} {command}`` and runs it
    in a subprocess.  The current working directory is inherited.

    Parameters
    ----------
    env_name:
        Name of the conda environment (must already exist on the system).
    command:
        Shell command string to execute, e.g. ``"python train.py --config cfg.yaml"``.
    capture_output:
        If ``True``, stdout and stderr are captured and available on the
        returned ``CompletedProcess`` object.  Defaults to ``False`` (output
        streams to the terminal in real-time).
    check:
        If ``True`` (default), raises ``subprocess.CalledProcessError`` on
        non-zero exit codes.

    Returns
    -------
    subprocess.CompletedProcess
        The result object from ``subprocess.run``.

    Raises
    ------
    subprocess.CalledProcessError
        If *check* is ``True`` and the subprocess exits with a non-zero code.
    FileNotFoundError
        If ``conda`` is not found on PATH.
    """
    full_cmd = f"conda run -n {env_name} {command}"
    logger.info("Running in env '%s': %s", env_name, full_cmd)
    return subprocess.run(
        full_cmd,
        shell=True,
        capture_output=capture_output,
        text=True,
        check=check,
    )


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def _handle_batch_ingest(args: argparse.Namespace) -> None:
    """Dispatch batch-ingest subcommand to batch_convert.run_batch_ingestion."""
    _bc.run_batch_ingestion(
        source_root=Path(args.src_root).resolve(),
        dest_root=Path(args.dst_root).resolve(),
        max_workers=args.workers,
        crf=args.crf,
        gop=args.gop,
    )


def _handle_preprocess(args: argparse.Namespace) -> None:
    """Dispatch preprocessing subcommand to the appropriate module function."""

    if args.mode == "standardize":
        out = _pre.standardize_video(
            input_path=args.input,
            output_path=args.output,
            target_res=(args.width, args.height),
        )
        logger.info("Done. Output: %s", out)

    elif args.mode == "concatenate":
        out = _pre.concatenate_videos(
            video_list=args.inputs,
            output_path=args.output,
        )
        logger.info("Done. Output: %s", out)

    elif args.mode == "crop-mirror":
        direct_coords = tuple(map(int, args.direct_coords)) if args.direct_coords else None
        mirror_coords = tuple(map(int, args.mirror_coords)) if args.mirror_coords else None

        out_d, out_m = _pre.crop_mirror(
            input_path=args.input,
            output_direct=args.output_direct,
            output_mirror=args.output_mirror,
            direct_coords=direct_coords,
            mirror_coords=mirror_coords,
            flip_mirror=args.flip_mirror,
        )
        logger.info("Done. Direct: %s  |  Mirror: %s", out_d, out_m)

    else:
        logger.error("Unknown preprocess mode: '%s'", args.mode)
        sys.exit(1)


def _handle_convert(args: argparse.Namespace) -> None:
    """Dispatch format-conversion subcommand to the appropriate module function."""

    if args.mode == "dlc2lp":
        out = _fmt.dlc_to_lp_csv(
            input_csv=args.input,
            output_csv=args.output,
            frame_dir_id=args.frame_dir_id,
            scorer_override=args.scorer_override,
        )
        logger.info("Done. Output: %s", out)

    elif args.mode == "eks2anipose":
        if args.trial_dir:
            # Trial-based: process all CSVs in the directory
            trial_dir = Path(args.trial_dir).resolve()
            outputs = _fmt.process_trial_eks2anipose(
                trial_dir=trial_dir,
                scorer=args.scorer,
            )
            logger.info("Done. %d .h5 file(s) written to %s/pose-2d/", len(outputs), trial_dir)
        else:
            # Legacy single-file mode (--input / --output)
            out = _fmt.eks_to_anipose_h5(
                input_csv=Path(args.input).resolve(),
                output_h5=Path(args.output).resolve(),
                scorer=args.scorer,
            )
            logger.info("Done. Output: %s", out)

    else:
        logger.error("Unknown convert mode: '%s'", args.mode)
        sys.exit(1)


def _handle_visualize(args: argparse.Namespace) -> None:
    """Dispatch visualization subcommand to the appropriate module function."""

    if args.mode == "eks-plot":
        out = _post.plot_eks_smoothing(
            eks_csv_path=args.eks_csv,
            output_plot_path=args.output,
            raw_csv_path=args.raw_csv,
            bodyparts=args.bodyparts,
            coords=args.coords,
            max_cols=args.max_cols,
        )
        logger.info("Done. Plot saved to: %s", out)

    elif args.mode == "overlay":
        if args.trial_dir:
            # Trial-based: process all mp4/csv pairs in the directory
            trial_dir = Path(args.trial_dir).resolve()
            outputs = _post.process_trial_overlays(
                trial_dir=trial_dir,
                threshold=args.likelihood_threshold,
                dot_radius=args.dot_radius,
                show_labels=not args.no_labels,
            )
            logger.info(
                "Done. %d video(s) written to %s/videos-labeled/",
                len(outputs), trial_dir,
            )
        else:
            # Legacy single-file mode (--video / --csv / --output)
            out = _post.overlay_labels(
                video_path=Path(args.video).resolve(),
                csv_path=Path(args.csv).resolve(),
                output_path=Path(args.output).resolve(),
                likelihood_threshold=args.likelihood_threshold,
                dot_radius=args.dot_radius,
                show_labels=not args.no_labels,
            )
            logger.info("Done. Annotated video saved to: %s", out)

    else:
        logger.error("Unknown visualize mode: '%s'", args.mode)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Construct and return the top-level argument parser with all subparsers."""

    parser = argparse.ArgumentParser(
        prog="run_pipeline",
        description=(
            "Master CLI for the multicam 3D animal-behavior tracking pipeline.\n"
            "Bridges DeepLabCut → Lightning Pose → EKS → Anipose.\n\n"
            "Use  run_pipeline.py <subcommand> --help  for subcommand-specific help."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set logging verbosity (default: INFO).",
    )

    subparsers = parser.add_subparsers(dest="subcommand", title="Subcommands", metavar="<subcommand>")
    subparsers.required = True

    # -----------------------------------------------------------------------
    # 0. batch-ingest subcommand
    # -----------------------------------------------------------------------
    bi_parser = subparsers.add_parser(
        "batch-ingest",
        help="Batch-convert raw .avi recordings to archival MKV + working MP4.",
        description=(
            "Two-stage parallel video conversion pipeline.\n\n"
            "Walks source_root / YYYY-MM-DD / Experiment_Name / Trial_Name\n"
            "and converts every .avi through:\n"
            "  Stage 1: AVI (MJPEG)  →  MKV (FFV1 lossless)   ← archival master\n"
            "  Stage 2: MKV (FFV1)   →  MP4 (H.264)            ← working copy\n\n"
            "Date folders must match YYYY-MM-DD; others are skipped with a warning.\n"
            "A crash-safe CSV ledger is written to dest_root/conversion_ledger.csv."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    bi_parser.add_argument(
        "--src-root",
        required=True,
        metavar="PATH",
        help="Root directory containing raw .avi recordings (YYYY-MM-DD / Exp / Trial).",
    )
    bi_parser.add_argument(
        "--dst-root",
        required=True,
        metavar="PATH",
        help="Root directory where converted MKV + MP4 files will be written.",
    )
    bi_parser.add_argument(
        "--workers",
        type=int,
        default=3,
        metavar="N",
        help=(
            "Number of .avi files to convert concurrently via ThreadPoolExecutor.\n"
            "Each slot runs two sequential FFmpeg processes.  Recommended: 2–4.\n"
            "(default: 3)"
        ),
    )
    bi_parser.add_argument(
        "--crf",
        type=int,
        default=15,
        metavar="N",
        help=(
            "H.264 Constant Rate Factor for the working MP4.\n"
            "15 = visually lossless for 8-bit grayscale.  Range: 0–51.\n"
            "(default: 15)"
        ),
    )
    bi_parser.add_argument(
        "--gop",
        type=int,
        default=30,
        metavar="N",
        help=(
            "H.264 keyframe interval (GOP size) in frames.\n"
            "30 enables exact frame-seeking in DeepLabCut.  (default: 30)"
        ),
    )
    bi_parser.set_defaults(func=_handle_batch_ingest)

    # -----------------------------------------------------------------------
    # 1. preprocess subcommand
    # -----------------------------------------------------------------------
    pre_parser = subparsers.add_parser(
        "preprocess",
        help="Standardize, concatenate, or split (crop-mirror) videos.",
        description=(
            "Video preprocessing for the multicam tracking pipeline.\n\n"
            "Modes\n"
            "-----\n"
            "  standardize   Resize and re-encode a single video as H.264 MP4.\n"
            "  concatenate   Merge multiple videos temporally into one MP4.\n"
            "  crop-mirror   Split a combined direct+mirror frame into two streams.\n\n"
            "Crop-mirror coordinates default to the DIRECT_CROP_COORDS /\n"
            "MIRROR_CROP_COORDS globals in modules/preprocess.py — edit those\n"
            "once for your rig and omit --direct-coords / --mirror-coords here."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    pre_parser.add_argument(
        "--mode",
        required=True,
        choices=["standardize", "concatenate", "crop-mirror"],
        help="Processing mode.",
    )
    pre_parser.add_argument(
        "--input", "-i",
        metavar="PATH",
        help="[standardize / crop-mirror] Path to the input video.",
    )
    pre_parser.add_argument(
        "--inputs",
        nargs="+",
        metavar="PATH",
        help="[concatenate] Space-separated list of input video paths (in order).",
    )
    pre_parser.add_argument(
        "--output", "-o",
        metavar="PATH",
        help="[standardize / concatenate] Destination video path.",
    )
    pre_parser.add_argument(
        "--width",
        type=int,
        default=720,
        help="[standardize] Target output width in pixels (default: 720).",
    )
    pre_parser.add_argument(
        "--height",
        type=int,
        default=540,
        help="[standardize] Target output height in pixels (default: 540).",
    )
    pre_parser.add_argument(
        "--output-direct",
        metavar="PATH",
        help="[crop-mirror] Destination path for the direct-view stream.",
    )
    pre_parser.add_argument(
        "--output-mirror",
        metavar="PATH",
        help="[crop-mirror] Destination path for the mirror-view stream.",
    )
    pre_parser.add_argument(
        "--direct-coords",
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help=(
            "[crop-mirror] Pixel bounding box for the direct view: x1 y1 x2 y2.\n"
            "Overrides DIRECT_CROP_COORDS in modules/preprocess.py."
        ),
    )
    pre_parser.add_argument(
        "--mirror-coords",
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help=(
            "[crop-mirror] Pixel bounding box for the mirror view: x1 y1 x2 y2.\n"
            "Overrides MIRROR_CROP_COORDS in modules/preprocess.py."
        ),
    )
    pre_parser.add_argument(
        "--flip-mirror",
        action="store_true",
        default=None,
        help="[crop-mirror] Horizontally flip the mirror stream. Overrides MIRROR_FLIP_HORIZONTAL.",
    )
    pre_parser.add_argument(
        "--no-flip-mirror",
        dest="flip_mirror",
        action="store_false",
        help="[crop-mirror] Disable horizontal flip on the mirror stream.",
    )
    pre_parser.set_defaults(func=_handle_preprocess)

    # -----------------------------------------------------------------------
    # 2. convert subcommand
    # -----------------------------------------------------------------------
    conv_parser = subparsers.add_parser(
        "convert",
        help="Convert pose prediction CSVs between tool-specific formats.",
        description=(
            "Format conversion for the multicam tracking pipeline.\n\n"
            "Modes\n"
            "-----\n"
            "  dlc2lp        Convert DLC output CSV → Lightning Pose CSV.\n"
            "                Requires --input and --output.\n"
            "  eks2anipose   Convert EKS output CSV(s) → Anipose HDF5 (.h5).\n"
            "                Trial mode: --trial-dir processes all CSVs in a\n"
            "                            Trial directory, writes .h5 to pose-2d/.\n"
            "                File mode:  --input / --output for a single CSV.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    conv_parser.add_argument(
        "--mode",
        required=True,
        choices=["dlc2lp", "eks2anipose"],
        help="Conversion mode.",
    )
    # Trial-dir (new, preferred for eks2anipose)
    conv_parser.add_argument(
        "--trial-dir",
        metavar="PATH",
        default=None,
        help=(
            "[eks2anipose] Path to a Trial directory "
            "(YYYY-MM-DD/Experiment/Trial_Name).  "
            "All .csv files are aligned and converted; outputs go to pose-2d/."
        ),
    )
    # Legacy single-file arguments
    conv_parser.add_argument(
        "--input", "-i",
        metavar="PATH",
        help="[dlc2lp / eks2anipose single-file] Path to the input CSV file.",
    )
    conv_parser.add_argument(
        "--output", "-o",
        metavar="PATH",
        help="[dlc2lp / eks2anipose single-file] Destination path for the converted file.",
    )
    conv_parser.add_argument(
        "--frame-dir-id",
        metavar="STR",
        default="videos_frames/session",
        help=(
            "[dlc2lp] Sub-directory ID used to build Lightning Pose image_id paths.\n"
            "Example: 'videos_frames/session01_cam0'  (default: 'videos_frames/session')"
        ),
    )
    conv_parser.add_argument(
        "--scorer-override",
        metavar="STR",
        default=None,
        help="[dlc2lp] Override the DLC scorer name in the output header.",
    )
    conv_parser.add_argument(
        "--scorer",
        metavar="STR",
        default="EKS",
        help="[eks2anipose] Scorer label for the MultiIndex top level (default: 'EKS').",
    )
    conv_parser.set_defaults(func=_handle_convert)

    # -----------------------------------------------------------------------
    # 3. visualize subcommand
    # -----------------------------------------------------------------------
    vis_parser = subparsers.add_parser(
        "visualize",
        help="Generate diagnostic plots and annotated overlay videos.",
        description=(
            "Visualization tools for the multicam tracking pipeline.\n\n"
            "Modes\n"
            "-----\n"
            "  eks-plot   Plot raw vs. EKS-smoothed trajectories per body part.\n"
            "  overlay    Render body-part dots onto a video with likelihood masking.\n"
            "             Trial mode: --trial-dir processes all .mp4/.csv pairs;\n"
            "                         writes labeled videos to videos-labeled/.\n"
            "             File mode:  --video / --csv / --output for a single pair.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    vis_parser.add_argument(
        "--mode",
        required=True,
        choices=["eks-plot", "overlay"],
        help="Visualization mode.",
    )
    # Trial-dir (new, preferred for overlay)
    vis_parser.add_argument(
        "--trial-dir",
        metavar="PATH",
        default=None,
        help=(
            "[overlay] Path to a Trial directory "
            "(YYYY-MM-DD/Experiment/Trial_Name).  "
            "All .mp4 + matching .csv pairs are processed; "
            "outputs go to videos-labeled/."
        ),
    )
    # EKS-plot arguments
    vis_parser.add_argument(
        "--eks-csv",
        metavar="PATH",
        help="[eks-plot] Path to the EKS output CSV.",
    )
    vis_parser.add_argument(
        "--raw-csv",
        metavar="PATH",
        default=None,
        help="[eks-plot] Optional path to the raw (unsmoothed) predictions CSV.",
    )
    # Shared / legacy overlay arguments
    vis_parser.add_argument(
        "--output", "-o",
        metavar="PATH",
        help="[eks-plot / overlay single-file] Destination path for the output.",
    )
    vis_parser.add_argument(
        "--bodyparts",
        nargs="+",
        metavar="NAME",
        default=None,
        help="[eks-plot] Subset of body-part names to include in the plot.",
    )
    vis_parser.add_argument(
        "--coords",
        nargs="+",
        metavar="NAME",
        default=None,
        help="[eks-plot] Subset of coordinate labels to include (e.g. x y).",
    )
    vis_parser.add_argument(
        "--max-cols",
        type=int,
        default=3,
        help="[eks-plot] Maximum subplot columns per row (default: 3).",
    )
    vis_parser.add_argument(
        "--video",
        metavar="PATH",
        help="[overlay single-file] Path to the source video.",
    )
    vis_parser.add_argument(
        "--csv",
        metavar="PATH",
        help="[overlay single-file] Path to the flat-column coordinates CSV.",
    )
    vis_parser.add_argument(
        "--likelihood-threshold",
        type=float,
        default=0.6,
        help="[overlay] Minimum likelihood to draw a solid dot (default: 0.6).",
    )
    vis_parser.add_argument(
        "--dot-radius",
        type=int,
        default=5,
        help="[overlay] Radius in pixels of rendered dots (default: 5).",
    )
    vis_parser.add_argument(
        "--no-labels",
        action="store_true",
        help="[overlay] Suppress body-part name labels next to dots.",
    )
    vis_parser.set_defaults(func=_handle_visualize)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    """Parse arguments and dispatch to the appropriate handler."""
    parser = build_parser()
    args = parser.parse_args(argv)

    # Adjust global log level.
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    try:
        args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)


if __name__ == "__main__":
    main()
