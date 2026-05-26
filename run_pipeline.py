#!/usr/bin/env python3
"""
run_pipeline.py
===============
Master CLI for the multicam 3D animal-behavior tracking pipeline.

Usage
-----
  python run_pipeline.py <subcommand> --help
  python run_pipeline.py batch-ingest  --src-root /raw/data  --analysis-root /processed
  python run_pipeline.py preflight     --input /processed/2024-01-15/Exp/Trial --config config.yml
  python run_pipeline.py build-dlc     --input /processed/analysis --config config.yml --ref-camera SideCam
  python run_pipeline.py build-lp      --input /processed/analysis/2024-01-15/Exp --output /lp_project --config config.yml
  python run_pipeline.py convert       --mode dlc2lp --input file.csv --output out.csv
  python run_pipeline.py visualize     --mode overlay --input /trial/dir --output /labeled

Path safety
-----------
  Every --input and --output path is immediately resolved with
  pathlib.Path.resolve() so the script works from any working directory
  on any OS (Windows / macOS / Linux).

Subcommands
-----------
  batch-ingest   Convert raw AVIs -> converted/ (H.264 MP4)
  preflight      Verify camera synchronisation (system_time TSV drift ≤ 2 ms)
  build-dlc      Auto-scaffold DLC projects for secondary cameras
  build-lp       Scaffold a Lightning Pose project directory
  preprocess     Standardize / concatenate / crop-mirror videos
  convert        Convert pose CSVs between DLC / LP / EKS / Anipose formats
  visualize      EKS diagnostic plots and annotated overlay videos
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

try:
    import yaml as _yaml
except ImportError:
    _yaml = None  # type: ignore[assignment]

# ─────────────────────────────────────────────────────────────────────────────
# Ensure the repo root is on sys.path so `pipeline` is importable regardless
# of the working directory from which the script is invoked.
# ─────────────────────────────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline import batch_convert as _bc
from pipeline import preflight    as _pf
from pipeline import dlc_builder  as _dlc
from pipeline import lp_builder   as _lp
from pipeline import preprocess   as _pre
from pipeline import format_utils as _fmt
from pipeline import postprocess  as _post

# ─────────────────────────────────────────────────────────────────────────────
# Logging — configured once here; individual modules use getLogger(__name__)
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_pipeline")


# ─────────────────────────────────────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_config(config_path: Optional[str] = None) -> dict:
    """
    Load and return the YAML config.  Falls back to config.yml next to this
    script when *config_path* is not given.  Returns an empty dict on any
    error so callers can always use .get() safely.
    """
    if _yaml is None:
        logger.warning("PyYAML not installed; using built-in defaults for all conversion params.")
        return {}
    path = Path(config_path).resolve() if config_path else _REPO_ROOT / "config.yml"
    if not path.exists():
        logger.warning("Config not found at %s; using built-in defaults.", path)
        return {}
    with path.open(encoding="utf-8") as fh:
        return _yaml.safe_load(fh) or {}


# ─────────────────────────────────────────────────────────────────────────────
# Conda environment helper
# ─────────────────────────────────────────────────────────────────────────────

def run_in_env(
    env_name: str,
    command: str,
    capture_output: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """Run *command* inside a named conda environment via ``conda run``."""
    full_cmd = f"conda run -n {env_name} {command}"
    logger.info("Running in env '%s': %s", env_name, full_cmd)
    return subprocess.run(
        full_cmd,
        shell=True,
        capture_output=capture_output,
        text=True,
        check=check,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Subcommand handlers  (one function per subcommand)
# ─────────────────────────────────────────────────────────────────────────────

def _handle_batch_ingest(args: argparse.Namespace) -> None:
    """
    batch-ingest: raw AVIs -> <analysis-root>/ (H.264 MP4)

    All encoding parameters are read from config.yml first; individual CLI
    flags override the config value when explicitly supplied.
    """
    src           = Path(args.src_root).resolve()
    analysis_root = Path(args.analysis_root).resolve()

    conv = _load_config(args.config).get("conversion", {})

    def _pick(cli_val, key: str, default):
        """CLI value wins if given (not None), else config, else hard default."""
        return cli_val if cli_val is not None else conv.get(key, default)

    _bc.run_batch_ingestion(
        source_root   = src,
        analysis_root = analysis_root,
        max_workers   = _pick(args.workers, "workers", 3),
        crf           = _pick(args.crf,     "archive_crf", 15),
        gop           = _pick(args.gop,     "archive_gop", 1),
        preset        = _pick(getattr(args, "preset", None), "preset", "slow"),
    )


def _handle_preflight(args: argparse.Namespace) -> None:
    """preflight: verify camera sync for a single Trial directory."""
    try:
        _pf.verify_trial_sync(
            trial_dir   = Path(args.input).resolve(),
            config_path = Path(args.config).resolve(),
        )
    except _pf.SyncError as exc:
        logger.error("%s", exc)
        sys.exit(1)


def _handle_build_dlc(args: argparse.Namespace) -> None:
    """build-dlc: scaffold DLC projects for secondary cameras."""
    _dlc.auto_build_dlc(
        analysis_root = Path(args.input).resolve(),
        config_path   = Path(args.config).resolve(),
        ref_camera    = args.ref_camera,
    )


def _handle_build_lp(args: argparse.Namespace) -> None:
    """build-lp: scaffold Lightning Pose project from MP4s and pose-2d/ CSVs."""
    _lp.auto_build_lp(
        experiment_dir = Path(args.input).resolve(),
        config_path    = Path(args.config).resolve(),
        output_lp_dir  = Path(args.output).resolve(),
    )


def _handle_preprocess(args: argparse.Namespace) -> None:
    """preprocess: standardize / concatenate / crop-mirror videos."""
    if args.mode == "standardize":
        out = _pre.standardize_video(
            input_path  = Path(args.input).resolve(),
            output_path = Path(args.output).resolve(),
            target_res  = (args.width, args.height),
        )
        logger.info("Done. Output: %s", out)

    elif args.mode == "concatenate":
        out = _pre.concatenate_videos(
            video_list  = [Path(p).resolve() for p in args.inputs],
            output_path = Path(args.output).resolve(),
        )
        logger.info("Done. Output: %s", out)

    elif args.mode == "crop-mirror":
        direct_coords = tuple(map(int, args.direct_coords)) if args.direct_coords else None
        mirror_coords = tuple(map(int, args.mirror_coords)) if args.mirror_coords else None
        out_d, out_m = _pre.crop_mirror(
            input_path    = Path(args.input).resolve(),
            output_direct = Path(args.output_direct).resolve(),
            output_mirror = Path(args.output_mirror).resolve(),
            direct_coords = direct_coords,
            mirror_coords = mirror_coords,
            flip_mirror   = args.flip_mirror,
        )
        logger.info("Done. Direct: %s  |  Mirror: %s", out_d, out_m)

    else:
        logger.error("Unknown preprocess mode: '%s'", args.mode)
        sys.exit(1)


def _handle_convert(args: argparse.Namespace) -> None:
    """convert: DLC→LP CSV or EKS→Anipose H5."""
    if args.mode == "dlc2lp":
        out = _fmt.dlc_to_lp_csv(
            input_csv       = Path(args.input).resolve(),
            output_csv      = Path(args.output).resolve(),
            frame_dir_id    = getattr(args, "frame_dir_id", None),
            scorer_override = args.scorer_override,
        )
        logger.info("Done. Output: %s", out)

    elif args.mode == "eks2anipose":
        if args.input and Path(args.input).resolve().is_dir():
            # Trial-dir mode: --input is a Trial directory
            trial_dir = Path(args.input).resolve()
            outputs = _fmt.process_trial_eks2anipose(
                trial_dir = trial_dir,
                scorer    = args.scorer,
            )
            logger.info(
                "Done. %d .h5 file(s) written to %s/pose-2d/",
                len(outputs), trial_dir,
            )
        else:
            out = _fmt.eks_to_anipose_h5(
                input_csv = Path(args.input).resolve(),
                output_h5 = Path(args.output).resolve(),
                scorer    = args.scorer,
            )
            logger.info("Done. Output: %s", out)

    else:
        logger.error("Unknown convert mode: '%s'", args.mode)
        sys.exit(1)


def _handle_build_lp_from_dlc(args: argparse.Namespace) -> None:
    """build-lp-from-dlc: scaffold one LP project directly from a DLC project."""
    _lp.build_lp_from_dlc(
        dlc_config    = Path(args.dlc_config).resolve(),
        output_lp_dir = Path(args.output).resolve(),
        video_dir     = Path(args.video_dir).resolve() if args.video_dir else None,
        image_resize  = (args.height, args.width),
        max_epochs    = args.max_epochs,
        train_prob    = args.train_prob,
        backbone      = args.backbone,
        model_name    = args.model_name,
    )


def _handle_visualize(args: argparse.Namespace) -> None:
    """visualize: EKS plots or label overlay videos."""
    if args.mode == "eks-plot":
        out = _post.plot_eks_smoothing(
            eks_csv_path     = Path(args.input).resolve(),
            output_plot_path = Path(args.output).resolve(),
            raw_csv_path     = Path(args.raw_csv).resolve() if args.raw_csv else None,
            bodyparts        = args.bodyparts,
            coords           = args.coords,
            max_cols         = args.max_cols,
        )
        logger.info("Done. Plot saved to: %s", out)

    elif args.mode == "overlay":
        inp = Path(args.input).resolve()
        if inp.is_dir():
            # Trial-dir mode
            outputs = _post.process_trial_overlays(
                trial_dir  = inp,
                threshold  = args.likelihood_threshold,
                dot_radius = args.dot_radius,
                show_labels = not args.no_labels,
            )
            logger.info(
                "Done. %d video(s) written to %s/videos-labeled/",
                len(outputs), inp,
            )
        else:
            # Single-file mode: --input is a video, --output is destination
            out = _post.overlay_labels(
                video_path          = inp,
                csv_path            = Path(args.csv).resolve(),
                output_path         = Path(args.output).resolve(),
                likelihood_threshold = args.likelihood_threshold,
                dot_radius          = args.dot_radius,
                show_labels         = not args.no_labels,
            )
            logger.info("Done. Annotated video saved to: %s", out)

    elif args.mode == "qc-plot":
        analysis_root = Path(args.analysis_root).resolve() if args.analysis_root else None
        if analysis_root is None:
            logger.error("--analysis-root is required for 'qc-plot' mode.")
            sys.exit(1)
        ledger  = analysis_root / "conversion_ledger.csv"
        out_png = analysis_root / "quality_analysis_plot.png"
        out = _post.plot_conversion_analysis(
            ledger_path = ledger,
            output_png  = out_png,
        )
        logger.info("Done. QC plot saved to: %s", out)

    else:
        logger.error("Unknown visualize mode: '%s'", args.mode)
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_pipeline",
        description=(
            "Multicam 3D animal-behavior tracking pipeline.\n"
            "All paths are CLI-injected and resolved at runtime.\n\n"
            "Recommended execution order:\n"
            "  1. batch-ingest  →  2. preflight  →  3. build-dlc\n"
            "  4. convert       →  5. build-lp   →  6. visualize"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )

    sub = parser.add_subparsers(dest="subcommand", title="Subcommands", metavar="<subcommand>")
    sub.required = True

    # ── 1. batch-ingest ───────────────────────────────────────────────────────
    p = sub.add_parser(
        "batch-ingest",
        help="Convert raw AVIs -> analysis-root/ (H.264 MP4).",
        description=(
            "Walks  --src-root / YYYY-MM-DD / Experiment / Trial / *.avi\n"
            "and converts every .avi directly to H.264 MP4 (CRF 10, GOP 1).\n\n"
            "All encoding defaults are read from config.yml.  CLI flags override\n"
            "the config value when explicitly supplied.\n\n"
            "Auxiliary .txt / .mat files are mirrored into the converted tree.\n"
            "A crash-safe ledger is written to <analysis-root>/conversion_ledger.csv.\n"
            "Date folders not matching YYYY-MM-DD are skipped with a warning."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--src-root",      required=True,  dest="src_root",      metavar="PATH",
                   help="Root directory of raw .avi recordings (YYYY-MM-DD/Exp/Trial).")
    p.add_argument("--analysis-root", required=True,  dest="analysis_root", metavar="PATH",
                   help="Output root for all converted MP4s and the conversion ledger.")
    p.add_argument("--config", default=None, metavar="PATH",
                   help="Path to config.yml (default: config.yml next to this script).")
    p.add_argument("--workers", type=int,  default=None, metavar="N",
                   help="Concurrent FFmpeg workers (default: config.yml -> 3).")
    p.add_argument("--crf",     type=int,  default=15,   metavar="N",
                   help="H.264 CRF (default: 15).")
    p.add_argument("--gop",     type=int,  default=None, metavar="N",
                   help="H.264 GOP (default: config.yml -> 1, all-keyframe).")
    p.add_argument("--preset",  type=str,  default="slow",
                   choices=["ultrafast", "fast", "medium", "slow", "veryslow"],
                   help="H.264 encoder preset (default: slow).")
    p.set_defaults(func=_handle_batch_ingest)

    # ── 2. preflight ──────────────────────────────────────────────────────────
    p = sub.add_parser(
        "preflight",
        help="Verify camera synchronisation for a Trial directory.",
        description=(
            "Reads {CameraName}-relative times.txt files from --input,\n"
            "parses frame_index / relative_time / system_time columns, and asserts:\n"
            "  1. All cameras recorded the same number of frames.\n"
            "  2. Temporal drift between cameras ≤ 2 ms at every frame.\n\n"
            "Exits 0 on success, 1 on failure."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input",  required=True, metavar="PATH",
                   help="Trial-level directory containing the camera TSV files.")
    p.add_argument("--config", required=True, metavar="PATH",
                   help="Path to config.yml (cameras list + reference_camera).")
    p.set_defaults(func=_handle_preflight)

    # ── 3. build-dlc ──────────────────────────────────────────────────────────
    p = sub.add_parser(
        "build-dlc",
        help="Auto-scaffold DLC projects for secondary cameras.",
        description=(
            "Locates the existing DLC project for --ref-camera inside --input\n"
            "(analysis root), then for each secondary camera:\n"
            "  1. deeplabcut.create_new_project(copy_videos=False)\n"
            "  2. extract_synchronized_frames() to enforce frame alignment.\n\n"
            "Run inside the 'dlc' conda environment."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input",      required=True, metavar="PATH",
                   help="Analysis root (output/analysis/ from batch-ingest).")
    p.add_argument("--config",     required=True, metavar="PATH",
                   help="Path to config.yml.")
    p.add_argument("--ref-camera", required=True, metavar="NAME",
                   help="Reference camera name (e.g. SideCam). DLC project must already exist.")
    p.set_defaults(func=_handle_build_dlc)

    # ── 4. build-lp ───────────────────────────────────────────────────────────
    p = sub.add_parser(
        "build-lp",
        help="Scaffold a Lightning Pose project from MP4s and pose-2d/ CSVs.",
        description=(
            "Collects MP4s and LP CSVs (from pose-2d/ subdirs) under --input,\n"
            "scaffolds  <output>/video/  and  <output>/labeled_data/,\n"
            "copies all files, and generates <output>/config.yaml.\n\n"
            "Run AFTER: batch-ingest → build-dlc → convert"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input",  required=True, metavar="PATH",
                   help="Experiment directory to harvest MP4s and pose-2d/ CSVs from.")
    p.add_argument("--output", required=True, metavar="PATH",
                   help="Output root for the Lightning Pose project scaffold.")
    p.add_argument("--config", required=True, metavar="PATH",
                   help="Path to config.yml.")
    p.set_defaults(func=_handle_build_lp)

    # ── 5. preprocess ─────────────────────────────────────────────────────────
    p = sub.add_parser(
        "preprocess",
        help="Standardize, concatenate, or crop-mirror videos.",
        description=(
            "Modes\n"
            "  standardize  Resize + re-encode as H.264 MP4.\n"
            "  concatenate  Merge multiple videos into one MP4.\n"
            "  crop-mirror  Split a combined direct+mirror frame into two streams."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mode", required=True,
                   choices=["standardize", "concatenate", "crop-mirror"],
                   help="Processing mode.")
    p.add_argument("--input", "-i", metavar="PATH",
                   help="[standardize / crop-mirror] Input video path.")
    p.add_argument("--inputs", nargs="+", metavar="PATH",
                   help="[concatenate] Ordered list of input video paths.")
    p.add_argument("--output", "-o", metavar="PATH",
                   help="[standardize / concatenate] Destination video path.")
    p.add_argument("--width",  type=int, default=720,
                   help="[standardize] Output width in pixels (default: 720).")
    p.add_argument("--height", type=int, default=540,
                   help="[standardize] Output height in pixels (default: 540).")
    p.add_argument("--output-direct", metavar="PATH",
                   help="[crop-mirror] Destination for the direct-view stream.")
    p.add_argument("--output-mirror", metavar="PATH",
                   help="[crop-mirror] Destination for the mirror-view stream.")
    p.add_argument("--direct-coords", nargs=4, metavar=("X1","Y1","X2","Y2"),
                   help="[crop-mirror] Direct-view bounding box: x1 y1 x2 y2.")
    p.add_argument("--mirror-coords", nargs=4, metavar=("X1","Y1","X2","Y2"),
                   help="[crop-mirror] Mirror-view bounding box: x1 y1 x2 y2.")
    p.add_argument("--flip-mirror", action="store_true", default=None,
                   help="[crop-mirror] Horizontally flip the mirror stream.")
    p.add_argument("--no-flip-mirror", dest="flip_mirror", action="store_false",
                   help="[crop-mirror] Disable horizontal flip on the mirror stream.")
    p.set_defaults(func=_handle_preprocess)

    # ── 6. convert ────────────────────────────────────────────────────────────
    p = sub.add_parser(
        "convert",
        help="Convert pose CSVs between DLC / LP / EKS / Anipose formats.",
        description=(
            "Modes\n"
            "  dlc2lp       DLC output CSV → Lightning Pose CSV.\n"
            "  eks2anipose  EKS CSV(s) → Anipose HDF5.\n"
            "               Pass a Trial directory as --input to process all CSVs\n"
            "               in batch (outputs go to pose-2d/ inside that directory)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mode", required=True, choices=["dlc2lp", "eks2anipose"],
                   help="Conversion mode.")
    p.add_argument("--input", "-i", metavar="PATH",
                   help="Input CSV file, or Trial directory (for eks2anipose batch mode).")
    p.add_argument("--output", "-o", metavar="PATH",
                   help="Output file path (single-file modes).")
    p.add_argument("--frame-dir-id", metavar="STR",
                   default=None,
                   help="[dlc2lp] Deprecated — has no effect (image paths come from the DLC CSV index).")
    p.add_argument("--scorer-override", metavar="STR", default=None,
                   help="[dlc2lp] Override DLC scorer name in output header.")
    p.add_argument("--scorer", metavar="STR", default="EKS",
                   help="[eks2anipose] Scorer label for MultiIndex top level (default: EKS).")
    p.set_defaults(func=_handle_convert)

    # ── 7. visualize ──────────────────────────────────────────────────────────
    p = sub.add_parser(
        "visualize",
        help="EKS diagnostic plots and annotated overlay videos.",
        description=(
            "Modes\n"
            "  eks-plot  Plot raw vs. EKS-smoothed trajectories per body part.\n"
            "            --input is the EKS CSV; --output is the figure file.\n"
            "  overlay   Render body-part dots onto a video.\n"
            "            --input can be a Trial directory (batch) or a video file\n"
            "            (single-file mode requires --csv and --output)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mode", required=True, choices=["eks-plot", "overlay", "qc-plot"],
                   help="Visualization mode.")
    p.add_argument("--input", "-i", metavar="PATH",
                   help="EKS CSV (eks-plot) or video / Trial directory (overlay).")
    p.add_argument("--output", "-o", metavar="PATH",
                   help="Output figure (eks-plot) or annotated video (overlay single-file).")
    p.add_argument("--raw-csv", metavar="PATH", default=None,
                   help="[eks-plot] Optional raw (unsmoothed) predictions CSV.")
    p.add_argument("--csv", metavar="PATH",
                   help="[overlay single-file] Coordinates CSV matching the input video.")
    p.add_argument("--bodyparts", nargs="+", metavar="NAME", default=None,
                   help="[eks-plot] Body parts to include (default: all).")
    p.add_argument("--coords", nargs="+", metavar="NAME", default=None,
                   help="[eks-plot] Coordinate labels to include (default: all).")
    p.add_argument("--max-cols", type=int, default=3,
                   help="[eks-plot] Subplot columns per row (default: 3).")
    p.add_argument("--likelihood-threshold", type=float, default=0.6,
                   help="[overlay] Minimum likelihood for a solid dot (default: 0.6).")
    p.add_argument("--dot-radius", type=int, default=5,
                   help="[overlay] Dot radius in pixels (default: 5).")
    p.add_argument("--no-labels", action="store_true",
                   help="[overlay] Suppress body-part name labels.")
    p.add_argument("--analysis-root", metavar="PATH", default=None,
                   help="[qc-plot] Root directory containing conversion_ledger.csv. "
                        "The plot is saved as quality_analysis_plot.png in the same directory.")
    p.set_defaults(func=_handle_visualize)

    # ── 8. build-lp-from-dlc ─────────────────────────────────────────────────
    p = sub.add_parser(
        "build-lp-from-dlc",
        help="Scaffold a Lightning Pose project directly from a labeled DLC project.",
        description=(
            "Reads a DLC config.yaml, copies labeled frames, converts the DLC\n"
            "CollectedData CSV to LP format (x+y only, no likelihood), and\n"
            "generates a ready-to-train LP Hydra config.yaml.\n\n"
            "Example:\n"
            "  python run_pipeline.py build-lp-from-dlc \\\n"
            "    --dlc-config projects/SideCam_DLC-anzalks-DATE/config.yaml \\\n"
            "    --output     projects/LP_SideCam \\\n"
            "    --video-dir  \"conversion comparison/cfr_15_4exp_converted/2026-05-08/experiment_1/09-35-24\"\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dlc-config", required=True, metavar="PATH",
                   help="Path to the DLC project config.yaml.")
    p.add_argument("--output", "-o", required=True, metavar="PATH",
                   help="LP project root directory to create.")
    p.add_argument("--video-dir", metavar="PATH", default=None,
                   help="Directory containing MP4 videos for unlabeled-frame training.")
    p.add_argument("--height", type=int, default=256,
                   help="Resize height for LP training (default: 256).")
    p.add_argument("--width",  type=int, default=256,
                   help="Resize width for LP training (default: 256).")
    p.add_argument("--max-epochs", type=int, default=300,
                   help="LP training max epochs (default: 300; use 50 for smoke test).")
    p.add_argument("--train-prob", type=float, default=0.8,
                   help="Fraction of labeled frames for training (default: 0.8).")
    p.add_argument("--backbone", default="resnet50_animal_ap10k",
                   help="LP backbone (default: resnet50_animal_ap10k).")
    p.add_argument("--model-name", default="test",
                   help="LP model name used as output sub-dir (default: test).")
    p.set_defaults(func=_handle_build_lp_from_dlc)

    return parser


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: Optional[List[str]] = None) -> None:
    """Parse arguments and dispatch to the appropriate handler."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    try:
        args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)


if __name__ == "__main__":
    main()
