#!/usr/bin/env python3
"""End-to-end smoke test for the multicam tracking pipeline.

Usage
-----
Each step is run separately (in the correct conda environment):

  Step 1  - create DLC project for SideCam and extract frames:
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step setup

  Step 2  - label SideCam frames in the DLC GUI (interactive):
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step label-side

  Step 3  - build secondary-camera DLC projects (FaceCam, FrontCam):
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step build-secondary

  Step 4a - label FaceCam frames in the DLC GUI (interactive):
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step label-face

  Step 4b - label FrontCam frames in the DLC GUI (interactive):
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step label-front

  Step 5  - build LP projects from all three labeled DLC projects:
    conda activate DEEPLABCUT   # or any env with pyyaml + numpy
    python scripts/run_e2e_test.py --step build-lp

  Step 6  - train LP models:
    conda activate lp
    python scripts/run_e2e_test.py --step train

  Step 7  - run LP inference on test video:
    conda activate lp
    python scripts/run_e2e_test.py --step predict

  Step 8  - render LP marker overlays onto each video:
    conda activate lp
    python scripts/run_e2e_test.py --step overlay

  Step 9  - run EKS temporal smoothing on LP prediction CSVs:
    conda activate eks
    python scripts/run_e2e_test.py --step eks

  Step 10 - render EKS-smoothed marker overlays onto each video:
    conda activate lp
    python scripts/run_e2e_test.py --step eks-overlay

  Step 11 - produce EKS diagnostic tracking plots (raw vs smoothed):
    conda activate lp
    python scripts/run_e2e_test.py --step eks-plot

  Step 12 - convert EKS CSVs to Anipose-compatible HDF5 files:
    conda activate lp
    python scripts/run_e2e_test.py --step eks2anipose

  Step 13 - run Anipose camera calibration on calibration AVIs:
    conda activate anipose
    python scripts/run_e2e_test.py --step calibrate

  Step 14 - run Anipose 3D triangulation:
    conda activate anipose
    python scripts/run_e2e_test.py --step triangulate

  Run all non-interactive steps in sequence:
    python scripts/run_e2e_test.py --step all

Configuration
-------------
Edit the CONSTANTS block below to match your data paths if they differ.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# ---------------------------------------------------------------------------
# Load constants from config.yml  (falls back to safe defaults)
# ---------------------------------------------------------------------------

def _load_e2e_config() -> dict:
    try:
        import yaml
        cfg_path = REPO_ROOT / "config.yml"
        with cfg_path.open(encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception:
        return {}


_CFG = _load_e2e_config()
_PATHS = _CFG.get("paths", {})
_ANN   = _CFG.get("annotation", {})
_LP    = _CFG.get("lightning_pose", {})

# Resolve analysis root → labeling trial dir
_analysis_root = None
if _PATHS.get("analysis_roots") and _PATHS.get("active_analysis_root"):
    _roots = _PATHS.get("analysis_roots", {})
    _active = _PATHS.get("active_analysis_root")
    if _active in _roots:
        _analysis_root = Path(_roots[_active]).resolve()

if _analysis_root is None:
    _analysis_root = Path(
        _PATHS.get("analysis_root", str(REPO_ROOT / "cfr_15_4exp_converted"))
    ).resolve()
_date  = _ANN.get("labeling_date",       "2026-05-08")
_exp   = _ANN.get("labeling_experiment", "experiment_1")
_trial = _ANN.get("labeling_trial",      "09-35-24")

TRIAL_DIR      = _analysis_root / _date / _exp / _trial
REF_CAMERA     = _CFG.get("reference_camera", "SideCam")
CAMERAS        = _CFG.get("cameras", ["SideCam", "FaceCam", "FrontCam"])
DLC_SCORER     = _ANN.get("scorer", "scorer")
DLC_PROJECT_DIR = Path(_PATHS.get("projects_root", str(REPO_ROOT / "projects"))).resolve()
BODYPARTS      = _ANN.get("bodyparts", ["left_paw", "right_paw", "head_bar"])
LP_MAX_EPOCHS  = _LP.get("max_epochs", 50)
LP_BACKBONE    = _LP.get("backbone", "resnet50_animal_ap10k")
CALIBRATION_DIR = Path(_PATHS.get("calibration_root",
                        str(REPO_ROOT / "Calibration" / "calibration"))).resolve()
OVERLAY_THRESHOLD = 0.6

# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("e2e_test")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: list, **kwargs) -> int:
    logger.info("Running: %s", " ".join(str(c) for c in cmd))
    result = subprocess.run(cmd, **kwargs)
    return result.returncode


def _find_dlc_config(project_prefix: str) -> "Path | None":
    for p in sorted(DLC_PROJECT_DIR.glob(f"{project_prefix}*/config.yaml")):
        return p
    return None


def _lp_dir(cam: str) -> Path:
    return DLC_PROJECT_DIR / f"LP_{cam}"


def _banner(title: str, next_cmd: str = "") -> None:
    lines = ["", "=" * 72, f"  DONE: {title}"]
    if next_cmd:
        lines += ["", "  Next:", f"    {next_cmd}"]
    lines.append("=" * 72)
    logger.info("\n".join(lines))


# ---------------------------------------------------------------------------
# Steps 1-7  (original steps, unchanged logic)
# ---------------------------------------------------------------------------

def step_setup() -> None:
    """Create the SideCam DLC project and extract frames. Run in DEEPLABCUT env."""
    try:
        import deeplabcut
    except ImportError:
        logger.error("Run in DEEPLABCUT env: conda activate DEEPLABCUT")
        sys.exit(1)

    video_path = TRIAL_DIR / f"{REF_CAMERA}.mp4"
    if not video_path.exists():
        logger.error("Reference video not found: %s", video_path)
        sys.exit(1)

    existing = _find_dlc_config(REF_CAMERA)
    if existing:
        logger.info("SideCam DLC project already exists: %s", existing)
    else:
        import yaml
        config_path = deeplabcut.create_new_project(
            project=f"{REF_CAMERA}_DLC",
            experimenter=DLC_SCORER,
            videos=[str(video_path)],
            working_directory=str(DLC_PROJECT_DIR),
            copy_videos=False,
        )
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        cfg["bodyparts"] = BODYPARTS
        cfg["skeleton"] = [[BODYPARTS[0], BODYPARTS[1]]]
        cfg["numframes2pick"] = 10
        cfg["dotsize"] = 8
        cfg["Task"] = f"{REF_CAMERA}_DLC"
        with open(config_path, "w", encoding="utf-8") as fh:
            yaml.dump(cfg, fh, default_flow_style=False, sort_keys=False)
        logger.info("Created and patched DLC project: %s", config_path)

    config_path = _find_dlc_config(REF_CAMERA)
    deeplabcut.extract_frames(str(config_path), mode="automatic", algo="uniform", userfeedback=False)
    _banner("Step 1 complete - frames extracted", "python scripts/run_e2e_test.py --step label-side")


def step_label_side() -> None:
    """Open the DLC napari labeling GUI for SideCam. Run in DEEPLABCUT env."""
    try:
        import deeplabcut
    except ImportError:
        logger.error("Run in DEEPLABCUT env.")
        sys.exit(1)
    config_path = _find_dlc_config(REF_CAMERA)
    if config_path is None:
        logger.error("SideCam DLC project not found. Run --step setup first.")
        sys.exit(1)
    logger.info("Opening labeling GUI for %s. Save and CLOSE when done.", REF_CAMERA)
    deeplabcut.label_frames(str(config_path))
    import napari
    napari.run()
    _banner("SideCam labeled", "python scripts/run_e2e_test.py --step build-secondary")
    import os as _os; _os._exit(0)


def step_build_secondary() -> None:
    """Build DLC projects for FaceCam and FrontCam. Run in DEEPLABCUT env."""
    side_config = _find_dlc_config(REF_CAMERA)
    if side_config is None:
        logger.error("SideCam DLC project not found. Run --step setup first.")
        sys.exit(1)
    csvs = list((side_config.parent / "labeled-data").rglob("CollectedData_*.csv"))
    if not csvs:
        logger.error("No labeled data for SideCam. Run --step label-side first.")
        sys.exit(1)
    code = _run([
        sys.executable, str(REPO_ROOT / "run_pipeline.py"),
        "build-dlc",
        "--input", str(REPO_ROOT / "projects"),
        "--config", str(REPO_ROOT / "config.yml"),
        "--ref-camera", REF_CAMERA,
    ])
    if code != 0:
        sys.exit(code)
    _banner("Secondary DLC projects created", "python scripts/run_e2e_test.py --step label-face")


def _label_one_cam(cam: str) -> None:
    try:
        import deeplabcut
    except ImportError:
        logger.error("Run in DEEPLABCUT env.")
        sys.exit(1)
    cfg = _find_dlc_config(cam)
    if cfg is None:
        logger.error("DLC project for %s not found. Run --step build-secondary first.", cam)
        sys.exit(1)
    logger.info("Opening labeling GUI for %s. Save and close when done.", cam)
    deeplabcut.label_frames(str(cfg))
    import napari
    napari.run()


def step_label_face() -> None:
    """Open the DLC labeling GUI for FaceCam. Run in DEEPLABCUT env."""
    _label_one_cam("FaceCam")
    _banner("FaceCam labeled", "python scripts/run_e2e_test.py --step label-front")
    import os as _os; _os._exit(0)


def step_label_front() -> None:
    """Open the DLC labeling GUI for FrontCam. Run in DEEPLABCUT env."""
    _label_one_cam("FrontCam")
    _banner("FrontCam labeled - all cameras done", "python scripts/run_e2e_test.py --step build-lp")
    import os as _os; _os._exit(0)


def step_build_lp() -> None:
    """Build LP projects from all labeled DLC projects. Any env with pyyaml."""
    from behavior_pipeline.pipeline import lp_builder as _lp
    for cam in CAMERAS:
        dlc_cfg = _find_dlc_config(cam)
        if dlc_cfg is None:
            logger.warning("No DLC project for %s - skipping.", cam)
            continue
        csvs = list((dlc_cfg.parent / "labeled-data").rglob("CollectedData_*.csv"))
        if not csvs:
            logger.warning("No labeled data for %s - skipping.", cam)
            continue
        lp_out = _lp_dir(cam)
        logger.info("Building LP project for %s -> %s", cam, lp_out)
        _lp.build_lp_from_dlc(
            dlc_config=dlc_cfg,
            output_lp_dir=lp_out,
            video_dir=TRIAL_DIR,
            max_epochs=LP_MAX_EPOCHS,
            backbone=LP_BACKBONE,
        )
    _banner("LP projects built", "conda activate lp && python scripts/run_e2e_test.py --step train")


def step_train() -> None:
    """Train all LP models. Run in the 'lp' conda environment."""
    try:
        import lightning_pose  # noqa: F401
    except ImportError:
        logger.error("Run in lp env: conda activate lp")
        sys.exit(1)
    lp_projects = sorted(DLC_PROJECT_DIR.glob("LP_*/config.yaml"))
    if not lp_projects:
        logger.error("No LP project configs found. Run --step build-lp first.")
        sys.exit(1)
    for cfg in lp_projects:
        cam = cfg.parent.name.replace("LP_", "")
        output_dir = cfg.parent / "outputs"
        output_dir.mkdir(exist_ok=True)
        logger.info("Training LP for %s ...", cam)
        code = _run(["litpose", "train", str(cfg), "--output_dir", str(output_dir)])
        if code != 0:
            sys.exit(code)
    _banner("Training complete", "python scripts/run_e2e_test.py --step predict")


def step_predict() -> None:
    """Run LP inference on the test videos. Run in the 'lp' conda environment."""
    try:
        import lightning_pose  # noqa: F401
    except ImportError:
        logger.error("Run in lp env: conda activate lp")
        sys.exit(1)
    any_model = False
    for lp_project in sorted(DLC_PROJECT_DIR.glob("LP_*/")):
        cam = lp_project.name.replace("LP_", "")
        model_dir = lp_project / "outputs"
        if not model_dir.exists() or not any(model_dir.rglob("*.ckpt")):
            logger.warning("No trained checkpoint in %s - skipping.", model_dir)
            continue
        videos = sorted((lp_project / "videos").glob("*.mp4"))
        if not videos:
            logger.warning("No videos for %s - skipping.", cam)
            continue
        any_model = True
        code = _run(["litpose", "predict", str(model_dir)] + [str(v) for v in videos])
        if code != 0:
            logger.error("Inference failed for %s.", cam)
    if not any_model:
        logger.error("No trained models found. Run --step train first.")
        sys.exit(1)
    _banner("LP inference complete", "python scripts/run_e2e_test.py --step overlay")


# ---------------------------------------------------------------------------
# Step 8 - Overlay LP predictions onto videos
# ---------------------------------------------------------------------------

def step_overlay() -> None:
    """Render LP prediction dots onto each camera video.

    Reads:   projects/LP_<Cam>/outputs/video_preds/<Cam>.csv
    Writes:  projects/LP_<Cam>/outputs/video_preds/<Cam>_labeled.mp4

    Run in the 'lp' environment (needs opencv-python).
    """
    from behavior_pipeline.pipeline import postprocess as _post

    any_done = False
    for cam in CAMERAS:
        lp      = _lp_dir(cam)
        video   = lp / "videos" / f"{cam}.mp4"
        csv     = lp / "outputs" / "video_preds" / f"{cam}.csv"
        out_mp4 = lp / "outputs" / "video_preds" / f"{cam}_labeled.mp4"

        if not video.exists():
            logger.warning("[overlay] Video not found: %s - skipping.", video)
            continue
        if not csv.exists():
            logger.warning("[overlay] Prediction CSV not found: %s - run --step predict first.", csv)
            continue

        logger.info("[overlay] %s + %s -> %s", video.name, csv.name, out_mp4.name)
        try:
            _post.overlay_labels(
                video_path=video,
                csv_path=csv,
                output_path=out_mp4,
                likelihood_threshold=OVERLAY_THRESHOLD,
                show_labels=True,
            )
            any_done = True
            logger.info("[overlay] Written: %s", out_mp4)
        except Exception as exc:
            logger.error("[overlay] Failed for %s: %s", cam, exc)

    if not any_done:
        logger.error("No overlay videos produced.")
        sys.exit(1)

    _banner(
        "LP overlay videos written",
        "conda activate eks && python scripts/run_e2e_test.py --step eks",
    )


# ---------------------------------------------------------------------------
# Step 9 - EKS temporal smoothing
# ---------------------------------------------------------------------------

def step_eks() -> None:
    """Apply RTS Kalman smoothing to all LP prediction CSVs.

    Reads:   projects/LP_<Cam>/outputs/video_preds/<Cam>.csv
    Writes:  projects/LP_<Cam>/outputs/video_preds/<Cam>_eks.csv

    Uses the built-in pipeline.eks_smoother module (pure NumPy).
    Run in the 'lp' environment -- no separate eks conda env needed.
    """
    from behavior_pipeline.pipeline import eks_smoother as _eks

    any_done = False
    for cam in CAMERAS:
        lp      = _lp_dir(cam)
        raw_csv = lp / "outputs" / "video_preds" / f"{cam}.csv"
        eks_csv = lp / "outputs" / "video_preds" / f"{cam}_eks.csv"

        if not raw_csv.exists():
            logger.warning("[eks] No prediction CSV for %s - skipping.", cam)
            continue

        logger.info("[eks] Smoothing %s ...", raw_csv.name)
        try:
            _eks.smooth_pose_csv(
                input_csv    = raw_csv,
                output_csv   = eks_csv,
                smooth_param = 1e-2,   # process noise; raise to smooth less
            )
            any_done = True
            logger.info("[eks] Written: %s", eks_csv)
        except Exception as exc:
            logger.error("[eks] Failed for %s: %s", cam, exc)

    if not any_done:
        logger.error("EKS produced no output. Check prediction CSVs exist.")
        sys.exit(1)

    _banner(
        "EKS smoothing complete - *_eks.csv written",
        "python scripts/run_e2e_test.py --step eks-overlay",
    )


# ---------------------------------------------------------------------------
# Step 10 - Overlay EKS-smoothed predictions onto videos
# ---------------------------------------------------------------------------

def step_eks_overlay() -> None:
    """Render EKS-smoothed prediction dots onto each camera video.

    Reads:   projects/LP_<Cam>/outputs/video_preds/<Cam>_eks.csv
    Writes:  projects/LP_<Cam>/outputs/video_preds/<Cam>_eks_labeled.mp4

    Run in the 'lp' environment (needs opencv-python).
    """
    from behavior_pipeline.pipeline import postprocess as _post

    any_done = False
    for cam in CAMERAS:
        lp      = _lp_dir(cam)
        video   = lp / "videos" / f"{cam}.mp4"
        eks_csv = lp / "outputs" / "video_preds" / f"{cam}_eks.csv"
        out_mp4 = lp / "outputs" / "video_preds" / f"{cam}_eks_labeled.mp4"

        if not video.exists():
            logger.warning("[eks-overlay] Video not found: %s - skipping.", video)
            continue
        if not eks_csv.exists():
            logger.warning("[eks-overlay] EKS CSV not found: %s - run --step eks first.", eks_csv)
            continue

        logger.info("[eks-overlay] %s + %s -> %s", video.name, eks_csv.name, out_mp4.name)
        try:
            _post.overlay_labels(
                video_path=video,
                csv_path=eks_csv,
                output_path=out_mp4,
                likelihood_threshold=OVERLAY_THRESHOLD,
                show_labels=True,
            )
            any_done = True
            logger.info("[eks-overlay] Written: %s", out_mp4)
        except Exception as exc:
            logger.error("[eks-overlay] Failed for %s: %s", cam, exc)

    if not any_done:
        logger.error("No EKS overlay videos produced.")
        sys.exit(1)

    _banner(
        "EKS overlay videos written",
        "python scripts/run_e2e_test.py --step eks-plot",
    )


# ---------------------------------------------------------------------------
# Step 11 - EKS diagnostic tracking plots
# ---------------------------------------------------------------------------

def step_eks_plot() -> None:
    """Generate raw-vs-EKS trajectory diagnostic plots for all cameras.

    Reads:   projects/LP_<Cam>/outputs/video_preds/<Cam>.csv        (raw LP)
             projects/LP_<Cam>/outputs/video_preds/<Cam>_eks.csv    (EKS)
    Writes:  projects/LP_<Cam>/outputs/video_preds/<Cam>_eks_plot.png

    Run in the 'lp' environment (needs matplotlib + pandas).
    Open the PNG files directly in VS Code to inspect tracking quality.
    """
    from behavior_pipeline.pipeline import postprocess as _post

    any_done = False
    for cam in CAMERAS:
        lp      = _lp_dir(cam)
        raw_csv = lp / "outputs" / "video_preds" / f"{cam}.csv"
        eks_csv = lp / "outputs" / "video_preds" / f"{cam}_eks.csv"
        out_png = lp / "outputs" / "video_preds" / f"{cam}_eks_plot.png"

        if not eks_csv.exists():
            logger.warning("[eks-plot] EKS CSV not found for %s - skipping.", cam)
            continue

        raw_arg = raw_csv if raw_csv.exists() else None
        logger.info("[eks-plot] Plotting %s ...", cam)
        try:
            _post.plot_eks_smoothing(
                eks_csv_path=eks_csv,
                output_plot_path=out_png,
                raw_csv_path=raw_arg,
                bodyparts=BODYPARTS,
                coords=["x", "y"],
            )
            any_done = True
            logger.info("[eks-plot] Written: %s", out_png)
        except Exception as exc:
            logger.error("[eks-plot] Failed for %s: %s", cam, exc)

    if not any_done:
        logger.error("No EKS plots produced. Run --step eks first.")
        sys.exit(1)

    _banner(
        "EKS diagnostic plots written  (open *_eks_plot.png in VS Code)",
        "python scripts/run_e2e_test.py --step eks2anipose",
    )


# ---------------------------------------------------------------------------
# Step 12 - Convert EKS CSVs to Anipose HDF5
# ---------------------------------------------------------------------------

def step_eks2anipose() -> None:
    """Convert per-camera EKS CSVs to Anipose-compatible HDF5 files.

    Reads:   projects/LP_<Cam>/outputs/video_preds/<Cam>_eks.csv
    Writes:  projects/LP_<Cam>/outputs/video_preds/<Cam>_eks.h5

    Can be run in any env that has pandas + tables (PyTables/h5py).
    """
    from behavior_pipeline.pipeline import format_utils as _fmt

    any_done = False
    for cam in CAMERAS:
        lp      = _lp_dir(cam)
        eks_csv = lp / "outputs" / "video_preds" / f"{cam}_eks.csv"
        out_h5  = lp / "outputs" / "video_preds" / f"{cam}_eks.h5"

        if not eks_csv.exists():
            logger.warning("[eks2anipose] EKS CSV not found for %s - skipping.", cam)
            continue

        logger.info("[eks2anipose] %s -> %s", eks_csv.name, out_h5.name)
        try:
            _fmt.eks_to_anipose_h5(input_csv=eks_csv, output_h5=out_h5, scorer="EKS")
            any_done = True
            logger.info("[eks2anipose] Written: %s", out_h5)
        except Exception as exc:
            logger.error("[eks2anipose] Failed for %s: %s", cam, exc)

    if not any_done:
        logger.error("No H5 files produced. Run --step eks first.")
        sys.exit(1)

    _banner(
        "Anipose HDF5 files written",
        "conda activate anipose && python scripts/run_e2e_test.py --step calibrate",
    )


# ---------------------------------------------------------------------------
# Step 13 - Anipose camera calibration
# ---------------------------------------------------------------------------

def step_calibrate() -> None:
    """Run Anipose camera calibration on the calibration AVI recordings.

    Reads:   Calibration/calibration/<session>/{FaceCam,FrontCam,SideCam}.avi
    Writes:  Calibration/calibration/calibration.toml  (anipose default)

    Run in the 'anipose' conda environment.

    The calibration AVIs must contain a visible checkerboard or ArUco pattern.
    Your anipose config.toml must be in the calibration directory and set the
    correct board type (checkerboard size, marker dict, etc.).
    """
    out_toml = CALIBRATION_DIR / "calibration.toml"
    if out_toml.exists():
        logger.info("[calibrate] calibration.toml already exists: %s", out_toml)
        logger.info("  Delete it to force re-calibration.")
        _banner(
            "Calibration already complete",
            "conda activate anipose && python scripts/run_e2e_test.py --step triangulate",
        )
        return

    sessions = [d for d in CALIBRATION_DIR.iterdir() if d.is_dir()]
    if not sessions:
        logger.error(
            "No calibration session directories found in %s.\n"
            "Expected subdirs with {FaceCam,FrontCam,SideCam}.avi inside.",
            CALIBRATION_DIR,
        )
        sys.exit(1)

    total_avis = sum(1 for s in sessions for c in CAMERAS if (s / f"{c}.avi").exists())
    logger.info(
        "[calibrate] %d session(s) found, %d camera AVI(s) total.", len(sessions), total_avis
    )

    try:
        import anipose  # noqa: F401
    except ImportError:
        logger.error("Run in anipose env: conda activate anipose")
        sys.exit(1)

    logger.info("[calibrate] Running anipose calibrate in %s ...", CALIBRATION_DIR)
    code = _run(["anipose", "calibrate"], cwd=str(CALIBRATION_DIR))
    if code != 0:
        logger.error(
            "[calibrate] anipose calibrate failed (exit %d).\n"
            "  Check that an anipose config.toml exists in %s\n"
            "  and the board type matches your calibration recordings.",
            code, CALIBRATION_DIR,
        )
        sys.exit(code)

    _banner(
        "Camera calibration complete - calibration.toml written",
        "conda activate anipose && python scripts/run_e2e_test.py --step triangulate",
    )


# ---------------------------------------------------------------------------
# Step 14 - Anipose 3D triangulation
# ---------------------------------------------------------------------------

def step_triangulate() -> None:
    """Run Anipose 3D triangulation using EKS HDF5 files and camera calibration.

    Reads:   Calibration/calibration/calibration.toml
             projects/LP_<Cam>/outputs/video_preds/<Cam>_eks.h5  (all 3 cams)
    Writes:  pose-3d/ directory with 3D joint coordinates (Anipose default)

    Run in the 'anipose' conda environment.

    After this step you can run:
      anipose label-3d-videos   -- render 3D skeleton overlays
      anipose combine-videos    -- side-by-side 2D + 3D view
    """
    calib_toml = CALIBRATION_DIR / "calibration.toml"
    if not calib_toml.exists():
        logger.error(
            "[triangulate] calibration.toml not found: %s\n"
            "  Run --step calibrate first.",
            calib_toml,
        )
        sys.exit(1)

    # Verify all 3 H5 files exist
    for cam in CAMERAS:
        h5 = _lp_dir(cam) / "outputs" / "video_preds" / f"{cam}_eks.h5"
        if not h5.exists():
            logger.error("[triangulate] H5 file missing for %s: %s", cam, h5)
            logger.error("  Run --step eks2anipose first.")
            sys.exit(1)
        logger.info("[triangulate] Found: %s", h5)

    try:
        import anipose  # noqa: F401
    except ImportError:
        logger.error("Run in anipose env: conda activate anipose")
        sys.exit(1)

    logger.info("[triangulate] Running anipose triangulate ...")
    code = _run(["anipose", "triangulate"], cwd=str(REPO_ROOT))
    if code != 0:
        logger.error(
            "[triangulate] anipose triangulate failed (exit %d).\n"
            "  Check your anipose config.toml (pose-2d paths and calibration file).",
            code,
        )
        sys.exit(code)

    logger.info(
        "\n3D triangulation complete!\n"
        "  3D pose data is in pose-3d/ (Anipose default output).\n"
        "  Next visualization steps:\n"
        "    anipose label-3d-videos   # render 3D skeleton onto video\n"
        "    anipose combine-videos    # side-by-side 2D + 3D\n"
    )
    _banner("3D triangulation complete! 3D joints in pose-3d/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

STEP_MAP = {
    # Annotation + project setup (DEEPLABCUT env)
    "setup":            step_setup,
    "label-side":       step_label_side,
    "build-secondary":  step_build_secondary,
    "label-face":       step_label_face,
    "label-front":      step_label_front,
    # LP project build + training (lp env)
    "build-lp":         step_build_lp,
    "train":            step_train,
    "predict":          step_predict,
    # Visualization + smoothing (lp / eks env)
    "overlay":          step_overlay,
    "eks":              step_eks,
    "eks-overlay":      step_eks_overlay,
    "eks-plot":         step_eks_plot,
    # 3D pipeline (lp env then anipose env)
    "eks2anipose":      step_eks2anipose,
    "calibrate":        step_calibrate,
    "triangulate":      step_triangulate,
}

# Non-interactive steps that can be chained with --step all
AUTO_STEPS = [
    "setup",
    "build-secondary",
    "build-lp",
    "predict",
    "overlay",
    "eks",
    "eks-overlay",
    "eks-plot",
    "eks2anipose",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--step",
        required=True,
        choices=list(STEP_MAP.keys()) + ["all"],
        help=(
            "Pipeline step to run. "
            "'all' runs all non-interactive steps "
            f"({', '.join(AUTO_STEPS)})."
        ),
    )
    args = parser.parse_args()

    if args.step == "all":
        for step_name in AUTO_STEPS:
            logger.info("=" * 72)
            logger.info("  Running step: %s", step_name)
            logger.info("=" * 72)
            STEP_MAP[step_name]()
    else:
        STEP_MAP[args.step]()


if __name__ == "__main__":
    main()
