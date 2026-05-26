#!/usr/bin/env python3
"""End-to-end smoke test for the multicam tracking pipeline.

Usage
-----
Each step is run separately (in the correct conda environment):

  Step 1 — create DLC project for SideCam and extract frames for labeling:
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step setup

  Step 2 — label SideCam frames in the DLC GUI (interactive):
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step label-side

  Step 3 — build secondary-camera DLC projects (FaceCam, FrontCam):
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step build-secondary

  Step 4a — label FaceCam frames in the DLC GUI (interactive):
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step label-face

  Step 4b — label FrontCam frames in the DLC GUI (interactive):
    conda activate DEEPLABCUT
    python scripts/run_e2e_test.py --step label-front

  Step 5 — build LP projects from all three labeled DLC projects:
    conda activate DEEPLABCUT   # or any env with pyyaml + numpy
    python scripts/run_e2e_test.py --step build-lp

  Step 6 — train LP models (run in the 'lp' conda environment):
    conda activate lp
    python scripts/run_e2e_test.py --step train

  Step 7 — run LP inference on test video (run in the 'lp' conda environment):
    conda activate lp
    python scripts/run_e2e_test.py --step predict

  Run all steps that can be run non-interactively (skips GUI steps):
    python scripts/run_e2e_test.py --step all

Configuration
-------------
Edit the CONSTANTS block below to match your data paths if they differ.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  (edit these if your paths differ)
# ─────────────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[1]

# Path to one set of converted videos (one trial directory)
TRIAL_DIR = (
    REPO_ROOT
    / "conversion comparison"
    / "cfr_15_4exp_converted"
    / "2026-05-08"
    / "experiment_1"
    / "09-35-24"
)

# Reference camera used to create the primary DLC project
REF_CAMERA = "SideCam"

# DLC project settings
DLC_SCORER      = "anzalks"
DLC_PROJECT_DIR = REPO_ROOT / "projects"

# Bodyparts for the 3-point quick test
BODYPARTS = ["left_paw", "right_paw", "head_bar"]

# LP settings (low values for a quick smoke test)
LP_MAX_EPOCHS = 50
LP_BACKBONE   = "resnet50_animal_ap10k"

# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("e2e_test")


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run(cmd: list[str], **kwargs) -> int:
    """Run a subprocess and return its exit code."""
    logger.info("Running: %s", " ".join(str(c) for c in cmd))
    result = subprocess.run(cmd, **kwargs)
    return result.returncode


def _find_dlc_config(project_prefix: str) -> Path | None:
    """Return the first config.yaml under projects/{project_prefix}*."""
    for p in sorted(DLC_PROJECT_DIR.glob(f"{project_prefix}*/config.yaml")):
        return p
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  Step functions
# ─────────────────────────────────────────────────────────────────────────────

def step_setup() -> None:
    """Create the SideCam DLC project and extract frames.

    Must be run in the DEEPLABCUT conda environment.
    """
    try:
        import deeplabcut  # noqa: F401
    except ImportError:
        logger.error(
            "deeplabcut is not importable.  Run this step in the DEEPLABCUT env:\n"
            "  conda activate DEEPLABCUT && python scripts/run_e2e_test.py --step setup"
        )
        sys.exit(1)

    video_path = TRIAL_DIR / f"{REF_CAMERA}.mp4"
    if not video_path.exists():
        logger.error("Reference video not found: %s", video_path)
        logger.error(
            "Check that batch-ingest has been run and the video is at:\n  %s", video_path
        )
        sys.exit(1)

    # Check if project already exists
    existing = _find_dlc_config(REF_CAMERA)
    if existing:
        logger.info("SideCam DLC project already exists: %s", existing)
        logger.info("Skipping project creation.  Delete the project to re-run.")
    else:
        logger.info("Creating DLC project for %s …", REF_CAMERA)
        import deeplabcut
        config_path = deeplabcut.create_new_project(
            project      = f"{REF_CAMERA}_DLC",
            experimenter = DLC_SCORER,
            videos       = [str(video_path)],
            working_directory = str(DLC_PROJECT_DIR),
            copy_videos  = False,
        )
        logger.info("Created DLC project: %s", config_path)

        # Patch config: set bodyparts and frames to extract
        import yaml
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        cfg["bodyparts"]         = BODYPARTS
        cfg["skeleton"]          = [[BODYPARTS[0], BODYPARTS[1]]]
        cfg["numframes2pick"]    = 10
        cfg["dotsize"]           = 8
        cfg["Task"]              = f"{REF_CAMERA}_DLC"

        with open(config_path, "w", encoding="utf-8") as fh:
            yaml.dump(cfg, fh, default_flow_style=False, sort_keys=False)
        logger.info("Patched config: bodyparts=%s, numframes2pick=10", BODYPARTS)

    config_path = _find_dlc_config(REF_CAMERA)
    logger.info("Extracting frames …")
    import deeplabcut
    deeplabcut.extract_frames(
        str(config_path),
        mode          = "automatic",
        algo          = "uniform",
        userfeedback  = False,
    )

    logger.info(
        "\n" + "═" * 72 + "\n"
        "  STEP 1 COMPLETE  —  Frames extracted for %s\n"
        "  Next: label these frames with the DLC GUI:\n\n"
        "    conda activate DEEPLABCUT\n"
        "    python scripts/run_e2e_test.py --step label-side\n"
        + "═" * 72,
        REF_CAMERA,
    )


def step_label_side() -> None:
    """Open the DLC napari labeling GUI for SideCam.

    Must be run in the DEEPLABCUT conda environment on a machine with a display.
    """
    try:
        import deeplabcut
    except ImportError:
        logger.error("Run in DEEPLABCUT env.")
        sys.exit(1)

    config_path = _find_dlc_config(REF_CAMERA)
    if config_path is None:
        logger.error("SideCam DLC project not found.  Run --step setup first.")
        sys.exit(1)

    logger.info(
        "Opening labeling GUI for %s.\n"
        "  Label bodyparts: %s\n"
        "  Save and CLOSE the GUI when done.",
        REF_CAMERA, BODYPARTS,
    )
    deeplabcut.label_frames(str(config_path))
    import napari; napari.run()

    logger.info(
        "\n" + "═" * 72 + "\n"
        "  Labeling done.  Next step:\n\n"
        "    python scripts/run_e2e_test.py --step build-secondary\n"
        + "═" * 72
    )
    # PySide6/Qt cleanup on macOS crashes with SIGABRT (QThread still running
    # during Py_FinalizeEx).  The labeled data is already saved to disk before
    # label_frames() returns, so bypassing atexit with os._exit is safe.
    import os as _os; _os._exit(0)


def step_build_secondary() -> None:
    """Build DLC projects for FaceCam and FrontCam from the SideCam project.

    Uses run_pipeline.py build-dlc.  Must be run in the DEEPLABCUT env.
    """
    side_config = _find_dlc_config(REF_CAMERA)
    if side_config is None:
        logger.error("SideCam DLC project not found.  Run --step setup first.")
        sys.exit(1)

    # Verify SideCam has labeled data
    labeled_root = side_config.parent / "labeled-data"
    csvs = list(labeled_root.rglob("CollectedData_*.csv"))
    if not csvs:
        logger.error(
            "No labeled data found in %s.\n"
            "  Complete SideCam labeling with --step label-side first.",
            labeled_root,
        )
        sys.exit(1)

    logger.info("Building secondary-camera DLC projects …")
    code = _run(
        [
            sys.executable, str(REPO_ROOT / "run_pipeline.py"),
            "build-dlc",
            "--input",  str(REPO_ROOT / "projects"),
            "--config", str(REPO_ROOT / "config.yml"),
            "--ref-camera", REF_CAMERA,
        ]
    )
    if code != 0:
        logger.error("build-dlc failed (exit %d).", code)
        sys.exit(code)

    logger.info(
        "\n" + "═" * 72 + "\n"
        "  Secondary DLC projects created.\n"
        "  Next: label FaceCam frames:\n\n"
        "    python scripts/run_e2e_test.py --step label-face\n"
        + "═" * 72
    )


def _label_one_cam(cam: str) -> None:
    """Open the DLC labeling GUI for a single camera and block until closed."""
    try:
        import deeplabcut
    except ImportError:
        logger.error("Run in DEEPLABCUT env.")
        sys.exit(1)

    cfg = _find_dlc_config(cam)
    if cfg is None:
        logger.error("DLC project for %s not found.  Run --step build-secondary first.", cam)
        sys.exit(1)

    logger.info(
        "Opening labeling GUI for %s.\n"
        "  Label: %s  →  Save and close the GUI when done.",
        cam, BODYPARTS,
    )
    deeplabcut.label_frames(str(cfg))
    # label_frames creates the napari viewer but does NOT start the event loop.
    # Call napari.run() to block until the user closes the window.
    import napari
    napari.run()


def step_label_face() -> None:
    """Open the DLC labeling GUI for FaceCam only.

    Run this step, label all frames, save and close the GUI.
    Then run --step label-front in a fresh terminal.
    """
    _label_one_cam("FaceCam")
    logger.info(
        "\n" + "═" * 72 + "\n"
        "  FaceCam labeled.  Next: label FrontCam in a NEW terminal:\n\n"
        "    python scripts/run_e2e_test.py --step label-front\n"
        + "═" * 72
    )
    # Bypass PySide6/Qt atexit cleanup crash on macOS (SIGABRT / QThread dtor).
    import os as _os; _os._exit(0)


def step_label_front() -> None:
    """Open the DLC labeling GUI for FrontCam only.

    Run after --step label-face is fully saved and closed.
    """
    _label_one_cam("FrontCam")
    logger.info(
        "\n" + "═" * 72 + "\n"
        "  FrontCam labeled.  All cameras done.  Next step:\n\n"
        "    python scripts/run_e2e_test.py --step build-lp\n"
        + "═" * 72
    )
    import os as _os; _os._exit(0)


def step_build_lp() -> None:
    """Convert all three labeled DLC projects to Lightning Pose projects.

    Can be run in any env that has pyyaml + numpy (e.g. DEEPLABCUT or base).
    """
    # Import the builder directly (avoids subprocess overhead)
    sys.path.insert(0, str(REPO_ROOT))
    from pipeline import lp_builder as _lp

    cameras = [REF_CAMERA, "FaceCam", "FrontCam"]

    for cam in cameras:
        dlc_cfg = _find_dlc_config(cam)
        if dlc_cfg is None:
            logger.warning("No DLC project found for %s — skipping.", cam)
            continue

        # Check that labeling is complete
        labeled_root = dlc_cfg.parent / "labeled-data"
        csvs = list(labeled_root.rglob("CollectedData_*.csv"))
        if not csvs:
            logger.warning(
                "No labeled data for %s (no CollectedData CSV found).  "
                "Label this camera first.  Skipping.",
                cam,
            )
            continue

        lp_out = DLC_PROJECT_DIR / f"LP_{cam}"
        logger.info("Building LP project for %s → %s …", cam, lp_out)
        try:
            config_path = _lp.build_lp_from_dlc(
                dlc_config    = dlc_cfg,
                output_lp_dir = lp_out,
                video_dir     = TRIAL_DIR,
                max_epochs    = LP_MAX_EPOCHS,
                backbone      = LP_BACKBONE,
            )
            logger.info("  LP config: %s", config_path)
        except Exception as exc:
            logger.error("  Failed to build LP project for %s: %s", cam, exc)
            raise

    logger.info(
        "\n" + "═" * 72 + "\n"
        "  LP projects built.  Next: train in the lp environment:\n\n"
        "    conda activate lp\n"
        "    python scripts/run_e2e_test.py --step train\n"
        + "═" * 72
    )


def step_train() -> None:
    """Train all LP models.

    Must be run in the 'lp' conda environment.
    """
    try:
        import lightning_pose  # noqa: F401
    except ImportError:
        logger.error(
            "lightning_pose is not importable.  Run in the lp env:\n"
            "  conda activate lp && python scripts/run_e2e_test.py --step train"
        )
        sys.exit(1)

    lp_projects = sorted(DLC_PROJECT_DIR.glob("LP_*/config.yaml"))
    if not lp_projects:
        logger.error(
            "No LP project configs found under %s/LP_*/.\n"
            "Run --step build-lp first.",
            DLC_PROJECT_DIR,
        )
        sys.exit(1)

    for cfg in lp_projects:
        # Derive cam name from project dir (LP_SideCam → SideCam)
        cam = cfg.parent.name.replace("LP_", "")
        output_dir = cfg.parent / "outputs"
        output_dir.mkdir(exist_ok=True)
        logger.info("Training LP model for %s → %s …", cam, output_dir)
        code = _run(["litpose", "train", str(cfg), "--output_dir", str(output_dir)])
        if code != 0:
            logger.error("Training failed for %s (exit %d).", cfg, code)
            sys.exit(code)

    logger.info(
        "\n" + "═" * 72 + "\n"
        "  Training complete.  Next: run inference:\n\n"
        "    conda activate lp\n"
        "    python scripts/run_e2e_test.py --step predict\n"
        + "═" * 72
    )


def step_predict() -> None:
    """Run LP inference on the test videos.

    Must be run in the 'lp' conda environment.
    """
    try:
        import lightning_pose  # noqa: F401
    except ImportError:
        logger.error(
            "lightning_pose is not importable.  Run in the lp env:\n"
            "  conda activate lp && python scripts/run_e2e_test.py --step predict"
        )
        sys.exit(1)

    lp_projects = sorted(DLC_PROJECT_DIR.glob("LP_*/"))
    if not lp_projects:
        logger.error("No LP projects found.  Run --step build-lp and --step train first.")
        sys.exit(1)

    any_model = False
    for lp_dir in lp_projects:
        cam = lp_dir.name.replace("LP_", "")
        # litpose saves the model directly to outputs/ (set by --output_dir in step_train)
        model_dir = lp_dir / "outputs"
        if not model_dir.exists() or not any(model_dir.rglob("*.ckpt")):
            logger.warning("No trained checkpoint found in %s — skipping.", model_dir)
            continue

        video_dir = lp_dir / "videos"
        videos = sorted(video_dir.glob("*.mp4"))
        if not videos:
            logger.warning("No videos in %s — skipping inference.", video_dir)
            continue

        any_model = True
        logger.info("Running inference: model=%s  video=%s", model_dir, videos[0])
        # litpose predict <model_dir> <video_path> [<video_path> ...]
        code = _run(["litpose", "predict", str(model_dir)] + [str(v) for v in videos])
        if code != 0:
            logger.error("Inference failed for %s (exit %d).", model_dir, code)

    if not any_model:
        logger.error("No trained models found.  Run --step train first.")
        sys.exit(1)

    logger.info(
        "\n" + "═" * 72 + "\n"
        "  E2E test complete!\n"
        "  Predictions are saved alongside the model checkpoints.\n"
        + "═" * 72
    )


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

STEP_MAP = {
    "setup":            step_setup,
    "label-side":       step_label_side,
    "build-secondary":  step_build_secondary,
    "label-face":       step_label_face,
    "label-front":      step_label_front,
    "build-lp":         step_build_lp,
    "train":            step_train,
    "predict":          step_predict,
}

AUTO_STEPS = ["setup", "build-secondary", "build-lp"]  # non-interactive steps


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
            "Pipeline step to run.  "
            "'all' runs all non-interactive steps "
            f"({', '.join(AUTO_STEPS)})."
        ),
    )
    args = parser.parse_args()

    if args.step == "all":
        for step_name in AUTO_STEPS:
            logger.info("═" * 72)
            logger.info("  Running step: %s", step_name)
            logger.info("═" * 72)
            STEP_MAP[step_name]()
    else:
        STEP_MAP[args.step]()


if __name__ == "__main__":
    main()
