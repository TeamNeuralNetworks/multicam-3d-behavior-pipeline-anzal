"""
Behavior Pipeline Modules
=========================
Sub-package containing preprocessing, format conversion, postprocessing,
batch ingestion, pre-flight synchronisation checking, and project scaffolding
utilities for the multicam 3D animal behavior tracking pipeline.

Modules
-------
preprocess     : Video standardization, concatenation, and mirror-crop splitting.
                 Also provides ``extract_synchronized_frames`` for strict
                 software-level multi-camera frame alignment.
format_utils   : CSV/H5 format conversion bridging DLC → LP → EKS → Anipose.
postprocess    : Visualization helpers (EKS smoothing plots, label overlays).
eks_smoother   : Native RTS Kalman smoother (NumPy only) — drop-in replacement
                 for the external ``eks`` conda package.  Runs in the lp env.
batch_convert  : Two-stage AVI → MKV (FFV1 archive) / MP4 (H.264 analysis)
                 batch conversion pipeline with split-root routing.
preflight      : Pre-flight TSV synchronisation checker — validates temporal
                 drift across camera views before pose estimation begins.
dlc_builder    : DeepLabCut project auto-builder for secondary cameras.
lp_builder     : Lightning Pose project scaffolder (video/ + labeled_data/ +
                 config.yaml generation).
"""

import importlib

__all__ = [
    "preprocess",
    "format_utils",
    "postprocess",
    "eks_smoother",
    "batch_convert",
    "preflight",
    "dlc_builder",
    "lp_builder",
    "orchestrator",
]


def __getattr__(name):
    """Lazily import pipeline submodules on first attribute access."""
    if name in __all__:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
