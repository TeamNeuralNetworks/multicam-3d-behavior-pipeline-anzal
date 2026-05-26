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

from . import preprocess
from . import format_utils
from . import postprocess
from . import eks_smoother
from . import batch_convert
from . import preflight
from . import dlc_builder
from . import lp_builder

__all__ = [
    "preprocess",
    "format_utils",
    "postprocess",
    "eks_smoother",
    "batch_convert",
    "preflight",
    "dlc_builder",
    "lp_builder",
]
