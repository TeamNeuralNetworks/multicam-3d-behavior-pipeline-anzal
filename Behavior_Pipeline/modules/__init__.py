"""
Behavior Pipeline Modules
=========================
Sub-package containing preprocessing, format conversion, postprocessing,
and batch ingestion utilities for the multicam 3D animal behavior tracking
pipeline.

Modules
-------
preprocess     : Video standardization, concatenation, and mirror-crop splitting.
format_utils   : CSV/H5 format conversion bridging DLC → LP → EKS → Anipose.
postprocess    : Visualization helpers (EKS smoothing plots, label overlays).
batch_convert  : Two-stage AVI → MKV → MP4 batch conversion pipeline.
"""

from . import preprocess
from . import format_utils
from . import postprocess
from . import batch_convert

__all__ = ["preprocess", "format_utils", "postprocess", "batch_convert"]
