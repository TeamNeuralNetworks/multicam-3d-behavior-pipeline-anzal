"""
Behavior Pipeline Modules
=========================
Sub-package containing preprocessing, format conversion, and postprocessing
utilities for the multicam 3D animal behavior tracking pipeline.

Modules
-------
preprocess   : Video standardization, concatenation, and mirror-crop splitting.
format_utils : CSV/H5 format conversion bridging DLC → LP → EKS → Anipose.
postprocess  : Visualization helpers (EKS smoothing plots, label overlays).
"""

from . import preprocess
from . import format_utils
from . import postprocess

__all__ = ["preprocess", "format_utils", "postprocess"]
