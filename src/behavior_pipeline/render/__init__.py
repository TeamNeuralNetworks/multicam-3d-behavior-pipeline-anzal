"""
behavior_pipeline.render
========================
Unified rendering sub-package for overlay video generation.

Public API
----------
OverlayRenderer
    Consolidated class replacing the six legacy render scripts.
    Supports single-view (raw/EKS) overlays, multi-view overlays, and
    multi-quality-marker overlays with full OpenCV → ffmpeg pipeline.
"""

from behavior_pipeline.render.overlays import OverlayRenderer

__all__ = ["OverlayRenderer"]
