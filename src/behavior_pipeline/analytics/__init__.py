"""
behavior_pipeline.analytics
============================
Sub-package for post-hoc analysis of tracking quality.

Public API
----------
CompressionEvaluator
    Class-based interface for evaluating compression artifacts and
    generating multi-camera / multi-quality comparison plots.

plot_3d_trajectory
    Unified 3D trajectory plotting function (serial or parallel).

generate_static_gradient_plot
    Static 3D scatter plot with time-gradient colouring.
"""

from behavior_pipeline.analytics.metrics import CompressionEvaluator, generate_static_gradient_plot
from behavior_pipeline.analytics.kinematics import plot_3d_trajectory
from behavior_pipeline.analytics.ssim_audit import run_ssim_audit, compute_ssim

__all__ = [
    "CompressionEvaluator",
    "generate_static_gradient_plot",
    "plot_3d_trajectory",
    "run_ssim_audit",
    "compute_ssim",
]
