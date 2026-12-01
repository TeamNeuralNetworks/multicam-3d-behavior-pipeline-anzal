"""
behavior_pipeline.web
=====================
FastAPI + SQLite + browser-native HTML5/ES6/Canvas web platform for
multi-camera 3D animal behavior pipeline configuration, annotation,
orchestration, HPC coordination, and diagnostic reporting.
"""
from __future__ import annotations

from behavior_pipeline.web.app import create_app

__all__ = ["create_app"]
