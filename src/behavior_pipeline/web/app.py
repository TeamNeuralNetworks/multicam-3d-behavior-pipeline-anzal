"""
behavior_pipeline.web.app
=========================
FastAPI application factory exposing workspace/rig setup, virtual camera crop
configuration, synchronized multi-camera annotation, subprocess pipeline
execution, SSH/Slurm HPC backlog coordination, environment management, static
diagnostics, and `avialsync` tracking CSV export.
"""
from __future__ import annotations

import asyncio
import copy
import csv
import datetime
import json
import logging
import os
import re
import shutil
import stat
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml
from fastapi import Body, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from behavior_pipeline.core.config import (
    INTERACTIVE_STEPS,
    MODEL_TAG_STEPS,
    PHASE_STEPS,
    REPEATABLE_STEPS,
    TAG_STEPS,
    init_dynamic_steps,
    resolve_paths,
    edit_config,
    load_config_template,
)
from behavior_pipeline.core.state import load_state, record_steps
from behavior_pipeline.core.provenance import freshness, load_workspace_locations
from behavior_pipeline.utils.file_io import atomic_destination
from behavior_pipeline.utils.path_utils import (
    get_configured_trial_dirs,
    get_trial_dirs,
    robust_resolve,
    trial_pose2d_dir,
    trial_pose3d_dir,
    trial_pred_dir,
)
from behavior_pipeline.web import adapters
from behavior_pipeline.web.db import WebDatabase
from behavior_pipeline.web.jobs import EventHub, JobManager

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPO_ROOT = Path(__file__).resolve().parents[3]


# ==============================================================================
# Request Schemas
# ==============================================================================


class OpenProjectRequest(BaseModel):
    config_path: str
    create_if_missing: bool = False
    name: Optional[str] = None
    analysis_root: Optional[str] = None


class SaveConfigRequest(BaseModel):
    config_path: Optional[str] = None
    config: Dict[str, Any]
    baseline: Optional[Dict[str, Any]] = None


def _current_export_files(directory: Path, tag: str) -> list[str]:
    from behavior_pipeline.utils.file_io import file_digest

    path = directory / "avialsync_manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("model_tag") != tag:
            return []
        return sorted({str(candidate) for entry in manifest["trials"]
                       if (candidate := Path(entry["exported_csv"]).resolve()).parent == directory.resolve()
                       and candidate.is_file() and entry.get("sha256") == file_digest(candidate)})
    except (OSError, KeyError, TypeError, ValueError):
        return []


def _calibration_is_ready(calib_root: Path, analysis_root: Path, cfg: dict) -> bool:
    from behavior_pipeline.pipeline.steps.anipose import _check_calibration_solution

    calibration = next((path for path in (calib_root / "calibration.toml",
                                         calib_root / "calibration" / "calibration.toml") if path.is_file()), None)
    if calibration is None:
        return False
    try:
        quality = cfg.get("quality_control") or {}
        cameras = cfg.get("cameras") or []
        _check_calibration_solution(calibration, cameras, float(quality.get("max_calibration_error_px", 2.0)))
        return freshness(calibration, cfg, locations=load_workspace_locations(analysis_root)) != "stale"
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return False


def _merge_config_edits(current: dict, baseline: dict, edited: dict) -> None:
    """Apply just the submitted edits and identify concurrent edits to the same field."""
    missing = object()

    def update(target: dict, before: dict, after: dict, prefix: str = "") -> None:
        for key in dict.fromkeys((*after, *before)):
            old = before.get(key, missing)
            new = after.get(key, missing)
            if old == new:
                continue
            live = target.get(key, missing)
            field = f"{prefix}{key}"
            if isinstance(new, dict) and (isinstance(old, dict) or old is missing) and (
                isinstance(live, dict) or live is missing
            ):
                child = dict(live) if isinstance(live, dict) else {}
                update(child, old if isinstance(old, dict) else {}, new, field + ".")
                target[key] = child
            elif live != old and live != new:
                raise HTTPException(status_code=409, detail=f"{field} changed since it was loaded. Reload the workspace.")
            elif new is missing:
                target.pop(key, None)
            else:
                target[key] = new

    update(current, {key: baseline[key] for key in edited if key in baseline}, edited)


class ActiveRunRequest(BaseModel):
    config_path: Optional[str] = None
    active_analysis_root: Optional[str] = None
    active_model_tag: Optional[str] = None
    multiview: Optional[bool] = None
    selected_trials: Optional[List[str]] = None


class SaveVirtualCamerasRequest(BaseModel):
    config_path: Optional[str] = None
    virtual_cameras: Dict[str, Dict[str, Any]]
    sync_cameras_list: bool = True


class IngestRequest(BaseModel):
    config_path: Optional[str] = None
    dropzones: List[str] = Field(default_factory=list)
    output_dir: Optional[str] = None
    calibration_source: Optional[str] = None
    calibration_root: Optional[str] = None
    reset_board_config: bool = False
    workers: int = 3
    crf: int = 15
    gop: int = 1
    preset: str = "slow"
    force: bool = False
    smart_sync: bool = True
    flexible_layout: bool = True
    convert_only: bool = False


class CalibrationConfigRequest(BaseModel):
    config_path: Optional[str] = None
    calibration_root: Optional[str] = None
    board_type: str = "checkerboard"  # "checkerboard" | "charuco"
    board_size: List[int] = Field(default_factory=lambda: [6, 9])
    board_square_side_length: float = 20.0
    board_marker_length: float = 15.0
    board_marker_bits: int = 4
    board_dict_number: int = 50
    fisheye: bool = False
    cameras: Optional[List[str]] = None


class ExtractFramesRequest(BaseModel):
    config_path: Optional[str] = None
    frame_selection: str = "mixed"
    num_frames: Optional[int] = None
    add_frames: int = 0
    force: bool = False
    trials: Optional[List[str]] = None
    extract_only_trials: Optional[List[str]] = None


class SaveLabelingTrialsRequest(BaseModel):
    config_path: Optional[str] = None
    trials: Optional[List[str]] = None


class SaveFrameAnnotationsRequest(BaseModel):
    config_path: Optional[str] = None
    session_id: str
    frame_name: str
    annotations_by_camera: Dict[str, Dict[str, Dict[str, Optional[float]]]]


class ExtractOutliersRequest(BaseModel):
    config_path: Optional[str] = None
    threshold: float = 0.6
    max_frames: int = 50
    jump_threshold: float = 50.0


class BuildLPRequest(BaseModel):
    config_path: Optional[str] = None
    force: bool = True


class PipelineRunRequest(BaseModel):
    config_path: Optional[str] = None
    target_type: str = "step"  # "step" | "phase" | "evaluate" | "ssim-audit" | "status"
    target_name: str = ""
    profile_id: str = "local"
    force: bool = False
    slots: Optional[List[int]] = None
    multiview: Optional[bool] = None
    model_tag: Optional[str] = None
    train_n: Optional[int] = None
    max_epochs: Optional[int] = None
    views: Optional[str] = None
    training_mode: str = "parallel"
    score_threshold: Optional[float] = None
    static_only: bool = False
    analysis_root: Optional[str] = None
    raw_root: Optional[str] = None
    baseline: str = "test_raw"
    camera_comparison: bool = True
    model_comparison: bool = False
    slot_comparison: bool = False
    export_errors_csv: bool = True


class PipelineSequenceRequest(BaseModel):
    config_path: Optional[str] = None
    steps: List[str] = Field(default_factory=list)
    profile_id: str = "local"
    force: bool = False
    slots: Optional[List[int]] = None
    multiview: Optional[bool] = None
    model_tag: Optional[str] = None
    score_threshold: Optional[float] = None
    static_only: bool = True
    analysis_root: Optional[str] = None


class SaveProfileRequest(BaseModel):
    config_path: Optional[str] = None
    profile: Dict[str, Any]


class PreviewScriptRequest(BaseModel):
    config_path: Optional[str] = None
    profile: Dict[str, Any]
    steps: List[str] = Field(default_factory=lambda: ["train", "predict", "eks", "eks2anipose"])
    remote_config_path: str = "config.yml"
    job_name: str = "bp_hpc_job"
    extra_cli_args: List[str] = Field(default_factory=list)


class TestProfileRequest(BaseModel):
    profile: Dict[str, Any]


class BacklogPreviewRequest(BaseModel):
    config_path: Optional[str] = None
    model_tag: Optional[str] = None
    budget_gb: Optional[float] = None
    per_group: Optional[int] = None


class BacklogStartRequest(BaseModel):
    config_path: Optional[str] = None
    profile_id: str
    model_tag: Optional[str] = None
    budget_gb: Optional[float] = None
    per_group: Optional[int] = None
    dry_run: bool = False
    auto_cleanup: bool = False


class RemoteCleanupRequest(BaseModel):
    config_path: Optional[str] = None
    profile_id: str
    session_id: Optional[str] = None
    model_tag: Optional[str] = None
    confirm_delete: bool = False
    audit_id: Optional[str] = None
    discard_approval: bool = False


class MapEnvRequest(BaseModel):
    role_key: str
    python_path: str
    env_name: Optional[str] = None


class ProvisionEnvRequest(BaseModel):
    role_key: str
    env_name: Optional[str] = None


class DaliToggleRequest(BaseModel):
    enable: bool


class ExportAvialsyncRequest(BaseModel):
    config_path: Optional[str] = None
    model_tag: Optional[str] = None


class RemoteEnvMapRequest(BaseModel):
    role: str
    python_path: str
    config_path: Optional[str] = None


class ProfileSessionActionRequest(BaseModel):
    config_path: Optional[str] = None
    profile: Optional[Dict[str, Any]] = None


class LaunchRemoteSessionRequest(BaseModel):
    profile_id: str
    steps: List[str] = Field(default_factory=list)
    config_path: Optional[str] = None
    session_mode: Optional[str] = None
    sync_before_submit: bool = True
    extra_cli_args: List[str] = Field(default_factory=list)
    job_name: str = "bp_run"
    trial_rel_paths: Optional[List[str]] = None


class SessionActionRequest(BaseModel):
    config_path: Optional[str] = None


# ==============================================================================
# Configuration & Path Helpers
# ==============================================================================


def _read_yaml_config(config_path: Path) -> Dict[str, Any]:
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root mapping in {path}")
    return data


def _strip_view_suffix(tag: str) -> str:
    for sfx in ("_mv", "_sv"):
        if tag.endswith(sfx):
            return tag[: -len(sfx)]
    return tag


def _effective_prediction_tag(cfg: Dict[str, Any]) -> str:
    paths_cfg = cfg.get("paths") or {}
    explicit = paths_cfg.get("model_tag")
    if explicit:
        return str(explicit)
    multiview = bool((cfg.get("lightning_pose") or {}).get("multiview", False))
    suffix = "_mv" if multiview else "_sv"
    base_tag = _strip_view_suffix(str(paths_cfg.get("active_model_tag", "default")))
    return f"{base_tag}{suffix}"


def _resolve_cfg_paths_anchored(cfg: Dict[str, Any], config_path: Path) -> Dict[str, Path]:
    """Resolve config paths anchored to `config_path.parent` using `robust_resolve`."""
    cfg_copy = json.loads(json.dumps(cfg))
    cfg_copy.setdefault("paths", {})["config_path"] = str(config_path.resolve())
    cfg_dir = config_path.resolve().parent

    p = cfg_copy.get("paths") or {}
    for key in ("analysis_root", "raw_root", "projects_root", "calibration_root", "model_dir"):
        if p.get(key):
            p[key] = str(robust_resolve(str(p[key]), config_dir=cfg_dir))
    if isinstance(p.get("analysis_roots"), dict):
        p["analysis_roots"] = {
            k: str(robust_resolve(str(v), config_dir=cfg_dir))
            for k, v in p["analysis_roots"].items()
        }
    if not p.get("analysis_root") and not p.get("analysis_roots"):
        p["analysis_root"] = str(cfg_dir)

    resolved = resolve_paths(cfg_copy)
    resolved["config_path"] = config_path.resolve()
    resolved["workspace_dir"] = cfg_dir
    return resolved


def _default_config_skeleton(analysis_root: Path) -> Dict[str, Any]:
    cfg = load_config_template(REPO_ROOT)
    cfg.setdefault("paths", {})
    cfg["paths"]["analysis_root"] = str(analysis_root.resolve())
    cfg["paths"]["projects_root"] = str((analysis_root.resolve() / "projects"))
    cfg["paths"].setdefault("active_model_tag", "default")
    cfg.setdefault("sync", {"mode": "aol_tsv"})
    return cfg


def _validate_config_payload(cfg: Dict[str, Any]) -> None:
    cameras = cfg.get("cameras")
    if cameras is not None:
        if not isinstance(cameras, list) or not cameras or any(not str(c).strip() for c in cameras):
            raise HTTPException(status_code=400, detail="'cameras' must be a non-empty list of camera identifiers.")
        ref = cfg.get("reference_camera")
        if ref and ref not in cameras:
            raise HTTPException(
                status_code=400,
                detail=f"reference_camera '{ref}' must be listed in cameras {cameras}.",
            )

    bps = cfg.get("bodyparts")
    if bps is not None:
        if not isinstance(bps, list) or not bps or any(not str(b).strip() for b in bps):
            raise HTTPException(status_code=400, detail="'bodyparts' must be a non-empty list of keypoint names.")

    tri = (cfg.get("anipose") or {}).get("triangulation") or {}
    if "score_threshold" in tri and tri["score_threshold"] is not None:
        try:
            st = float(tri["score_threshold"])
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="score_threshold must be numeric.") from exc
        if not 0.0 <= st <= 1.0:
            raise HTTPException(status_code=400, detail="score_threshold must lie within [0.0, 1.0].")

    sync = cfg.get("sync")
    if isinstance(sync, dict) and sync.get("mode"):
        if sync["mode"] not in {"aol_tsv", "bonsai_tsv", "generic_table", "video_only"}:
            raise HTTPException(
                status_code=400,
                detail="sync.mode must be 'aol_tsv', 'bonsai_tsv', 'generic_table', or 'video_only'.",
            )


def _render_calibration_toml(req: CalibrationConfigRequest, cameras: List[str]) -> str:
    cam_tokens = ", ".join(f'"{c}"' for c in cameras)
    rows = int(req.board_size[0]) if len(req.board_size) >= 1 else 6
    cols = int(req.board_size[1]) if len(req.board_size) >= 2 else 9
    btype = req.board_type.strip().lower()
    if btype not in {"checkerboard", "charuco"}:
        raise HTTPException(status_code=400, detail="board_type must be 'checkerboard' or 'charuco'.")

    lines = [
        "nesting = 0",
        "",
        "[calibration]",
        f'board_type = "{btype}"',
        f"board_size = [{rows}, {cols}]",
        f"board_square_side_length = {float(req.board_square_side_length)}",
    ]
    if btype == "charuco":
        lines.extend(
            [
                f"board_marker_length = {float(req.board_marker_length)}",
                f"board_marker_bits = {int(req.board_marker_bits)}",
                f"board_dict_number = {int(req.board_dict_number)}",
            ]
        )
    lines.extend(
        [
            f"fisheye = {'true' if req.fisheye else 'false'}",
            "",
            "[cameras]",
            f"names = [{cam_tokens}]",
            "",
        ]
    )
    return "\n".join(lines)


# ==============================================================================
# Application Factory
# ==============================================================================


def create_app(
    default_config: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> FastAPI:
    """Construct the Behavior Pipeline FastAPI web application."""
    app = FastAPI(
        title="Behavior Pipeline Multicam Web Platform",
        version="0.1.0",
        description="Operational control plane for multi-camera 3D animal behavior tracking.",
    )

    db = WebDatabase(db_path=db_path)
    hub = EventHub()
    jobs = JobManager(db=db, hub=hub)
    backlog_stop_events: Dict[str, threading.Event] = {}
    backlog_lock = threading.Lock()
    cleanup_audits: Dict[str, Any] = {}
    cleanup_lock = threading.Lock()

    app_state: Dict[str, Optional[Path]] = {"active_config": None}
    if default_config is not None:
        cand = Path(default_config)
        if cand.exists():
            resolved_default = cand.resolve()
            app_state["active_config"] = resolved_default
            db.register_project(resolved_default)

    app.state.db = db
    app.state.hub = hub
    app.state.jobs = jobs
    app.state.app_state = app_state
    app.state.browser_connections = 0
    app.state.browser_idle_since = None

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _resolve_active_config(explicit: Optional[str] = None, *, mutate_active: bool = False) -> Path:
        if explicit:
            p = Path(explicit).expanduser().resolve()
            if not p.exists():
                raise HTTPException(status_code=404, detail=f"config.yml not found: {p}")
            if mutate_active or app_state["active_config"] is None or not app_state["active_config"].exists():
                app_state["active_config"] = p
            return p
        if app_state["active_config"] and app_state["active_config"].exists():
            return app_state["active_config"]
        cwd_cfg = (Path.cwd() / "config.yml").resolve()
        if cwd_cfg.exists():
            app_state["active_config"] = cwd_cfg
            return cwd_cfg
        projects = db.list_projects()
        for proj in projects:
            cand = Path(proj["config_path"])
            if cand.exists():
                app_state["active_config"] = cand.resolve()
                return app_state["active_config"]
        raise HTTPException(
            status_code=400,
            detail="No active config.yml loaded. Open or initialize a project configuration first.",
        )

    def _build_config_snapshot(cfg_path: Path) -> Dict[str, Any]:
        cfg = _read_yaml_config(cfg_path)
        init_dynamic_steps(cfg)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        tag = _effective_prediction_tag(cfg)
        return {
            "config_path": str(cfg_path.resolve()),
            "config": cfg,
            "resolved_paths": {k: str(v) if v is not None else None for k, v in paths_map.items()},
            "effective_model_tag": tag,
            "virtual_cameras": adapters.get_virtual_cameras_dict(cfg),
            "sync": adapters.get_sync_spec_dict(cfg),
            "phases": {k: list(v) for k, v in PHASE_STEPS.items()},
            "interactive_steps": sorted(INTERACTIVE_STEPS),
            "repeatable_steps": sorted(REPEATABLE_STEPS),
            "tag_steps": sorted(TAG_STEPS),
        }

    # -- Shell & Health --------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html is missing.")
        return FileResponse(index_file, headers={"Cache-Control": "no-cache"})

    @app.get("/api/health")
    def get_health() -> Dict[str, Any]:
        active = app_state["active_config"]
        return {
            "status": "ok",
            "active_config": str(active) if active and active.exists() else None,
            "peer_modules": adapters.peer_module_status(),
        }

    # -- WebSocket Event Stream ------------------------------------------------

    @app.websocket("/ws/events")
    async def websocket_events(ws: WebSocket) -> None:
        async def send_events(queue: asyncio.Queue) -> None:
            await ws.send_json(
                {
                    "type": "hello",
                    "active_config": str(app_state["active_config"]) if app_state["active_config"] else None,
                }
            )
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=20.0)
                    await ws.send_json(event)
                except asyncio.TimeoutError:
                    await ws.send_json({"type": "heartbeat"})

        async def wait_for_disconnect() -> None:
            async for _ in ws.iter_text():
                pass

        await ws.accept()
        app.state.browser_connections += 1
        app.state.browser_idle_since = None
        sub = hub.subscribe()
        sender = asyncio.create_task(send_events(sub[1]))
        receiver = asyncio.create_task(wait_for_disconnect())
        try:
            done, _ = await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, OSError):
            pass
        finally:
            app.state.browser_connections -= 1
            if app.state.browser_connections == 0:
                app.state.browser_idle_since = time.monotonic()
            hub.unsubscribe(sub)
            sender.cancel()
            receiver.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)

    # -- Workspace & Filesystem Browser ----------------------------------------

    @app.get("/api/fs/browse")
    def browse_filesystem(
        path: Optional[str] = Query(default=None),
        include_hidden: bool = Query(default=False),
        include_videos: bool = Query(default=False),
    ) -> Dict[str, Any]:
        if path:
            target = Path(path).expanduser()
        elif app_state["active_config"]:
            target = app_state["active_config"].parent
        else:
            target = Path.cwd()

        try:
            if target.is_file():
                target = target.parent
            target = target.resolve()
            children = list(target.iterdir())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=f"Permission denied: {target}") from exc
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise HTTPException(status_code=404, detail=f"Directory not found: {target}") from exc
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"Cannot resolve path: {exc}") from exc

        roots: List[Dict[str, str]] = [
            {"label": "Current Working Directory", "path": str(Path.cwd().resolve())},
            {"label": "Home Directory", "path": str(Path.home().resolve())},
        ]
        if Path("/mnt/c").is_dir():
            roots.append({"label": "Windows C: (/mnt/c)", "path": "/mnt/c"})
        if os.name == "nt":
            for drv in ("C:\\", "D:\\", "E:\\"):
                if Path(drv).exists():
                    roots.append({"label": f"Drive {drv}", "path": drv})

        entries: List[Dict[str, Any]] = []
        video_exts = {".mp4", ".avi", ".mkv", ".mov"}

        def has_config(directory: Path, name: str) -> bool:
            try:
                return (directory / name).exists()
            except OSError:
                return False

        video_count_here = 0
        for child in children:
            if not include_hidden and child.name.startswith("."):
                continue
            try:
                mode = child.stat().st_mode
            except OSError:
                # Windows drive roots can contain entries which WSL cannot stat.
                continue
            if stat.S_ISREG(mode):
                if child.suffix.lower() in video_exts:
                    video_count_here += 1
                    if include_videos:
                        entries.append(
                            {
                                "name": child.name,
                                "path": str(child),
                                "kind": "file",
                                "file_type": "video",
                            }
                        )
                elif child.name in ("config.yml", "config.yaml", "config.toml", "calibration.toml"):
                    entries.append(
                        {
                            "name": child.name,
                            "path": str(child),
                            "kind": "file",
                        }
                    )
                continue
            if stat.S_ISDIR(mode):
                entries.append(
                    {
                        "name": child.name,
                        "path": str(child),
                        "kind": "dir",
                        "has_config_yml": has_config(child, "config.yml"),
                        "has_config_toml": has_config(child, "config.toml"),
                    }
                )

        entries.sort(key=lambda entry: (entry["kind"] != "dir", entry["name"].lower()))
        parent = str(target.parent) if target.parent != target else None
        return {
            "current_path": str(target),
            "parent_path": parent,
            "has_config_yml": has_config(target, "config.yml"),
            "video_count": video_count_here,
            "roots": roots,
            "entries": entries,
        }

    @app.get("/api/projects")
    def list_projects() -> Dict[str, Any]:
        return {
            "active_config": str(app_state["active_config"]) if app_state["active_config"] else None,
            "projects": db.list_projects(),
        }

    @app.post("/api/projects/open")
    def open_or_create_project(req: OpenProjectRequest) -> Dict[str, Any]:
        raw = Path(req.config_path).expanduser()
        if raw.exists() and raw.is_dir():
            cfg_path = (raw / "config.yml").resolve()
        elif raw.suffix.lower() in (".yml", ".yaml"):
            cfg_path = raw.resolve()
        else:
            cfg_path = (raw / "config.yml").resolve()

        if not cfg_path.exists():
            if not req.create_if_missing:
                raise HTTPException(
                    status_code=404,
                    detail=f"config.yml does not exist at {cfg_path}. Enable initialization to create a new project.",
                )
            analysis_dir = Path(req.analysis_root).expanduser().resolve() if req.analysis_root else cfg_path.parent
            analysis_dir.mkdir(parents=True, exist_ok=True)
            cfg_data = _default_config_skeleton(analysis_dir)
            with edit_config(cfg_path, initial=cfg_data):
                pass

        snapshot = _build_config_snapshot(cfg_path)
        app_state["active_config"] = cfg_path
        project_row = db.register_project(
            cfg_path,
            name=req.name,
            analysis_root=snapshot["resolved_paths"].get("analysis_root"),
        )
        return {"project": project_row, **snapshot}

    @app.get("/api/config")
    def get_config(config_path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(config_path)
        return _build_config_snapshot(cfg_path)

    @app.put("/api/config")
    def save_config(req: SaveConfigRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        with edit_config(cfg_path) as config:
            if req.baseline is None:
                config.update(req.config)
            else:
                _merge_config_edits(config, req.baseline, req.config)
            _validate_config_payload(config)
        snapshot = _build_config_snapshot(cfg_path)
        db.register_project(
            cfg_path,
            analysis_root=snapshot["resolved_paths"].get("analysis_root"),
        )
        return snapshot

    @app.post("/api/config/active-run")
    def update_active_run(req: ActiveRunRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        with edit_config(cfg_path) as cfg:
            cfg.setdefault("paths", {})
            if req.active_analysis_root is not None:
                if str(req.active_analysis_root).strip():
                    cfg["paths"]["active_analysis_root"] = str(req.active_analysis_root).strip()
                else:
                    cfg["paths"].pop("active_analysis_root", None)
            if req.active_model_tag is not None:
                cfg["paths"]["active_model_tag"] = _strip_view_suffix(req.active_model_tag)
                cfg["paths"].pop("model_tag", None)
            if req.multiview is not None:
                cfg.setdefault("lightning_pose", {})["multiview"] = bool(req.multiview)
                cfg["paths"].pop("model_tag", None)
            if req.selected_trials is not None:
                if req.selected_trials:
                    cfg["paths"]["selected_trials"] = list(req.selected_trials)
                    cfg["paths"].pop("trial_scope", None)
                else:
                    cfg["paths"].pop("selected_trials", None)
                    cfg["paths"]["trial_scope"] = []
        return _build_config_snapshot(cfg_path)

    # -- Rig, Trials, Virtual Cameras, Ingest & Calibration -------------------

    @app.get("/api/trials")
    def get_trials(
        config_path: Optional[str] = Query(default=None),
        source_root: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        if source_root:
            cfg: Dict[str, Any] = {}
            cfg_dir: Optional[Path] = None
            try:
                cfg_path = _resolve_active_config(config_path)
                cfg = _read_yaml_config(cfg_path)
                cfg_dir = cfg_path.parent
            except HTTPException:
                if config_path:
                    raise
            src = robust_resolve(source_root, config_dir=cfg_dir) if cfg_dir else Path(source_root).expanduser().resolve()
            req_date = bool((cfg.get("conversion") or {}).get("require_date_hierarchy", False))
            cameras = list(cfg.get("cameras") or [])
            discovered = adapters.discover_source_trials(
                [src],
                require_date_hierarchy=req_date,
                camera_names=cameras or None,
            )
            return {
                "mode": "source_preview",
                "root": str(src),
                "trials": discovered,
                "total_trials": len(discovered),
            }

        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        cameras = list(cfg.get("cameras") or [])

        analysis_root = paths_map["analysis_root"]
        tag = _effective_prediction_tag(cfg)
        configured = get_configured_trial_dirs(analysis_root, cfg, strict=False) if analysis_root.exists() else []
        all_raw = get_trial_dirs(analysis_root) if analysis_root.exists() else []
        configured_set = {t.resolve() for t in configured}

        from behavior_pipeline.pipeline.preflight import current_preflight
        trial_rows: List[Dict[str, Any]] = []
        pose3d_ready_count = 0
        checked_freshness = {}
        try:
            locations = load_workspace_locations(analysis_root)
        except (ValueError, OSError):
            locations = {}

        for tdir in all_raw:
            is_selected = tdir.resolve() in configured_set
            failed_sentinel = tdir / ".preflight_failed"
            is_failed = failed_sentinel.exists()
            try:
                rel_path = tdir.resolve().relative_to(analysis_root.resolve()).as_posix()
            except ValueError:
                rel_path = tdir.name

            mp4s = sorted(p.name for p in tdir.glob("*.mp4"))
            cam_videos: Dict[str, Optional[str]] = {}
            for cam in cameras:
                vp = adapters.resolve_camera_video(tdir, cam, cfg)
                cam_videos[cam] = str(vp) if vp else None

            pred_dir = trial_pred_dir(tdir, tag)
            p2d = trial_pose2d_dir(tdir, tag)
            has_p2d_any = p2d.exists() and any(p2d.glob("*.h5"))
            if cameras:
                has_preds = pred_dir.exists() and all(
                    (pred_dir / f"{c}.csv").is_file() or any(pred_dir.glob(f"model_*/{c}.csv"))
                    for c in cameras
                )
                has_eks = pred_dir.exists() and all((pred_dir / f"{c}_eks.csv").is_file() for c in cameras)
                has_p2d = p2d.exists() and all(
                    (p2d / f"{c}_eks.h5").is_file() or (p2d / f"{c}.h5").is_file()
                    for c in cameras
                )
            else:
                has_preds = pred_dir.exists() and (
                    any(pred_dir.glob("model_*/*.csv")) or any(f for f in pred_dir.glob("*.csv") if not f.name.endswith("_eks.csv"))
                )
                has_eks = pred_dir.exists() and any(pred_dir.glob("*_eks.csv"))
                has_p2d = has_p2d_any
            p3d = trial_pose3d_dir(tdir, tag)
            pose3d_files = [file for file in sorted(p3d.glob("*.csv")) if file.is_file() and file.stat().st_size > 0]
            from behavior_pipeline.compute.ssh_sync import has_valid_pose3d_csv

            has_p3d = has_valid_pose3d_csv(tdir, tag, cfg=cfg, locations=locations, workspace_paths=paths_map)
            if is_selected and not is_failed and has_p3d:
                pose3d_ready_count += 1

            verification = {} if is_failed else current_preflight(tdir, cfg)
            sync_ready = (verification.get("status") in {"timestamps_verified", "repair_verified"}
                          or verification.get("acquisition_sync") == "externally_confirmed")

            trial_rows.append(
                {
                    "name": tdir.name,
                    "trial_dir": str(tdir.resolve()),
                    "relative_path": rel_path,
                    "selected": is_selected,
                    "preflight_failed": is_failed,
                    "preflight_verification": verification,
                    "preflight_error": failed_sentinel.read_text(encoding="utf-8", errors="replace").strip() if is_failed else None,
                    "mp4_files": mp4s,
                    "camera_videos": cam_videos,
                    "pose_3d_freshness": {file.name: freshness(file, cfg, checked_freshness, locations=locations,
                                                                          workspace_paths=paths_map)
                                          for file in pose3d_files},
                    "matrix": {
                        "mp4": bool(mp4s),
                        "preflight": "failed" if is_failed else ("ready" if sync_ready else "unverified"),
                        "predictions": bool(has_preds),
                        "eks": bool(has_eks),
                        "pose_2d": bool(has_p2d),
                        "pose_2d_partial": bool(has_p2d_any),
                        "pose_3d": bool(has_p3d),
                    },
                }
            )

        return {
            "mode": "analysis_root",
            "analysis_root": str(analysis_root),
            "model_tag": tag,
            "trials": trial_rows,
            "configured_count": len(configured),
            "pose3d_ready_count": pose3d_ready_count,
        }

    @app.get("/api/sync/inspect")
    def inspect_sync_files(
        source_root: Optional[str] = Query(default=None),
        config_path: Optional[str] = Query(default=None),
        cameras: Optional[str] = Query(default=None),
        pattern: Optional[str] = Query(default=None),
        sample_file: Optional[str] = Query(default=None),
        delimiter: Optional[str] = Query(default=None),
        frame_col: Optional[str] = Query(default=None),
        timestamp_col: Optional[str] = Query(default=None),
        time_unit: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {}
        cfg_dir: Optional[Path] = None
        paths_map: Dict[str, Path] = {}
        try:
            cfg_path = _resolve_active_config(config_path)
            cfg = _read_yaml_config(cfg_path)
            cfg_dir = cfg_path.parent
            paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        except HTTPException:
            if config_path:
                raise

        if source_root:
            src = robust_resolve(source_root, config_dir=cfg_dir) if cfg_dir else Path(source_root).expanduser().resolve()
        elif paths_map.get("analysis_root"):
            src = paths_map["analysis_root"]
        else:
            raise HTTPException(status_code=400, detail="Provide source_root or open a workspace configuration.")

        if cameras is not None:
            cam_list = [c.strip() for c in re.split(r"[,;\r\n]+", cameras) if c.strip()]
        else:
            cam_list = list(cfg.get("cameras") or [])
        return adapters.inspect_sync_directory(
            src,
            camera_names=cam_list or None,
            selected_pattern=pattern,
            selected_file=sample_file,
            delimiter=delimiter,
            frame_col=frame_col if frame_col is not None else "auto",
            timestamp_col=timestamp_col if timestamp_col is not None else "auto",
            time_unit=time_unit,
        )

    def _resolve_requested_video(
        video_path: Optional[str],
        config_path: Optional[str],
        trial_dir: Optional[str],
        camera: Optional[str],
    ) -> Path:
        if video_path:
            vp = Path(video_path).expanduser().resolve()
            if not vp.exists():
                raise HTTPException(status_code=404, detail=f"Video file not found: {vp}")
            if vp.is_dir():
                cam = camera or "SideCam"
                found = adapters.resolve_camera_video(vp, cam, {})
                if found is None:
                    for ext in (".mp4", ".avi", ".mkv", ".mov"):
                        matches = sorted(vp.glob(f"*{ext}"))
                        if matches:
                            found = matches[0]
                            break
                if found is None:
                    raise HTTPException(status_code=404, detail=f"No video files found in directory: {vp}")
                return found
            return vp
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        cam = camera or cfg.get("reference_camera") or (cfg.get("cameras") or ["SideCam"])[0]
        if trial_dir:
            tdir = Path(trial_dir).expanduser().resolve()
        else:
            trials = get_configured_trial_dirs(paths_map["analysis_root"], cfg, strict=False)
            if not trials:
                raise HTTPException(status_code=404, detail="No trial directories available for video preview.")
            tdir = trials[0]
        found = adapters.resolve_camera_video(tdir, cam, cfg)
        if found is None or not found.exists():
            raise HTTPException(status_code=404, detail=f"No video found for camera '{cam}' in {tdir}")
        return found

    @app.get("/api/video/info")
    def get_video_info(
        video_path: Optional[str] = Query(default=None),
        config_path: Optional[str] = Query(default=None),
        trial_dir: Optional[str] = Query(default=None),
        camera: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        vp = _resolve_requested_video(video_path, config_path, trial_dir, camera)
        try:
            return adapters.probe_video_info(vp)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/video/frame")
    def get_video_frame_jpeg(
        video_path: Optional[str] = Query(default=None),
        config_path: Optional[str] = Query(default=None),
        trial_dir: Optional[str] = Query(default=None),
        camera: Optional[str] = Query(default=None),
        frame_index: int = Query(default=0, ge=0),
        crop: Optional[str] = Query(default=None),
        flip_h: bool = Query(default=False),
        flip_v: bool = Query(default=False),
    ) -> Response:
        vp = _resolve_requested_video(video_path, config_path, trial_dir, camera)
        crop_tuple: Optional[Tuple[int, int, int, int]] = None
        if crop:
            parts = [p.strip() for p in crop.split(",") if p.strip()]
            if len(parts) != 4:
                raise HTTPException(status_code=400, detail="crop must contain 4 comma-separated integers: x1,y1,x2,y2")
            try:
                vals = [int(float(v)) for v in parts]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="crop coordinates must be numeric.") from exc
            if vals[2] <= vals[0] or vals[3] <= vals[1]:
                raise HTTPException(status_code=400, detail="crop requires x2 > x1 and y2 > y1.")
            crop_tuple = (vals[0], vals[1], vals[2], vals[3])

        try:
            info = adapters.probe_video_info(vp)
            vid_w = int(info.get("width") or 0)
            vid_h = int(info.get("height") or 0)
            vid_frames = int(info.get("frame_count") or 0)
            clamped_frame = max(0, min(int(frame_index), vid_frames - 1)) if vid_frames > 0 else max(0, int(frame_index))
            if crop_tuple is not None and vid_w > 0 and vid_h > 0:
                cx1 = max(0, min(crop_tuple[0], vid_w - 1))
                cy1 = max(0, min(crop_tuple[1], vid_h - 1))
                cx2 = max(cx1 + 1, min(crop_tuple[2], vid_w))
                cy2 = max(cy1 + 1, min(crop_tuple[3], vid_h))
                crop_tuple = (cx1, cy1, cx2, cy2)
            jpeg = adapters.extract_preview_frame_jpeg(
                video_path=vp,
                frame_index=clamped_frame,
                crop=crop_tuple,
                flip_horizontal=flip_h,
                flip_vertical=flip_v,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        headers = {
            "Cache-Control": "no-store",
            "X-Video-Width": str(info.get("width", 0)),
            "X-Video-Height": str(info.get("height", 0)),
            "X-Video-Frames": str(info.get("frame_count", 0)),
        }
        return Response(content=jpeg, media_type="image/jpeg", headers=headers)

    @app.post("/api/virtual-cameras/save")
    def save_virtual_cameras(req: SaveVirtualCamerasRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        with edit_config(cfg_path) as cfg:

            cleaned_vc: Dict[str, Dict[str, Any]] = {}
            for view_name, spec in (req.virtual_cameras or {}).items():
                vname = str(view_name).strip()
                if not vname:
                    continue
                src_cam = str(spec.get("source_camera") or vname).strip()
                crop_raw = spec.get("crop")
                crop_clean: Optional[List[int]] = None
                if crop_raw is not None:
                    if not isinstance(crop_raw, (list, tuple)) or len(crop_raw) != 4:
                        raise HTTPException(status_code=400, detail=f"Virtual view '{vname}' crop must have 4 integers [x1, y1, x2, y2].")
                    coords = [int(round(float(c))) for c in crop_raw]
                    if coords[0] < 0 or coords[1] < 0 or coords[2] <= coords[0] or coords[3] <= coords[1]:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Virtual view '{vname}' crop {coords} must satisfy 0 <= x1 < x2 and 0 <= y1 < y2.",
                        )
                    crop_clean = coords
                cleaned_vc[vname] = {
                    "source_camera": src_cam,
                    "crop": crop_clean,
                    "flip_horizontal": bool(spec.get("flip_horizontal", False)),
                    "flip_vertical": bool(spec.get("flip_vertical", False)),
                }

            cfg["virtual_cameras"] = cleaned_vc

            # Synchronize legacy `preprocess` block when SideCam / MirrorSideCam are configured
            if "SideCam" in cleaned_vc or "MirrorSideCam" in cleaned_vc:
                pre = dict(cfg.get("preprocess") or {})
                if "SideCam" in cleaned_vc and cleaned_vc["SideCam"].get("crop"):
                    pre["direct_crop"] = list(cleaned_vc["SideCam"]["crop"])
                if "MirrorSideCam" in cleaned_vc:
                    if cleaned_vc["MirrorSideCam"].get("crop"):
                        pre["mirror_crop"] = list(cleaned_vc["MirrorSideCam"]["crop"])
                    pre["mirror_flip"] = bool(cleaned_vc["MirrorSideCam"].get("flip_horizontal", True))
                if pre:
                    cfg["preprocess"] = pre

            if req.sync_cameras_list:
                cams = list(cfg.get("cameras") or [])
                for vname, spec in cleaned_vc.items():
                    if spec["source_camera"] not in cams:
                        cams.append(spec["source_camera"])
                    if vname not in cams:
                        cams.append(vname)
                if cams:
                    cfg["cameras"] = cams
                    if not cfg.get("reference_camera") or cfg["reference_camera"] not in cams:
                        cfg["reference_camera"] = cams[0]

        return _build_config_snapshot(cfg_path)

    @app.post("/api/ingest")
    def trigger_ingest(req: IngestRequest) -> Dict[str, Any]:
        cfg_path: Optional[Path] = None
        if req.config_path:
            p = Path(req.config_path).expanduser()
            if p.exists():
                cfg_path = p.resolve()
        elif app_state["active_config"] and app_state["active_config"].exists():
            cfg_path = app_state["active_config"]

        out_dir = req.output_dir
        if not out_dir and cfg_path:
            out_dir = str(cfg_path.parent)
        if not out_dir:
            raise HTTPException(status_code=400, detail="output_dir is required for ingestion.")

        cli_args: List[str] = ["ingest", "--output", str(Path(out_dir).expanduser().resolve())]
        if cfg_path and not req.convert_only:
            cli_args.extend(["--config", str(cfg_path)])
        if req.calibration_source:
            cli_args.extend(["--calibration-source", str(Path(req.calibration_source).expanduser().resolve())])
            if req.calibration_root:
                destination = robust_resolve(req.calibration_root, config_dir=cfg_path.parent if cfg_path else None)
                cli_args.extend(["--calibration-dir", str(destination)])
            if req.reset_board_config:
                cli_args.append("--reset-board-config")
        else:
            if not req.dropzones:
                raise HTTPException(status_code=400, detail="Specify at least one --dropzone directory or --calibration-source.")
            cli_args.extend(["--dropzone", *[str(Path(d).expanduser().resolve()) for d in req.dropzones]])
            cli_args.extend(
                [
                    "--workers",
                    str(int(req.workers)),
                    "--crf",
                    str(int(req.crf)),
                    "--gop",
                    str(int(req.gop)),
                    "--preset",
                    req.preset,
                ]
            )
            cli_args.append("--smart-sync" if req.smart_sync else "--no-smart-sync")
            cli_args.append("--flexible-layout" if req.flexible_layout else "--no-flexible-layout")
            if req.convert_only:
                cli_args.append("--convert-only")

        if req.force:
            cli_args.append("--force")

        job = jobs.start_cli_job(
            kind="ingest_calibration" if req.calibration_source else "ingest",
            cli_args=cli_args,
            config_path=cfg_path,
            cwd=cfg_path.parent if cfg_path else Path.cwd(),
            summary={"output_dir": out_dir, "calibration": bool(req.calibration_source)},
        )
        return {"job": job}

    @app.get("/api/calibration/config")
    def get_calibration_config(config_path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        calib_root = paths_map["calibration_root"]
        if calib_root == cfg_path.parent and not (calib_root / "config.toml").exists():
            calib_root = paths_map["analysis_root"] / "calibration"
        toml_path = calib_root / "config.toml"
        content = toml_path.read_text(encoding="utf-8") if toml_path.exists() else ""
        return {
            "calibration_root": str(calib_root),
            "config_toml_path": str(toml_path),
            "exists": toml_path.exists(),
            "calibrated": _calibration_is_ready(calib_root, paths_map["analysis_root"], cfg),
            "content": content,
            "cameras": list(cfg.get("cameras") or []),
        }

    @app.post("/api/calibration/config")
    def save_calibration_config(req: CalibrationConfigRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        with edit_config(cfg_path) as cfg:
            paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)

            if req.calibration_root:
                calib_root = robust_resolve(req.calibration_root, config_dir=cfg_path.parent)
            else:
                calib_root = paths_map["analysis_root"] / "calibration"

            calib_root.mkdir(parents=True, exist_ok=True)
            (calib_root / "calibration").mkdir(parents=True, exist_ok=True)
            cams = list(req.cameras or cfg.get("cameras") or ["FaceCam", "FrontCam", "SideCam"])
            toml_text = _render_calibration_toml(req, cams)
            toml_path = calib_root / "config.toml"
            with atomic_destination(toml_path) as staged:
                staged.write_text(toml_text, encoding="utf-8")

            cfg.setdefault("paths", {})["calibration_root"] = str(calib_root.resolve())
        return {
            "calibration_root": str(calib_root.resolve()),
            "config_toml_path": str(toml_path.resolve()),
            "content": toml_text,
        }

    # -- Multi-Camera Synchronized Annotator & Active Learning -----------------

    def _build_labeling_trial_catalog(
        analysis_root: Path,
        cfg: Dict[str, Any],
        sessions: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Optional[List[str]]]:
        from behavior_pipeline.pipeline.native_extractor import _disambiguated_trial_labels
        from behavior_pipeline.pipeline.preflight import current_preflight

        raw_labeling_sel = (cfg.get("annotation") or {}).get("labeling_trials")
        explicit_labeling: Optional[List[str]] = (
            [str(item).strip() for item in raw_labeling_sel if str(item).strip()]
            if isinstance(raw_labeling_sel, list)
            else None
        )
        if not analysis_root.is_dir():
            return [], explicit_labeling

        all_raw = get_trial_dirs(analysis_root)
        if not all_raw:
            return [], explicit_labeling

        disambiguated = _disambiguated_trial_labels(all_raw, analysis_root)
        configured_tracking = {
            t.resolve() for t in get_configured_trial_dirs(analysis_root, cfg, strict=False)
        }
        if explicit_labeling is not None:
            subset_cfg = {
                **cfg,
                "paths": {
                    **(cfg.get("paths") or {}),
                    "selected_trials": list(explicit_labeling),
                },
            }
            labeling_set = {
                t.resolve() for t in get_configured_trial_dirs(analysis_root, subset_cfg, strict=False)
            }
        else:
            labeling_set = set(configured_tracking)

        non_outlier_by_rel: Dict[str, Dict[str, Any]] = {}
        non_outlier_by_sid: Dict[str, Dict[str, Any]] = {}
        for sess in sessions:
            if sess.get("is_outlier"):
                continue
            s_rel = str(sess.get("trial_rel_path") or "").strip()
            s_id = str(sess.get("session_id") or "").strip()
            if s_rel and s_rel not in non_outlier_by_rel:
                non_outlier_by_rel[s_rel] = sess
            if s_id and s_id not in non_outlier_by_sid:
                non_outlier_by_sid[s_id] = sess

        rows: List[Dict[str, Any]] = []
        for tdir in all_raw:
            resolved_td = tdir.resolve()
            failed_sentinel = tdir / ".preflight_failed"
            is_failed = failed_sentinel.exists()
            try:
                rel_path = resolved_td.relative_to(analysis_root.resolve()).as_posix()
            except ValueError:
                rel_path = tdir.name
            label = disambiguated.get(tdir) or disambiguated.get(resolved_td) or tdir.name
            matched_sess = non_outlier_by_rel.get(rel_path) or non_outlier_by_sid.get(label)
            if matched_sess is None and tdir.name not in disambiguated.values():
                matched_sess = non_outlier_by_sid.get(tdir.name)

            verification = {} if is_failed else current_preflight(tdir, cfg)
            sync_verified = (
                verification.get("status") in {"timestamps_verified", "repair_verified"}
                or verification.get("acquisition_sync") == "externally_confirmed"
            )
            labeled_by_cam = (matched_sess or {}).get("labeled_frames_by_camera") or {}
            rows.append(
                {
                    "name": tdir.name,
                    "label": label,
                    "relative_path": rel_path,
                    "preflight_failed": is_failed,
                    "preflight_error": (
                        failed_sentinel.read_text(encoding="utf-8", errors="replace").strip()
                        if is_failed
                        else None
                    ),
                    "sync_verified": bool(sync_verified),
                    "selected_for_tracking": resolved_td in configured_tracking,
                    "selected_for_labeling": (not is_failed) and (resolved_td in labeling_set),
                    "session_id": str((matched_sess or {}).get("session_id") or label),
                    "extracted_frames": int((matched_sess or {}).get("total_frames") or 0),
                    "labeled_frames": int(max(labeled_by_cam.values(), default=0)),
                }
            )
        return rows, explicit_labeling

    def _validate_and_persist_labeling_trials(
        cfg_path: Path,
        raw_trials: Optional[List[str]],
    ) -> Dict[str, Any]:
        if raw_trials is not None:
            cleaned = list(dict.fromkeys(str(item).strip() for item in raw_trials if str(item).strip()))
            if not cleaned:
                raise HTTPException(
                    status_code=400,
                    detail="Select at least one eligible trial for training and labeling.",
                )
            cfg_preview = _read_yaml_config(cfg_path)
            paths_preview = _resolve_cfg_paths_anchored(cfg_preview, cfg_path)
            analysis_preview = paths_preview["analysis_root"]
            if analysis_preview.is_dir() and get_trial_dirs(analysis_preview):
                check_cfg = {
                    **cfg_preview,
                    "paths": {
                        **(cfg_preview.get("paths") or {}),
                        "selected_trials": list(cleaned),
                    },
                }
                matched_dirs = get_configured_trial_dirs(analysis_preview, check_cfg, strict=False)
                if not matched_dirs:
                    raise HTTPException(
                        status_code=400,
                        detail="None of the selected training trials matched verified trial folders in the active dataset.",
                    )
            with edit_config(cfg_path) as cfg_mut:
                cfg_mut.setdefault("annotation", {})["labeling_trials"] = cleaned
        else:
            with edit_config(cfg_path) as cfg_mut:
                ann_block = cfg_mut.get("annotation")
                if isinstance(ann_block, dict):
                    ann_block.pop("labeling_trials", None)
        return _read_yaml_config(cfg_path)

    def _anchored_annotator_cfg(cfg: Dict[str, Any], paths_map: Dict[str, Path]) -> Dict[str, Any]:
        return {
            **cfg,
            "paths": {
                **(cfg.get("paths") or {}),
                "analysis_root": str(paths_map["analysis_root"]),
            },
        }

    @app.post("/api/annotator/trials")
    def update_annotator_trials(req: SaveLabelingTrialsRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        cfg = _validate_and_persist_labeling_trials(cfg_path, req.trials)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        sessions = adapters.list_annotation_sessions(
            paths_map["projects_root"], _anchored_annotator_cfg(cfg, paths_map)
        )
        available_trials, labeling_trials = _build_labeling_trial_catalog(
            paths_map["analysis_root"], cfg, sessions
        )
        return {
            "ok": True,
            "sessions": sessions,
            "available_trials": available_trials,
            "labeling_trials": labeling_trials,
        }

    @app.post("/api/annotator/extract")
    def extract_annotator_frames(req: ExtractFramesRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        if req.trials is not None:
            cfg = _validate_and_persist_labeling_trials(cfg_path, req.trials)
        else:
            cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        extract_cfg = copy.deepcopy(cfg)
        requested_extract_subset = (
            req.extract_only_trials
            if req.extract_only_trials is not None
            else (cfg.get("annotation") or {}).get("labeling_trials")
        )
        if isinstance(requested_extract_subset, list) and requested_extract_subset:
            subset_probe = {
                **cfg,
                "paths": {
                    **(cfg.get("paths") or {}),
                    "selected_trials": list(requested_extract_subset),
                },
            }
            if paths_map["analysis_root"].is_dir() and get_configured_trial_dirs(
                paths_map["analysis_root"], subset_probe, strict=False
            ):
                extract_cfg.setdefault("paths", {})["selected_trials"] = list(requested_extract_subset)
        try:
            summary = adapters.extract_synchronized_all_cameras(
                analysis_root=paths_map["analysis_root"],
                projects_root=paths_map["projects_root"],
                cfg=extract_cfg,
                frame_selection=req.frame_selection,
                num_frames=req.num_frames,
                add_frames=req.add_frames,
                force=req.force,
            )
            sessions = adapters.list_annotation_sessions(
                paths_map["projects_root"], _anchored_annotator_cfg(cfg, paths_map)
            )
            available_trials, labeling_trials = _build_labeling_trial_catalog(
                paths_map["analysis_root"], cfg, sessions
            )
            return {
                "extraction": summary,
                "sessions": sessions,
                "available_trials": available_trials,
                "labeling_trials": labeling_trials,
            }
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/annotator/sessions")
    def get_annotator_sessions(config_path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        sessions = adapters.list_annotation_sessions(
            paths_map["projects_root"], _anchored_annotator_cfg(cfg, paths_map)
        )
        available_trials, labeling_trials = _build_labeling_trial_catalog(
            paths_map["analysis_root"], cfg, sessions
        )
        return {
            "projects_root": str(paths_map["projects_root"]),
            "analysis_root": str(paths_map["analysis_root"]),
            "bodyparts": list(cfg.get("bodyparts") or []),
            "cameras": list(cfg.get("cameras") or []),
            "sessions": sessions,
            "available_trials": available_trials,
            "labeling_trials": labeling_trials,
        }

    @app.get("/api/annotator/session")
    def get_annotator_session_bulk(
        session_id: str = Query(...),
        config_path: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        try:
            payload = adapters.get_session_all_frames_annotations(
                paths_map["projects_root"], cfg, session_id
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        vc_map = adapters.get_virtual_cameras_dict(cfg)
        from urllib.parse import urlencode

        norm_sid = str(payload.get("session_id") or session_id)
        for fname, fentry in (payload.get("frames") or {}).items():
            for cam, cinfo in (fentry.get("cameras") or {}).items():
                mtime_ns = int(cinfo.get("mtime_ns") or 0)
                q_params: Dict[str, str] = {
                    "config_path": str(cfg_path),
                    "session_id": norm_sid,
                    "frame_name": fname,
                    "camera": cam,
                }
                if mtime_ns > 0:
                    q_params["v"] = str(mtime_ns)
                cinfo["image_url"] = f"/api/annotator/image?{urlencode(q_params)}"
                cinfo["virtual_spec"] = vc_map.get(cam)
        return payload

    @app.get("/api/annotator/frame")
    def get_annotator_frame(
        session_id: str = Query(...),
        frame_name: str = Query(...),
        config_path: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        try:
            payload = adapters.get_multicam_frame_annotations(
                paths_map["projects_root"], cfg, session_id, frame_name
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        vc_map = adapters.get_virtual_cameras_dict(cfg)
        from urllib.parse import urlencode

        for cam, cinfo in payload.get("cameras", {}).items():
            raw_ip = cinfo.get("image_path") or ""
            if raw_ip:
                ip_obj = Path(raw_ip)
                resolved_ip = ip_obj.resolve() if ip_obj.is_absolute() else (paths_map["projects_root"] / ip_obj).resolve()
                cinfo["exists"] = resolved_ip.exists()
            else:
                cinfo.setdefault("exists", False)
            mtime_ns = int(cinfo.get("mtime_ns") or 0)
            q_params: Dict[str, str] = {
                "config_path": str(cfg_path),
                "session_id": session_id,
                "frame_name": frame_name,
                "camera": cam,
            }
            if mtime_ns > 0:
                q_params["v"] = str(mtime_ns)
            cinfo["image_url"] = f"/api/annotator/image?{urlencode(q_params)}"
            cinfo["virtual_spec"] = vc_map.get(cam)
        return payload

    @app.get("/api/annotator/image")
    def get_annotator_frame_image(
        session_id: str = Query(...),
        frame_name: str = Query(...),
        camera: str = Query(...),
        config_path: Optional[str] = Query(default=None),
        v: Optional[str] = Query(default=None),
    ) -> FileResponse:
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        projects_root = paths_map["projects_root"].resolve()

        try:
            img_path = adapters.resolve_annotator_image_path(
                projects_root, cfg, session_id, frame_name, camera
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if img_path is None:
            raise HTTPException(status_code=404, detail=f"Image not found for {camera} / {session_id} / {frame_name}")

        img_path = img_path.resolve()
        try:
            img_path.relative_to(projects_root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Image path lies outside projects_root.") from exc

        if not img_path.exists():
            raise HTTPException(status_code=404, detail=f"Frame PNG missing on disk: {img_path}")
        cache_header = "private, max-age=3600" if v else "no-cache"
        return FileResponse(img_path, media_type="image/png", headers={"Cache-Control": cache_header})

    @app.post("/api/annotator/frame")
    def save_annotator_frame(req: SaveFrameAnnotationsRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        try:
            res = adapters.save_multicam_frame_annotations(
                projects_root=paths_map["projects_root"],
                cfg=cfg,
                session_id=req.session_id,
                frame_name=req.frame_name,
                annotations_by_camera=req.annotations_by_camera,
            )
            return {"ok": True, **res}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/annotator/extract-outliers")
    def trigger_extract_outliers(req: ExtractOutliersRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        cli_args = [
            "step",
            "extract-outliers",
            "--config",
            str(cfg_path),
            "--threshold",
            str(req.threshold),
            "--max-frames",
            str(req.max_frames),
            "--jump-threshold",
            str(req.jump_threshold),
        ]
        job = jobs.start_cli_job(
            kind="step:extract-outliers",
            cli_args=cli_args,
            config_path=cfg_path,
            cwd=cfg_path.parent,
        )
        return {"job": job}

    @app.post("/api/annotator/build-lp")
    def trigger_build_lp(req: BuildLPRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        cli_args = ["step", "build-lp", "--config", str(cfg_path)]
        if req.force:
            cli_args.append("--force")
        job = jobs.start_cli_job(
            kind="step:build-lp",
            cli_args=cli_args,
            config_path=cfg_path,
            cwd=cfg_path.parent,
        )
        return {"job": job}

    # -- Pipeline Status, Runner & Jobs ----------------------------------------

    @app.get("/api/pipeline/status")
    def get_pipeline_status(config_path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        init_dynamic_steps(cfg)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        analysis_root = paths_map["analysis_root"]
        tag = _effective_prediction_tag(cfg)

        raw_state = load_state(analysis_root) if analysis_root.exists() else {"steps": {}}
        steps_dict = raw_state.get("steps") or {}
        selected_scope = sorted(path.relative_to(analysis_root).as_posix()
                                for path in get_configured_trial_dirs(analysis_root, cfg, strict=False))

        phases_status: Dict[str, List[Dict[str, Any]]] = {}
        for phase_name, step_list in PHASE_STEPS.items():
            cards: List[Dict[str, Any]] = []
            for step in step_list:
                scoped_key = f"{step}:{tag}" if step in TAG_STEPS else step
                entry = steps_dict.get(scoped_key) or steps_dict.get(step) or {"status": "pending", "ts": None}
                state_status = entry.get("status", "pending")
                if state_status == "done" and "trial_scope" in entry and entry["trial_scope"] != selected_scope:
                    state_status = "pending"
                cards.append(
                    {
                        "step": step,
                        "state_key": scoped_key,
                        "status": state_status,
                        "ts": entry.get("ts"),
                        "interactive": step in INTERACTIVE_STEPS and step != "extract-outliers",
                        "repeatable": step in REPEATABLE_STEPS,
                        "tag_scoped": step in TAG_STEPS,
                    }
                )
            phases_status[phase_name] = cards

        trials_info = get_trials(config_path=str(cfg_path), source_root=None)
        trials_rows = list(trials_info["trials"] or [])
        calib_root = paths_map["calibration_root"]
        if calib_root == cfg_path.parent and not (calib_root / "config.toml").exists():
            calib_root = analysis_root / "calibration"
        is_calibrated = _calibration_is_ready(calib_root, analysis_root, cfg)

        calib_video_exts = {".mp4", ".avi", ".mkv", ".mov"}
        has_calibration_videos = bool(is_calibrated)
        if not has_calibration_videos:
            for cdir in (calib_root, calib_root / "calibration"):
                if cdir.is_dir():
                    try:
                        if any(p.is_file() and p.suffix.lower() in calib_video_exts for p in cdir.iterdir()):
                            has_calibration_videos = True
                            break
                    except OSError:
                        pass

        sessions_list: List[Dict[str, Any]] = []
        if paths_map["projects_root"].exists():
            try:
                sessions_list = adapters.list_annotation_sessions(
                    paths_map["projects_root"], _anchored_annotator_cfg(cfg, paths_map)
                )
            except Exception:
                sessions_list = []
        sessions_count = len(sessions_list)
        extracted_frames_count = sum(int(s.get("total_frames") or 0) for s in sessions_list)
        labeled_frames_count = sum(
            len(s.get("any_labeled_frames") or [])
            or max((s.get("labeled_frames_by_camera") or {}).values(), default=0)
            for s in sessions_list
        )
        fully_labeled_frames_count = sum(len(s.get("fully_labeled_frames") or []) for s in sessions_list)

        export_dir = analysis_root / "tracking_export"
        exported_csvs_count = len(_current_export_files(export_dir, tag))
        from behavior_pipeline.core import hardware as _hw

        cams_cfg = [str(c).strip() for c in (cfg.get("cameras") or []) if str(c).strip()]
        bps_cfg = [str(b).strip() for b in (cfg.get("bodyparts") or []) if str(b).strip()]
        rig_ready = bool(cams_cfg and bps_cfg)

        is_mv = bool((cfg.get("lightning_pose") or {}).get("multiview", False))
        projects_root_path = paths_map["projects_root"]
        if is_mv:
            has_lp_dataset = (projects_root_path / f"multiview_{tag}" / "config.yaml").is_file() or (
                bool(cams_cfg)
                and all((projects_root_path / f"LP_{c}_{tag}" / "config.yaml").is_file() for c in cams_cfg)
            )
        else:
            has_lp_dataset = (
                bool(cams_cfg)
                and all((projects_root_path / f"LP_{c}_{tag}" / "config.yaml").is_file() for c in cams_cfg)
            ) or (projects_root_path.is_dir() and any(projects_root_path.glob(f"LP_*_{tag}/config.yaml")))

        max_ep = int((cfg.get("lightning_pose") or {}).get("max_epochs", 300))
        model_tag_dir = paths_map["model_dir"] / tag
        if is_mv:
            mv_dir = model_tag_dir / "multiview"
            has_trained_model = mv_dir.exists() and any(
                _hw._is_training_complete(slot_dir, max_epochs=max_ep)
                for slot_dir in sorted(mv_dir.glob("model_*"))
                if slot_dir.is_dir()
            )
        else:
            sv_dir = model_tag_dir / "single"
            if cams_cfg and sv_dir.exists():
                slot_dirs = [d for d in sorted(sv_dir.glob("model_*")) if d.is_dir()]
                has_trained_model = all(
                    any(
                        (slot_dir / cam).is_dir()
                        and _hw._is_training_complete(slot_dir / cam, max_epochs=max_ep)
                        for slot_dir in slot_dirs
                    )
                    or (
                        (sv_dir / cam).is_dir()
                        and any(
                            _hw._is_training_complete(legacy_slot, max_epochs=max_ep)
                            for legacy_slot in sorted((sv_dir / cam).glob("model_*"))
                            if legacy_slot.is_dir()
                        )
                    )
                    for cam in cams_cfg
                )
            else:
                has_trained_model = model_tag_dir.exists() and any(
                    _hw._is_training_complete(slot_dir, max_epochs=max_ep)
                    for slot_dir in sorted(model_tag_dir.rglob("model_*"))
                    if slot_dir.is_dir()
                )
        if not has_trained_model and model_tag_dir.exists() and not any(model_tag_dir.rglob("model_*")):
            has_trained_model = any(model_tag_dir.rglob("*.ckpt"))

        total_trials_count = len(trials_rows)
        eligible_trials_count = sum(1 for t in trials_rows if not t.get("preflight_failed"))
        selected_eligible = [t for t in trials_rows if t.get("selected") and not t.get("preflight_failed")]
        verified_selected_trials = sum(
            1 for t in selected_eligible if (t.get("matrix") or {}).get("preflight") == "ready"
        )
        predictions_ready_trials = sum(
            1 for t in selected_eligible if (t.get("matrix") or {}).get("predictions")
        )
        eks_ready_trials = sum(
            1 for t in selected_eligible if (t.get("matrix") or {}).get("eks")
        )
        pose2d_ready_trials = sum(
            1 for t in selected_eligible if (t.get("matrix") or {}).get("pose_2d")
        )
        any_trial_has_eval_outputs = any(
            (t.get("matrix") or {}).get("predictions")
            or (t.get("matrix") or {}).get("eks")
            or (t.get("matrix") or {}).get("pose_3d")
            for t in trials_rows
            if not t.get("preflight_failed")
        )

        return {
            "config_path": str(cfg_path),
            "analysis_root": str(analysis_root),
            "model_tag": tag,
            "multiview": is_mv,
            "rig_ready": rig_ready,
            "cameras_count": len(cams_cfg),
            "bodyparts_count": len(bps_cfg),
            "annotation_sessions_count": sessions_count,
            "extracted_frames_count": extracted_frames_count,
            "labeled_frames_count": labeled_frames_count,
            "fully_labeled_frames_count": fully_labeled_frames_count,
            "has_lp_dataset": bool(has_lp_dataset),
            "calibrated": is_calibrated,
            "has_calibration_videos": has_calibration_videos,
            "has_trained_model": has_trained_model,
            "exported_csvs_count": exported_csvs_count,
            "phases": phases_status,
            "total_trials": total_trials_count,
            "eligible_trials": eligible_trials_count,
            "configured_trials": trials_info["configured_count"],
            "verified_selected_trials": verified_selected_trials,
            "predictions_ready_trials": predictions_ready_trials,
            "eks_ready_trials": eks_ready_trials,
            "pose2d_ready_trials": pose2d_ready_trials,
            "pose3d_ready_trials": trials_info["pose3d_ready_count"],
            "has_any_evaluation_inputs": bool(any_trial_has_eval_outputs),
            "trials": trials_rows,
            "recent_jobs": db.list_jobs(limit=15),
        }

    def _resolve_requested_analysis_root(raw_root_arg: str, cfg: Dict[str, Any], cfg_path: Path) -> Path:
        roots_map = (cfg.get("paths") or {}).get("analysis_roots") or {}
        if isinstance(roots_map, dict) and raw_root_arg in roots_map:
            return robust_resolve(str(roots_map[raw_root_arg]), config_dir=cfg_path.parent)
        return robust_resolve(str(raw_root_arg), config_dir=cfg_path.parent)

    @app.post("/api/pipeline/run")
    def run_pipeline_command(req: PipelineRunRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)

        cli_args: List[str] = []
        if req.target_type == "status":
            cli_args = ["status", "--config", str(cfg_path)]
        elif req.target_type in ("step", "phase"):
            if not req.target_name:
                raise HTTPException(status_code=400, detail="target_name is required for step/phase execution.")
            cli_args = [req.target_type, req.target_name, "--config", str(cfg_path)]
            if req.analysis_root:
                resolved_ar = _resolve_requested_analysis_root(req.analysis_root, cfg, cfg_path)
                cli_args.extend(["--analysis-root", str(resolved_ar)])
            if req.multiview is True:
                cli_args.append("--multiview")
            elif req.multiview is False:
                cli_args.append("--singleview")
            if req.model_tag:
                cli_args.extend(["--model-tag", req.model_tag])
            if req.score_threshold is not None:
                cli_args.extend(["--score-threshold", str(req.score_threshold)])
            if req.static_only:
                cli_args.append("--static-only")
            if req.target_type == "step":
                if req.train_n is not None and req.target_name == "train":
                    cli_args.extend(["--n", str(req.train_n)])
                if req.max_epochs is not None and req.target_name == "train":
                    cli_args.extend(["--max-epochs", str(req.max_epochs)])
                if req.views and req.target_name == "train":
                    cli_args.extend(["--views", req.views])
                if req.training_mode and req.target_name == "train":
                    cli_args.extend(["--training-mode", req.training_mode])
            if req.force or req.slots:
                cli_args.append("--force")
                if req.slots:
                    cli_args.append(",".join(str(int(s)) for s in req.slots))
        elif req.target_type == "evaluate":
            mode_str = "multiview" if (req.multiview if req.multiview is not None else (cfg.get("lightning_pose") or {}).get("multiview")) else "singleview"
            out_eval = paths_map["analysis_root"] / "outputs" / "evaluation"
            cli_args = [
                "evaluate",
                "--config",
                str(cfg_path),
                "--mode",
                mode_str,
                "--baseline",
                req.baseline,
                "--outdir",
                str(out_eval),
            ]
            if req.camera_comparison:
                cli_args.append("--camera-comparison")
            if req.model_comparison:
                cli_args.append("--model-comparison")
            if req.slot_comparison:
                cli_args.append("--slot-comparison")
            if req.export_errors_csv:
                cli_args.append("--export-errors-csv")
        elif req.target_type == "ssim-audit":
            raw_dir = Path(req.raw_root).expanduser().resolve() if req.raw_root else paths_map["raw_root"]
            cli_args = [
                "ssim-audit",
                "--raw",
                str(raw_dir),
                "--converted",
                str(paths_map["analysis_root"]),
            ]
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported target_type: {req.target_type!r}")

        profiles = {p["id"]: p for p in adapters.load_compute_profiles(cfg_path)}
        profile = profiles.get(req.profile_id)
        if profile is None:
            raise HTTPException(status_code=404, detail=f"Compute profile '{req.profile_id}' not found.")

        if profile.get("kind", "local") == "local":
            kind_label = f"{req.target_type}:{req.target_name}" if req.target_name else req.target_type
            job = jobs.start_cli_job(
                kind=kind_label,
                cli_args=cli_args,
                config_path=cfg_path,
                profile_id=profile["id"],
                cwd=cfg_path.parent,
            )
            return {"job": job}

        if req.target_type not in {"step", "phase"}:
            raise HTTPException(status_code=400, detail="Remote execution requires a pipeline step or phase.")
        init_dynamic_steps(cfg)
        steps = [req.target_name] if req.target_type == "step" else list(PHASE_STEPS.get(req.target_name, []))
        args_by_step = []
        for step in steps:
            args = []
            if req.multiview is not None:
                args.append("--multiview" if req.multiview else "--singleview")
            if req.model_tag:
                args.extend(["--model-tag", req.model_tag])
            if req.score_threshold is not None and step == "triangulate":
                args.extend(["--score-threshold", str(req.score_threshold)])
            if req.static_only and step == "visualize-3d":
                args.append("--static-only")
            if req.force or req.slots:
                args.append("--force")
                if req.slots and step in REPEATABLE_STEPS:
                    args.append(",".join(str(slot) for slot in req.slots))
            if step == "train":
                for flag, value in (("--n", req.train_n), ("--max-epochs", req.max_epochs),
                                    ("--views", req.views), ("--training-mode", req.training_mode)):
                    if value is not None:
                        args.extend([flag, str(value)])
            args_by_step.append(args)
        if req.analysis_root:
            paths_map["analysis_root"] = _resolve_requested_analysis_root(req.analysis_root, cfg, cfg_path)
        return _launch_workspace_session(
            cfg_path, cfg, paths_map, profile, steps,
            job_name=f"bp_{req.target_name}", step_cli_args=args_by_step,
        )

    @app.post("/api/pipeline/run-sequence")
    def run_pipeline_sequence(req: PipelineSequenceRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        cfg = _read_yaml_config(cfg_path)
        cleaned_steps = [str(s).strip() for s in (req.steps or []) if str(s).strip()]
        if not cleaned_steps:
            raise HTTPException(status_code=400, detail="steps must contain at least one step name.")

        resolved_req_ar = (
            _resolve_requested_analysis_root(req.analysis_root, cfg, cfg_path)
            if req.analysis_root
            else None
        )
        cli_commands: List[List[str]] = []
        remote_step_args: List[List[str]] = []
        for step_name in cleaned_steps:
            cmd = ["step", step_name, "--config", str(cfg_path)]
            if resolved_req_ar is not None:
                cmd.extend(["--analysis-root", str(resolved_req_ar)])
            step_args: List[str] = []
            if req.multiview is True:
                step_args.append("--multiview")
            elif req.multiview is False:
                step_args.append("--singleview")
            if req.model_tag:
                step_args.extend(["--model-tag", req.model_tag])
            if req.score_threshold is not None and step_name == "triangulate":
                step_args.extend(["--score-threshold", str(req.score_threshold)])
            if req.static_only and step_name == "visualize-3d":
                step_args.append("--static-only")
            if req.force or req.slots:
                step_args.append("--force")
                if req.slots and step_name in REPEATABLE_STEPS:
                    step_args.append(",".join(str(int(s)) for s in req.slots))
            cmd.extend(step_args)
            cli_commands.append(cmd)
            remote_step_args.append(step_args)

        profiles = {p["id"]: p for p in adapters.load_compute_profiles(cfg_path)}
        profile = profiles.get(req.profile_id)
        if profile is None:
            raise HTTPException(status_code=404, detail=f"Compute profile '{req.profile_id}' not found.")
        seq_label = "+".join(cleaned_steps)

        if profile.get("kind", "local") == "local":
            job = jobs.start_cli_sequence_job(
                kind=f"sequence:{seq_label}",
                cli_commands=cli_commands,
                config_path=cfg_path,
                profile_id=profile["id"],
                cwd=cfg_path.parent,
                summary={"steps": cleaned_steps},
            )
            return {"job": job}

        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        if resolved_req_ar is not None:
            paths_map["analysis_root"] = resolved_req_ar
        return _launch_workspace_session(
            cfg_path, cfg, paths_map, profile, cleaned_steps,
            job_name=f"bp_{cleaned_steps[0]}",
            step_cli_args=remote_step_args,
        )

    @app.get("/api/jobs")
    def list_jobs(limit: int = Query(default=30, ge=1, le=200)) -> Dict[str, Any]:
        return {"jobs": db.list_jobs(limit=limit)}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        job = db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {"job": job}

    @app.get("/api/jobs/{job_id}/logs")
    def get_job_logs(
        job_id: str,
        after_seq: int = Query(default=0, ge=0),
        limit: int = Query(default=2000, ge=1, le=10000),
    ) -> Dict[str, Any]:
        job = db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        lines = db.get_job_logs(job_id=job_id, after_seq=after_seq, limit=limit)
        return {"job": job, "logs": lines}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> Dict[str, Any]:
        updated = jobs.cancel_job(job_id)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        run_id = (updated.get("summary") or {}).get("backlog_run_id")
        if run_id and updated["status"] == "cancelling":
            run = db.request_backlog_stop(run_id)
            if run:
                hub.publish({"type": "backlog_update", "run": run})
        return {"job": updated}

    # -- Compute Profiles & HPC Backlog Coordinator ----------------------------

    @app.get("/api/compute/profiles")
    def get_compute_profiles(config_path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        cfg_path = None
        if config_path:
            p = Path(config_path).expanduser()
            if p.exists():
                cfg_path = p.resolve()
        elif app_state["active_config"] and app_state["active_config"].exists():
            cfg_path = app_state["active_config"]
        return {"profiles": adapters.load_compute_profiles(cfg_path)}

    @app.post("/api/compute/profiles")
    def upsert_compute_profile(req: SaveProfileRequest) -> Dict[str, Any]:
        cfg_path = None
        if req.config_path and Path(req.config_path).expanduser().exists():
            cfg_path = Path(req.config_path).expanduser().resolve()
        elif app_state["active_config"] and app_state["active_config"].exists():
            cfg_path = app_state["active_config"]

        prof = dict(req.profile or {})
        pid = str(prof.get("id") or "").strip()
        if not pid:
            pid = re.sub(r"[^a-z0-9_-]+", "-", str(prof.get("name") or "profile").lower()).strip("-") or uuid.uuid4().hex[:8]
            prof["id"] = pid
        if prof.get("kind") not in {"local", "ssh", "hpc"}:
            raise HTTPException(status_code=400, detail="profile.kind must be 'local', 'ssh', or 'hpc'.")

        existing = adapters.load_compute_profiles(cfg_path)
        updated_list = [p for p in existing if p.get("id") != pid]
        updated_list.append(prof)
        saved = adapters.save_compute_profiles(updated_list, config_path=cfg_path)
        return {"profiles": saved, "saved_id": pid}

    @app.delete("/api/compute/profiles/{profile_id}")
    def delete_compute_profile(
        profile_id: str,
        config_path: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        if profile_id == "local":
            raise HTTPException(status_code=400, detail="The built-in 'local' profile cannot be deleted.")
        cfg_path = None
        if config_path and Path(config_path).expanduser().exists():
            cfg_path = Path(config_path).expanduser().resolve()
        elif app_state["active_config"] and app_state["active_config"].exists():
            cfg_path = app_state["active_config"]

        existing = adapters.load_compute_profiles(cfg_path)
        filtered = [p for p in existing if p.get("id") != profile_id]
        saved = adapters.save_compute_profiles(filtered, config_path=cfg_path)
        return {"profiles": saved}

    @app.post("/api/compute/preview-script")
    def preview_scheduler_script(req: PreviewScriptRequest) -> Dict[str, Any]:
        script = adapters.render_scheduler_script(
            profile_dict=req.profile,
            steps=req.steps,
            remote_config_path=req.remote_config_path,
            job_name=req.job_name,
            extra_cli_args=req.extra_cli_args or None,
        )
        return {"script": script}

    @app.post("/api/compute/test-profile")
    def test_profile_endpoint(req: TestProfileRequest) -> Dict[str, Any]:
        return adapters.test_compute_profile(req.profile)

    def _optional_active_config(explicit: Optional[str] = None, *, mutate_active: bool = False) -> Optional[Path]:
        if explicit:
            p = Path(explicit).expanduser().resolve()
            if not p.exists():
                raise HTTPException(status_code=404, detail=f"config.yml not found: {p}")
            if mutate_active or app_state["active_config"] is None or not app_state["active_config"].exists():
                app_state["active_config"] = p
            return p
        if app_state["active_config"] and app_state["active_config"].exists():
            return app_state["active_config"]
        cwd_cfg = (Path.cwd() / "config.yml").resolve()
        if cwd_cfg.exists():
            return cwd_cfg
        for proj in db.list_projects():
            cand = Path(proj["config_path"])
            if cand.exists():
                return cand.resolve()
        return None

    def _resolve_profile_by_id(
        profile_id: str,
        config_path: Optional[str] = None,
        override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg_path = _optional_active_config(config_path)
        profiles = {p["id"]: p for p in adapters.load_compute_profiles(cfg_path)}
        stored = profiles.get(profile_id)
        if override:
            merged = dict(stored or {})
            merged.update(override)
            merged["id"] = profile_id
            return merged
        if stored is None:
            raise HTTPException(status_code=404, detail=f"Compute profile '{profile_id}' not found.")
        return dict(stored)

    def _enrich_remote_session_dict(
        sess: Dict[str, Any],
        profiles_by_id: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        out = dict(sess)
        if not isinstance(out.get("steps"), list):
            try:
                out["steps"] = json.loads(out.get("steps_json") or "[]")
            except Exception:
                out["steps"] = []
        if not isinstance(out.get("summary"), dict):
            try:
                out["summary"] = json.loads(out.get("summary_json") or "{}")
            except Exception:
                out["summary"] = {}

        summary = out["summary"]
        out["can_pull"] = bool(summary.get("workspace_profile") and summary.get("result_paths"))
        out["status_message"] = summary.get("status_message")
        attach_cmd = out.get("tmux_attach_cmd") or summary.get("tmux_attach_cmd")
        prof = profiles_by_id.get(str(out.get("profile_id") or "")) or {}
        if not attach_cmd and out.get("tmux_session") and prof.get("host"):
            from behavior_pipeline.compute.profiles import build_tmux_attach_command

            attach_cmd = build_tmux_attach_command(prof, out["tmux_session"])
        out["tmux_attach_cmd"] = attach_cmd
        out["job_name"] = (
            out.get("job_name")
            or summary.get("job_name")
            or out.get("tmux_session")
            or out.get("remote_job_id")
            or out.get("session_id")
        )
        out["profile_name"] = prof.get("name") or out.get("profile_id")
        return out

    def _recorded_session_profile(session: Dict[str, Any]) -> Dict[str, Any]:
        profile = (session.get("summary") or {}).get("workspace_profile")
        if profile:
            return dict(profile)
        config_path = session.get("config_path")
        if config_path and not Path(config_path).is_file():
            config_path = None
        return _resolve_profile_by_id(session["profile_id"], config_path)

    def _persist_session_record(
        raw_item: Dict[str, Any],
        *,
        default_profile_id: str,
        default_cfg_path: Optional[Path] = None,
        default_tag: Optional[str] = None,
        existing_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        prof_id = str(raw_item.get("profile_id") or default_profile_id)
        r_job_id = str(
            raw_item.get("remote_job_id")
            or raw_item.get("job_id")
            or raw_item.get("tmux_session")
            or raw_item.get("name")
            or raw_item.get("session_id")
            or uuid.uuid4().hex[:10]
        )
        sid = str(raw_item.get("session_id") or f"{prof_id}:{r_job_id}")
        prev = (existing_by_id or {}).get(sid) or {}
        mode_val = str(raw_item.get("mode") or prev.get("mode") or "slurm")
        status_val = str(raw_item.get("status") or raw_item.get("state") or prev.get("status") or "RUNNING")
        tmux_val = raw_item.get("tmux_session") or prev.get("tmux_session") or (r_job_id if mode_val == "tmux" else None)

        raw_steps = raw_item.get("steps")
        if not isinstance(raw_steps, list):
            prev_steps = prev.get("steps")
            if isinstance(prev_steps, list):
                raw_steps = prev_steps
            else:
                try:
                    raw_steps = json.loads(prev.get("steps_json") or "[]")
                except Exception:
                    raw_steps = []

        prev_summary = prev.get("summary") if isinstance(prev.get("summary"), dict) else {}
        if not prev_summary and prev.get("summary_json"):
            try:
                prev_summary = json.loads(prev["summary_json"])
            except Exception:
                prev_summary = {}
        merged_summary = dict(prev_summary)
        if isinstance(raw_item.get("summary"), dict):
            merged_summary.update(raw_item["summary"])
        if raw_item.get("name"):
            merged_summary.setdefault("job_name", str(raw_item["name"]))
        if raw_item.get("elapsed") is not None:
            merged_summary["elapsed"] = raw_item["elapsed"]
        if raw_item.get("tmux_attach_cmd"):
            merged_summary["tmux_attach_cmd"] = raw_item["tmux_attach_cmd"]

        exit_raw = raw_item.get("exit_code", prev.get("exit_code"))
        exit_str = str(exit_raw) if exit_raw is not None else None

        return db.upsert_remote_session(
            sid,
            profile_id=prof_id,
            remote_job_id=r_job_id,
            mode=mode_val,
            config_path=raw_item.get("config_path")
            or prev.get("config_path")
            or (str(default_cfg_path) if default_cfg_path else None),
            model_tag=raw_item.get("model_tag") or prev.get("model_tag") or default_tag,
            tmux_session=tmux_val,
            remote_script_path=raw_item.get("remote_script_path") or prev.get("remote_script_path"),
            remote_log_path=raw_item.get("remote_log_path") or prev.get("remote_log_path"),
            steps=raw_steps,
            status=status_val,
            exit_code=exit_str,
            summary=merged_summary,
        )

    # -- Remote HPC Conda Environments & SSH ControlMaster Session Login -------

    @app.get("/api/compute/profiles/{profile_id}/environments")
    def get_remote_profile_environments(
        profile_id: str,
        config_path: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        profile = _resolve_profile_by_id(profile_id, config_path=config_path)
        try:
            return adapters.inspect_remote_environments(profile)
        except AttributeError as exc:
            raise HTTPException(status_code=501, detail=f"Remote environment inspection unavailable: {exc}") from exc

    @app.post("/api/compute/profiles/{profile_id}/environments/map")
    def map_remote_profile_environment(
        profile_id: str,
        req: RemoteEnvMapRequest,
    ) -> Dict[str, Any]:
        profile = _resolve_profile_by_id(profile_id, config_path=req.config_path)
        try:
            return adapters.save_remote_environment_mapping(profile, req.role, req.python_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except AttributeError as exc:
            raise HTTPException(status_code=501, detail=f"Remote environment mapping unavailable: {exc}") from exc

    @app.get("/api/compute/profiles/{profile_id}/session-status")
    def get_profile_session_status_endpoint(
        profile_id: str,
        config_path: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        profile = _resolve_profile_by_id(profile_id, config_path=config_path)
        try:
            return adapters.check_profile_session_status(profile)
        except AttributeError as exc:
            raise HTTPException(status_code=501, detail=f"SSH session status check unavailable: {exc}") from exc

    @app.post("/api/compute/profiles/{profile_id}/connect")
    def connect_profile_session_endpoint(
        profile_id: str,
        req: Optional[ProfileSessionActionRequest] = Body(default=None),
    ) -> Dict[str, Any]:
        cfg_arg = req.config_path if req else None
        prof_override = req.profile if req else None
        profile = _resolve_profile_by_id(profile_id, config_path=cfg_arg, override=prof_override)
        try:
            return adapters.connect_profile_session(profile)
        except AttributeError as exc:
            raise HTTPException(status_code=501, detail=f"SSH session connection unavailable: {exc}") from exc

    @app.post("/api/compute/profiles/{profile_id}/disconnect")
    def disconnect_profile_session_endpoint(
        profile_id: str,
        req: Optional[ProfileSessionActionRequest] = Body(default=None),
    ) -> Dict[str, Any]:
        cfg_arg = req.config_path if req else None
        prof_override = req.profile if req else None
        profile = _resolve_profile_by_id(profile_id, config_path=cfg_arg, override=prof_override)
        try:
            return adapters.disconnect_profile_session(profile)
        except AttributeError as exc:
            raise HTTPException(status_code=501, detail=f"SSH session disconnect unavailable: {exc}") from exc

    # -- Disconnect-Safe Detached Remote `tmux` & Slurm Sessions ---------------

    @app.get("/api/compute/sessions")
    def list_detached_remote_sessions(
        profile_id: Optional[str] = Query(default=None),
        refresh: bool = Query(default=False),
        discover: bool = Query(default=True),
        config_path: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> Dict[str, Any]:
        cfg_path = _optional_active_config(config_path)
        default_tag: Optional[str] = None
        if cfg_path and cfg_path.exists():
            try:
                default_tag = _effective_prediction_tag(_read_yaml_config(cfg_path))
            except Exception:
                default_tag = None

        profiles_by_id = {p["id"]: p for p in adapters.load_compute_profiles(cfg_path)}
        if not hasattr(db, "list_remote_sessions"):
            return {"sessions": []}

        tracked = db.list_remote_sessions(profile_id=profile_id, limit=limit, config_path=cfg_path)
        errors = []
        if refresh and hasattr(adapters, "poll_and_discover_remote_sessions"):
            existing_by_id = {str(s.get("session_id")): s for s in tracked if s.get("session_id")}
            if profile_id:
                target_prof = profiles_by_id.get(profile_id)
                target_profiles = [target_prof] if target_prof and target_prof.get("kind") != "local" else []
            else:
                target_profiles = [
                    p for p in profiles_by_id.values() if p.get("kind") != "local" and p.get("host")
                ]
            target_ids = {profile["id"] for profile in target_profiles}
            for session in tracked:
                saved_profile = (session.get("summary") or {}).get("workspace_profile")
                if saved_profile and session["profile_id"] not in target_ids:
                    target_profiles.append(saved_profile)
                    target_ids.add(session["profile_id"])

            for prof in target_profiles:
                pid = prof["id"]
                prof_tracked = [s for s in tracked if s.get("profile_id") == pid]
                if not discover and not prof_tracked:
                    continue
                poll_res = adapters.poll_and_discover_remote_sessions(
                    prof, prof_tracked, **({"discover": False} if not discover else {}),
                )
                if poll_res.get("error"):
                    errors.append(f"{prof.get('name', pid)}: {poll_res['error']}")
                for upd in poll_res.get("updated_sessions") or []:
                    saved = _persist_session_record(
                        upd,
                        default_profile_id=pid,
                        default_cfg_path=cfg_path,
                        default_tag=default_tag,
                        existing_by_id=existing_by_id,
                    )
                    existing_by_id[str(saved.get("session_id"))] = saved
                for disc in poll_res.get("discovered_untracked") or []:
                    if db.has_remote_job(pid, disc.get("mode") or "slurm", str(disc.get("remote_job_id") or "")):
                        continue
                    saved = _persist_session_record(
                        disc,
                        default_profile_id=pid,
                        default_cfg_path=cfg_path,
                        default_tag=default_tag,
                        existing_by_id=existing_by_id,
                    )
                    existing_by_id[str(saved.get("session_id"))] = saved

            tracked = db.list_remote_sessions(profile_id=profile_id, limit=limit, config_path=cfg_path)

        return {"sessions": [_enrich_remote_session_dict(s, profiles_by_id) for s in tracked], "errors": errors}

    def _launch_workspace_session(
        cfg_path: Path,
        cfg: Dict[str, Any],
        paths_map: Dict[str, Path],
        profile: Dict[str, Any],
        steps: List[str],
        *,
        job_name: str,
        extra_cli_args: Optional[List[str]] = None,
        step_cli_args: Optional[List[List[str]]] = None,
        sync_before_submit: bool = True,
        trial_rel_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        steps = [str(step).strip() for step in steps if str(step).strip()]
        remote_steps = set(PHASE_STEPS["hpc"]) | set(PHASE_STEPS["3d"]) | {"build-lp", "extract-outliers"}
        if not steps or not set(steps) <= remote_steps:
            raise HTTPException(status_code=400, detail="Choose supported, headless pipeline steps for remote execution.")

        launch_cfg = json.loads(json.dumps(cfg))
        args = (extra_cli_args or []) + [arg for options in step_cli_args or [] for arg in options]
        if "--multiview" in args or "--singleview" in args:
            launch_cfg.setdefault("lightning_pose", {})["multiview"] = "--multiview" in args
            launch_cfg.setdefault("paths", {}).pop("model_tag", None)
        for index, arg in enumerate(args):
            if arg.startswith("--model-tag=") or (arg == "--model-tag" and index + 1 < len(args)):
                tag = arg.split("=", 1)[1] if "=" in arg else args[index + 1]
                launch_cfg.setdefault("paths", {})["active_model_tag"] = _strip_view_suffix(tag)
                launch_cfg["paths"].pop("model_tag", None)
        model_tag = _effective_prediction_tag(launch_cfg)
        launch_res = adapters.launch_detached_remote_session(
            profile,
            steps=steps,
            local_analysis_root=paths_map["analysis_root"],
            config_dict=launch_cfg,
            paths=paths_map,
            model_tag=model_tag,
            extra_cli_args=extra_cli_args,
            step_cli_args=step_cli_args,
            job_name=job_name,
            sync_before_submit=sync_before_submit,
            trial_rel_paths=trial_rel_paths,
        )
        if not launch_res.get("ok"):
            raise HTTPException(status_code=400, detail=launch_res.get("error") or "Detached remote session launch failed.")

        recorded_result_paths = {
            key: str(paths_map[key])
            for key in ("analysis_root", "projects_root", "dlc_projects_root", "calibration_root", "model_dir")
            if paths_map.get(key) is not None
        }
        if trial_rel_paths is not None:
            recorded_scope = sorted(dict.fromkeys(str(item) for item in trial_rel_paths))
        elif paths_map["analysis_root"].exists():
            recorded_scope = sorted(
                t.resolve().relative_to(paths_map["analysis_root"].resolve()).as_posix()
                for t in get_configured_trial_dirs(paths_map["analysis_root"], launch_cfg, strict=False)
            )
        else:
            recorded_scope = None

        saved = db.upsert_remote_session(
            launch_res["session_id"],
            profile_id=profile["id"],
            remote_job_id=launch_res["remote_job_id"],
            mode=launch_res["mode"],
            config_path=str(cfg_path),
            model_tag=model_tag,
            tmux_session=launch_res.get("tmux_session"),
            remote_script_path=launch_res.get("remote_script_path"),
            remote_log_path=launch_res.get("remote_log_path"),
            steps=steps,
            status=launch_res.get("status", "PENDING"),
            summary={
                "job_name": job_name,
                "tmux_attach_cmd": launch_res.get("tmux_attach_cmd"),
                "remote_exit_path": launch_res.get("remote_exit_path"),
                "workspace_profile": launch_res.get("workspace_profile"),
                "result_paths": recorded_result_paths,
                "trial_scope": recorded_scope,
            },
        )
        session = _enrich_remote_session_dict(saved, {profile["id"]: profile})
        hub.publish({"type": "remote_session_update", "session": session})
        return {"session": session}

    @app.post("/api/compute/sessions/launch")
    def launch_detached_remote_session_endpoint(req: LaunchRemoteSessionRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        cfg = _read_yaml_config(cfg_path)
        profile = _resolve_profile_by_id(req.profile_id, str(cfg_path))
        if profile.get("kind") == "local":
            raise HTTPException(status_code=400, detail="Detached remote sessions require an SSH or HPC profile.")
        if req.session_mode:
            profile["session_mode"] = req.session_mode

        return _launch_workspace_session(
            cfg_path, cfg, _resolve_cfg_paths_anchored(cfg, cfg_path), profile, req.steps,
            job_name=req.job_name or "bp_run", extra_cli_args=req.extra_cli_args,
            sync_before_submit=req.sync_before_submit, trial_rel_paths=req.trial_rel_paths,
        )

    @app.post("/api/compute/sessions/{session_id}/poll")
    def poll_remote_session_endpoint(
        session_id: str,
        req: Optional[SessionActionRequest] = Body(default=None),
    ) -> Dict[str, Any]:
        if not hasattr(db, "get_remote_session"):
            raise HTTPException(status_code=501, detail="Remote session store unavailable.")
        session = db.get_remote_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Remote session '{session_id}' not found.")

        profile = _recorded_session_profile(session)
        cfg_path = Path(session["config_path"]) if session.get("config_path") else None
        profiles_by_id = {session["profile_id"]: profile}

        try:
            poll_res = adapters.poll_and_discover_remote_sessions(profile, [session], discover=False)
        except AttributeError as exc:
            raise HTTPException(status_code=501, detail=f"Remote session polling unavailable: {exc}") from exc

        updated_list = poll_res.get("updated_sessions") or []
        matched = next((u for u in updated_list if u.get("session_id") == session_id), None)
        if matched is None and updated_list:
            matched = updated_list[0]

        if matched is not None:
            saved = _persist_session_record(
                matched,
                default_profile_id=session["profile_id"],
                default_cfg_path=cfg_path,
                default_tag=session.get("model_tag"),
                existing_by_id={session_id: session},
            )
        else:
            saved = session

        enriched = _enrich_remote_session_dict(saved, profiles_by_id)
        hub.publish({"type": "remote_session_update", "session": enriched})
        return {
            "ok": bool(poll_res.get("ok", True)),
            "session": enriched,
            "error": poll_res.get("error"),
        }

    @app.get("/api/compute/sessions/{session_id}/logs")
    def get_remote_session_logs_endpoint(
        session_id: str,
        tail_lines: int = Query(default=160, ge=1, le=5000),
        config_path: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        if not hasattr(db, "get_remote_session"):
            raise HTTPException(status_code=501, detail="Remote session store unavailable.")
        session = db.get_remote_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Remote session '{session_id}' not found.")

        profile = _recorded_session_profile(session)
        profiles_by_id = {session["profile_id"]: profile}

        enriched = _enrich_remote_session_dict(session, profiles_by_id)
        try:
            log_res = adapters.read_remote_session_logs(profile, enriched, tail_lines=tail_lines)
        except AttributeError as exc:
            raise HTTPException(status_code=501, detail=f"Remote session log reader unavailable: {exc}") from exc

        return {
            "session_id": session_id,
            "session": enriched,
            **log_res,
            "tmux_attach_cmd": log_res.get("tmux_attach_cmd") or enriched.get("tmux_attach_cmd"),
        }

    @app.post("/api/compute/sessions/{session_id}/pull")
    def pull_remote_session_results_endpoint(
        session_id: str,
        req: Optional[SessionActionRequest] = Body(default=None),
    ) -> Dict[str, Any]:
        if not hasattr(db, "get_remote_session"):
            raise HTTPException(status_code=501, detail="Remote session store unavailable.")
        session = db.get_remote_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Remote session '{session_id}' not found.")

        summary = session.get("summary") or {}
        profile = summary.get("workspace_profile")
        result_paths = summary.get("result_paths")
        if not profile or not result_paths:
            raise HTTPException(status_code=409, detail="This session has no recorded result destination. Pull its files from the server manually.")
        if session["status"] != "COMPLETED":
            raise HTTPException(status_code=409, detail="Refresh the session and wait for it to complete before pulling results.")

        paths = {name: Path(path) for name, path in result_paths.items()}
        result = adapters.pull_remote_session_results(profile, paths, session["model_tag"], session["steps"])
        if result.get("ok"):
            session_tag = str(session.get("model_tag") or "").strip()
            session_steps = [str(s).strip() for s in (session.get("steps") or []) if str(s).strip()]
            analysis_dir = paths.get("analysis_root")
            if session_steps and analysis_dir is not None and analysis_dir.is_dir():
                scoped_statuses = {
                    (f"{step}:{session_tag}" if step in TAG_STEPS and session_tag else step): "done"
                    for step in session_steps
                }
                trial_scope = summary.get("trial_scope")
                scopes = (
                    {k: sorted(str(item) for item in trial_scope) for k in scoped_statuses}
                    if isinstance(trial_scope, list)
                    else None
                )
                try:
                    record_steps(analysis_dir, scopes=scopes, **scoped_statuses)
                except OSError:
                    pass
            hub.publish({"type": "step_state", "source": "remote_pull", "session_id": session_id})
        return {"session_id": session_id, "analysis_root": str(paths["analysis_root"]), **result}

    @app.post("/api/compute/sessions/{session_id}/cancel")
    def cancel_remote_session_endpoint(
        session_id: str,
        req: Optional[SessionActionRequest] = Body(default=None),
    ) -> Dict[str, Any]:
        if not hasattr(db, "get_remote_session"):
            raise HTTPException(status_code=501, detail="Remote session store unavailable.")
        session = db.get_remote_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Remote session '{session_id}' not found.")

        profile = _recorded_session_profile(session)
        cfg_path = Path(session["config_path"]) if session.get("config_path") else None
        profiles_by_id = {session["profile_id"]: profile}
        if session["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            return {"session": _enrich_remote_session_dict(session, profiles_by_id),
                    "ok": True, "message": f"Remote session is already {session['status'].lower()}."}

        enriched_prev = _enrich_remote_session_dict(session, profiles_by_id)
        try:
            cancel_res = adapters.cancel_detached_remote_session(profile, enriched_prev)
        except AttributeError as exc:
            raise HTTPException(status_code=501, detail=f"Remote session cancellation unavailable: {exc}") from exc
        if not cancel_res.get("ok"):
            raise HTTPException(status_code=502, detail=cancel_res.get("message") or "Remote cancellation failed.")

        new_status = str(cancel_res.get("status") or "CANCELLED")
        saved = _persist_session_record(
            {**session, "status": new_status},
            default_profile_id=session["profile_id"],
            default_cfg_path=cfg_path,
            default_tag=session.get("model_tag"),
            existing_by_id={session_id: session},
        )
        enriched = _enrich_remote_session_dict(saved, profiles_by_id)
        hub.publish({"type": "remote_session_update", "session": enriched})
        return {"session": enriched, **cancel_res}

    @app.delete("/api/compute/sessions/{session_id}")
    def delete_remote_session_endpoint(session_id: str) -> Dict[str, Any]:
        if not hasattr(db, "delete_remote_session"):
            raise HTTPException(status_code=501, detail="Remote session store unavailable.")
        deleted = db.delete_remote_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Remote session '{session_id}' not found.")
        return {"ok": True, "deleted": session_id}

    @app.post("/api/hpc/backlog/preview")
    def preview_backlog_selection(req: BacklogPreviewRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        tag = req.model_tag or _effective_prediction_tag(cfg)
        try:
            selection = adapters.select_untracked_trials(
                local_data_root=paths_map["analysis_root"],
                model_tag=tag,
                budget_gb=req.budget_gb,
                per_group=req.per_group,
                cfg=cfg,
            )
            return {"model_tag": tag, "analysis_root": str(paths_map["analysis_root"]), **selection}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/hpc/backlog")
    def list_backlog_runs_endpoint(config_path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        cfg_path = _optional_active_config(config_path)
        return {"runs": db.list_backlog_runs(limit=25, config_path=cfg_path)}

    @app.post("/api/hpc/backlog/start")
    def start_backlog_run(req: BacklogStartRequest) -> Dict[str, Any]:
        if req.budget_gb is not None and req.per_group is not None:
            raise HTTPException(status_code=400, detail="budget_gb and per_group are mutually exclusive.")
        cfg_path = _resolve_active_config(req.config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        tag = req.model_tag or _effective_prediction_tag(cfg)

        profiles = {p["id"]: p for p in adapters.load_compute_profiles(cfg_path)}
        profile = profiles.get(req.profile_id)
        if not profile:
            raise HTTPException(status_code=404, detail=f"Compute profile '{req.profile_id}' not found.")
        if profile.get("kind") == "local" and not req.dry_run:
            raise HTTPException(status_code=400, detail="Choose a remote compute profile for the backlog loop.")

        run_id = uuid.uuid4().hex[:10]
        stop_ev = threading.Event()
        with backlog_lock:
            backlog_stop_events[run_id] = stop_ev

        backlog_record = db.create_backlog_run(
            run_id=run_id,
            profile_id=req.profile_id,
            config_path=str(cfg_path),
            model_tag=tag,
            budget_gb=req.budget_gb,
            per_group=req.per_group,
            dry_run=req.dry_run,
            auto_cleanup=req.auto_cleanup,
            status="running",
        )
        hub.publish({"type": "backlog_update", "run": backlog_record})

        def _on_backlog_progress(progress: Dict[str, Any]) -> None:
            job = progress.get("remote_job")
            state = progress.get("current_job_state")
            if job and state and progress.get("current_job_id"):
                remote_id = job["remote_job_id"]
                workspace_id = job["profile"]["remote_data_root"].rsplit("/", 1)[-1]
                session_id = f"{profile['id']}:{workspace_id}"
                session = db.upsert_remote_session(
                    session_id, profile_id=profile["id"], remote_job_id=remote_id, mode=job.get("mode") or "slurm",
                    config_path=str(cfg_path), model_tag=tag, remote_log_path=job.get("remote_log_path"),
                    steps=job["steps"], status="PENDING" if state == "SUBMITTED" else state,
                    summary={
                        "job_name": f"HPC backlog batch {progress['batch_index']}",
                        "backlog_run_id": run_id, "workspace_profile": job["profile"],
                        "remote_exit_path": job.get("remote_exit_path"),
                        "status_message": progress.get("current_job_reason") if state in {"UNKNOWN", "PENDING"} else None,
                        "result_paths": job.get("result_paths") or {key: str(paths_map[key]) for key in
                                         ("analysis_root", "projects_root", "calibration_root", "model_dir")},
                    },
                )
                hub.publish({"type": "remote_session_update", "session": _enrich_remote_session_dict(session, profiles)})
            db.update_backlog_run(
                run_id, trials_completed=progress.get("trials_completed"),
                summary={"phase": progress["phase"], "remaining_untracked": progress.get("remaining_untracked"),
                         "current_job_id": progress.get("current_job_id"), "error": progress.get("error")},
            )
            hub.publish({"type": "backlog_progress", "run_id": run_id, "progress": progress})

        def _backlog_worker(on_log, job_cancel_ev):
            try:
                try:
                    from behavior_pipeline.compute import BacklogCoordinator  # type: ignore

                    coord = BacklogCoordinator(
                        profile=adapters._coerce_peer_profile(profile),
                        local_data_root=paths_map["analysis_root"],
                        model_tag=tag,
                        budget_gb=req.budget_gb,
                        per_group=req.per_group,
                        dry_run=req.dry_run,
                        cleanup_remote_videos=req.auto_cleanup,
                        cfg=cfg,
                        workspace_paths=paths_map,
                        stop_event=job_cancel_ev,
                        on_log=on_log,
                        on_progress=_on_backlog_progress,
                    )
                    summary = coord.run()
                    batches = int(summary.get("batches_completed", 0))
                    trials_done = int(summary.get("trials_completed", 0))
                except ImportError:
                    sel = adapters.select_untracked_trials(
                        local_data_root=paths_map["analysis_root"],
                        model_tag=tag,
                        budget_gb=req.budget_gb,
                        per_group=req.per_group,
                        cfg=cfg,
                    )
                    on_log(
                        f"[backlog] Selected {len(sel['selected'])} of {sel['total_untracked']} untracked trial(s) "
                        f"({sel['selected_bytes']} bytes)."
                    )
                    if req.dry_run or job_cancel_ev.is_set():
                        summary = {"ok": True, "dry_run": True, **sel}
                        batches = 1 if sel["selected"] else 0
                        trials_done = 0
                    else:
                        if profile.get("kind") == "local":
                            raise RuntimeError("Select an SSH or HPC compute profile for remote backlog execution (or enable dry_run).")
                        raise RuntimeError("SSH/HPC backlog execution requires reachable remote host.")

                was_stopped = bool(summary.get("stopped"))
                finished_ts = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
                if was_stopped:
                    job_cancel_ev.set()
                    rec = db.update_backlog_run(
                        run_id,
                        status="cancelled",
                        batches_completed=batches,
                        trials_completed=trials_done,
                        finished_at=finished_ts,
                        summary=summary,
                    )
                    if rec:
                        hub.publish({"type": "backlog_update", "run": rec})
                    return summary

                if summary.get("ok") is False:
                    job_cancel_ev.clear()
                    rec = db.update_backlog_run(
                        run_id,
                        status="failed",
                        batches_completed=batches,
                        trials_completed=trials_done,
                        finished_at=finished_ts,
                        summary=summary,
                    )
                    if rec:
                        hub.publish({"type": "backlog_update", "run": rec})
                    raise RuntimeError(str(summary.get("error") or "Backlog coordinator run failed."))

                rec = db.update_backlog_run(
                    run_id,
                    status="completed",
                    batches_completed=batches,
                    trials_completed=trials_done,
                    finished_at=finished_ts,
                    summary=summary,
                )
                if rec:
                    hub.publish({"type": "backlog_update", "run": rec})
                return summary
            except Exception as exc:
                existing_rec = db.get_backlog_run(run_id)
                if existing_rec and existing_rec.get("status") not in ("failed", "cancelled"):
                    rec = db.update_backlog_run(
                        run_id,
                        status="failed",
                        finished_at=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                        summary={"ok": False, "error": str(exc)},
                    )
                    if rec:
                        hub.publish({"type": "backlog_update", "run": rec})
                raise
            finally:
                with backlog_lock:
                    backlog_stop_events.pop(run_id, None)

        try:
            job = jobs.start_callable_job(
                kind="hpc:backlog",
                description=f"HPC Backlog ({req.profile_id}, tag={tag})",
                target_fn=_backlog_worker,
                profile_id=req.profile_id,
                config_path=cfg_path,
                summary={"backlog_run_id": run_id},
                cancel_event=stop_ev,
            )
        except Exception:
            db.update_backlog_run(run_id, status="failed")
            raise

        return {"run": db.get_backlog_run(run_id), "job": job}

    @app.post("/api/hpc/backlog/{run_id}/stop")
    def stop_backlog_run(run_id: str) -> Dict[str, Any]:
        rec = db.get_backlog_run(run_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Backlog run not found: {run_id}")
        with backlog_lock:
            ev = backlog_stop_events.get(run_id)
        if ev is None or rec["status"] != "running":
            return {"run": rec}
        updated = db.request_backlog_stop(run_id)
        if updated and updated["status"] == "cancelling":
            ev.set()
        if updated:
            hub.publish({"type": "backlog_update", "run": updated})
        return {"run": updated}

    @app.post("/api/hpc/cleanup")
    def remote_video_cleanup(req: RemoteCleanupRequest) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(req.config_path)
        cfg = _read_yaml_config(cfg_path)
        tag = req.model_tag or _effective_prediction_tag(cfg)
        profiles = {p["id"]: p for p in adapters.load_compute_profiles(cfg_path)}
        profile = profiles.get(req.profile_id)
        if not profile:
            raise HTTPException(status_code=404, detail=f"Compute profile '{req.profile_id}' not found.")
        resolved_paths = _resolve_cfg_paths_anchored(cfg, cfg_path)
        local_root = resolved_paths["analysis_root"]
        cleanup_paths: Dict[str, Any] = dict(resolved_paths)
        if req.session_id:
            session = db.get_remote_session(req.session_id)
            if (not session or session.get("config_path") != str(cfg_path)
                    or session["profile_id"] != req.profile_id):
                raise HTTPException(status_code=404, detail="Remote batch was not found in this workspace.")
            summary = session.get("summary") or {}
            profile = summary.get("workspace_profile")
            result_paths = summary.get("result_paths") or {}
            if (session["status"] != "COMPLETED" or "triangulate" not in session.get("steps", [])
                    or not profile or "analysis_root" not in result_paths):
                raise HTTPException(status_code=409, detail="Cleanup needs a completed isolated 3D batch.")
            tag = session["model_tag"]
            local_root = Path(result_paths["analysis_root"])
            cleanup_paths = {k: Path(v) for k, v in result_paths.items() if v}

        from hashlib import sha256
        from behavior_pipeline.utils.file_io import locked_path

        audit_key = (str(cfg_path), profile, tag, str(local_root), req.session_id)
        scope_key = sha256(json.dumps(audit_key, sort_keys=True).encode()).hexdigest()[:20]
        pending_path = local_root / ".bp_runs" / f"cleanup-{scope_key}.json"

        def pending_cleanup():
            return json.loads(pending_path.read_text(encoding="utf-8")) if pending_path.is_file() else None

        if req.confirm_delete or req.discard_approval:
            try:
                with locked_path(pending_path, timeout=0):
                    pending = pending_cleanup()
                    if req.discard_approval:
                        if not pending or pending["audit_id"] != req.audit_id:
                            raise HTTPException(status_code=409, detail="Reload the pending cleanup approval first.")
                        pending_path.unlink()
                        with cleanup_lock:
                            cleanup_audits.pop(req.audit_id, None)
                        return {"ok": True}
                    if pending is None:
                        with cleanup_lock:
                            audit = cleanup_audits.get(req.audit_id)
                        if not audit or audit[0] <= time.monotonic() or audit[1] != audit_key:
                            raise HTTPException(status_code=409, detail="Run a cleanup audit for this workspace and batch first.")
                        pending = {**audit[2], "audit_id": req.audit_id}
                    elif pending["audit_id"] != req.audit_id:
                        raise HTTPException(status_code=409, detail="Reload the pending cleanup audit before confirming.")
                    expected = pending["outputs"]
                    if (
                        adapters.verify_cleanup_download(
                            local_root, tag, expected, cfg=cfg, workspace_paths=cleanup_paths
                        )
                        != expected
                    ):
                        raise HTTPException(status_code=409, detail="Local 3D results have changed since the audit.")
                    if not pending_path.exists():
                        with atomic_destination(pending_path) as staged:
                            staged.write_text(json.dumps(pending), encoding="utf-8")
                    result = adapters.cleanup_remote_tracked_videos(
                        profile, tag, confirm_delete=True, approved_files=pending["file_details"],
                        expected_outputs=expected, journal_id=pending["audit_id"],
                    )
                    if result.get("ok"):
                        pending_path.unlink(missing_ok=True)
                        with cleanup_lock:
                            cleanup_audits.pop(req.audit_id, None)
                    else:
                        result["audit_id"] = pending["audit_id"]
                        result["pending_approval"] = True
                    return result
            except OSError as exc:
                raise HTTPException(status_code=409, detail=f"Could not record cleanup approval: {exc}") from exc

        pending = pending_cleanup()
        if pending:
            return {**pending, "pending_approval": True,
                    "message": "Cleanup was interrupted. Confirm to resume the same approved file set."}
        res = adapters.cleanup_remote_tracked_videos(profile, tag)
        if res.get("ok") and res.get("file_details"):
            expected = res.get("outputs", {})
            if (
                expected
                and adapters.verify_cleanup_download(
                    local_root, tag, expected, cfg=cfg, workspace_paths=cleanup_paths
                )
                == expected
            ):
                audit_id = uuid.uuid4().hex
                with cleanup_lock:
                    now = time.monotonic()
                    for stale_id, (expires_at, _, _) in list(cleanup_audits.items()):
                        if expires_at <= now:
                            cleanup_audits.pop(stale_id)
                    cleanup_audits[audit_id] = (now + 600, audit_key, res)
                res["audit_id"] = audit_id
            else:
                res["error"] = "Download and validate matching 3D results for every trial before cleanup."
        return res

    # -- Telemetry: GPUs & Training Loss Curves --------------------------------

    @app.get("/api/telemetry/gpus")
    def get_gpu_telemetry() -> Dict[str, Any]:
        return adapters.query_local_gpus()

    @app.get("/api/telemetry/metrics")
    def get_training_metrics(config_path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)

        tag = _effective_prediction_tag(cfg)
        is_mv = bool((cfg.get("lightning_pose") or {}).get("multiview", False))
        scoped_model_root = paths_map["model_dir"] / tag / ("multiview" if is_mv else "single")

        search_roots = []
        if scoped_model_root.exists() and any(scoped_model_root.rglob("metrics.csv")):
            search_roots.append(scoped_model_root)
        else:
            tag_model_root = paths_map["model_dir"] / tag
            if tag_model_root.exists() and any(tag_model_root.rglob("metrics.csv")):
                search_roots.append(tag_model_root)
            else:
                for key in ("model_dir", "projects_root", "analysis_root"):
                    cand = paths_map.get(key)
                    if cand and Path(cand).exists() and Path(cand) not in search_roots:
                        search_roots.append(Path(cand))

        curves: List[Dict[str, Any]] = []
        seen_files: set[Path] = set()
        for root in search_roots:
            for mfile in sorted(root.rglob("metrics.csv")):
                resolved_m = mfile.resolve()
                if resolved_m in seen_files:
                    continue
                seen_files.add(resolved_m)
                try:
                    df = pd.read_csv(resolved_m)
                except Exception:
                    continue
                if "epoch" not in df.columns:
                    continue

                train_cols = [
                    c for c in df.columns
                    if ("train" in c.lower() and "loss" in c.lower()) or c == "total_unweighted_loss"
                ]
                val_cols = [c for c in df.columns if "val" in c.lower() and "loss" in c.lower()]
                t_col = train_cols[0] if train_cols else None
                v_col = val_cols[0] if val_cols else None
                if not t_col and not v_col:
                    continue

                by_epoch: Dict[int, Dict[str, Optional[float]]] = {}
                for _, row in df.iterrows():
                    ep_raw = pd.to_numeric(row.get("epoch"), errors="coerce")
                    if pd.isna(ep_raw):
                        continue
                    ep = int(ep_raw)
                    pt = by_epoch.setdefault(ep, {"epoch": ep, "train_loss": None, "val_loss": None})
                    if t_col:
                        tv = pd.to_numeric(row.get(t_col), errors="coerce")
                        if pd.notna(tv) and pd.notna(float(tv)):
                            pt["train_loss"] = round(float(tv), 6)
                    if v_col:
                        vv = pd.to_numeric(row.get(v_col), errors="coerce")
                        if pd.notna(vv) and pd.notna(float(vv)):
                            pt["val_loss"] = round(float(vv), 6)

                points = [by_epoch[k] for k in sorted(by_epoch)]
                if not points:
                    continue
                try:
                    label = resolved_m.relative_to(root.resolve()).as_posix()
                except ValueError:
                    label = resolved_m.name
                curves.append(
                    {
                        "label": label,
                        "path": str(resolved_m),
                        "train_metric": t_col,
                        "val_metric": v_col,
                        "points": points,
                    }
                )

        return {"curves": curves}

    # -- Diagnostics, Static Plots, CSV Ledgers & `avialsync` Export ----------

    def _allowed_report_roots(paths_map: Dict[str, Path]) -> List[Path]:
        roots: List[Path] = []
        for p in (
            paths_map.get("analysis_root"),
            paths_map.get("projects_root"),
            paths_map.get("model_dir"),
            REPO_ROOT / "outputs",
        ):
            if p is not None:
                roots.append(Path(p).resolve())
        return roots

    @app.get("/api/reports/summary")
    def get_reports_summary(config_path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        analysis_root = paths_map["analysis_root"]
        tag = _effective_prediction_tag(cfg)

        from urllib.parse import urlencode

        plot_dirs = [
            ("3D Trajectory Static Plots", analysis_root / "outputs" / "3D_trajectory" / "static_plots"),
            ("3D Triangulation Plots", analysis_root / "outputs" / "3d_triangulation"),
            ("Evaluation Raincloud & Error Plots", analysis_root / "outputs" / "evaluation"),
            ("Hardware Synchronization Plots", analysis_root / "outputs" / "hardware_analysis"),
            ("Repository Evaluation Outputs", REPO_ROOT / "outputs" / "evaluation"),
            ("Repository Summary Plots", REPO_ROOT / "outputs" / "summary"),
        ]
        plots: List[Dict[str, Any]] = []
        seen_pngs: set[Path] = set()
        for category, pdir in plot_dirs:
            if not pdir.exists():
                continue
            for png in sorted(pdir.rglob("*.png")):
                rp = png.resolve()
                if rp in seen_pngs:
                    continue
                seen_pngs.add(rp)
                q = urlencode({"config_path": str(cfg_path), "path": str(rp)})
                plots.append(
                    {
                        "name": png.name,
                        "category": category,
                        "path": str(rp),
                        "url": f"/api/reports/image?{q}",
                        "size_bytes": rp.stat().st_size,
                    }
                )

        def _read_csv_preview(csv_file: Path, max_rows: int = 250) -> Optional[Dict[str, Any]]:
            if not csv_file.exists():
                return None
            with csv_file.open("r", encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(fh)
                rows = []
                for idx, row in enumerate(reader):
                    if idx >= max_rows:
                        break
                    rows.append(dict(row))
                return {
                    "path": str(csv_file.resolve()),
                    "columns": list(reader.fieldnames or []),
                    "rows": rows,
                }

        ledger = (
            _read_csv_preview(analysis_root / "outputs" / "hardware_analysis" / "conversion_ledger.csv")
            or _read_csv_preview(analysis_root / "conversion_ledger.csv")
        )
        ssim_report = (
            _read_csv_preview(analysis_root / "outputs" / "ssim_report.csv")
            or _read_csv_preview(analysis_root / "ssim_report.csv")
        )

        export_dir = analysis_root / "tracking_export"
        exported_csvs = _current_export_files(export_dir, _effective_prediction_tag(cfg))

        return {
            "analysis_root": str(analysis_root),
            "model_tag": tag,
            "plots": plots,
            "conversion_ledger": ledger,
            "ssim_report": ssim_report,
            "tracking_export_dir": str(export_dir.resolve()),
            "exported_csvs": exported_csvs,
        }

    @app.get("/api/reports/image")
    def serve_report_image(
        path: str = Query(...),
        config_path: Optional[str] = Query(default=None),
    ) -> FileResponse:
        cfg_path = _resolve_active_config(config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        target = Path(path).resolve()

        if target.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg"}:
            raise HTTPException(status_code=400, detail="Only static diagnostic image files may be served.")

        allowed = _allowed_report_roots(paths_map)
        if not any(_is_subpath(target, root) for root in allowed):
            raise HTTPException(status_code=403, detail="Requested image path is outside workspace report directories.")
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Diagnostic image not found: {target}")
        media = "image/svg+xml" if target.suffix.lower() == ".svg" else ("image/png" if target.suffix.lower() == ".png" else "image/jpeg")
        return FileResponse(target, media_type=media)

    @app.post("/api/reports/export-avialsync")
    def export_for_avialsync(req: ExportAvialsyncRequest) -> Dict[str, Any]:
        from behavior_pipeline.pipeline.export import ExportError, export_trajectories

        cfg_path = _resolve_active_config(req.config_path)
        cfg = _read_yaml_config(cfg_path)
        paths_map = _resolve_cfg_paths_anchored(cfg, cfg_path)
        try:
            return export_trajectories(cfg, paths_map, req.model_tag or _effective_prediction_tag(cfg))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (ExportError, OSError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # -- Conda Environments & WSL2 DALI Manager --------------------------------

    @app.get("/api/environments")
    def get_environments() -> Dict[str, Any]:
        info = adapters.inspect_environments()
        dali = adapters.get_wsl2_dali_status()
        return {**info, "wsl2_dali": dali}

    @app.post("/api/environments/map")
    def map_environment_endpoint(req: MapEnvRequest) -> Dict[str, Any]:
        try:
            return adapters.map_environment(
                role_key=req.role_key,
                python_path=req.python_path,
                env_name=req.env_name,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/environments/provision")
    def provision_environment_endpoint(req: ProvisionEnvRequest) -> Dict[str, Any]:
        def _prov(on_log, _cancel):
            prov_kwargs: Dict[str, Any] = {"role_key": req.role_key, "on_log": on_log}
            if req.env_name:
                prov_kwargs["env_name"] = req.env_name
            res = adapters.provision_environment(**prov_kwargs)
            if isinstance(res, dict) and res.get("ok") is False:
                raise RuntimeError(str(res.get("error") or res.get("stderr") or f"Provisioning failed for {req.role_key}."))
            return res

        job = jobs.start_callable_job(
            kind=f"env:provision:{req.role_key}",
            description=f"Provision Conda environment for {req.role_key}",
            target_fn=_prov,
        )
        return {"job": job}

    @app.get("/api/environments/dali")
    def get_dali_status_endpoint() -> Dict[str, Any]:
        return adapters.get_wsl2_dali_status()

    @app.post("/api/environments/dali")
    def toggle_dali_patch_endpoint(req: DaliToggleRequest) -> Dict[str, Any]:
        try:
            res = adapters.set_wsl2_dali_patch(enable=req.enable)
            if isinstance(res, dict) and res.get("ok") is False:
                raise RuntimeError(str(res.get("error") or res.get("message") or "Failed to update WSL2 DALI patch."))
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def _is_subpath(target: Path, parent: Path) -> bool:
    try:
        target.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False
