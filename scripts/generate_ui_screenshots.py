#!/usr/bin/env python3
"""
Programmatic Web UI Screenshot Generator
========================================
Deterministic, self-contained documentation asset generator for the
``behavior-pipeline ui`` browser control plane.

Underlying Mechanics
--------------------
1. Constructs an isolated temporary multi-camera workspace populated with
   synthetic dual-sensor and single-sensor H.264/MP4 trial recordings,
   hardware synchronization logs, extracted multi-camera frames, atomic
   3-level MultiIndex ``CollectedData_*.csv`` annotations, Lightning Pose
   per-slot ``metrics.csv`` convergence histories, Anipose calibration files,
   2D/3D pose artifacts, ``avialsync`` export manifests, diagnostic figures,
   and SQLite job/session records.
2. Starts the production FastAPI + Uvicorn application (``create_app``) on an
   ephemeral loopback port with deterministic host/cluster environment stubs
   so generated screenshots never expose developer-specific paths or require
   live cluster hardware.
3. Drives a headless Chromium-family browser over the Chrome DevTools Protocol,
   captures clean README previews and outlined examples for the detailed guide,
   and keeps each numbered action table beside its screenshot.

Usage (from a git clone of the repository)
------------------------------------------
    python scripts/generate_ui_screenshots.py
    python scripts/generate_ui_screenshots.py --output-dir docs/images --scale 2.0
    python scripts/generate_ui_screenshots.py --verify-only
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import csv
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

EXPECTED_SCREENSHOTS: Tuple[str, ...] = (
    "ui_start.png",
    "ui_workspace_modal.png",
    "ui_folder_browser.png",
    "ui_step1_rig.png",
    "ui_step1_virtual_cameras.png",
    "ui_step2_ingest.png",
    "ui_step2_custom_sync.png",
    "ui_step2_existing_mp4.png",
    "ui_step2_convert.png",
    "ui_step2_import_result.png",
    "ui_step3_extract.png",
    "ui_step3_label.png",
    "ui_step4_train_hpc.png",
    "ui_step4_train_local.png",
    "ui_step5_track_local.png",
    "ui_step5_track_sessions.png",
    "ui_cluster_jobs.png",
    "ui_cluster_retry_download.png",
    "ui_step5_quota_loop.png",
    "ui_remote_logs_modal.png",
    "ui_step6_calibrate.png",
    "ui_step6_charuco.png",
    "ui_step7_triangulate.png",
    "ui_step8_export.png",
    "ui_figure_preview.png",
    "ui_system_envs.png",
    "ui_system_remote_envs.png",
    "ui_hpc_server_modal.png",
    "ui_console_drawer.png",
    "ui_run_context.png",
)

README_PREVIEWS = {
    "ui_start.png": "ui_preview_start.png",
    "ui_step3_label.png": "ui_preview_label.png",
}
SCREENSHOT_FILES = (*EXPECTED_SCREENSHOTS, *README_PREVIEWS.values())
UI_GUIDE = REPO_ROOT / "docs" / "07_web_ui_and_hpc_sessions.md"
GUIDE_SCREENSHOT = re.compile(
    r"^(?P<image>!\[[^\n]*\]\(images/(?P<name>ui_\w+\.png)\))\n\n"
    r"(?P<controls><details>\n<summary>What the numbers mean</summary>\n\n.*?\n</details>)$",
    re.MULTILINE | re.DOTALL,
)
DISPLAY_WORKSPACE_ROOT = "/data/reaching_cohort_01"
DISPLAY_RAW_ROOT = "/data/raw_recordings/2026-11-15"


# ==============================================================================
# 1. Synthetic Multi-Camera Workspace & Diagnostic Artifact Builder
# ==============================================================================


def _draw_synthetic_rodent_view(
    width: int,
    height: int,
    camera_label: str,
    frame_idx: int,
    mirror: bool = False,
) -> Tuple["Any", Dict[str, Tuple[float, float]]]:
    """Render a clean, high-contrast synthetic behavioral arena frame and return exact keypoint coordinates."""
    import cv2
    import numpy as np

    canvas = np.full((height, width, 3), 26, dtype=np.uint8)

    # Subtle arena background gradient & calibration grid
    for y in range(0, height, 40):
        cv2.line(canvas, (0, y), (width, y), (38, 38, 42), 1)
    for x in range(0, width, 40):
        cv2.line(canvas, (x, 0), (x, height), (38, 38, 42), 1)

    floor_y = int(height * 0.76)
    cv2.rectangle(canvas, (28, 28), (width - 28, height - 28), (72, 72, 78), 1)
    cv2.line(canvas, (28, floor_y), (width - 28, floor_y), (96, 102, 112), 2)

    # Perch & reaching pellet pedestal
    pedestal_x = int(width * 0.74)
    cv2.rectangle(canvas, (pedestal_x - 8, floor_y - 78), (pedestal_x + 8, floor_y), (92, 96, 104), -1)
    cv2.circle(canvas, (pedestal_x, floor_y - 84), 6, (180, 210, 245), -1, cv2.LINE_AA)

    phase = 0.14 * frame_idx
    reach_dx = int(14 * math.sin(phase))
    reach_dy = int(10 * math.cos(phase))

    cx = int(width * 0.44)
    cy = floor_y - 46

    # Body silhouette
    cv2.ellipse(canvas, (cx, cy), (88, 42), -6, 0, 360, (168, 172, 178), -1, cv2.LINE_AA)
    # Head silhouette
    head_cx, head_cy = cx + 88, cy - 18
    cv2.ellipse(canvas, (head_cx, head_cy), (42, 27), 10, 0, 360, (182, 186, 192), -1, cv2.LINE_AA)
    # Ear
    cv2.ellipse(canvas, (head_cx - 18, head_cy - 24), (11, 16), -18, 0, 360, (150, 154, 160), -1, cv2.LINE_AA)

    tail_pt = (cx - 96, cy + 8)
    tail_end = (cx - 158, cy - 18)
    cv2.line(canvas, tail_pt, tail_end, (152, 156, 164), 6, cv2.LINE_AA)

    snout_pt = (head_cx + 46, head_cy - 6)
    head_bar_pt = (head_cx - 8, head_cy - 32)
    cv2.rectangle(
        canvas,
        (head_bar_pt[0] - 12, head_bar_pt[1] - 4),
        (head_bar_pt[0] + 12, head_bar_pt[1] + 4),
        (215, 220, 228),
        -1,
    )

    left_paw_pt = (cx + 58 + reach_dx, floor_y - 36 - reach_dy)
    right_paw_pt = (cx + 28, floor_y - 8)
    cv2.line(canvas, (cx + 42, cy + 12), left_paw_pt, (176, 180, 188), 8, cv2.LINE_AA)
    cv2.line(canvas, (cx + 22, cy + 20), right_paw_pt, (150, 154, 162), 8, cv2.LINE_AA)
    cv2.circle(canvas, left_paw_pt, 6, (205, 208, 214), -1, cv2.LINE_AA)
    cv2.circle(canvas, right_paw_pt, 6, (185, 188, 196), -1, cv2.LINE_AA)

    keypoints: Dict[str, Tuple[float, float]] = {
        "snout": (float(snout_pt[0]), float(snout_pt[1])),
        "head_bar": (float(head_bar_pt[0]), float(head_bar_pt[1])),
        "left_paw": (float(left_paw_pt[0]), float(left_paw_pt[1])),
        "right_paw": (float(right_paw_pt[0]), float(right_paw_pt[1])),
        "tail_base": (float(tail_pt[0]), float(tail_pt[1])),
    }

    if mirror:
        canvas = cv2.flip(canvas, 1)
        keypoints = {k: (float(width - 1 - vx), float(vy)) for k, (vx, vy) in keypoints.items()}

    hud = f"{camera_label}   frame={frame_idx:05d}"
    cv2.putText(canvas, hud, (40, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (185, 192, 202), 1, cv2.LINE_AA)
    return canvas, keypoints


def _write_mp4(video_path: Path, frames: Sequence["Any"], fps: float = 100.0) -> None:
    import cv2

    video_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter could not open {video_path}")
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()


def _generate_diagnostic_figures(analysis_root: Path) -> None:
    """Render publication-style static 3D orthographic and evaluation raincloud figures."""
    import matplotlib.pyplot as plt
    import numpy as np

    rng = np.random.default_rng(42)

    # 1. Three-view orthographic 3D trajectory plot
    static_dir = analysis_root / "outputs" / "3D_trajectory" / "static_plots"
    static_dir.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, 1.0, 220)
    x = 35.0 * np.sin(2.0 * np.pi * t) + 12.0 * t
    y = 22.0 * np.cos(2.0 * np.pi * t)
    z = 42.0 * np.exp(-((t - 0.52) ** 2) / 0.035) + 4.0

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), dpi=160)
    projections = [
        (x, y, "Top-Down Projection (XY)", "X (mm)", "Y (mm)"),
        (x, z, "Front Projection (XZ)", "X (mm)", "Z (mm)"),
        (y, z, "Sagittal Projection (YZ)", "Y (mm)", "Z (mm)"),
    ]
    for ax, (u, v, title, xl, yl) in zip(axes, projections):
        sc = ax.scatter(u, v, c=t, cmap="viridis", s=14, alpha=0.9)
        ax.plot(u, v, color="#1d1d1f", linewidth=0.7, alpha=0.35)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel(xl, fontsize=8.5)
        ax.set_ylabel(yl, fontsize=8.5)
        ax.grid(True, alpha=0.25, linestyle="--")
    fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.82, label="Normalized Trial Time")
    fig.suptitle("Reaching Cohort 01 — Trial 01 Left Paw 3D Reconstruction (EKS)", fontsize=10.5, y=1.02)
    fig.savefig(
        static_dir / "date-2026-11-15__experiment-reaching__trial-trial_01__camera-3D__tag-cohort1_mv__filter-eks__static.png",
        bbox_inches="tight",
    )
    plt.close(fig)

    # 2. Evaluation error distribution comparison (Raw vs EKS)
    eval_dir = analysis_root / "outputs" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    bodyparts = ["snout", "head_bar", "left_paw", "right_paw", "tail_base"]
    raw_errs = [rng.lognormal(mean=0.65, sigma=0.38, size=140) for _ in bodyparts]
    eks_errs = [rng.lognormal(mean=0.22, sigma=0.26, size=140) for _ in bodyparts]

    fig2, ax2 = plt.subplots(figsize=(8.4, 3.6), dpi=160)
    pos_raw = np.arange(len(bodyparts)) * 2.2 - 0.32
    pos_eks = np.arange(len(bodyparts)) * 2.2 + 0.32
    bp1 = ax2.boxplot(raw_errs, positions=pos_raw, widths=0.48, patch_artist=True, showfliers=False)
    bp2 = ax2.boxplot(eks_errs, positions=pos_eks, widths=0.48, patch_artist=True, showfliers=False)
    for patch in bp1["boxes"]:
        patch.set_facecolor("#8ec5ff")
        patch.set_alpha(0.85)
    for patch in bp2["boxes"]:
        patch.set_facecolor("#34c759")
        patch.set_alpha(0.85)
    ax2.set_xticks(np.arange(len(bodyparts)) * 2.2)
    ax2.set_xticklabels(bodyparts, fontsize=9)
    ax2.set_ylabel("Euclidean Pixel Error (px)", fontsize=9)
    ax2.set_title("SideCam Multi-View Ensemble Pixel Error: Raw Mean vs. Paninski Lab EKS", fontsize=10, fontweight="bold")
    ax2.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Ensemble Mean (Raw)", "Kalman Smoothed (EKS)"], frameon=False, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    fig2.tight_layout()
    fig2.savefig(eval_dir / "SideCam_multiview_error_plot.png", bbox_inches="tight")
    plt.close(fig2)


def build_demo_workspace(root_dir: Path) -> Dict[str, Any]:
    """Populate a realistic, mathematically consistent multi-camera workspace for UI rendering."""
    import cv2
    import numpy as np
    import pandas as pd
    import yaml

    exp_dir = root_dir / "reaching_cohort_01"
    raw_root = root_dir / "raw_recordings" / "2026-11-15"
    run_dir = exp_dir / "run_20261115_103000"
    projects_dir = exp_dir / "projects"
    calib_dir = exp_dir / "calibration"
    outputs_dir = exp_dir / "outputs"

    for d in (exp_dir, raw_root, run_dir, projects_dir, calib_dir / "calibration", outputs_dir):
        d.mkdir(parents=True, exist_ok=True)

    cameras = ["SideCam", "MirrorSideCam", "FaceCam", "FrontCam"]
    bodyparts = ["snout", "head_bar", "left_paw", "right_paw", "tail_base"]
    skeleton = [
        ["head_bar", "snout"],
        ["head_bar", "left_paw"],
        ["head_bar", "right_paw"],
        ["head_bar", "tail_base"],
    ]

    # Generate combined physical SideCam (1440x540 = direct [0..720] + mirror [720..1440]) and secondary cams
    direct_frames = []
    combined_frames = []
    face_frames = []
    front_frames = []
    kps_by_cam_frame: Dict[str, Dict[int, Dict[str, Tuple[float, float]]]] = {c: {} for c in cameras}

    for f_idx in range(6):
        direct_img, direct_kp = _draw_synthetic_rodent_view(720, 540, "SideCam (Direct)", f_idx * 10, mirror=False)
        mirror_img_unflipped, mirror_kp_flipped = _draw_synthetic_rodent_view(
            720, 540, "MirrorSideCam", f_idx * 10, mirror=True
        )
        combined = np.concatenate([direct_img, mirror_img_unflipped], axis=1)
        face_img, face_kp = _draw_synthetic_rodent_view(720, 540, "FaceCam", f_idx * 10, mirror=False)
        front_img, front_kp = _draw_synthetic_rodent_view(720, 540, "FrontCam", f_idx * 10, mirror=False)

        direct_frames.append(direct_img)
        combined_frames.append(combined)
        face_frames.append(face_img)
        front_frames.append(front_img)

        kps_by_cam_frame["SideCam"][f_idx] = direct_kp
        kps_by_cam_frame["MirrorSideCam"][f_idx] = mirror_kp_flipped
        kps_by_cam_frame["FaceCam"][f_idx] = face_kp
        kps_by_cam_frame["FrontCam"][f_idx] = front_kp

    trial_specs = [
        ("2026-11-15/reaching_block_A/trial_01", True, None),
        ("2026-11-15/reaching_block_A/trial_02", True, None),
        ("2026-11-15/reaching_block_B/trial_03", True, None),
        ("2026-11-15/reaching_block_B/trial_04_drift", False, "Inter-camera drift 4.8 ms exceeds tolerance 2.0 ms"),
    ]

    # Calibration config.toml + solved calibration.toml (created before trial provenance sidecars)
    (calib_dir / "config.toml").write_text(
        'nesting = 0\n\n[calibration]\nboard_type = "checkerboard"\nboard_size = [6, 9]\nboard_square_side_length = 20.0\nfisheye = false\n',
        encoding="utf-8",
    )
    calib_toml_path = calib_dir / "calibration.toml"
    calib_blocks = []
    for c_idx, cname in enumerate(cameras):
        calib_blocks.append(
            f"[cam_{c_idx}]\n"
            f'name = "{cname}"\n'
            "size = [720, 540]\n"
            "matrix = [[820.0, 0.0, 360.0], [0.0, 820.0, 270.0], [0.0, 0.0, 1.0]]\n"
            "distortions = [0.0, 0.0, 0.0, 0.0]\n"
            f"rotation = [0.0, {c_idx * 0.12:.2f}, 0.0]\n"
            f"translation = [{c_idx * 48.0:.1f}, 0.0, 320.0]\n"
        )
    calib_blocks.append("[metadata]\nerror = 0.38\n")
    calib_toml_path.write_text("\n".join(calib_blocks), encoding="utf-8")

    from behavior_pipeline.core.provenance import input_identity
    from behavior_pipeline.utils.file_io import file_digest

    tag = "cohort1_mv"
    for rel_path, preflight_ok, err_msg in trial_specs:
        tdir = run_dir / rel_path
        tdir.mkdir(parents=True, exist_ok=True)
        _write_mp4(tdir / "SideCam.mp4", combined_frames)
        _write_mp4(tdir / "FaceCam.mp4", face_frames)
        _write_mp4(tdir / "FrontCam.mp4", front_frames)

        # Raw dropzone placeholders for scan preview
        raw_tdir = raw_root / Path(rel_path).name
        raw_tdir.mkdir(parents=True, exist_ok=True)
        for pcam in ("SideCam", "FaceCam", "FrontCam"):
            (raw_tdir / f"{pcam}-relative times.txt").write_text(
                "\n".join(f"{i}\t{i * 0.01:.6f}\t{1763200000.0 + i * 0.01:.6f}" for i in range(6)) + "\n",
                encoding="utf-8",
            )
            (tdir / f"{pcam}-relative times.txt").write_text(
                "\n".join(f"{i}\t{i * 0.01:.6f}\t{1763200000.0 + i * 0.01:.6f}" for i in range(6)) + "\n",
                encoding="utf-8",
            )

        if preflight_ok:
            (tdir / ".preflight_ok").write_text("ok\n", encoding="utf-8")
            pred_dir = tdir / "predictions" / tag
            pose2d_dir = tdir / "pose-2d" / tag
            pose3d_dir = tdir / "pose-3d" / tag
            pred_dir.mkdir(parents=True, exist_ok=True)
            pose2d_dir.mkdir(parents=True, exist_ok=True)
            pose3d_dir.mkdir(parents=True, exist_ok=True)

            for cam in cameras:
                (pred_dir / f"{cam}.csv").write_text("scorer,x,y,likelihood\n0,310.2,240.5,0.99\n", encoding="utf-8")
                (pred_dir / f"{cam}_eks.csv").write_text("scorer,x,y,likelihood\n0,310.1,240.4,0.99\n", encoding="utf-8")
                (pose2d_dir / f"{cam}.h5").write_bytes(b"HDF5_PLACEHOLDER")

            p3d_cols = ["fnum", "frame_time_s"]
            for bp in bodyparts:
                p3d_cols.extend([f"{bp}_x", f"{bp}_y", f"{bp}_z", f"{bp}_error", f"{bp}_ncams", f"{bp}_score"])
            p3d_rows = [",".join(p3d_cols)]
            for r_i in range(6):
                vals = [str(r_i), f"{r_i * 0.01:.6f}"]
                for bp_i in range(len(bodyparts)):
                    vals.extend([
                        f"{12.4 + bp_i * 4.0 + 0.3 * r_i:.3f}",
                        f"{-5.2 + bp_i * 2.1:.3f}",
                        f"{18.0 + 0.4 * r_i:.3f}",
                        "0.38",
                        "4",
                        "0.94",
                    ])
                p3d_rows.append(",".join(vals))
            pose3d_csv = pose3d_dir / f"{tdir.name}.csv"
            pose3d_csv.write_text("\n".join(p3d_rows) + "\n", encoding="utf-8")
            pose3d_csv.with_suffix(".metadata.json").write_text(
                json.dumps(
                    {
                        "pipeline_step": "triangulate",
                        "environment_role": "anipose",
                        "model_tag": tag,
                        "frames": 6,
                        "fps": 100.0,
                        "acquisition_sync": "timestamps_verified",
                        "bodyparts": bodyparts,
                        "output_sha256": file_digest(pose3d_csv),
                        "inputs": [
                            input_identity(calib_toml_path),
                            *(input_identity(pose2d_dir / f"{cam}.h5") for cam in cameras),
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            (tdir / ".preflight_failed").write_text(f"{err_msg}\n", encoding="utf-8")

    # Extracted multi-camera labeling sessions + atomic CollectedData_researcher.csv
    scorer = "researcher"
    frame_names = ["img00000.png", "img00020.png", "img00040.png"]
    for cam in cameras:
        dlc_proj = projects_dir / f"{cam}_DLC-{scorer}-2026-11-15"
        for session_stub in ("trial_01", "trial_02", "outliers_20261116_142000"):
            folder_name = session_stub if session_stub.startswith("outliers_") else f"{session_stub}_{cam}"
            ldir = dlc_proj / "labeled-data" / folder_name
            ldir.mkdir(parents=True, exist_ok=True)

            tuples = [(scorer, bp, coord) for bp in bodyparts for coord in ("x", "y")]
            mcols = pd.MultiIndex.from_tuples(tuples, names=["scorer", "bodyparts", "coords"])
            idx_tuples = []
            data_rows = []

            for f_i, fname in enumerate(frame_names):
                if cam == "SideCam":
                    img = direct_frames[f_i]
                elif cam == "MirrorSideCam":
                    img = combined_frames[f_i][:, 720:1440]
                elif cam == "FaceCam":
                    img = face_frames[f_i]
                else:
                    img = front_frames[f_i]
                cv2.imwrite(str(ldir / fname), img)

                idx_tuples.append(("labeled-data", folder_name, fname))
                row_vals: List[float] = []
                kp_map = kps_by_cam_frame[cam][f_i]
                for bp in bodyparts:
                    bx, by = kp_map[bp]
                    row_vals.extend([round(bx, 2), round(by, 2)])
                data_rows.append(row_vals)

            df = pd.DataFrame(data_rows, index=pd.MultiIndex.from_tuples(idx_tuples), columns=mcols)
            df.to_csv(ldir / f"CollectedData_{scorer}.csv")

        (dlc_proj / "config.yaml").write_text(
            yaml.safe_dump({"Task": f"{cam}_DLC", "scorer": scorer, "bodyparts": bodyparts, "skeleton": skeleton}),
            encoding="utf-8",
        )

    # Compiled Lightning Pose multiview dataset config + per-slot metrics.csv for Training Convergence plot
    lp_mv_dir = projects_dir / f"multiview_{tag}"
    lp_mv_dir.mkdir(parents=True, exist_ok=True)
    (lp_mv_dir / "config.yaml").write_text("data:\n  view_names: [SideCam, MirrorSideCam, FaceCam, FrontCam]\n", encoding="utf-8")

    for slot_idx, scale in enumerate((1.0, 0.92, 1.07)):
        slot_dir = outputs_dir / tag / "multiview" / f"model_{slot_idx}"
        slot_dir.mkdir(parents=True, exist_ok=True)
        rows = ["epoch,train_supervised_loss,val_supervised_loss"]
        for ep in range(0, 151, 5):
            tr_loss = (4.8 * math.exp(-ep / 38.0) + 0.34) * scale
            va_loss = (5.2 * math.exp(-ep / 42.0) + 0.46) * scale
            rows.append(f"{ep},{tr_loss:.5f},{va_loss:.5f}")
        (slot_dir / "metrics.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (slot_dir / "train_status.json").write_text(
            json.dumps({"status": "COMPLETED", "progress": {"completed": 150, "total": 150}, "epochs_completed": 150}),
            encoding="utf-8",
        )

    # Hardware conversion_ledger.csv & ssim_report.csv
    hw_dir = run_dir / "outputs" / "hardware_analysis"
    hw_dir.mkdir(parents=True, exist_ok=True)
    (hw_dir / ".ingest_complete").write_text("ok\n", encoding="utf-8")
    with (hw_dir / "conversion_ledger.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Trial", "Camera_Name", "AVI_Frames", "MP4_Frames", "Frame_Mismatch", "CRF", "Status"])
        for tname in ("trial_01", "trial_02", "trial_03"):
            for pcam in ("SideCam", "FaceCam", "FrontCam"):
                writer.writerow([tname, pcam, 9000, 9000, 0, 15, "OK"])

    with (run_dir / "outputs" / "ssim_report.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Trial", "Camera", "CRF", "SSIM", "Status"])
        for tname, ssim_v in (("trial_01", "0.9914"), ("trial_02", "0.9908"), ("trial_03", "0.9921")):
            for pcam in ("SideCam", "FaceCam", "FrontCam"):
                writer.writerow([tname, pcam, 15, ssim_v, "OK"])

    # Static 3D orthographic & evaluation diagnostic figures
    _generate_diagnostic_figures(run_dir)

    # Pipeline state manifest (written via canonical InterProcessLock-backed save_state)
    from behavior_pipeline.core.state import load_state, mark_step, save_state

    st = load_state(run_dir)
    for done_key in (
        "ingest",
        "preflight",
        "dlc-setup",
        "build-secondary",
        f"build-lp:{tag}",
        "train",
        "predict",
        "eks",
        f"eks2anipose:{tag}",
        "calibrate",
        f"triangulate:{tag}",
        f"visualize-3d:{tag}",
    ):
        mark_step(st, done_key, "done")
    save_state(st, run_dir)

    # Project config.yml
    cfg = {
        "cameras": cameras,
        "reference_camera": "SideCam",
        "bodyparts": bodyparts,
        "skeleton": skeleton,
        "ensemble_size": 3,
        "paths": {
            "raw_root": str(raw_root),
            "analysis_root": str(run_dir),
            "analysis_roots": {
                "run_20261115_103000": str(run_dir),
            },
            "active_analysis_root": "run_20261115_103000",
            "projects_root": str(projects_dir),
            "calibration_root": str(calib_dir),
            "model_dir": str(outputs_dir),
            "active_model_tag": "cohort1",
        },
        "annotation": {
            "backend": "native",
            "scorer": scorer,
            "num_frames": 40,
        },
        "sync": {
            "mode": "bonsai_tsv",
            "tolerance_ms": 2.0,
            "timestamp_col": 2,
            "frame_col": 0,
            "time_unit": "s",
        },
        "virtual_cameras": {
            "SideCam": {
                "source_camera": "SideCam",
                "crop": [0, 0, 720, 540],
                "flip_horizontal": False,
                "flip_vertical": False,
            },
            "MirrorSideCam": {
                "source_camera": "SideCam",
                "crop": [720, 0, 1440, 540],
                "flip_horizontal": True,
                "flip_vertical": False,
            },
        },
        "lightning_pose": {
            "multiview": True,
            "max_epochs": 150,
            "backbone": "resnet50_animal_ap10k",
            "image_height": 256,
            "image_width": 256,
            "smooth_param": 10.0,
        },
        "anipose": {
            "triangulation": {
                "score_threshold": 0.45,
            },
        },
    }
    cfg_path = exp_dir / "config.yml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Compute server profiles
    profiles_path = root_dir / "compute_profiles.json"
    profiles_payload = {
        "profiles": [
            {
                "id": "local",
                "name": "Local Workstation",
                "kind": "local",
            },
            {
                "id": "cluster-a100",
                "name": "Institutional Slurm HPC (A100)",
                "kind": "hpc",
                "host": "login.hpc.university.edu",
                "port": 22,
                "user": "researcher",
                "ssh_key_path": "~/.ssh/id_ed25519",
                "use_control_master": True,
                "session_mode": "auto",
                "remote_data_root": "/scratch/researcher/reaching_cohort_01",
                "remote_pipeline_root": "/home/researcher/multicam-3d-behavior-pipeline",
                "env_activate": "conda activate behavior-pipeline",
                "scheduler": "slurm",
                "partition": "gpu-a100",
                "account": "neuro_behavior_lab",
                "gpus": 1,
                "gpu_type": "a100",
                "cpus_per_task": 16,
                "mem_gb": 64,
                "walltime": "24:00:00",
                "module_loads": ["cuda/12.1"],
                "extra_directives": ["#SBATCH --qos=normal"],
            },
            {
                "id": "lab-gpu-srv",
                "name": "Lab Linux GPU Server (tmux)",
                "kind": "ssh",
                "host": "gpu01.neuro.university.edu",
                "port": 22,
                "user": "researcher",
                "ssh_key_path": "~/.ssh/id_ed25519",
                "use_control_master": True,
                "session_mode": "tmux",
                "remote_data_root": "/data/researcher/reaching_cohort_01",
                "remote_pipeline_root": "/opt/behavior-pipeline",
                "env_activate": "conda activate behavior-pipeline",
            },
        ]
    }
    profiles_path.write_text(json.dumps(profiles_payload, indent=2), encoding="utf-8")

    return {
        "exp_dir": exp_dir,
        "raw_root": raw_root,
        "run_dir": run_dir,
        "projects_dir": projects_dir,
        "calib_dir": calib_dir,
        "outputs_dir": outputs_dir,
        "cfg_path": cfg_path,
        "profiles_path": profiles_path,
        "tag": tag,
    }


# ==============================================================================
# 2. Deterministic Backend Adapter Stubs & SQLite Seeding
# ==============================================================================


@contextlib.contextmanager
def patched_deterministic_adapters():
    """Patch host-dependent environment and SSH probes with deterministic scientific fixtures."""
    from behavior_pipeline.web import adapters

    orig_inspect_env = adapters.inspect_environments
    orig_dali = adapters.get_wsl2_dali_status
    orig_rem_env = adapters.inspect_remote_environments
    orig_sess_status = adapters.check_profile_session_status
    orig_connect = adapters.connect_profile_session
    orig_read_logs = adapters.read_remote_session_logs
    orig_poll_sessions = adapters.poll_and_discover_remote_sessions

    def _fake_inspect_environments() -> Dict[str, Any]:
        discovered = [
            {
                "name": "behavior-pipeline",
                "prefix": "/opt/conda/envs/behavior-pipeline",
                "python_path": "/opt/conda/envs/behavior-pipeline/bin/python",
            },
            {
                "name": "bp_lightning-pose-eks",
                "prefix": "/opt/conda/envs/bp_lightning-pose-eks",
                "python_path": "/opt/conda/envs/bp_lightning-pose-eks/bin/python",
            },
            {
                "name": "bp_anipose",
                "prefix": "/opt/conda/envs/bp_anipose",
                "python_path": "/opt/conda/envs/bp_anipose/bin/python",
            },
            {
                "name": "bp_deeplabcut",
                "prefix": "/opt/conda/envs/bp_deeplabcut",
                "python_path": "/opt/conda/envs/bp_deeplabcut/bin/python",
            },
        ]
        return {
            "conda_available": True,
            "ffmpeg_available": True,
            "ffprobe_available": True,
            "is_wsl2": True,
            "host_platform": "wsl2",
            "discovered_envs": discovered,
            "gpus": [
                {
                    "index": 0,
                    "name": "NVIDIA RTX 4090",
                    "memory_used_mib": 1420,
                    "memory_total_mib": 24564,
                }
            ],
            "roles": {
                "lightning-pose": {
                    "label": "Lightning Pose + EKS",
                    "required": True,
                    "exists": True,
                    "env_name": "bp_lightning-pose-eks",
                    "python_path": "/opt/conda/envs/bp_lightning-pose-eks/bin/python",
                },
                "anipose": {
                    "label": "Anipose 3D",
                    "required": True,
                    "exists": True,
                    "env_name": "bp_anipose",
                    "python_path": "/opt/conda/envs/bp_anipose/bin/python",
                },
                "DEEPLABCUT": {
                    "label": "DeepLabCut (Optional Legacy)",
                    "required": False,
                    "exists": True,
                    "env_name": "bp_deeplabcut",
                    "python_path": "/opt/conda/envs/bp_deeplabcut/bin/python",
                },
            },
        }

    def _fake_dali_status() -> Dict[str, Any]:
        return {
            "available": True,
            "patched": True,
            "is_wsl2": True,
            "dali_py_path": "/opt/conda/envs/bp_lightning-pose-eks/lib/python3.10/site-packages/lightning_pose/data/dali.py",
            "message": "WSL2 CPU video reader active (fn.experimental.readers.video -> GPU tensor transfer).",
        }

    def _fake_remote_envs(profile_dict: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ok": True,
            "host": profile_dict.get("host") or "login.hpc.university.edu",
            "conda_available": True,
            "tmux_available": True,
            "discovered_envs": [
                {
                    "name": "behavior-pipeline",
                    "prefix": "/home/researcher/miniconda3/envs/behavior-pipeline",
                    "python_path": "/home/researcher/miniconda3/envs/behavior-pipeline/bin/python",
                },
                {
                    "name": "bp_lightning-pose-eks",
                    "prefix": "/home/researcher/miniconda3/envs/bp_lightning-pose-eks",
                    "python_path": "/home/researcher/miniconda3/envs/bp_lightning-pose-eks/bin/python",
                },
                {
                    "name": "bp_anipose",
                    "prefix": "/home/researcher/miniconda3/envs/bp_anipose",
                    "python_path": "/home/researcher/miniconda3/envs/bp_anipose/bin/python",
                },
            ],
            "gpus": [
                {"name": "NVIDIA A100-SXM4-80GB", "memory_total_mib": 81920},
            ],
            "roles": {
                "lightning-pose": {
                    "label": "Lightning Pose + EKS",
                    "exists": True,
                    "python_path": "/home/researcher/miniconda3/envs/bp_lightning-pose-eks/bin/python",
                },
                "anipose": {
                    "label": "Anipose 3D",
                    "exists": True,
                    "python_path": "/home/researcher/miniconda3/envs/bp_anipose/bin/python",
                },
            },
        }

    def _fake_session_status(profile_dict: Dict[str, Any]) -> Dict[str, Any]:
        user = profile_dict.get("user") or "researcher"
        host = profile_dict.get("host") or "login.hpc.university.edu"
        port = profile_dict.get("port") or 22
        return {
            "ok": True,
            "connected": True,
            "multiplex_active": True,
            "auth_required": False,
            "tmux_available": True,
            "scheduler_available": profile_dict.get("kind") == "hpc",
            "message": "Multiplexed SSH ControlMaster active (12h persistence)",
            "interactive_login_cmd": f"ssh -MNf -o ControlPersist=12h -S /tmp/bp_ctl_{user}_9f4c2a1b -p {port} {user}@{host}",
        }

    def _fake_read_logs(profile_dict: Dict[str, Any], session: Dict[str, Any], tail_lines: int = 160) -> Dict[str, Any]:
        tmux_name = session.get("tmux_session") or "bp_track_20261115T150500Z"
        user = profile_dict.get("user") or "researcher"
        host = profile_dict.get("host") or "gpu01.neuro.university.edu"
        port = profile_dict.get("port") or 22
        log_lines = [
            "[2026-11-15 15:05:02] Activated environment: behavior-pipeline",
            "[2026-11-15 15:05:04] Switching child worker via os.execve -> bp_lightning-pose-eks",
            "[predict] Selected GPU 0 (NVIDIA A100-SXM4-80GB, 79410 MiB free)",
            "[predict] Batched 3 verified trials across 4 views (model_0..model_2)",
            "[predict] Completed slot 0..2 inference in 41.8s — provenance sidecars written",
            "[eks] Running Paninski Lab singlecam Ensemble Kalman Smoother (workers=16, smooth_param=10.0)",
            "[eks] Wrote <Cam>.csv and <Cam>_eks.csv across 3/3 trials",
            "[eks2anipose] Transformed MirrorSideCam crop [720, 0, 1440, 540] + horizontal reflection -> pose-2d/cohort1_mv/",
            "EXIT:0",
        ]
        remote_log_path = session.get("remote_log_path") or "/data/researcher/reaching_cohort_01/.bp_jobs/bp_track.out"
        joined = "\n".join(log_lines)
        return {
            "ok": True,
            "remote_log_path": remote_log_path,
            "log_path": remote_log_path,
            "lines": joined,
            "output": joined,
            "tmux_attach_cmd": (
                f'ssh -t -p {port} {user}@{host} "tmux attach -t {tmux_name}"'
                if str(session.get("mode", "")).lower() == "tmux"
                else ""
            ),
        }

    adapters.inspect_environments = _fake_inspect_environments  # type: ignore[assignment]
    adapters.get_wsl2_dali_status = _fake_dali_status  # type: ignore[assignment]
    adapters.inspect_remote_environments = _fake_remote_envs  # type: ignore[assignment]
    adapters.check_profile_session_status = _fake_session_status  # type: ignore[assignment]
    adapters.connect_profile_session = _fake_session_status  # type: ignore[assignment]
    adapters.read_remote_session_logs = _fake_read_logs  # type: ignore[assignment]
    adapters.poll_and_discover_remote_sessions = lambda profile, sessions, **kwargs: {
        "ok": True, "updated_sessions": sessions, "discovered_untracked": [],
    }
    try:
        yield
    finally:
        adapters.inspect_environments = orig_inspect_env  # type: ignore[assignment]
        adapters.get_wsl2_dali_status = orig_dali  # type: ignore[assignment]
        adapters.inspect_remote_environments = orig_rem_env  # type: ignore[assignment]
        adapters.check_profile_session_status = orig_sess_status  # type: ignore[assignment]
        adapters.connect_profile_session = orig_connect  # type: ignore[assignment]
        adapters.read_remote_session_logs = orig_read_logs  # type: ignore[assignment]
        adapters.poll_and_discover_remote_sessions = orig_poll_sessions


def seed_database_records(app: Any, demo: Dict[str, Any]) -> None:
    """Seed realistic SQLite workspace, remote session, backlog, and job log records."""
    db = app.state.db
    cfg_str = str(demo["cfg_path"].resolve())
    tag = demo["tag"]

    db.register_project(demo["cfg_path"], name="reaching_cohort_01", analysis_root=str(demo["run_dir"]))

    db.upsert_remote_session(
        "sess_tmux_track_01",
        profile_id="lab-gpu-srv",
        remote_job_id="bp_track_20261115T150500Z",
        mode="tmux",
        config_path=cfg_str,
        model_tag=tag,
        tmux_session="bp_track_20261115T150500Z",
        remote_script_path="/data/researcher/reaching_cohort_01/.bp_jobs/bp_track_20261115T150500Z.sh",
        remote_log_path="/data/researcher/reaching_cohort_01/.bp_jobs/bp_track_20261115T150500Z.log",
        steps=["predict", "eks", "eks2anipose"],
        status="COMPLETED",
        exit_code="0",
        summary={
            "job_name": "bp_track_20261115T150500Z",
            "tmux_attach_cmd": 'ssh -t -p 22 researcher@gpu01.neuro.university.edu "tmux attach -t bp_track_20261115T150500Z"',
            "workspace_profile": {"remote_data_root": "/data/researcher/reaching_cohort_01"},
            "result_paths": {"analysis_root": str(demo["run_dir"])},
        },
    )

    db.upsert_remote_session(
        "sess_slurm_train_02",
        profile_id="cluster-a100",
        remote_job_id="4829104",
        mode="slurm",
        config_path=cfg_str,
        model_tag=tag,
        remote_script_path="/scratch/researcher/reaching_cohort_01/.bp_jobs/bp_train_4829104.sbatch",
        remote_log_path="/scratch/researcher/reaching_cohort_01/.bp_jobs/bp_train_4829104.out",
        steps=["train"],
        status="RUNNING",
        summary={"job_name": "bp_train_cohort1_mv"},
    )

    db.create_backlog_run(
        run_id="bkl_94a21c",
        profile_id="cluster-a100",
        config_path=cfg_str,
        model_tag=tag,
        budget_gb=50.0,
        dry_run=False,
        auto_cleanup=True,
        status="completed",
        summary={"batches_completed": 2, "trials_completed": 12},
    )
    db.update_backlog_run("bkl_94a21c", status="completed", batches_completed=2, trials_completed=12)
    db.create_backlog_run(
        run_id="bkl_372c67", profile_id="cluster-a100", config_path=cfg_str,
        model_tag=tag, budget_gb=50.0, status="interrupted",
        summary={"phase": "downloading", "error": "SSH connection expired."},
    )

    db.create_job(
        job_id="job_demo_seq_01",
        kind="sequence:predict+eks+eks2anipose",
        command="behavior-pipeline step predict && behavior-pipeline step eks && behavior-pipeline step eks2anipose",
        profile_id="local",
        config_path=cfg_str,
        status="completed",
    )
    db.update_job("job_demo_seq_01", status="completed", exit_code=0)
    sample_logs = [
        "[orchestrator] Active configuration: /data/reaching_cohort_01/config.yml (tag=cohort1_mv)",
        "[predict] GPU 0: NVIDIA RTX 4090 (22840 / 24564 MiB free) — launching batched multiview predictor",
        "[predict] Completed model_0, model_1, model_2 across 3 verified trials (trial_04_drift excluded by .preflight_failed)",
        "[eks] Smoothing 4 camera streams x 3 trials across 12 CPU workers (smooth_param=10.0)",
        "[eks2anipose] Wrote Anipose MultiIndex HDF5 files under <trial>/pose-2d/cohort1_mv/*.h5",
        "[orchestrator] Sequence completed cleanly (exit_code=0).",
    ]
    for idx, line in enumerate(sample_logs, start=1):
        db.append_job_log("job_demo_seq_01", idx, line)


# ==============================================================================
# 3. Headless Browser Engine (CDP over WebSockets)
# ==============================================================================


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def discover_browser_executable(explicit: Optional[str] = None) -> Optional[str]:
    """Locate a local Chromium, Chrome, or Edge binary across Linux, WSL2, macOS, and Windows."""
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists():
            return str(p)
        found = shutil.which(explicit)
        if found:
            return found
        raise FileNotFoundError(f"Requested browser binary not found: {explicit}")

    for cmd in (
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "microsoft-edge",
        "microsoft-edge-stable",
        "msedge",
        "chrome",
    ):
        found = shutil.which(cmd)
        if found:
            return found

    well_known = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
        "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    ]
    for cand in well_known:
        if Path(cand).exists():
            return cand
    return None


class CdpBrowserSession:
    """Minimal Chrome DevTools Protocol driver over ``websockets`` (a core package dependency)."""

    def __init__(self, browser_bin: str, width: int, height: int, scale: float) -> None:
        self.browser_bin = browser_bin
        self.width = width
        self.height = height
        self.scale = scale
        self._debug_port = _find_free_port()
        self._profile_dir = tempfile.TemporaryDirectory(prefix="bp_cdp_profile_")
        self._proc: Optional[subprocess.Popen] = None
        self._ws: Any = None
        self._msg_id = 0

    async def __aenter__(self) -> "CdpBrowserSession":
        import websockets

        args = [
            self.browser_bin,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--no-first-run",
            "--no-default-browser-check",
            "--hide-scrollbars",
            f"--window-size={self.width},{self.height}",
            f"--remote-debugging-port={self._debug_port}",
            "--remote-allow-origins=*",
            f"--user-data-dir={self._profile_dir.name}",
            "about:blank",
        ]
        self._proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        ws_url: Optional[str] = None
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self._debug_port}/json/list", timeout=1.0) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                    for t in targets:
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
            except Exception:
                await asyncio.sleep(0.2)

        if not ws_url:
            raise RuntimeError(f"Timed out waiting for DevTools WebSocket from {self.browser_bin}")

        self._ws = await websockets.connect(ws_url, max_size=64 * 1024 * 1024)
        await self.call("Page.enable")
        await self.call("Runtime.enable")
        await self.set_viewport(self.width, self.height)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
        if self._proc is not None:
            with contextlib.suppress(Exception):
                self._proc.terminate()
                self._proc.wait(timeout=5)
        with contextlib.suppress(Exception):
            self._profile_dir.cleanup()

    async def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._msg_id += 1
        req_id = self._msg_id
        payload = {"id": req_id, "method": method, "params": params or {}}
        await self._ws.send(json.dumps(payload))
        while True:
            raw = await self._ws.recv()
            msg = json.loads(raw)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result") or {}

    async def set_viewport(self, width: int, height: int) -> None:
        await self.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": int(width),
                "height": int(height),
                "deviceScaleFactor": float(self.scale),
                "mobile": False,
            },
        )

    async def goto(self, url: str) -> None:
        await self.call("Page.navigate", {"url": url})
        await self.evaluate(
            """
            new Promise((resolve) => {
              if (document.readyState === 'complete') resolve(true);
              else window.addEventListener('load', () => resolve(true), { once: true });
            })
            """
        )

    async def evaluate(self, expression: str) -> Any:
        res = await self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS evaluation error: {res['exceptionDetails']}")
        return (res.get("result") or {}).get("value")

    async def screenshot(self, dst_path: Path, min_height: int = 860, *, annotate: bool = False) -> List[Dict[str, str]]:
        await self.set_viewport(self.width, min_height)
        await asyncio.sleep(0.12)
        try:
            measured_h = await self.evaluate(
                """
                (() => {
                  window.scrollTo(0, 0);
                  document.documentElement.classList.add('screenshot-capture-mode');

                  const skipTags = new Set(['HTML', 'BODY', 'CANVAS', 'IMG', 'SVG', 'INPUT', 'SELECT', 'BUTTON', 'TEXTAREA']);
                  const isExcluded = (el) =>
                    !el ||
                    skipTags.has(el.tagName) ||
                    Boolean(el.closest('#console-drawer')) ||
                    el.classList.contains('cam-canvas-wrap') ||
                    el.classList.contains('crop-preview-box') ||
                    el.classList.contains('stepper-progress-track') ||
                    el.classList.contains('hig-progress-track');

                  const openBackdrop = [...document.querySelectorAll('.hig-backdrop:not(.hidden)')].at(-1) || null;
                  const openModal = openBackdrop ? openBackdrop.querySelector('.hig-sheet') : null;
                  const rootScope = openModal || document.querySelector('.app-shell') || document.body;

                  const rememberStyle = (el) => {
                    if (!el.hasAttribute('data-shot-orig-style')) {
                      el.setAttribute('data-shot-orig-style', el.getAttribute('style') ?? '__NONE__');
                    }
                  };

                  if (openBackdrop) {
                    rememberStyle(openBackdrop);
                    openBackdrop.style.setProperty('position', 'fixed', 'important');
                    openBackdrop.style.setProperty('align-items', 'flex-start', 'important');
                    openBackdrop.style.setProperty('overflow-y', 'visible', 'important');
                  }
                  if (openModal) {
                    rememberStyle(openModal);
                    openModal.style.setProperty('max-height', 'none', 'important');
                    openModal.style.setProperty('overflow', 'visible', 'important');
                  }

                  for (const el of rootScope.querySelectorAll('*')) {
                    if (isExcluded(el)) continue;
                    const cs = window.getComputedStyle(el);
                    if (cs.display === 'none' || cs.visibility === 'hidden') continue;

                    if (cs.position === 'sticky') {
                      rememberStyle(el);
                      el.style.setProperty('position', 'static', 'important');
                      el.style.setProperty('top', 'auto', 'important');
                    }

                    const scrollableY = cs.overflowY === 'auto' || cs.overflowY === 'scroll';
                    const clampedY = el.scrollHeight > el.clientHeight + 2 && cs.maxHeight && cs.maxHeight !== 'none';
                    if (scrollableY || clampedY) {
                      rememberStyle(el);
                      el.style.setProperty('max-height', 'none', 'important');
                      el.style.setProperty('overflow-y', 'visible', 'important');
                      if (el.scrollHeight > el.clientHeight + 2) {
                        el.style.setProperty('height', 'auto', 'important');
                      }
                    }
                  }

                  if (openModal) {
                    const rect = openModal.getBoundingClientRect();
                    return Math.ceil(Math.max(rect.bottom + 48, rect.height + 96));
                  }

                  let maxBottom = Math.max(document.body.scrollHeight, document.documentElement.scrollHeight);
                  const activePanel = document.querySelector('.step-panel.active');
                  if (activePanel) {
                    const pRect = activePanel.getBoundingClientRect();
                    maxBottom = Math.max(maxBottom, pRect.bottom + 44);
                    for (const child of activePanel.querySelectorAll('.hig-card, .step-footer-nav, details[open]')) {
                      const cRect = child.getBoundingClientRect();
                      if (cRect.height > 0) {
                        maxBottom = Math.max(maxBottom, cRect.bottom + 44);
                      }
                    }
                  }
                  const drawer = document.getElementById('console-drawer');
                  if (drawer && !drawer.classList.contains('hidden')) {
                    const dRect = drawer.getBoundingClientRect();
                    maxBottom += Math.ceil(dRect.height + 24);
                  }
                  return Math.ceil(maxBottom);
                })()
                """
            )
            target_h = max(int(min_height), min(int(measured_h or min_height), 12000))
            await self.set_viewport(self.width, target_h)
            await asyncio.sleep(0.18)

            clip_issue = await self.evaluate(
                """
                (() => {
                  const openBackdrop = [...document.querySelectorAll('.hig-backdrop:not(.hidden)')].at(-1) || null;
                  const openModal = openBackdrop ? openBackdrop.querySelector('.hig-sheet') : null;
                  if (openModal) {
                    const mRect = openModal.getBoundingClientRect();
                    if (mRect.bottom > window.innerHeight + 2) {
                      return `Modal ${openModal.id || openModal.className} bottom ${Math.round(mRect.bottom)} exceeds viewport ${window.innerHeight}`;
                    }
                    return '';
                  }
                  const activePanel = document.querySelector('.step-panel.active');
                  if (activePanel) {
                    const pRect = activePanel.getBoundingClientRect();
                    if (pRect.bottom > window.innerHeight + 4) {
                      return `Active panel ${activePanel.id} bottom ${Math.round(pRect.bottom)} exceeds viewport ${window.innerHeight}`;
                    }
                  }
                  return '';
                })()
                """
            )
            if clip_issue:
                raise RuntimeError(f"Screenshot vertical clipping detected for {dst_path.name}: {clip_issue}")

            actions = await self.evaluate(ANNOTATE_CONTROLS_JS) if annotate else []
            shot = await self.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        finally:
            await self.evaluate(
                """
                (() => {
                  document.getElementById('docs-action-callouts')?.remove();
                  document.documentElement.classList.remove('screenshot-capture-mode');
                  for (const el of document.querySelectorAll('[data-shot-orig-style]')) {
                    const orig = el.getAttribute('data-shot-orig-style');
                    el.removeAttribute('data-shot-orig-style');
                    if (orig === '__NONE__') el.removeAttribute('style');
                    else el.setAttribute('style', orig);
                  }
                })()
                """
            )
        png_bytes = base64.b64decode(shot["data"])
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dst_path.with_suffix(".png.tmp")
        tmp_path.write_bytes(png_bytes)
        tmp_path.replace(dst_path)
        return actions


# ==============================================================================
# 4. Deterministic UI Scene Orchestration
# ==============================================================================


SANITIZE_PATHS_JS = """
(paths) => {
  const replaceStr = (val) => {
    if (!val || typeof val !== 'string') return val;
    const norm = val.replace(/\\\\/g, '/');
    return paths.reduce((value, [from, to]) => value.split(from).join(to), norm);
  };
  document.querySelectorAll('input[type="text"], textarea').forEach((el) => {
    if (el.value) el.value = replaceStr(el.value);
  });
  const tree = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (tree.nextNode()) {
    const node = tree.currentNode;
    if (paths.some(([from]) => node.data.replace(/\\\\/g, '/').includes(from))) node.data = replaceStr(node.data);
  }
  document.querySelectorAll('[title]').forEach((el) => {
    if (paths.some(([from]) => el.title.replace(/\\\\/g, '/').includes(from))) el.title = replaceStr(el.title);
  });
}
"""

ANNOTATE_CONTROLS_JS = """
(() => {
  const dialog = [...document.querySelectorAll('.hig-backdrop:not(.hidden)')].at(-1);
  const scope = dialog || document;
  const normalize = (value) => (value || '').replace(/\\s+/g, ' ').trim();
  const label = (el) => normalize(el.getAttribute('aria-label')) ||
    normalize([...el.labels || []].map((item) => item.textContent).join(' ')) ||
    normalize(el.innerText) || normalize(el.title) || normalize(el.placeholder);
  const controls = [];
  const selector = 'button, summary, select, input:not([type="hidden"]), a[href], ' +
    '.fs-entry[title], .plot-card, #crop-canvas, #ann-multicam-grid canvas';
  for (const el of scope.querySelectorAll(selector)) {
    const rect = el.getBoundingClientRect();
    if (!rect.width || !rect.height || rect.left < 0 || rect.top < 0 ||
        rect.right > innerWidth || rect.bottom > innerHeight) continue;
    const hit = document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2);
    if (!el.contains(hit)) continue;
    controls.push({el, rect});
  }
  controls.sort((a, b) => Math.round(a.rect.top / 10) - Math.round(b.rect.top / 10) || a.rect.left - b.rect.left);

  const layer = document.createElement('div');
  layer.id = 'docs-action-callouts';
  layer.setAttribute('aria-hidden', 'true');
  layer.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647';
  const actions = controls.map(({el, rect}, index) => {
    const number = index + 1;
    const outline = document.createElement('div');
    outline.style.cssText = 'position:absolute;box-sizing:border-box;border:2px solid #1555a5;' +
      'border-radius:4px;box-shadow:0 0 0 1px white';
    Object.assign(outline.style, {left: rect.left + 'px', top: rect.top + 'px',
      width: rect.width + 'px', height: rect.height + 'px'});
    const badge = document.createElement('span');
    badge.textContent = String(number);
    badge.style.cssText = 'position:absolute;right:-5px;top:-9px;min-width:16px;padding:0 2px;' +
      'background:#1555a5;color:white;border:1px solid white;border-radius:4px;text-align:center;' +
      'font:bold 10px/13px system-ui;box-sizing:border-box';
    outline.append(badge);
    layer.append(outline);
    let name = label(el) || el.id || el.tagName.toLowerCase();
    let hint = normalize(el.title || el.getAttribute('aria-description'));
    if (el.matches('.plot-card')) hint = 'Open this figure in the larger preview.';
    if (el.matches('#crop-canvas')) name = 'Crop canvas';
    if (el.matches('#ann-multicam-grid canvas')) {
      name = el.closest('.ann-camera-card')?.querySelector('.ann-camera-name')?.textContent || 'Camera canvas';
      hint = 'Click to place a landmark. Right-click to mark it occluded. Scroll to zoom.';
    }
    return {number: String(number), label: name, hint,
      kind: el.tagName.toLowerCase(), disabled: Boolean(el.disabled)};
  });
  document.body.append(layer);
  return actions;
})()
"""

ACTION_HELP = {
    "Start": "Open the workflow chooser.",
    "Continue with the current dataset": "Go to Track using the active dataset and saved model.",
    "Change Dataset or Model": "Open the run context. Apply saves the dataset, model, and view mode.",
    "Review Trials": "Open the active dataset’s trial table.",
    "Import raw recordings": "Choose conversion and synchronization verification.",
    "Use existing MP4s": "Choose videos that are already converted. Verify them before activating the folder.",
    "Convert videos only": "Choose MP4 conversion to an output folder with synchronization checks skipped.",
    "Convert videos": "Return to the conversion form.",
    "Extract Frames": "Sample synchronized frames from the selected trials.",
    "Previous frame ([)": "Save pending edits and open the previous synchronized frame.",
    "Next frame (])": "Save pending edits and open the next synchronized frame.",
    "Save": "Save the current frame to the annotation CSV files.",
    "Prepare Training Dataset": "Build Lightning Pose training datasets from the saved labels.",
    "Reset Zoom & Pan": "Restore the original framing of the camera canvases.",
    "Add": "Extract additional frames per trial while preserving existing labels.",
    "Extract Outlier Frames": "Sample prediction frames that need review based on confidence and motion.",
    "This Computer": "Run the job on the machine or WSL environment where the UI was started.",
    "Cluster": "Show server and job options for remote execution.",
    "Connect": "Open SSH or show the terminal login command for interactive authentication.",
    "Manage Servers...": "Open server profiles and SSH settings.",
    "Multi-View": "Use a model with cross-camera constraints.",
    "Single-View": "Use independent per-camera models.",
    "Rebuild LP Dataset": "Refresh the Lightning Pose dataset from the current labels.",
    "Submit Detached Training": "Stage training inputs as configured and start a durable remote job.",
    "Cluster Jobs": "Open the workspace’s remote jobs and backlog history.",
    "Train Pose Model": "Start local Lightning Pose training for the active model.",
    "Predict": "Run pose inference for this selection with the active model.",
    "Smooth (EKS)": "Smooth predicted 2D coordinates with the Ensemble Kalman Smoother.",
    "Format 2D": "Write Anipose-compatible 2D pose files.",
    "Render Labeled Videos": "Render videos with pose predictions overlaid.",
    "Track Selected Trials": "Run prediction, smoothing, and 2D formatting in sequence.",
    "One Job": "Configure a detached remote tracking job.",
    "Process a Backlog": "Configure batches of untracked recordings within available scratch space.",
    "Submit Tracking Job": "Stage inputs as configured and queue the selected tracking steps.",
    "Refresh Jobs": "Poll the cluster and update the status of recorded or discovered jobs.",
    "Close": "Dismiss this panel.",
    "Logs": "Open the selected remote job’s log viewer.",
    "Stop": "Request cancellation of the selected job or backlog.",
    "Download Results": "Transfer artifacts from the completed job to its recorded local workspace.",
    "Retry Download": "Repeat the result transfer for the same job.",
    "Reuse Settings": "Load the server and batch settings for review before starting.",
    "1. Run Cleanup Audit": "Preview eligible remote videos and their reclaimable size. This records an approval.",
    "2. Confirm Delete Verified Videos": "Apply the recorded approval after rechecking the file set and 3D results.",
    "Discard Approval": "Remove the saved cleanup approval.",
    "Preview Batch": "Estimate the first batch from local recordings, sizes, and the chosen policy.",
    "Start or Resume Backlog": "Start processing or use a matching dataset, model, and server checkpoint.",
    "Use Saved Calibration": "Continue to 3D reconstruction using the existing calibration.",
    "Run Static Plots Only": "Generate plots from already reconstructed coordinates.",
    "Reconstruct 3D": "Triangulate selected trials using formatted 2D poses and camera calibration.",
    "Copy Export Folder": "Copy the local export folder path.",
    "Export 3D Trajectories": "Write trajectory CSVs and the avialsync manifest into the export folder.",
    "Run Evaluation Plots": "Generate evaluation diagnostics from available data.",
    "Run SSIM Quality Audit": "Compare source and converted image quality where both videos are available.",
    "Enter a directory or file path and press Enter to open it": "Enter a path on the machine hosting the UI.",
    "Kalman Smoothness Parameter": "Set the smoothing strength passed to EKS.",
    "Re-run completed sub-steps": "Run the selected tracking steps again even if their outputs already exist.",
    **{str(slot): f"Target model slot {slot} when running the selected training or tracking action." for slot in range(5)},
    "Check to include this trial in downstream extraction, prediction, and 3D reconstruction":
        "Include this trial when you save the selection.",
    "Excluded automatically because synchronization verification failed": "Fix the sync issue and verify the trial again before selecting it.",
    "Number of Frames": "Set how many synchronized frames to extract from the selected trials.",
    "Sampling Strategy": "Choose how the extractor distributes samples across time and appearance.",
    "Re-extract existing frames": "Allow extraction to replace previously sampled frames.",
    "Session": "Open another extracted trial or outlier session.",
    "Active frame": "Open a synchronized frame across all camera views.",
    "Brightness": "Adjust the display brightness of the camera views.",
    "Contrast": "Adjust the display contrast of the camera views.",
    "Session Filter": "Show all frames across selected sessions, only frames that still need labeling, or outlier sessions only.",
    "Show skeleton lines": "Display the saved connections between visible keypoints.",
    "Auto-advance keypoint": "Select the next keypoint after placing the current one.",
    "Add Frames per Trial": "Set how many additional synchronized frames to sample per trial.",
    "Sampling": "Choose how to sample the additional frames.",
    "Confidence <": "Flag predictions below this confidence when extracting outliers.",
    "Jump (px) >": "Flag predictions that move more than this threshold when extracting outliers.",
    "Ensemble Size (Models)": "Set the number of Lightning Pose models in the ensemble.",
    "Maximum Epochs": "Set the training epoch limit for each model.",
    "Backbone Network": "Choose the feature extractor used by Lightning Pose.",
    "Image Size (Height x Width)": "Set the training input image height in pixels.",
    "cfg-lp-w": "Set the training input image width in pixels.",
    "Re-train completed models": "Train the selected models again even if checkpoints already exist.",
    "Training target server": "Choose the compute profile that will run training.",
    "Session persistence mode": "Choose how the remote training process stays active after disconnecting.",
    "Upload local training inputs": "Stage training projects and dependencies before submitting the remote job.",
    "Remote tracking server": "Choose the compute profile that will run tracking.",
    "Tracking session persistence mode": "Choose how the remote tracking process stays active after disconnecting.",
    "Upload local trials and dependencies": "Stage the selected trials and their dependencies before starting tracking.",
    "Triangulate 3D": "Include 3D reconstruction in the remote job after the selected 2D steps.",
    "Force re-run": "Rerun the selected remote steps even if earlier results exist.",
    "Backlog target server": "Choose the cluster profile and scratch location for batch processing.",
    "Batch Policy": "Limit each batch by upload size, trials per experiment, or the remaining backlog.",
    "Maximum Trial Upload per Batch (GiB)": "Cap the recording data selected for upload in one batch.",
    "Preview the first batch without connecting": "Run the backlog in preview mode using the local trial selection.",
    "Cleanup workspace": "Choose the remote workspace whose eligible videos will be audited.",
    "Allow this backlog to remove remote videos after local 3D verification":
        "Allow automatic cleanup for this backlog after verifying the batch’s downloaded 3D results.",
    "Number of distinct markers in the ArUco dictionary (e.g., 50, 100, 250, 1000)":
        "Choose the dictionary size that matches the printed ChArUco board.",
    "Also generate static 3D trajectory plots": "Queue the plots after reconstructing the selected trials.",
    "Confidence Threshold": "Set the minimum 2D prediction confidence used for 3D reconstruction.",
    "Re-run completed trials": "Regenerate 3D results for selected trials that already have reconstruction output.",
}

def render_numbered_controls(actions: List[Dict[str, str]]) -> str:
    def cell(text: str) -> str:
        return text.replace("|", "&#124;").replace("[", "&#91;").replace("]", "&#93;").replace("<", "&lt;")

    lines = [
        "<details>", "<summary>What the numbers mean</summary>", "",
        "| No. | Control | Detail |", "| --- | --- | --- |",
    ]
    for action in actions:
        hint = action["hint"]
        if not hint or hint.casefold() == action["label"].casefold():
            hint = ACTION_HELP.get(action["label"]) or {
                "summary": "Show or hide these options.",
                "select": "Choose a value for this setting.",
                "input": "Set this value or toggle this option.",
            }.get(action["kind"], "Choose this action in the current view.")
        if action["label"].startswith(("Track new recordings ", "Train a new model ", "Convert videos only ")):
            hint = "Open this workflow and show its relevant steps."
        if action["disabled"]:
            hint = f"{hint} Unavailable in this example.".strip()
        lines.append(f"| {action['number']} | {cell(action['label'])} | {cell(hint)} |")
    lines += ["", "</details>"]
    return "\n".join(lines)


def write_screenshot_controls(output_dir: Path, scenes: Dict[str, List[Dict[str, str]]]) -> None:
    """Keep each action table attached to the screenshot whose numbers it explains."""
    tables = {filename: render_numbered_controls(actions) for filename, actions in scenes.items()}
    if output_dir.resolve() == (UI_GUIDE.parent / "images").resolve():
        guide = UI_GUIDE.read_text(encoding="utf-8")
        names = [match["name"] for match in GUIDE_SCREENSHOT.finditer(guide)]
        if sorted(names) != sorted(EXPECTED_SCREENSHOTS):
            raise ValueError(f"Every numbered screenshot needs one adjacent action table in {UI_GUIDE}")

        updated = GUIDE_SCREENSHOT.sub(
            lambda match: f"{match['image']}\n\n{tables.get(match['name'], match['controls'])}", guide
        )
        if updated != guide:
            UI_GUIDE.write_text(updated, encoding="utf-8")
        return

    lines = ["# Browser UI screenshots", "", "Numbers restart in each screenshot.", ""]
    for filename, table in tables.items():
        title = Path(filename).stem.removeprefix("ui_").replace("_", " ").capitalize()
        lines += [f"## {title}", "", f"![{title}](./{filename})", "", table, ""]
    (output_dir / "ui_screenshots.md").write_text("\n".join(lines), encoding="utf-8")


async def capture_all_scenes(
    session: CdpBrowserSession,
    base_url: str,
    demo: Dict[str, Any],
    output_dir: Path,
    only_names: Optional[set[str]] = None,
) -> List[Path]:
    """Navigate through every UI stage, drawer, popover, and modal and save crisp PNG screenshots."""
    written: List[Path] = []
    scenes: Dict[str, List[Dict[str, str]]] = {}
    real_exp = str(demo["exp_dir"].resolve())
    real_raw = str(demo["raw_root"].resolve())

    def _want(filename: str) -> bool:
        return not only_names or filename in only_names or Path(filename).stem in only_names

    async def _sanitize_dom() -> None:
        replacements = [
            (demo["exp_dir"].resolve().as_posix(), DISPLAY_WORKSPACE_ROOT),
            (demo["raw_root"].resolve().as_posix(), DISPLAY_RAW_ROOT),
            (demo["exp_dir"].resolve().parent.as_posix(), "/data/example"),
            (REPO_ROOT.as_posix(), "/opt/behavior-pipeline"),
            (Path.home().as_posix(), "/home/researcher"),
        ]
        await session.evaluate(f"({SANITIZE_PATHS_JS})({json.dumps(replacements)})")

    async def _close_overlays() -> None:
        await session.evaluate(
            """
            (() => {
              document.querySelectorAll('.hig-backdrop').forEach((m) => m.classList.add('hidden'));
              const pop = document.getElementById('popover-run-context');
              if (pop) pop.classList.add('hidden');
              const drawer = document.getElementById('console-drawer');
              if (drawer) drawer.classList.add('hidden');
              const banner = document.getElementById('inline-job-banner');
              if (banner) banner.classList.add('hidden');
              const badge = document.getElementById('header-console-badge');
              if (badge) badge.classList.add('hidden');
              const toast = document.getElementById('global-toast');
              if (toast) toast.classList.add('hidden');
            })()
            """
        )

    def _record_capture(dst: Path) -> None:
        print(f"  [OK] {dst.relative_to(REPO_ROOT) if dst.is_relative_to(REPO_ROOT) else dst}")
        written.append(dst)

    async def _save_preview(scene: str, min_height: int) -> None:
        filename = README_PREVIEWS[scene]
        if not _want(filename):
            return
        await _sanitize_dom()
        dst = output_dir / filename
        await session.screenshot(dst, min_height=max(min_height, math.ceil(700 / session.scale)))
        _record_capture(dst)

    async def _save(filename: str, min_height: int = 860) -> None:
        if not _want(filename):
            return
        await _sanitize_dom()
        dst = output_dir / filename
        actions = await session.screenshot(dst, min_height=min_height, annotate=True)
        if not actions:
            raise RuntimeError(f"No visible controls to annotate in {filename}")
        scenes[filename] = actions
        _record_capture(dst)

    # Seed a real export so the example can show its folder and manifest.
    req = urllib.request.Request(
        f"{base_url}/api/reports/export-avialsync",
        data=json.dumps({"config_path": str(demo["cfg_path"].resolve())}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        resp.read()

    await session.goto(base_url)
    await asyncio.sleep(0.9)
    await _save_preview("ui_start.png", min_height=560)
    await _save("ui_start.png", min_height=760)

    # 1. Workspace Project Modal
    await _close_overlays()
    await session.evaluate(
        """
        (() => {
          document.getElementById('btn-open-project-modal').click();
          document.getElementById('modal-project-name').value = 'reaching_cohort_01';
        })()
        """
    )
    await asyncio.sleep(0.25)
    await _save("ui_workspace_modal.png", min_height=780)
    await session.evaluate(f"""
        (async () => {{
          const mod = await import('/static/app.js');
          await mod.openFolderBrowser({json.dumps(real_exp)}, () => {{}}, {{allowFiles: true}});
        }})()
        """)
    await asyncio.sleep(0.4)
    await _save("ui_folder_browser.png", min_height=820)

    # 2. Step 1: Rig & Keypoints (Standard card + Skeleton Connections expanded)
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.switchView('step-setup');
          const toggle = document.getElementById('toggle-virtual-cameras');
          if (toggle.checked) {
            toggle.checked = false;
            toggle.dispatchEvent(new Event('change'));
          }
          const disclosures = document.querySelectorAll('#step-setup details.hig-disclosure');
          if (disclosures[0]) disclosures[0].open = true;
          if (disclosures[1]) disclosures[1].open = true;
        })()
        """
    )
    await asyncio.sleep(0.35)
    await _save("ui_step1_rig.png", min_height=920)

    # 3. Step 1: Virtual & Mirror Camera Regions Crop Drawer (with live frame & split preview)
    await session.evaluate(
        """
        (async () => {
          const disclosures = document.querySelectorAll('#step-setup details.hig-disclosure');
          if (disclosures[0]) disclosures[0].open = false;
          if (disclosures[1]) disclosures[1].open = false;
          const toggle = document.getElementById('toggle-virtual-cameras');
          toggle.checked = true;
          toggle.dispatchEvent(new Event('change'));
          const viewSel = document.getElementById('crop-view-select');
          if (viewSel && Array.from(viewSel.options).some(o => o.value === 'MirrorSideCam')) {
            viewSel.value = 'MirrorSideCam';
            viewSel.dispatchEvent(new Event('change'));
          }
          document.getElementById('btn-crop-load-frame').click();
        })()
        """
    )
    await session.evaluate(
        """
        new Promise((resolve) => {
          const deadline = Date.now() + 5000;
          const check = () => {
            const img = document.getElementById('crop-split-preview-img');
            if ((img && !img.classList.contains('hidden') && img.complete && img.naturalWidth > 0) || Date.now() > deadline) {
              resolve(true);
            } else {
              setTimeout(check, 80);
            }
          };
          check();
        })
        """
    )
    await asyncio.sleep(0.25)
    await _save("ui_step1_virtual_cameras.png", min_height=1100)

    # 4. Step 2: Import & Verify Videos (with Encoding & Sync Options + Imported Trials table)
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.switchView('step-ingest');
          const disc = document.querySelector('#step-ingest details.hig-disclosure');
          if (disc) disc.open = true;
          document.getElementById('raw-preview-summary').textContent =
            'Discovered 4 candidate trial folders (12 camera streams) in /data/raw_recordings/2026-11-15';
        })()
        """
    )
    await asyncio.sleep(0.4)
    await _save("ui_step2_ingest.png", min_height=980)
    await session.evaluate("""
        (() => {
          const mode = document.getElementById('cfg-sync-mode');
          mode.value = 'generic_table';
          mode.dispatchEvent(new Event('change'));
        })()
        """)
    await _save("ui_step2_custom_sync.png", min_height=1000)
    await session.evaluate("""
        (() => {
          const mode = document.getElementById('cfg-sync-mode');
          mode.value = 'bonsai_tsv';
          mode.dispatchEvent(new Event('change'));
        })()
        """)

    await session.evaluate("""document.querySelector('[data-ingest-mode="adopt"]').click()""")
    await _save("ui_step2_existing_mp4.png", min_height=880)
    await session.evaluate("""document.querySelector('[data-ingest-mode="convert"]').click()""")
    await _save("ui_step2_convert.png", min_height=840)
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          document.querySelector('[data-ingest-mode="ingest"]').click();
          const job = mod.state.jobs[0];
          window.originalScreenshotJobSummary = job.summary;
          job.summary = {...job.summary, ingest_result: {
            output_dir: '/data/reaching_cohort_01/run_20261115_154500',
            conversion: 'saved', verification: 'verified', audit: 'saved', activation: 'failed'
          }};
          await mod.focusJobInTerminal(job);
          document.querySelector('#ingest-result-card details').open = true;
          document.querySelector('#step-ingest > div details').open = false;
        })()
        """
    )
    await _save("ui_step2_import_result.png", min_height=960)
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          mod.state.jobs[0].summary = window.originalScreenshotJobSummary;
          await mod.refreshPipelineStatus();
        })()
        """
    )

    # 5. Step 3a: Initial Frame Extraction Progressive Empty State
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.switchView('step-label');
          document.getElementById('ann-studio-state').classList.add('hidden');
          document.getElementById('ann-empty-state').classList.remove('hidden');
          mod.setWideStudio('label', false);
          const disc = document.querySelector('#ann-empty-state details.hig-disclosure');
          if (disc) disc.open = true;
        })()
        """
    )
    await asyncio.sleep(0.25)
    await _save("ui_step3_extract.png", min_height=760)

    # 6. Step 3b: Synchronized Multi-Camera Labeling Studio
    await session.evaluate(
        """
        (async () => {
          const ann = await import('/static/annotator.js');
          await ann.refreshAnnotator();
          document.querySelectorAll('#ann-studio-state details').forEach((disclosure) => { disclosure.open = false; });
        })()
        """
    )
    await session.evaluate(
        """
        new Promise((resolve) => {
          const deadline = Date.now() + 5000;
          const check = () => {
            const canvases = document.querySelectorAll('#ann-multicam-grid canvas');
            if (canvases.length >= 4 || Date.now() > deadline) setTimeout(() => resolve(true), 350);
            else setTimeout(check, 80);
          };
          check();
        })
        """
    )
    await _save_preview("ui_step3_label.png", min_height=900)
    await session.evaluate("""
        document.querySelectorAll('#ann-studio-state details.hig-disclosure')
          .forEach((disclosure) => { disclosure.open = true; })
        """)
    await _save("ui_step3_label.png", min_height=980)

    # 7. Step 4: Train Pose Model (Remote GPU/HPC + Advanced Options + Sessions + Convergence Curves)
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.switchView('step-train');
          document.querySelector('[data-train-runon="remote"]').click();
          const disc = document.querySelector('#step-train details.hig-disclosure');
          if (disc) disc.open = true;
        })()
        """
    )
    await asyncio.sleep(0.5)
    await _save("ui_step4_train_hpc.png", min_height=1180)
    await session.evaluate("""document.querySelector('[data-train-runon="local"]').click()""")
    await _save("ui_step4_train_local.png", min_height=900)

    # 8. Step 5a: Track 2D Trajectories — Remote Session (tmux / Slurm) & Reconnect List
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.switchView('step-track');
          document.querySelector('[data-track-mode="local"]').click();
          document.querySelector('#track-local-pane details').open = true;
        })()
        """
    )
    await _save("ui_step5_track_local.png", min_height=940)
    await session.evaluate("document.getElementById('btn-track-cluster').click()")
    await asyncio.sleep(0.45)
    await _save("ui_step5_track_sessions.png", min_height=980)
    await session.evaluate("document.getElementById('btn-track-refresh-sessions').click()")
    await asyncio.sleep(0.45)
    await _save("ui_cluster_jobs.png", min_height=900)
    await session.evaluate(
        """
        (async () => {
          const success = document.querySelector('#track-sessions-list .btn-sess-pull:not([disabled])');
          if (!success) throw new Error('No completed cluster job with a result destination');
          const originalFetch = window.fetch;
          window.fetch = (url, init) => new URL(url, location.origin).pathname.endsWith('/pull')
            ? Promise.resolve(new Response(JSON.stringify({ok: false, error: 'Example SSH connection expired.'}),
                {headers: {'Content-Type': 'application/json'}}))
            : originalFetch(url, init);
          try {
            success.click();
            const until = Date.now() + 3000;
            while (![...document.querySelectorAll('.btn-sess-pull')].some((button) => button.textContent === 'Retry Download')) {
              if (Date.now() > until) throw new Error('Retry Download did not appear');
              await new Promise((resolve) => setTimeout(resolve, 50));
            }
          } finally {
            window.fetch = originalFetch;
          }
        })()
        """
    )
    await _save("ui_cluster_retry_download.png", min_height=900)

    # 9. Remote Session Logs & tmux Terminal Attach Modal
    await session.evaluate(
        """
        (() => {
          const rows = Array.from(document.querySelectorAll('#track-sessions-list .session-row-card'));
          const tmuxRow = rows.find((r) => r.textContent.includes('tmux')) || rows[0];
          const logBtn = tmuxRow ? tmuxRow.querySelector('.btn-sess-logs') : null;
          if (!logBtn) throw new Error('No recorded cluster jobs are available');
          logBtn.click();
          document.getElementById('modal-cluster-jobs').classList.add('hidden');
        })()
        """
    )
    await asyncio.sleep(0.45)
    await _save("ui_remote_logs_modal.png", min_height=820)

    # 10. Step 5b: Quota-Batched HPC Loop & Two-Step Verified Video Cleanup
    await _close_overlays()
    await session.evaluate(
        """
        (() => {
          document.querySelector('[data-track-mode="hpc"]').click();
          const cleanupDisc = document.querySelector('#track-hpc-pane details.hig-disclosure');
          if (cleanupDisc) cleanupDisc.open = true;
          const box = document.getElementById('cleanup-output-box');
          if (box) {
            box.classList.remove('hidden');
            box.textContent =
              '[DRY-RUN AUDIT] Verified non-empty pose-3d/cohort1_mv/*.csv on 3 remote trial directories:\\n' +
              '  /scratch/researcher/reaching_cohort_01/2026-11-15/reaching_block_A/trial_01 (3 MP4s, 780.4 MiB)\\n' +
              '  /scratch/researcher/reaching_cohort_01/2026-11-15/reaching_block_A/trial_02 (3 MP4s, 781.1 MiB)\\n' +
              '  /scratch/researcher/reaching_cohort_01/2026-11-15/reaching_block_B/trial_03 (3 MP4s, 779.8 MiB)\\n' +
              'Total reclaimable scratch space: 2.29 GiB (0 unverified trials touched).';
          }
          const confirmBtn = document.getElementById('btn-cleanup-confirm');
          if (confirmBtn) confirmBtn.disabled = false;
          document.getElementById('btn-cleanup-discard').classList.remove('hidden');
        })()
        """
    )
    await asyncio.sleep(0.35)
    await _save("ui_step5_quota_loop.png", min_height=1120)

    # 11. Step 6: Calibrate Camera Array
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.switchView('step-calibrate');
          document.querySelectorAll('#step-calibrate details.hig-disclosure').forEach((d) => { d.open = true; });
        })()
        """
    )
    await asyncio.sleep(0.35)
    await _save("ui_step6_calibrate.png", min_height=880)
    await session.evaluate("""document.querySelector('[data-calib-board="charuco"]').click()""")
    await _save("ui_step6_charuco.png", min_height=880)

    # 12. Step 7: Reconstruct 3D Trajectories
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.switchView('step-triangulate');
          const disc = document.querySelector('#step-triangulate details.hig-disclosure');
          if (disc) disc.open = true;
        })()
        """
    )
    await asyncio.sleep(0.35)
    await _save("ui_step7_triangulate.png", min_height=780)

    # 13. Step 8: Export & Diagnostics (Exported avialsync bundle + Figures Gallery + Sync/SSIM Ledgers)
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.switchView('step-export');
          document.querySelectorAll('#step-export details').forEach((disclosure) => { disclosure.open = true; });
        })()
        """
    )
    await session.evaluate(
        """
        new Promise((resolve) => {
          const deadline = Date.now() + 5000;
          const check = () => {
            const imgs = Array.from(document.querySelectorAll('#reports-plot-gallery img'));
            if ((imgs.length >= 2 && imgs.every(i => i.complete && i.naturalWidth > 0)) || Date.now() > deadline) {
              resolve(true);
            } else {
              setTimeout(check, 80);
            }
          };
          check();
        })
        """
    )
    await asyncio.sleep(0.25)
    await _save("ui_step8_export.png", min_height=1180)
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          const plot = document.querySelector('#reports-plot-gallery img');
          if (!plot) throw new Error('No report figure is available');
          mod.openLightbox(plot.alt || '3D trajectory', plot.src);
        })()
        """
    )
    await _save("ui_figure_preview.png", min_height=860)

    # 14. System & Environments — Local / WSL2 Tab
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.openSystemModal();
          document.querySelector('[data-env-scope="local"]').click();
        })()
        """
    )
    await asyncio.sleep(0.4)
    await _save("ui_system_envs.png", min_height=920)

    # 15. System & Environments — Remote Server / HPC Tab
    await session.evaluate(
        """
        (() => {
          document.querySelector('[data-env-scope="remote"]').click();
        })()
        """
    )
    await asyncio.sleep(0.5)
    await _save("ui_system_remote_envs.png", min_height=880)

    # 16. Compute Server Profiles Modal (with 2FA Multiplexed Login Command + Batch Script Preview)
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.openComputeProfilesModal();
          const sel = document.getElementById('hpc-profile-select');
          if (sel) {
            sel.value = 'cluster-a100';
            sel.dispatchEvent(new Event('change'));
          }
        })()
        """
    )
    await asyncio.sleep(0.4)
    await session.evaluate(
        """
        (() => {
          const twoFaBox = document.getElementById('prof-2fa-box');
          const cmdEl = document.getElementById('prof-login-cmd');
          if (twoFaBox && cmdEl) {
            cmdEl.textContent =
              'ssh -MNf -o ControlPersist=12h -S /tmp/bp_ctl_researcher_9f4c2a1b -p 22 researcher@login.hpc.university.edu';
            twoFaBox.classList.remove('hidden');
          }
          const scriptDisc = document.getElementById('prof-script-disclosure');
          if (scriptDisc) scriptDisc.open = true;
        })()
        """
    )
    await asyncio.sleep(0.3)
    await _save("ui_hpc_server_modal.png", min_height=1220)

    # 17. Header Active Tag Popover + Inline Running Banner + Slide-Up Console Drawer
    await _close_overlays()
    await session.evaluate(
        """
        (async () => {
          const mod = await import('/static/app.js');
          await mod.switchView('step-track');
          document.querySelector('[data-track-mode="local"]').click();
          document.getElementById('btn-open-console').click();
          const jobSel = document.getElementById('job-select');
          if (jobSel && jobSel.options.length > 0) {
            jobSel.selectedIndex = 0;
            jobSel.dispatchEvent(new Event('change'));
          }
          const banner = document.getElementById('inline-job-banner');
          if (banner) {
            banner.classList.remove('hidden');
            document.getElementById('inline-job-title').textContent = 'Running Prediction & Smoothing...';
            document.getElementById('inline-job-line').textContent =
              '[eks] Smoothing 4 camera streams x 3 trials across 12 CPU workers (smooth_param=10.0)';
          }
          const badge = document.getElementById('header-console-badge');
          if (badge) badge.classList.remove('hidden');
        })()
        """
    )
    await asyncio.sleep(0.4)
    await _save("ui_console_drawer.png", min_height=920)
    await _close_overlays()
    await session.evaluate("document.getElementById('btn-edit-run-context').click()")
    await _save("ui_run_context.png", min_height=850)

    if scenes:
        write_screenshot_controls(output_dir, scenes)

    return written


# ==============================================================================
# 5. PNG Integrity & Dimension Verification
# ==============================================================================


def verify_screenshots(output_dir: Path, names: Sequence[str] = SCREENSHOT_FILES) -> None:
    """Validate that every expected PNG exists, has intact CRC32 chunks, and decodes cleanly."""
    missing = [name for name in names if not (output_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing expected UI screenshot(s) in {output_dir}: {', '.join(missing)}")

    for name in names:
        path = output_dir / name
        raw = path.read_bytes()
        if len(raw) < 4096 or raw[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Invalid or truncated PNG header: {path}")
        width, height = struct.unpack(">II", raw[16:24])
        if width < 1200 or height < 700:
            raise ValueError(f"Unexpectedly small dimensions ({width}x{height}) in {path}")

        pos = 8
        idat_buf = bytearray()
        while pos < len(raw):
            length = struct.unpack(">I", raw[pos : pos + 4])[0]
            ctype = raw[pos + 4 : pos + 8]
            cdata = raw[pos + 8 : pos + 8 + length]
            crc_exp = struct.unpack(">I", raw[pos + 8 + length : pos + 12 + length])[0]
            crc_act = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
            if crc_exp != crc_act:
                raise ValueError(f"Corrupt PNG chunk {ctype!r} CRC in {path}")
            if ctype == b"IDAT":
                idat_buf.extend(cdata)
            pos += 12 + length
        zlib.decompress(bytes(idat_buf))


# ==============================================================================
# 6. Server Lifecycle & CLI Entry Point
# ==============================================================================


def run_generation(
    output_dir: Path,
    width: int = 1360,
    scale: float = 2.0,
    browser_bin: Optional[str] = None,
    only_names: Optional[Sequence[str]] = None,
) -> List[Path]:
    import uvicorn
    from behavior_pipeline.web.app import create_app

    resolved_browser = discover_browser_executable(browser_bin)
    if not resolved_browser:
        raise RuntimeError(
            "No Chromium, Google Chrome, or Microsoft Edge executable found on this host. "
            "Pass --browser-bin /path/to/chromium or install chromium / google-chrome."
        )

    with tempfile.TemporaryDirectory(prefix="bp_ui_docs_") as tmp_str:
        tmp_root = Path(tmp_str)
        demo = build_demo_workspace(tmp_root)

        prev_profiles_env = os.environ.get("BEHAVIOR_PIPELINE_PROFILES_PATH")
        os.environ["BEHAVIOR_PIPELINE_PROFILES_PATH"] = str(demo["profiles_path"])

        try:
            with patched_deterministic_adapters():
                app = create_app(
                    default_config=demo["cfg_path"],
                    db_path=tmp_root / "web_state.db",
                )
                seed_database_records(app, demo)

                port = _find_free_port()
                config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
                server = uvicorn.Server(config)
                server_thread = threading.Thread(target=server.run, daemon=True)
                server_thread.start()

                base_url = f"http://127.0.0.1:{port}"
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    try:
                        with urllib.request.urlopen(f"{base_url}/api/health", timeout=1.0) as resp:
                            if resp.status == 200:
                                break
                    except Exception:
                        time.sleep(0.15)
                else:
                    raise RuntimeError("Timed out waiting for ephemeral FastAPI server startup.")

                async def _drive() -> List[Path]:
                    async with CdpBrowserSession(
                        browser_bin=resolved_browser,
                        width=width,
                        height=900,
                        scale=scale,
                    ) as session:
                        return await capture_all_scenes(
                            session=session,
                            base_url=base_url,
                            demo=demo,
                            output_dir=output_dir,
                            only_names=set(only_names) if only_names else None,
                        )

                try:
                    written = asyncio.run(_drive())
                finally:
                    server.should_exit = True
                    server_thread.join(timeout=5.0)
        finally:
            if prev_profiles_env is None:
                os.environ.pop("BEHAVIOR_PIPELINE_PROFILES_PATH", None)
            else:
                os.environ["BEHAVIOR_PIPELINE_PROFILES_PATH"] = prev_profiles_env

    target_verify = [p.name for p in written] if only_names else SCREENSHOT_FILES
    verify_screenshots(output_dir, names=target_verify)
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Programmatically generate deterministic Web UI documentation screenshots."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "images",
        help="Destination directory for generated PNG screenshots (default: docs/images).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1360,
        help="Logical CSS viewport width in pixels (default: 1360).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="Device pixel ratio scale factor (default: 2.0).",
    )
    parser.add_argument(
        "--browser-bin",
        type=str,
        default=None,
        help="Optional explicit path to Chromium, Chrome, or Edge executable.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of screenshot filenames or stems to generate.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing PNG screenshots in --output-dir without regenerating.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = args.output_dir.resolve()
    if args.verify_only:
        verify_screenshots(out_dir)
        print(f"Verified {len(SCREENSHOT_FILES)} PNG screenshot(s) in {out_dir}")
        return 0

    print(f"Generating Web UI documentation screenshots into {out_dir} ...")
    written = run_generation(
        output_dir=out_dir,
        width=args.width,
        scale=args.scale,
        browser_bin=args.browser_bin,
        only_names=args.only,
    )
    print(f"Completed generation and CRC verification of {len(written)} screenshot(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
