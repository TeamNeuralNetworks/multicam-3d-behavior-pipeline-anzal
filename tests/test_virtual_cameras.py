"""
Unit tests for behavior_pipeline.core.virtual_cameras and downstream virtual
camera integrations across format_utils, preprocess, lp, anipose, and postprocess.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from behavior_pipeline.core.virtual_cameras import (
    VirtualViewSpec,
    extract_preview_frame_jpeg,
    get_virtual_cameras,
    is_derived_virtual_camera,
    resolve_camera_video,
    split_virtual_calibration_videos,
    transform_virtual_2d_coords,
)
from behavior_pipeline.pipeline import format_utils, orchestrator, preprocess
from behavior_pipeline.pipeline.steps import anipose as anipose_steps
from behavior_pipeline.pipeline.steps import postprocess as postprocess_steps


def _write_quadrant_video(path: Path, width: int = 120, height: int = 80, n_frames: int = 3) -> Path:
    cv2 = pytest.importorskip("cv2")
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (width, height))
    assert writer.isOpened(), "OpenCV VideoWriter failed to open test MP4"

    mid_x = width // 2
    mid_y = height // 2
    try:
        for idx in range(n_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            # Top-left: blue; Top-right: green; Bottom-left: red; Bottom-right: white
            frame[:mid_y, :mid_x] = (240, 20, 20)
            frame[:mid_y, mid_x:] = (20, 240, 20)
            frame[mid_y:, :mid_x] = (20, 20, 240)
            frame[mid_y:, mid_x:] = (240, 240, 240)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_zero_virtual_cameras_returns_empty_mapping():
    cfg = {"cameras": ["Overhead", "LateralLeft", "LateralRight"]}
    assert get_virtual_cameras(cfg) == {}
    for cam in cfg["cameras"]:
        assert is_derived_virtual_camera(cam, cfg) is False

    explicit_empty = {
        "cameras": ["SideCam", "MirrorSideCam"],
        "virtual_cameras": {},
        "preprocess": {
            "direct_crop": [0, 0, 720, 1080],
            "mirror_crop": [720, 0, 1440, 1080],
        },
    }
    assert get_virtual_cameras(explicit_empty) == {}


def test_legacy_preprocess_synthesizes_sidecam_and_mirrorsidecam():
    cfg = {
        "cameras": ["FaceCam", "SideCam", "MirrorSideCam"],
        "preprocess": {
            "direct_crop": [10, 20, 730, 1080],
            "mirror_crop": [730, 20, 1440, 1080],
            "mirror_flip": True,
        },
    }
    specs = get_virtual_cameras(cfg)
    assert set(specs.keys()) == {"SideCam", "MirrorSideCam"}
    assert specs["SideCam"] == VirtualViewSpec(
        name="SideCam",
        source_camera="SideCam",
        crop=(10, 20, 730, 1080),
        flip_horizontal=False,
        flip_vertical=False,
    )
    assert specs["MirrorSideCam"] == VirtualViewSpec(
        name="MirrorSideCam",
        source_camera="SideCam",
        crop=(730, 20, 1440, 1080),
        flip_horizontal=True,
        flip_vertical=False,
    )
    assert is_derived_virtual_camera("SideCam", cfg) is False
    assert is_derived_virtual_camera("MirrorSideCam", cfg) is True
    assert is_derived_virtual_camera("FaceCam", cfg) is False


def test_legacy_mirrorsidecam_without_preprocess_still_marks_derived(tmp_path: Path):
    cfg = {"cameras": ["SideCam", "MirrorSideCam"], "reference_camera": "SideCam"}
    specs = get_virtual_cameras(cfg)
    assert "MirrorSideCam" in specs
    assert specs["MirrorSideCam"].source_camera == "SideCam"
    assert is_derived_virtual_camera("MirrorSideCam", cfg) is True

    (tmp_path / "SideCam.mp4").touch()
    assert resolve_camera_video(tmp_path, "MirrorSideCam", cfg) == tmp_path / "SideCam.mp4"


def test_declarative_multi_mirror_dict_and_list_schemas(tmp_path: Path):
    cfg_dict = {
        "cameras": ["Overhead", "MirrorLeft", "MirrorRight", "MirrorVentral"],
        "virtual_cameras": {
            "Overhead": {
                "source_camera": "Overhead",
                "crop": [200, 100, 1000, 700],
            },
            "MirrorLeft": {
                "source_camera": "Overhead",
                "crop": [0, 100, 200, 700],
                "flip_horizontal": True,
            },
            "MirrorRight": {
                "source_camera": "Overhead",
                "crop": [1000, 100, 1200, 700],
                "flip_horizontal": True,
            },
            "MirrorVentral": {
                "source_camera": "Overhead",
                "crop": [200, 700, 1000, 900],
                "flip_vertical": True,
            },
        },
    }
    specs_from_dict = get_virtual_cameras(cfg_dict)
    assert len(specs_from_dict) == 4
    assert is_derived_virtual_camera("Overhead", cfg_dict) is False
    assert is_derived_virtual_camera("MirrorLeft", cfg_dict) is True
    assert is_derived_virtual_camera("MirrorRight", cfg_dict) is True
    assert is_derived_virtual_camera("MirrorVentral", cfg_dict) is True

    cfg_list = {
        "virtual_cameras": [spec.to_dict() for spec in specs_from_dict.values()]
    }
    specs_from_list = get_virtual_cameras(cfg_list)
    assert specs_from_list == specs_from_dict

    # Video fallback resolution for multiple virtual views sharing one physical camera
    (tmp_path / "Overhead.mp4").touch()
    for view in ("Overhead", "MirrorLeft", "MirrorRight", "MirrorVentral"):
        assert resolve_camera_video(tmp_path, view, cfg_dict) == tmp_path / "Overhead.mp4"

    # Dedicated pre-cropped virtual camera MP4 takes precedence over fallback
    (tmp_path / "MirrorLeft.mp4").touch()
    assert resolve_camera_video(tmp_path, "MirrorLeft", cfg_dict) == tmp_path / "MirrorLeft.mp4"


def test_invalid_virtual_view_spec_raises_value_error():
    with pytest.raises(ValueError, match="x2 > x1"):
        VirtualViewSpec(name="BadView", source_camera="Cam0", crop=(500, 0, 200, 400))

    with pytest.raises(ValueError, match="non-negative"):
        VirtualViewSpec(name="BadView", source_camera="Cam0", crop=(-1, 0, 200, 400))

    with pytest.raises(ValueError, match="4 integers"):
        VirtualViewSpec(name="BadView", source_camera="Cam0", crop=(0, 0, 100))  # type: ignore[arg-type]


def test_transform_virtual_2d_coords_crop_and_flips():
    spec_hv = VirtualViewSpec(
        name="CornerMirror",
        source_camera="MainCam",
        crop=(100, 50, 500, 350),  # width=400, height=300
        flip_horizontal=True,
        flip_vertical=True,
    )
    # Scalar point (150, 120) -> shifted (50, 70) -> flipped (349, 229)
    x_s, y_s = transform_virtual_2d_coords(150.0, 120.0, spec_hv)
    assert x_s == pytest.approx(349.0)
    assert y_s == pytest.approx(229.0)

    # NumPy array with NaN preservation and non-mutation of inputs
    x_in = np.array([100.0, 250.0, np.nan])
    y_in = np.array([50.0, 200.0, np.nan])
    x_arr, y_arr = transform_virtual_2d_coords(x_in, y_in, spec_hv)
    assert np.allclose(x_arr[:2], [399.0, 249.0])
    assert np.allclose(y_arr[:2], [299.0, 149.0])
    assert np.isnan(x_arr[2]) and np.isnan(y_arr[2])
    assert np.allclose(x_in[:2], [100.0, 250.0])

    # Flip without crop using explicit frame_shape=(height, width)
    spec_uncropped_flip = VirtualViewSpec(
        name="FullMirror",
        source_camera="MainCam",
        crop=None,
        flip_horizontal=True,
    )
    with pytest.raises(ValueError, match="without crop bounds or frame_shape"):
        transform_virtual_2d_coords(30.0, 40.0, spec_uncropped_flip)
    xf, yf = transform_virtual_2d_coords(30.0, 40.0, spec_uncropped_flip, frame_shape=(480, 640))
    assert (xf, yf) == (609.0, 40.0)


def test_eks_to_anipose_h5_generalizes_virtual_camera_transforms(tmp_path: Path):
    cols = pd.MultiIndex.from_tuples(
        [
            ("EKS", "paw", "x"),
            ("EKS", "paw", "y"),
            ("EKS", "paw", "likelihood"),
        ],
        names=["scorer", "bodyparts", "coords"],
    )
    cfg = {
        "cameras": ["Overhead", "MirrorLeft", "MirrorBottom"],
        "virtual_cameras": {
            "Overhead": {"source_camera": "Overhead", "crop": [200, 100, 800, 500]},
            "MirrorLeft": {
                "source_camera": "Overhead",
                "crop": [0, 100, 200, 500],
                "flip_horizontal": True,
            },
            "MirrorBottom": {
                "source_camera": "Overhead",
                "crop": [200, 500, 800, 700],
                "flip_vertical": True,
            },
        },
    }

    left_csv = tmp_path / "MirrorLeft_eks.csv"
    pd.DataFrame([[40.0, 160.0, 0.95]], columns=cols).to_csv(left_csv)
    left_h5 = format_utils.eks_to_anipose_h5(left_csv, tmp_path / "MirrorLeft_eks.h5", cfg=cfg)
    left_df = pd.read_hdf(left_h5, key="df_with_missing")
    # width=200: 199 - (40 - 0) = 159; y: 160 - 100 = 60
    assert left_df.iloc[0].tolist() == pytest.approx([159.0, 60.0, 0.95])

    bottom_csv = tmp_path / "MirrorBottom_eks.csv"
    pd.DataFrame([[250.0, 550.0, 0.90]], columns=cols).to_csv(bottom_csv)
    bottom_h5 = format_utils.eks_to_anipose_h5(bottom_csv, tmp_path / "MirrorBottom_eks.h5", cfg=cfg)
    bottom_df = pd.read_hdf(bottom_h5, key="df_with_missing")
    # x: 250 - 200 = 50; height=200: 199 - (550 - 500) = 149
    assert bottom_df.iloc[0].tolist() == pytest.approx([50.0, 149.0, 0.90])

    # Verify load_crop_config compatibility when SideCam/MirrorSideCam are in virtual_cameras
    vc_legacy_cfg = {
        "virtual_cameras": {
            "SideCam": {"source_camera": "SideCam", "crop": [0, 0, 720, 1080]},
            "MirrorSideCam": {
                "source_camera": "SideCam",
                "crop": [720, 0, 1440, 1080],
                "flip_horizontal": True,
            },
        }
    }
    assert preprocess.load_crop_config(vc_legacy_cfg) == (
        (0, 0, 720, 1080),
        (720, 0, 1440, 1080),
        True,
    )


def test_extract_preview_frame_jpeg_crop_and_flips(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    vid_path = _write_quadrant_video(tmp_path / "Overhead.mp4", width=120, height=80, n_frames=3)

    full_jpeg = extract_preview_frame_jpeg(vid_path, frame_index=1)
    assert full_jpeg[:3] == b"\xff\xd8\xff"
    full_img = cv2.imdecode(np.frombuffer(full_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert full_img.shape == (80, 120, 3)

    # Crop top half [0, 0, 120, 40] (left=blue, right=green) and flip horizontally -> left=green, right=blue
    flipped_jpeg = extract_preview_frame_jpeg(
        vid_path,
        frame_index=0,
        crop=(0, 0, 120, 40),
        flip_horizontal=True,
        flip_vertical=False,
    )
    flipped_img = cv2.imdecode(np.frombuffer(flipped_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert flipped_img.shape == (40, 120, 3)
    left_pixel = flipped_img[20, 15]
    right_pixel = flipped_img[20, 105]
    assert int(left_pixel[1]) > 180 and int(left_pixel[0]) < 80  # green moved to left
    assert int(right_pixel[0]) > 180 and int(right_pixel[1]) < 80  # blue moved to right

    with pytest.raises(ValueError, match="exceeds frame bounds"):
        extract_preview_frame_jpeg(vid_path, crop=(0, 0, 999, 80))


def test_split_virtual_calibration_videos_multi_mirror_and_backup(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    calib_root = tmp_path / "calibration_proj"
    calib_sub = calib_root / "calibration"
    _write_quadrant_video(calib_sub / "Overhead.mp4", width=120, height=80, n_frames=4)

    cfg = {
        "cameras": ["Overhead", "MirrorLeft", "MirrorBottom"],
        "virtual_cameras": {
            "Overhead": {"source_camera": "Overhead", "crop": [0, 0, 60, 40]},
            "MirrorLeft": {
                "source_camera": "Overhead",
                "crop": [60, 0, 120, 40],
                "flip_horizontal": True,
            },
            "MirrorBottom": {
                "source_camera": "Overhead",
                "crop": [0, 40, 120, 80],
                "flip_vertical": True,
            },
        },
    }

    written = split_virtual_calibration_videos(calib_root, cfg)
    assert len(written) == 3
    assert (calib_sub / "Overhead_combined.mp4").exists()
    assert (calib_sub / "Overhead.mp4").exists()
    assert (calib_sub / "MirrorLeft.mp4").exists()
    assert (calib_sub / "MirrorBottom.mp4").exists()

    def _dims(p: Path) -> tuple[int, int]:
        cap = cv2.VideoCapture(str(p))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return w, h

    assert _dims(calib_sub / "Overhead_combined.mp4") == (120, 80)
    assert _dims(calib_sub / "Overhead.mp4") == (60, 40)
    assert _dims(calib_sub / "MirrorLeft.mp4") == (60, 40)
    assert _dims(calib_sub / "MirrorBottom.mp4") == (120, 40)

    # Idempotent on second invocation
    assert split_virtual_calibration_videos(calib_root, cfg) == []


def test_pipeline_steps_use_generalized_virtual_camera_helpers(monkeypatch, tmp_path: Path):
    cfg = {
        "paths": {"active_analysis_root": "default"},
        "cameras": ["Overhead", "MirrorLeft", "MirrorRight"],
        "reference_camera": "Overhead",
        "virtual_cameras": {
            "MirrorLeft": {"source_camera": "Overhead", "crop": [0, 0, 320, 480], "flip_horizontal": True},
            "MirrorRight": {"source_camera": "Overhead", "crop": [320, 0, 640, 480], "flip_horizontal": True},
        },
    }

    # 1. postprocess._build_render_jobs falls back to Overhead.mp4 for both virtual mirrors
    trial_dir = tmp_path / "run" / "trial_01"
    pred_dir = trial_dir / "predictions" / "default"
    pred_dir.mkdir(parents=True)
    (trial_dir / "Overhead.mp4").touch()
    for cam in cfg["cameras"]:
        (pred_dir / f"{cam}.csv").write_text("raw\n", encoding="utf-8")
        (pred_dir / f"{cam}_eks.csv").write_text("eks\n", encoding="utf-8")

    jobs, skipped_vid, skipped_eks, _, _ = postprocess_steps._build_render_jobs(
        [trial_dir],
        cfg["cameras"],
        "default",
        "default",
        "singleview",
        force=True,
        cfg=cfg,
    )
    assert skipped_vid == 0 and skipped_eks == 0
    assert len(jobs) == 3
    assert all(Path(j["video_src"]) == trial_dir / "Overhead.mp4" for j in jobs)

    # 2. anipose._calibration_preflight skips derived virtual cameras and requires only Overhead.mp4
    calib_root = tmp_path / "calib"
    (calib_root / "calibration").mkdir(parents=True)
    (calib_root / "config.toml").write_text('[cameras]\nnames = ["Overhead"]\n', encoding="utf-8")
    (calib_root / "calibration" / "Overhead.mp4").touch()
    with patch.object(
        anipose_steps,
        "_probe_video_format",
        return_value={"codec": "h264", "pix_fmt": "yuv420p", "width": "640", "height": "480", "fps": "30"},
    ):
        anipose_steps._calibration_preflight(cfg, calib_root, tmp_path / "run")

    # 3. lp.run_predict falls back to Overhead.mp4 for custom virtual camera MirrorLeft
    import json
    from behavior_pipeline.core.provenance import input_identity
    from tests.pose_fixtures import write_prediction

    monkeypatch.setattr("behavior_pipeline.pipeline.batch_convert.probe_frames_fast", lambda video: 2)
    outputs_root = tmp_path / "outputs"
    model_dir = outputs_root / "default" / "single" / "model_0" / "MirrorLeft"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("data:\n  keypoint_names: [paw]\n", encoding="utf-8")
    (model_dir / "train_status.json").write_text(
        '{"status": "COMPLETED", "progress": {"completed": 1, "total": 1}}',
        encoding="utf-8",
    )
    (model_dir / "model.ckpt").touch()

    class FakeProc:
        args = ["python", "-m", "behavior_pipeline.pipeline.lp_predict_video"]
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

        def kill(self):
            pass

    def fake_popen(cmd, env, stdout, stderr):
        out_idx = cmd.index("--output_dirs")
        end_idx = cmd.index("--skip_viz") if "--skip_viz" in cmd else len(cmd)
        for vp, od in zip([Path(p) for p in cmd[4:out_idx]], [Path(p) for p in cmd[out_idx + 1 : end_idx]]):
            od.mkdir(parents=True, exist_ok=True)
            write_prediction(od / f"{vp.stem}.csv")
            (od / "prediction_inputs.json").write_text(json.dumps({"inputs": [input_identity(vp)]}))
        return FakeProc()

    monkeypatch.setattr("behavior_pipeline.pipeline.steps.lp._require_env", lambda *a, **kw: None)
    monkeypatch.setattr(orchestrator, "_select_free_gpu", lambda: ("0", 9999, 9999))
    monkeypatch.setattr(orchestrator.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda s: None)

    predict_cfg = dict(cfg)
    predict_cfg["cameras"] = ["MirrorLeft"]
    paths = {
        "analysis_root": tmp_path / "run",
        "projects_root": tmp_path / "projects",
        "model_dir": outputs_root,
        "raw_root": tmp_path,
        "calibration_root": calib_root,
    }
    paths["projects_root"].mkdir(exist_ok=True)
    assert orchestrator._dispatch("predict", predict_cfg, paths, tmp_path, force=True) is True
    assert (pred_dir / "model_0" / "MirrorLeft.csv").exists()
