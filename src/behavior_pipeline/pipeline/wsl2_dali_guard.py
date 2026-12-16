"""Runtime WSL2 NVIDIA DALI compatibility guard and short-video sequence clamp."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Iterable


def ensure_wsl2_dali_compatible() -> str:
    """Ensure Lightning Pose's DALI video reader uses CPU decode + GPU transfer on WSL2.

    Native Linux workstations and Slurm HPC nodes are untouched and retain hardware
    NVDEC ``fn.readers.video(device='gpu')``.  On WSL2 (where NVDEC hardware video
    decoding is unavailable in Linux guests), this guard checks ``lightning_pose/data/dali.py``
    before Lightning Pose imports it:
      1. If unpatched and writable, applies ``set_wsl2_dali_patch(enable=True)`` atomically.
      2. If read-only or unpatchable on disk, installs an in-memory wrapper around
         ``nvidia.dali.fn.readers.video`` that transparently delegates ``device='gpu'``
         reads to ``fn.experimental.readers.video(device='cpu', ...)`` + ``FLOAT`` cast
         + ``.gpu()`` transfer.

    Returns one of ``"not_wsl2"``, ``"disabled"``, ``"already_patched"``,
    ``"patched_disk"``, ``"patched_memory"``, or ``"unavailable"``.
    """
    if os.environ.get("BEHAVIOR_DISABLE_WSL2_DALI_AUTOPATCH") == "1":
        return "disabled"

    from behavior_pipeline.compute.env_manager import _detect_wsl2, set_wsl2_dali_patch

    if not _detect_wsl2():
        return "not_wsl2"

    try:
        spec = importlib.util.find_spec("lightning_pose.data.dali")
    except Exception:
        spec = None

    dali_origin = Path(spec.origin) if spec and spec.origin else None
    if dali_origin and dali_origin.is_file():
        try:
            res = set_wsl2_dali_patch(enable=True, dali_py_path=dali_origin)
            if res.get("ok"):
                if res.get("changed"):
                    print(
                        f"[WSL2] Automatically patched DALI video reader to CPU decode + GPU transfer ({dali_origin}).",
                        flush=True,
                    )
                    return "patched_disk"
                return "already_patched"
        except OSError:
            pass

    if _install_in_memory_dali_cpu_fallback():
        print(
            "[WSL2] Installed in-memory DALI CPU video reader fallback (disk patch unavailable).",
            flush=True,
        )
        return "patched_memory"

    return "unavailable"


def _install_in_memory_dali_cpu_fallback() -> bool:
    """Wrap ``nvidia.dali.fn.readers.video`` in-memory when disk patching is impossible."""
    try:
        import importlib

        fn = importlib.import_module("nvidia.dali.fn")
        types = importlib.import_module("nvidia.dali.types")
    except ImportError:
        return False

    readers = getattr(fn, "readers", None)
    orig_video = getattr(readers, "video", None) if readers is not None else None
    if orig_video is None or getattr(orig_video, "_bp_wsl2_wrapped", False):
        return orig_video is not None

    def _wsl2_safe_video_reader(*args, **kwargs):
        if kwargs.get("device") == "gpu":
            pad_sequences = bool(kwargs.get("pad_sequences", True))
            cpu_kwargs = {
                "device": "cpu",
                "filenames": kwargs.get("filenames"),
                "random_shuffle": kwargs.get("random_shuffle", False),
                "sequence_length": kwargs.get("sequence_length", 16),
                "step": kwargs.get("step", 1),
                "pad_mode": "constant" if pad_sequences else "none",
                "initial_fill": kwargs.get("initial_fill", 16),
                "name": kwargs.get("name"),
                "pad_last_batch": kwargs.get("pad_last_batch", False),
            }
            cpu_kwargs = {k: v for k, v in cpu_kwargs.items() if v is not None}
            vid = fn.experimental.readers.video(*args, **cpu_kwargs)
            vid = fn.cast(vid, dtype=types.DALIDataType.FLOAT)
            return vid.gpu()
        return orig_video(*args, **kwargs)

    _wsl2_safe_video_reader._bp_wsl2_wrapped = True  # type: ignore[attr-defined]
    readers.video = _wsl2_safe_video_reader
    return True


def probe_min_video_frames(video_paths: Iterable[Path]) -> int | None:
    """Return the smallest positive frame count across *video_paths*, or ``None`` if unknown."""
    counts: list[int] = []
    try:
        import cv2
    except ImportError:
        cv2 = None  # type: ignore[assignment]

    for raw_path in video_paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        frame_count = 0
        if cv2 is not None:
            cap = cv2.VideoCapture(str(path))
            try:
                if cap.isOpened():
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            finally:
                cap.release()
        if frame_count > 0:
            counts.append(frame_count)
    return min(counts) if counts else None


def clamp_dali_sequence_lengths(dali_cfg, min_frames: int | None, *, stage: str) -> None:
    """Clamp DALI ``sequence_length`` / ``batch_size`` when videos are shorter than defaults."""
    if dali_cfg is None or min_frames is None or min_frames <= 0:
        return

    base_stage = (dali_cfg.get("base") or {}).get(stage)
    if base_stage is not None and base_stage.get("sequence_length"):
        cur = int(base_stage["sequence_length"])
        if min_frames < cur:
            clamped = max(1, min_frames)
            base_stage["sequence_length"] = clamped
            print(
                f"[DALI] Clamped dali.base.{stage}.sequence_length from {cur} to {clamped} "
                f"(shortest video has {min_frames} frames).",
                flush=True,
            )

    ctx_stage = (dali_cfg.get("context") or {}).get(stage)
    if ctx_stage is not None:
        key = "batch_size" if stage == "train" and "batch_size" in ctx_stage else "sequence_length"
        if ctx_stage.get(key):
            cur = int(ctx_stage[key])
            if min_frames < cur and min_frames >= 5:
                clamped = max(5, min_frames)
                ctx_stage[key] = clamped
                print(
                    f"[DALI] Clamped dali.context.{stage}.{key} from {cur} to {clamped} "
                    f"(shortest video has {min_frames} frames).",
                    flush=True,
                )
