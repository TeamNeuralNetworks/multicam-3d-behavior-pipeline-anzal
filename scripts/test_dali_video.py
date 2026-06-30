#!/usr/bin/env python3
"""
Quick sanity-check for the DALI video reader before starting training.

Tests the exact pipeline that LP training uses (video_pipe) on one real
video file. Completes in ~5 seconds. Run this after applying patch_dali_wsl2.py
to confirm frames load correctly before committing to a full training run.

Usage:
    conda activate bp_lightning-pose-eks
    python scripts/test_dali_video.py --video /path/to/any/video.mp4
    python scripts/test_dali_video.py  # auto-finds a video under current dir
"""

import sys
import argparse
from pathlib import Path


def find_any_video(search_root: Path) -> Path | None:
    for ext in ("*.mp4", "*.avi"):
        hits = list(search_root.rglob(ext))
        if hits:
            return hits[0]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, default=None,
                        help="Path to a video file to test. Auto-detected if omitted.")
    parser.add_argument("--frames", type=int, default=4,
                        help="Sequence length to decode (default: 4).")
    args = parser.parse_args()

    # ── Find video ────────────────────────────────────────────────────────────
    video_path = args.video
    if video_path is None:
        video_path = find_any_video(Path.cwd())
    if video_path is None:
        sys.exit("ERROR: No video found. Pass --video /path/to/file.mp4")
    if not video_path.exists():
        sys.exit(f"ERROR: Video not found: {video_path}")
    print(f"Using video: {video_path}")

    # ── Import DALI + run video_pipe ──────────────────────────────────────────
    try:
        from lightning_pose.data.dali import video_pipe
    except ImportError:
        sys.exit("ERROR: lightning_pose not installed.\n"
                 "Run:  conda activate bp_lightning-pose-eks  then retry.")

    import nvidia.dali.types as types
    from nvidia.dali.plugin.pytorch import DALIGenericIterator, LastBatchPolicy

    print(f"DALI version: ", end="")
    import nvidia.dali
    print(nvidia.dali.__version__)

    # Check which patch variant is active
    import inspect
    src = inspect.getsource(video_pipe)
    if 'fn.experimental.readers.video' in src:
        print("Patch status: APPLIED (fn.experimental.readers.video — FFmpeg CPU decode)")
    elif 'device="cpu"' in src:
        print("Patch status: WRONG PATCH (fn.readers.video has no cpu backend — re-run patch_dali_wsl2.py)")
    elif 'device="gpu"' in src:
        print("Patch status: NOT applied (NVDEC GPU decode)")
    else:
        print("Patch status: unknown")

    print(f"\nRunning DALI video pipeline (sequence_length={args.frames})...")

    try:
        pipe = video_pipe(
            filenames=[[str(video_path)]],
            resize_dims=[256, 256],
            random_shuffle=False,
            sequence_length=args.frames,
            batch_size=1,
            num_threads=2,
            device_id=0,
        )
        pipe.build()

        output_map = ["frames_0", "transform_0", "orig_size_0"]
        loader = DALIGenericIterator(
            pipelines=[pipe],
            output_map=output_map,
            last_batch_policy=LastBatchPolicy.FILL,
            auto_reset=True,
        )

        batch = next(iter(loader))
        frames = batch[0]["frames_0"]

        print(f"\nSUCCESS")
        print(f"  Batch shape : {list(frames.shape)}  (batch, frames, channels, H, W)")
        print(f"  Device      : {frames.device}")
        print(f"  dtype       : {frames.dtype}")
        print(f"  Value range : [{frames.min():.3f}, {frames.max():.3f}]")
        print(f"\nDALI video loading is working. Safe to start training.")
        return 0

    except Exception as exc:
        print(f"\nFAILED: {exc}")
        if "libcuda" in str(exc) or "CUDA is not available" in str(exc):
            print("\nDALI cannot find libcuda.so. On WSL2, run with:")
            print("  LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH python scripts/test_dali_video.py ...")
            print("Or add that export to ~/.bashrc so training also picks it up.")
        elif "cudaErrorUnknown" in str(exc):
            print("\nNVDEC error (cudaErrorUnknown 999) — NVDEC is not available on WSL2.")
            print("Apply the patch:  python scripts/patch_dali_wsl2.py")
        elif "not registered for cpu" in str(exc):
            print("\nWrong patch variant — fn.readers.video has no cpu backend.")
            print("Re-run the patch:  python scripts/patch_dali_wsl2.py")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
