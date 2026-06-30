#!/usr/bin/env python3
"""
Patch Lightning Pose's DALI video reader to work on WSL2.

WSL2 does not expose NVDEC hardware video decoding to DALI, causing
  cudaErrorUnknown (999)
during training. This script changes fn.readers.video from device="gpu"
(NVDEC) to device="cpu" (FFmpeg software decoder) and adds a .gpu() call
to move frames onto the GPU before the rest of the pipeline.

Safe to re-run — checks if already applied first.

Usage:
    # Apply patch (WSL2 — no NVDEC):
    conda activate bp_lightning-pose-eks
    python scripts/patch_dali_wsl2.py

    # Revert patch (native Linux / HPC — NVDEC works):
    python scripts/patch_dali_wsl2.py --revert

When to revert:
    If you updated the Windows NVIDIA driver (≥ 522) and confirmed that
    /usr/lib/wsl/lib/libnvcuvid.so.1 now exists, add
      export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
    to ~/.bashrc and then revert this patch to restore NVDEC speed.
    On HPC/native Linux this patch is not needed at all.
"""

import sys
import argparse
from pathlib import Path

OLD_DEVICE  = '            device="gpu",'
NEW_DEVICE  = '            device="cpu",  # WSL2: NVDEC unavailable; read on CPU then move to GPU'

OLD_SHAPES  = "        orig_size = fn.shapes(video)"
NEW_SHAPES  = (
    "        video = video.gpu()  # WSL2: NVDEC unavailable, move CPU-decoded frames to GPU\n"
    "        orig_size = fn.shapes(video)"
)


def find_dali_py() -> Path:
    try:
        import lightning_pose  # noqa: F401
    except ImportError:
        sys.exit("ERROR: lightning_pose not installed.\n"
                 "Run:  conda activate bp_lightning-pose-eks  then retry.")
    import importlib
    spec = importlib.util.find_spec("lightning_pose.data.dali")
    if spec is None or spec.origin is None:
        sys.exit("ERROR: Cannot locate lightning_pose/data/dali.py")
    return Path(spec.origin)


def apply_patch(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if NEW_DEVICE in text:
        print(f"Already patched: {path}")
        return
    if OLD_DEVICE not in text:
        sys.exit(f"ERROR: Patch target not found in {path}.\n"
                 "LP may have been updated — inspect dali.py manually.")
    text = text.replace(OLD_DEVICE, NEW_DEVICE, 1)
    text = text.replace(OLD_SHAPES, NEW_SHAPES, 1)
    path.write_text(text, encoding="utf-8")
    print(f"Patched: {path}")
    print("DALI now uses CPU FFmpeg decoding + GPU transfer (WSL2 safe).")


def revert_patch(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if OLD_DEVICE in text:
        print(f"Not patched, nothing to revert: {path}")
        return
    if NEW_DEVICE not in text:
        sys.exit(f"ERROR: Neither original nor patched device line found in {path}.")
    text = text.replace(NEW_DEVICE, OLD_DEVICE, 1)
    text = text.replace(NEW_SHAPES, OLD_SHAPES, 1)
    path.write_text(text, encoding="utf-8")
    print(f"Reverted: {path}")
    print("DALI now uses NVDEC GPU hardware decoding (requires libnvcuvid.so in LD_LIBRARY_PATH).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--revert", action="store_true",
                        help="Revert patch — restore NVDEC (use on HPC or after fixing WSL2 driver)")
    args = parser.parse_args()

    path = find_dali_py()
    if args.revert:
        revert_patch(path)
    else:
        apply_patch(path)


if __name__ == "__main__":
    main()
