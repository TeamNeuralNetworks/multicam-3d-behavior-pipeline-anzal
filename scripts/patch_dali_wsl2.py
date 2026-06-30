#!/usr/bin/env python3
"""
Patch Lightning Pose's DALI video reader to work on WSL2.

WSL2 does not expose NVDEC hardware video decoding to DALI, causing
  cudaErrorUnknown (999)
during training. This script changes fn.readers.video from device="gpu"
(NVDEC) to device="cpu" (FFmpeg software decoder) and adds a .gpu() call
to move frames onto the GPU before the rest of the pipeline.

Safe to re-run — it checks if the patch is already applied first.

Usage:
    # Run inside the Lightning Pose conda environment:
    conda activate bp_lightning-pose-eks
    python scripts/patch_dali_wsl2.py
"""

import sys
from pathlib import Path

OLD = '            device="gpu",'
NEW = '            device="cpu",  # WSL2: NVDEC unavailable; read on CPU then move to GPU'

OLD_SHAPES = "        orig_size = fn.shapes(video)"
NEW_SHAPES = (
    "        video = video.gpu()  # WSL2: NVDEC unavailable, move CPU-decoded frames to GPU\n"
    "        orig_size = fn.shapes(video)"
)

def find_dali_py() -> Path:
    try:
        import lightning_pose  # noqa: F401
    except ImportError:
        sys.exit("ERROR: lightning_pose is not installed in this environment.\n"
                 "Run:  conda activate bp_lightning-pose-eks  then retry.")
    import nvidia.dali  # noqa: F401
    import importlib
    spec = importlib.util.find_spec("lightning_pose.data.dali")
    if spec is None or spec.origin is None:
        sys.exit("ERROR: Cannot locate lightning_pose/data/dali.py")
    return Path(spec.origin)


def main():
    path = find_dali_py()
    text = path.read_text(encoding="utf-8")

    if NEW in text:
        print(f"Already patched: {path}")
        return

    if OLD not in text:
        sys.exit(
            f"ERROR: Expected patch target not found in {path}.\n"
            "LP may have been updated — inspect dali.py manually."
        )

    text = text.replace(OLD, NEW, 1)
    text = text.replace(OLD_SHAPES, NEW_SHAPES, 1)
    path.write_text(text, encoding="utf-8")
    print(f"Patched: {path}")
    print("DALI video reader will now use CPU FFmpeg decoding + GPU transfer (WSL2 safe).")


if __name__ == "__main__":
    main()
