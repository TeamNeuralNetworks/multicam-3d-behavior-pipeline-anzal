#!/usr/bin/env python3
"""
Patch Lightning Pose's DALI video reader to work on WSL2.

WSL2 does not expose NVDEC hardware video decoding to DALI, and
fn.readers.video does not support device="cpu" in DALI ≥ 1.x.
This patch replaces the call with fn.experimental.readers.video(device="cpu")
which uses FFmpeg software decoding, fully supported on CPU.

Safe to re-run — checks current state before making changes.

Usage:
    # Apply patch (WSL2 — no NVDEC):
    conda activate bp_lightning-pose-eks
    python scripts/patch_dali_wsl2.py

    # Revert to original (HPC / native Linux where NVDEC works):
    python scripts/patch_dali_wsl2.py --revert
"""

import sys
import argparse
from pathlib import Path

# ── What the original LP dali.py looks like ───────────────────────────────────
ORIGINAL_BLOCK = (
    '        video = fn.readers.video(\n'
    '            device="gpu",\n'
    '            filenames=filename_list,\n'
    '            random_shuffle=random_shuffle,\n'
    '            sequence_length=sequence_length,\n'
    '            step=step,\n'
    '            pad_sequences=pad_sequences,\n'
    '            initial_fill=initial_fill,\n'
    '            normalized=False,\n'
    '            name=f"{name}_{f}",\n'
    '            dtype=types.DALIDataType.FLOAT,\n'
    '            pad_last_batch=pad_last_batch,  # Important for context loaders\n'
    '            file_list_include_preceding_frame=True,  # to get rid of dali warnings\n'
    '            skip_vfr_check=skip_vfr_check,\n'
    '        )\n'
    '        orig_size = fn.shapes(video)'
)

# ── What our WRONG earlier patch produced ─────────────────────────────────────
# fn.readers.video does NOT support device="cpu" — this causes
#   Operator "readers__Video" not registered for cpu
WRONG_PATCH_BLOCK = (
    '        video = fn.readers.video(\n'
    '            device="cpu",  # WSL2: NVDEC unavailable; read on CPU then move to GPU\n'
    '            filenames=filename_list,\n'
    '            random_shuffle=random_shuffle,\n'
    '            sequence_length=sequence_length,\n'
    '            step=step,\n'
    '            pad_sequences=pad_sequences,\n'
    '            initial_fill=initial_fill,\n'
    '            normalized=False,\n'
    '            name=f"{name}_{f}",\n'
    '            dtype=types.DALIDataType.FLOAT,\n'
    '            pad_last_batch=pad_last_batch,  # Important for context loaders\n'
    '            file_list_include_preceding_frame=True,  # to get rid of dali warnings\n'
    '            skip_vfr_check=skip_vfr_check,\n'
    '        )\n'
    '        video = video.gpu()  # WSL2: NVDEC unavailable, move CPU-decoded frames to GPU\n'
    '        orig_size = fn.shapes(video)'
)

# ── Correct WSL2 patch: experimental reader (FFmpeg CPU) ──────────────────────
# fn.experimental.readers.video supports device="cpu" via libavcodec (FFmpeg).
# It omits normalized/dtype/file_list_include_preceding_frame/skip_vfr_check
# (not accepted); dtype is handled by an explicit fn.cast after reading.
# pad_sequences is mapped to pad_mode.
CORRECT_PATCH_BLOCK = (
    '        video = fn.experimental.readers.video(\n'
    '            device="cpu",  # WSL2: fn.readers.video has no cpu backend; use experimental\n'
    '            filenames=filename_list,\n'
    '            random_shuffle=random_shuffle,\n'
    '            sequence_length=sequence_length,\n'
    '            step=step,\n'
    '            pad_mode="constant" if pad_sequences else "none",\n'
    '            initial_fill=initial_fill,\n'
    '            name=f"{name}_{f}",\n'
    '            pad_last_batch=pad_last_batch,\n'
    '        )\n'
    '        video = fn.cast(video, dtype=types.DALIDataType.FLOAT)\n'
    '        video = video.gpu()\n'
    '        orig_size = fn.shapes(video)'
)


def find_dali_py() -> Path:
    try:
        import lightning_pose  # noqa: F401
    except ImportError:
        sys.exit("ERROR: lightning_pose not installed.\n"
                 "Run:  conda activate bp_lightning-pose-eks  then retry.")
    import importlib.util
    spec = importlib.util.find_spec("lightning_pose.data.dali")
    if spec is None or spec.origin is None:
        sys.exit("ERROR: Cannot locate lightning_pose/data/dali.py")
    return Path(spec.origin)


def detect_state(text: str) -> str:
    if CORRECT_PATCH_BLOCK in text:
        return "correct"
    if WRONG_PATCH_BLOCK in text:
        return "wrong"
    if ORIGINAL_BLOCK in text:
        return "original"
    return "unknown"


def apply_patch(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    state = detect_state(text)

    if state == "correct":
        print(f"Already correctly patched: {path}")
        return

    if state == "original":
        text = text.replace(ORIGINAL_BLOCK, CORRECT_PATCH_BLOCK, 1)
        path.write_text(text, encoding="utf-8")
        print(f"Patched: {path}")
        print("DALI now uses fn.experimental.readers.video (FFmpeg CPU) + GPU transfer.")
        return

    if state == "wrong":
        text = text.replace(WRONG_PATCH_BLOCK, CORRECT_PATCH_BLOCK, 1)
        path.write_text(text, encoding="utf-8")
        print(f"Replaced wrong patch with correct patch: {path}")
        print("DALI now uses fn.experimental.readers.video (FFmpeg CPU) + GPU transfer.")
        return

    sys.exit(
        f"ERROR: Patch target not found in {path}.\n"
        "LP may have been updated — inspect dali.py manually."
    )


def revert_patch(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    state = detect_state(text)

    if state == "original":
        print(f"Not patched, nothing to revert: {path}")
        return

    if state == "correct":
        text = text.replace(CORRECT_PATCH_BLOCK, ORIGINAL_BLOCK, 1)
        path.write_text(text, encoding="utf-8")
        print(f"Reverted: {path}")
        print("DALI uses NVDEC GPU hardware decoding (requires /usr/lib/wsl/lib in LD_LIBRARY_PATH on WSL2).")
        return

    if state == "wrong":
        text = text.replace(WRONG_PATCH_BLOCK, ORIGINAL_BLOCK, 1)
        path.write_text(text, encoding="utf-8")
        print(f"Reverted wrong patch to original: {path}")
        print("DALI uses NVDEC GPU hardware decoding.")
        return

    sys.exit(
        f"ERROR: Neither original nor any patch variant found in {path}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--revert", action="store_true",
                        help="Revert to original NVDEC GPU decoding (use on HPC or native Linux)")
    args = parser.parse_args()

    path = find_dali_py()
    if args.revert:
        revert_patch(path)
    else:
        apply_patch(path)


if __name__ == "__main__":
    main()
