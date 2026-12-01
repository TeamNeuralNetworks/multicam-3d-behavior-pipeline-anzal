"""
Copy tracking CSVs from the analysis root to tracking_export/.

Copies:
  - predictions/default_sv/*.csv      (2D inference + EKS per camera, ensemble level only)
  - pose-3d/default_sv/_eks.csv       (3D EKS trajectory)

Skips:
  - sync_drift_report.csv
  - conversion_ledger.csv

Destination mirrors the source path relative to ANALYSIS_ROOT.
"""

import shutil
from pathlib import Path

ANALYSIS_ROOT = Path("/mnt/c/Users/anzal.shahul/Documents/data/anthime_data")
EXPORT_DIR = ANALYSIS_ROOT / "tracking_export"

SKIP_NAMES = {"sync_drift_report.csv", "conversion_ledger.csv"}


def is_tracking_csv(path: Path) -> bool:
    if path.name in SKIP_NAMES:
        return False
    parts = path.parts
    if any(p.startswith("model_") for p in parts):
        return False
    return "predictions" in parts or "pose-3d" in parts


def main():
    candidates = list(ANALYSIS_ROOT.rglob("*.csv"))

    # Exclude anything already inside tracking_export
    candidates = [p for p in candidates if EXPORT_DIR not in p.parents and p != EXPORT_DIR]

    tracking = [p for p in candidates if is_tracking_csv(p)]

    print(f"Found {len(tracking)} tracking CSV(s) to copy.")

    copied = skipped = 0
    for src in sorted(tracking):
        rel = src.relative_to(ANALYSIS_ROOT)
        dst = EXPORT_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            skipped += 1
            continue
        shutil.copyfile(src, dst)
        copied += 1

    print(f"Done. Copied: {copied}  |  Already up-to-date: {skipped}")
    print(f"Output: {EXPORT_DIR}")


if __name__ == "__main__":
    main()
