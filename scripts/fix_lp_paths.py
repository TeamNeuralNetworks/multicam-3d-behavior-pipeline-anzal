#!/usr/bin/env python3
"""
fix_lp_paths.py
===============
Rewrite Windows-style absolute paths inside LP project config.yaml files
so they point to the current machine's filesystem.

Usage (run from repo root):
    python scripts/fix_lp_paths.py

The script:
1. Scans projects/ for every LP_*/config.yaml
2. Replaces every value that looks like a Windows path
   (C:\\Users\\Manip\\...) with the correct absolute Linux path
   derived from the actual project directory location.
3. Writes the file back in-place.
"""

from __future__ import annotations
import re
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_ROOT = REPO_ROOT / "projects"

# The Windows prefix we want to replace
WIN_PREFIX = re.compile(
    r"C:[/\\]Users[/\\]Manip[/\\]Documents[/\\]Python Scripts[/\\]anzal[/\\]Behavior_Pipeline_Multicam[/\\]",
    re.IGNORECASE,
)
LINUX_REPO_PREFIX = str(REPO_ROOT) + "/"


def fix_value(val: object, lp_dir: Path) -> object:
    """Recursively replace Windows paths in a config value."""
    if isinstance(val, str):
        if WIN_PREFIX.search(val):
            # Replace the Windows base prefix with Linux projects root prefix,
            # then normalise separators.
            fixed = WIN_PREFIX.sub(LINUX_REPO_PREFIX, val).replace("\\", "/")
            return fixed
        return val
    if isinstance(val, dict):
        return {k: fix_value(v, lp_dir) for k, v in val.items()}
    if isinstance(val, list):
        return [fix_value(item, lp_dir) for item in val]
    return val


def process_config(config_path: Path) -> None:
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if cfg is None:
        print(f"  [SKIP] Empty config: {config_path}")
        return

    lp_dir = config_path.parent
    fixed = fix_value(cfg, lp_dir)

    with config_path.open("w", encoding="utf-8") as fh:
        yaml.dump(fixed, fh, default_flow_style=False, sort_keys=False, allow_unicode=True)

    print(f"  [FIXED] {config_path.relative_to(REPO_ROOT)}")


def main() -> None:
    configs = sorted(PROJECTS_ROOT.glob("LP_*/config.yaml"))
    if not configs:
        print("No LP config.yaml files found under projects/")
        return

    print(f"Found {len(configs)} LP project config(s) to fix:\n")
    for cfg_path in configs:
        process_config(cfg_path)

    print(f"\nDone. {len(configs)} file(s) updated.")


if __name__ == "__main__":
    main()
