import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def probe_write_access(directory: Path) -> None:
    """
    Confirm *directory* is actually writable by doing a real write probe.

    ``os.access(dir, os.W_OK)`` only checks POSIX permission bits, which are
    unreliable on WSL→Windows NTFS mounts: mkdir can succeed even when Windows
    Controlled Folder Access (CFA) or OneDrive locks are blocking file writes.

    This function writes a small sentinel file, then deletes it.  If either
    step fails it logs a clear, actionable error and calls ``sys.exit(1)``
    so the pipeline stops before any file operations begin.

    Call this from the orchestrator before every step that writes to a
    Windows-mounted path.
    """
    directory = Path(directory)
    from behavior_pipeline.utils.file_io import probe_publication

    try:
        probe_publication(directory)
    except OSError as exc:
        logger.critical(
            "\n"
            "  ╔══ WRITE PERMISSION ERROR ════════════════════════════════════╗\n"
            "  ║  Cannot write files to:                                      ║\n"
            "  ║    %-58s  ║\n"
            "  ║  Error: %-53s  ║\n"
            "  ║                                                               ║\n"
            "  ║  Common causes on WSL + Windows paths:                       ║\n"
            "  ║  1. Windows Defender Controlled Folder Access (CFA) is ON.   ║\n"
            "  ║     Fix: Settings → Virus & threat protection →              ║\n"
            "  ║          Manage Controlled Folder Access →                   ║\n"
            "  ║          Add an allowed app → pick python.exe / wsl.exe.     ║\n"
            "  ║     Or turn CFA off for this folder.                         ║\n"
            "  ║  2. OneDrive is syncing the folder and has a file lock.      ║\n"
            "  ║     Fix: Pause OneDrive sync or move analysis_root outside   ║\n"
            "  ║          the OneDrive-managed tree.                          ║\n"
            "  ║  3. Windows ACLs deny the WSL Linux user write access.       ║\n"
            "  ║     Fix: right-click folder in Explorer → Properties →       ║\n"
            "  ║          Security → grant your account Full Control.         ║\n"
            "  ║                                                               ║\n"
            "  ║  Quickest fix: set analysis_root to a path outside           ║\n"
            "  ║  Documents, e.g. C:\\data\\analysis                            ║\n"
            "  ║  (maps to /mnt/c/data/analysis in WSL).                      ║\n"
            "  ╚═══════════════════════════════════════════════════════════════╝",
            str(directory),
            str(exc),
        )
        sys.exit(1)

def _filename_token(value: object, fallback: str = "unknown") -> str:
    if value is None:
        return fallback
    return str(value).replace(" ", "_").replace("/", "_").replace("\\", "_")

def _prediction_dir_name_from_cfg(cfg: dict) -> str:
    paths_cfg = cfg.get("paths", {}) if cfg else {}
    active_root = paths_cfg.get("active_analysis_root", "")
    model_tag = paths_cfg.get("model_tag", None)
    if model_tag is not None:
        return model_tag
    active_model_tag = paths_cfg.get("active_model_tag", None)
    if active_model_tag:
        tag_text = str(active_model_tag)
        if tag_text.endswith(("_sv", "_mv")):
            return tag_text
        suffix = "_mv" if (cfg or {}).get("lightning_pose", {}).get("multiview", False) else "_sv"
        return f"{tag_text}{suffix}"
    return active_root if active_root else "generic"

def _tracking_mode_from_cfg(cfg: dict) -> str:
    lp_cfg = cfg.get("lightning_pose", {}) if cfg else {}
    return "multiview" if lp_cfg.get("multiview", False) else "singleview"

def _relative_path_slug(path: Path, root: Path) -> str:
    import re, hashlib
    resolved_path = Path(path).resolve()
    resolved_root = Path(root).resolve()
    try:
        rel = resolved_path.relative_to(resolved_root)
    except ValueError:
        rel = resolved_path
    raw = "__".join(rel.parts)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    digest = hashlib.sha1(str(resolved_path).encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"

def _write_metadata_sidecar(target_filepath: Path, metadata: dict) -> None:
    """Write sidecar metadata explicitly decoupled from the pipeline state."""
    import json
    from behavior_pipeline.utils.file_io import atomic_destination

    sidecar_path = target_filepath.with_suffix('.metadata.json')
    try:
        with atomic_destination(sidecar_path) as staged:
            staged.write_text(json.dumps(metadata, indent=4, default=str), encoding="utf-8")
        logger.debug("Wrote sidecar metadata to %s", sidecar_path)
    except Exception as e:
        logger.warning("Failed to write sidecar metadata to %s: %s", sidecar_path, e)
