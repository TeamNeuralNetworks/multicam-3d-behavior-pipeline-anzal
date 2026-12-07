"""Publish verified, model-tagged trajectory bundles for avialsync."""

import datetime
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from behavior_pipeline.core.pose_quality import pose3d_quality
from behavior_pipeline.core.provenance import freshness, load_workspace_locations
from behavior_pipeline.core.virtual_cameras import resolve_camera_video
from behavior_pipeline.utils.file_io import file_digest, publish_files
from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, trial_pose3d_dir


class ExportError(RuntimeError):
    """The selected trajectories cannot be published as a complete bundle."""


def export_trajectories(cfg: dict, paths_map: dict, tag: str) -> dict:
    analysis_root = paths_map["analysis_root"]
    if not re.fullmatch(r"[A-Za-z0-9._-]+", tag) or tag in {".", ".."}:
        raise ValueError("Invalid model tag.")
    export_dir = (analysis_root / "tracking_export").resolve()
    cameras = list(cfg.get("cameras") or [])
    coverage = float((cfg.get("quality_control") or {}).get("min_pose3d_coverage", 0.5))
    locations = load_workspace_locations(analysis_root)
    items = []
    rejected = []
    trial_dirs = get_configured_trial_dirs(analysis_root, cfg, include_failed=True)
    for trial in trial_dirs:
        sources = sorted(trial_pose3d_dir(trial, tag).glob("*.csv"))
        relative = trial.relative_to(analysis_root)
        if (trial / ".preflight_failed").exists():
            rejected.append(f"{relative}: preflight failed")
            continue
        if not sources:
            rejected.append(f"{relative}: no trajectories for {tag}")
            continue
        slug = "__".join(relative.parts) or trial.name
        safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", slug).strip("._") or "trial"
        suffix = f"__{tag}__pose3d.csv"
        videos = {camera: str(video.resolve()) for camera in cameras
                  if (video := resolve_camera_video(trial, camera, cfg))}
        for source in sources:
            try:
                metadata = json.loads(source.with_suffix(".metadata.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rejected.append(f"{relative}/{source.name}: missing or invalid provenance")
                continue
            state = freshness(source, cfg, locations=locations, workspace_paths=paths_map)
            count, reason = pose3d_quality(source, expected_frames=metadata.get("frames"),
                                           bodyparts=metadata.get("bodyparts") or (),
                                           minimum_coverage=coverage)
            if (metadata.get("model_tag") != tag or metadata.get("pipeline_step") != "triangulate"
                    or not metadata.get("output_sha256") or state != "current" or not count):
                rejected.append(f"{relative}/{source.name}: tag={metadata.get('model_tag')}, {state}; {reason}")
                continue
            items.append((source, safe_slug + suffix, suffix, {
                "trial_name": trial.name,
                "trial_dir": str(trial.resolve()),
                "source_pose3d_csv": str(source.resolve()),
                "source_model_tag": tag,
                "freshness": state,
                "sha256": metadata["output_sha256"],
                "frames": metadata.get("frames"),
                "fps": metadata.get("fps"),
                "bodyparts": metadata.get("bodyparts"),
                "camera_videos": videos,
            }))
    if rejected or not items:
        detail = "; ".join(rejected) if rejected else "No eligible trajectories."
        raise ExportError(f"Cannot export {tag}. {detail}")

    counts = Counter(name.casefold() for _, name, _, _ in items)
    used = {name.casefold() for _, name, _, _ in items if counts[name.casefold()] == 1}
    exported_items = []
    for source, name, suffix, entry in items:
        if counts[name.casefold()] > 1:
            slug = name[:-len(suffix)]
            source_name = re.sub(r"[^A-Za-z0-9._-]+", "_", source.stem).strip("._") or "poses"
            identity = source.relative_to(analysis_root).as_posix()
            digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            name = f"{slug}__{source_name}__{digest[:12]}{suffix}"
            index = 2
            while name.casefold() in used:
                name = f"{slug}__{source_name}__{digest[:12]}_{index}{suffix}"
                index += 1
            used.add(name.casefold())
        destination = export_dir / name
        entry["exported_csv"] = str(destination)
        exported_items.append(entry)

    calibration_root = paths_map["calibration_root"]
    calib_toml = next((path for path in (calibration_root / "calibration.toml",
                                        calibration_root / "calibration" / "calibration.toml") if path.is_file()), None)
    manifest = {
        "application": "avialsync",
        "generated_at": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        "analysis_root": str(analysis_root.resolve()),
        "tracking_export_dir": str(export_dir),
        "model_tag": tag,
        "calibration_toml": str(calib_toml.resolve()) if calib_toml else None,
        "bodyparts": list(cfg.get("bodyparts") or []),
        "cameras": cameras,
        "trials": exported_items,
    }
    manifest_path = export_dir / "avialsync_manifest.json"
    try:
        with tempfile.TemporaryDirectory(prefix="bp-export-") as workdir:
            staged_manifest = Path(workdir) / manifest_path.name
            staged_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            staged_files = {}
            for index, entry in enumerate(exported_items):
                source = Path(entry["source_pose3d_csv"])
                snapshot = Path(workdir) / f"{index}.csv"
                shutil.copyfile(source, snapshot)
                if file_digest(snapshot) != entry["sha256"]:
                    raise OSError(f"{source} changed during export. Retry the export.")
                staged_files[snapshot] = Path(entry["exported_csv"])
            staged_files[staged_manifest] = manifest_path
            obsolete = set(export_dir.glob(f"*__{tag}__pose3d.csv")) - set(staged_files.values())
            publish_files(staged_files, export_dir, remove=obsolete)
    except OSError as exc:
        raise ExportError(f"Could not publish export at {export_dir}: {exc}") from exc

    return {
        "tracking_export_dir": str(export_dir),
        "manifest_path": str(manifest_path),
        "exported_count": len(exported_items),
        "trials": exported_items,
    }
