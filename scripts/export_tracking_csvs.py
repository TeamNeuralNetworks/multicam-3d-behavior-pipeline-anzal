"""Export current 3D trajectories and their manifest for avialsync."""

import argparse
from pathlib import Path

from behavior_pipeline.core.config import load_config, resolve_paths
from behavior_pipeline.pipeline.export import ExportError, export_trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yml"))
    parser.add_argument("--model-tag", help="Override the model tag from the config.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = cfg.setdefault("paths", {})
    paths["config_path"] = str(args.config.resolve())
    view_suffix = "_mv" if (cfg.get("lightning_pose") or {}).get("multiview") else "_sv"
    base_tag = paths.get("active_model_tag", "default").removesuffix("_mv").removesuffix("_sv")
    tag = args.model_tag or paths.get("model_tag") or f"{base_tag}{view_suffix}"
    try:
        result = export_trajectories(cfg, resolve_paths(cfg), tag)
    except (ExportError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Exported {result['exported_count']} trajectories to {result['tracking_export_dir']}")


if __name__ == "__main__":
    main()
