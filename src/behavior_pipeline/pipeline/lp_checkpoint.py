"""Resolve the Lightning Pose checkpoint used for prediction and evaluation."""

from pathlib import Path


def load_prediction_model(model_dir: Path, overrides: list[str] | None = None):
    import sys
    from lightning_pose.api.model import Model

    api_model = sys.modules["lightning_pose.api.model"]
    load_ckpt = getattr(api_model, "load_model_from_checkpoint", None)
    if load_ckpt is None:
        from lightning_pose.utils.predictions import load_model_from_checkpoint as load_ckpt

    model = Model.from_dir2(model_dir, hydra_overrides=overrides)
    logs = model_dir / "tb_logs" / model.cfg.model.model_name
    versions: dict[int, list[Path]] = {}
    for candidate in logs.glob("version_*/checkpoints/*.ckpt"):
        version = candidate.parent.parent.name.removeprefix("version_")
        if version.isdecimal() and candidate.is_file():
            versions.setdefault(int(version), []).append(candidate)
    if not versions:
        raise FileNotFoundError(f"No Lightning Pose checkpoints in {logs}")
    latest = sorted(versions[max(versions)])
    if len(latest) != 1:
        raise ValueError(f"Expected one checkpoint in the latest Lightning Pose version: {latest}")
    checkpoint = latest[0]
    model.model = load_ckpt(
        cfg=model.cfg, ckpt_file=str(checkpoint), eval=True, skip_data_module=True)
    return model, checkpoint, {
        "model_logs": str(logs.absolute()),
        "checkpoint": str(checkpoint.absolute()),
        "latest_at_prediction": [str(checkpoint.absolute())],
    }
