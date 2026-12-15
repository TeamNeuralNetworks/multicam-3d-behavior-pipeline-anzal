"""Resolve the Lightning Pose checkpoint used for prediction and evaluation."""

from pathlib import Path
import re

_EPOCH_RE = re.compile(r"epoch=(\d+)", re.IGNORECASE)
_STEP_RE = re.compile(r"step=(\d+)", re.IGNORECASE)


def _select_best_checkpoint(candidates: list[Path]) -> Path:
    """Deterministically select the preferred checkpoint from a single version directory."""
    if len(candidates) == 1:
        return candidates[0]
    non_last = [p for p in candidates if p.name.lower() != "last.ckpt"] or candidates
    best_tagged = [p for p in non_last if "best" in p.stem.lower()] or non_last

    def _sort_key(path: Path) -> tuple[int, int, int, str]:
        ep_match = _EPOCH_RE.search(path.stem)
        st_match = _STEP_RE.search(path.stem)
        epoch = int(ep_match.group(1)) if ep_match else -1
        step = int(st_match.group(1)) if st_match else -1
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        return (epoch, step, mtime_ns, path.name)

    return max(best_tagged, key=_sort_key)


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
    checkpoint = _select_best_checkpoint(latest)
    model.model = load_ckpt(
        cfg=model.cfg, ckpt_file=str(checkpoint), eval=True, skip_data_module=True)
    return model, checkpoint, {
        "model_logs": str(logs.absolute()),
        "checkpoint": str(checkpoint.absolute()),
        "latest_at_prediction": [str(p.absolute()) for p in latest],
    }
