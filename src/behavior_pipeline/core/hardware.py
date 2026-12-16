import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def find_nvidia_smi() -> Optional[str]:
    """Locate the nvidia-smi binary across Linux, HPC, and WSL2 environments."""
    if shutil.which("nvidia-smi"):
        return "nvidia-smi"
    for candidate in (
        "/usr/lib/wsl/lib/nvidia-smi",
        "/usr/bin/nvidia-smi",
        "/usr/local/nvidia/bin/nvidia-smi",
    ):
        cand_path = Path(candidate)
        if cand_path.is_file() and os.access(cand_path, os.X_OK):
            return str(cand_path)
    return None


def _select_free_gpu(exclude_gpus: Optional[set[str]] = None) -> tuple[str, int, int]:
    """Return (gpu_index_str, free_vram_mib, total_vram_mib) for the GPU with the most free memory.

    When *exclude_gpus* is provided, GPUs not in *exclude_gpus* are preferred first;
    if every visible GPU is excluded, falls back across all visible GPUs.
    Falls back to ("0", 0, 0) if nvidia-smi is unavailable.
    """
    import subprocess as _sp

    smi_bin = find_nvidia_smi() or "nvidia-smi"
    try:
        out = _sp.check_output(
            [smi_bin,
             "--query-gpu=index,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        rows: list[tuple[str, int, int]] = []
        for line in out.strip().splitlines():
            parts = line.split(",")
            if len(parts) != 3:
                continue
            idx = parts[0].strip()
            try:
                free = int(parts[1].strip())
                total = int(parts[2].strip())
            except ValueError:
                continue
            rows.append((idx, free, total))
        if not rows:
            return "0", -1, -1
        excluded = exclude_gpus or set()
        candidates = [r for r in rows if r[0] not in excluded] or rows
        best_idx, best_free, best_total = max(candidates, key=lambda item: item[1])
        logger.info("GPU selected: %s  (free VRAM: %s MiB, total: %s MiB)", best_idx, best_free, best_total)
        return best_idx, best_free, best_total
    except Exception as exc:
        logger.warning("Could not query nvidia-smi (%s); using GPU 0.", exc)
        return "0", 0, 0

def _is_training_complete(output_dir: Path, max_epochs: Optional[int] = None) -> bool:
    """Return True if a model output directory contains a completed run."""
    status_file = output_dir / "train_status.json"
    cfg: dict = {}

    # Check if early stopping was enabled for this project
    early_stopping_enabled = False
    try:
        import yaml
        with open(output_dir / "config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        early_stopping_enabled = cfg.get("training", {}).get("early_stopping", False)
    except Exception:
        cfg = {}

    if status_file.exists():
        try:
            with status_file.open(encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("status") != "COMPLETED":
                return False
            progress = data.get("progress")
            if isinstance(progress, dict) and "total" in progress:
                completed = progress.get("completed", 0)
                total     = progress.get("total", -1)
                if early_stopping_enabled:
                    return True
                return total > 0 and completed >= total
            if "epochs_completed" in data:
                target_ep = int(cfg.get("training", {}).get("max_epochs") or max_epochs or 0)
                if early_stopping_enabled or target_ep <= 0:
                    return int(data["epochs_completed"]) > 0
                return int(data["epochs_completed"]) >= target_ep
            return early_stopping_enabled
        except Exception as e:
            print(f"Exception in _is_training_complete: {e}")
            return False

    # Fallback: Ensure config exists and we have at least one checkpoint
    if not ((output_dir / "config.yaml").exists() and any(output_dir.rglob("*.ckpt"))):
        return False

    if early_stopping_enabled:
        return True

    # Stricter Check: Verify that metrics.csv shows the model actually reached the final epoch
    metrics_file = next(output_dir.rglob("metrics.csv"), None)
    if not metrics_file:
        return False

    try:
        import pandas as pd
        target_max_epochs = int(cfg.get("training", {}).get("max_epochs") or max_epochs or 0)
        if target_max_epochs <= 0:
            return False

        df = pd.read_csv(metrics_file)
        if "epoch" in df.columns:
            # PyTorch Lightning epochs are 0-indexed (max_epochs 500 = epoch 499)
            if df["epoch"].max() >= target_max_epochs - 1:
                return True
    except Exception:
        pass

    return False


def _parse_model_slots(force: List[str] | str | bool, max_slots: int) -> Optional[List[int]]:
    if force is False or force is None:
        return None
    if force is True or (isinstance(force, list) and not force):
        return [0]
    text = " ".join(force) if isinstance(force, list) else str(force)
    # Strip brackets and extra quotes
    text = text.replace("[", "").replace("]", "").replace("'", "").replace('"', "")
    slots: List[int] = []
    for part in re.split(r"[\s,]+", text):
        item = part.strip()
        if not item:
            continue
        try:
            slot = int(item)
        except ValueError as exc:
            raise ValueError(
                f"Invalid model slot selection '{force}'. Use --force 0 or --force 0,2."
            ) from exc
        if slot < 0 or slot >= max_slots:
            raise ValueError(
                f"Model slot {slot} is outside the allowed range 0-{max_slots - 1}."
            )
        if slot not in slots:
            slots.append(slot)
    return slots or [0]


def _model_slot_dir(base_model_dir: tuple[Path, Optional[str]], slot: int) -> Path:
    """
    Returns the absolute path to a specific model slot's directory.
    Single-view uses `{tag}/single/model_{slot}/{cam}`; multiview uses
    `{tag}/multiview/model_{slot}` with camera set to None.
    """
    model_root, cam = base_model_dir
    slot_dir = model_root / f"model_{slot}"
    return slot_dir / cam if cam else slot_dir


def _available_model_slots(base_model_dir: tuple[Path, Optional[str]], max_slots: int) -> List[int]:
    slots: List[int] = []
    for slot in range(max_slots):
        if _is_training_complete(_model_slot_dir(base_model_dir, slot)):
            slots.append(slot)
    return slots


def _select_next_training_slot(base_model_dirs: List[tuple[Path, Optional[str]]], max_slots: int) -> Optional[int]:
    for slot in range(max_slots):
        if any(not _is_training_complete(_model_slot_dir(base, slot)) for base in base_model_dirs):
            return slot
    return None


def _complete_training_slots(base_model_dirs: List[tuple[Path, Optional[str]]], max_slots: int) -> List[int]:
    """Return slots that are complete for every camera/model directory."""
    slots: List[int] = []
    for slot in range(max_slots):
        if all(_is_training_complete(_model_slot_dir(base, slot)) for base in base_model_dirs):
            slots.append(slot)
    return slots


def _select_training_slots_for_count(base_model_dirs: List[tuple[Path, Optional[str]]], target_count: int, max_slots: int) -> List[int]:
    """Select incomplete slots needed to reach ``target_count`` complete models."""
    if target_count < 1 or target_count > max_slots:
        raise ValueError(f"--n must be between 1 and {max_slots}.")

    complete_slots = _complete_training_slots(base_model_dirs, max_slots)
    remaining = target_count - len(complete_slots)
    if remaining <= 0:
        return []

    selected: List[int] = []
    for slot in range(max_slots):
        if slot in complete_slots:
            continue
        selected.append(slot)
        if len(selected) >= remaining:
            break
    return selected


def _model_slot_label(slot: int) -> str:
    return f"model_{slot}"
