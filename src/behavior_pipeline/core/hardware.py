import json
import logging
import re
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

def _select_free_gpu() -> tuple[str, int, int]:
    """
    Selects the first GPU with enough free VRAM for model training.

    Queries `nvidia-smi` to find GPUs. It calculates required VRAM dynamically
    (expecting at least 6000 MiB free) and checks if the GPU's total capacity
    meets the threshold. Returns a tuple of (status, gpu_id, free_vram).
    """
    """Return the index (as str), free VRAM, and total VRAM of the GPU with the most free memory.

    Falls back to ("0", 0, 0) if nvidia-smi is unavailable.
    Sets CUDA_VISIBLE_DEVICES so the litpose subprocess sees only that GPU.
    """
    import subprocess as _sp
    try:
        out = _sp.check_output(
            ["nvidia-smi",
             "--query-gpu=index,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        best_idx, best_free, best_total = "0", -1, -1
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
            if free > best_free:
                best_free, best_idx, best_total = free, idx, total
        logger.info("GPU selected: %s  (free VRAM: %s MiB, total: %s MiB)", best_idx, best_free, best_total)
        return best_idx, best_free, best_total
    except Exception as exc:
        logger.warning("Could not query nvidia-smi (%s); using GPU 0.", exc)
        return "0", 0, 0

def _is_training_complete(output_dir: Path) -> bool:
    """Return True if a model output directory contains a completed run."""
    status_file = output_dir / "train_status.json"
    
    # Check if early stopping was enabled for this project
    early_stopping_enabled = False
    try:
        import yaml
        with open(output_dir / "config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        early_stopping_enabled = cfg.get("training", {}).get("early_stopping", False)
    except Exception:
        pass

    if status_file.exists():
        try:
            with status_file.open(encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("status") != "COMPLETED":
                return False
            progress = data.get("progress", {})
            completed = progress.get("completed", 0)
            total     = progress.get("total", -1)
            
            if early_stopping_enabled:
                return True
            return total > 0 and completed >= total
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
        max_epochs = cfg.get("training", {}).get("max_epochs", 0)
        
        df = pd.read_csv(metrics_file)
        if "epoch" in df.columns:
            # PyTorch Lightning epochs are 0-indexed (max_epochs 500 = epoch 499)
            if df["epoch"].max() >= max_epochs - 1:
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
