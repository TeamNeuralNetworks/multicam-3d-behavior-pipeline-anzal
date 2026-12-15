import logging
from pathlib import Path

_FALLBACK_LOG = Path.home() / ".behavior_pipeline" / "pipeline_run.log"

_file_handler: logging.FileHandler | None = None


def setup_logging(log_file: Path | None = None) -> None:
    """Configure console and file logging.

    If *log_file* is None the log is placed in the current working directory.
    If that directory is inaccessible (WSL ghost dir, network mount gone) we
    silently fall back to ~/.behavior_pipeline/pipeline_run.log so the process
    never crashes just because the CWD is broken.
    """
    global _file_handler

    for noisy_logger in (
        "matplotlib",
        "matplotlib.font_manager",
        "matplotlib.pyplot",
        "PIL",
        "urllib3",
        "multipart",
        "python_multipart",
        "asyncio",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    root = logging.getLogger()
    if root.hasHandlers():
        return

    root.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S")
    )
    root.addHandler(console_handler)

    candidates = []
    if log_file is not None:
        candidates.append(Path(log_file))
    else:
        try:
            candidates.append(Path.cwd() / "pipeline_run.log")
        except OSError:
            pass  # CWD is a ghost dir — skip it
    candidates.append(_FALLBACK_LOG)

    for candidate in candidates:
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(candidate, mode="a")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(
                logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            )
            root.addHandler(fh)
            _file_handler = fh
            if candidate == _FALLBACK_LOG:
                logging.getLogger(__name__).info(
                    "CWD inaccessible — writing log to fallback: %s", candidate
                )
            return
        except OSError:
            continue

    # Last resort: console only (already added above)
    logging.getLogger(__name__).warning(
        "Could not open any log file — logging to console only."
    )


def redirect_log_to(data_root: Path) -> None:
    """After config is loaded, move file logging into the data directory.

    This ensures pipeline_run.log always ends up next to config.yml rather
    than scattered across whatever directory the user happened to run from.
    """
    global _file_handler

    root = logging.getLogger()
    new_log = data_root / "pipeline_run.log"
    if _file_handler is not None and Path(_file_handler.baseFilename) == new_log:
        return  # already pointing at the right place

    try:
        data_root.mkdir(parents=True, exist_ok=True)
        new_fh = logging.FileHandler(new_log, mode="a")
        new_fh.setLevel(logging.DEBUG)
        new_fh.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        if _file_handler is not None:
            root.removeHandler(_file_handler)
            _file_handler.close()
        root.addHandler(new_fh)
        _file_handler = new_fh
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "Could not redirect log to %s (%s) — keeping current log.", new_log, exc
        )


class RunSummary:
    """Collects pipeline execution metrics for a final per-step summary report.

    Call reset(step_name) at the start of each step so the summary always
    reflects the current step only.  print_summary() is idempotent — calling
    it a second time after it has already printed is a no-op.
    """

    def __init__(self):
        self._reset_internal()

    def _reset_internal(self):
        self._populated = False
        self._printed = False
        self.step_name = ""
        # Train-specific fields
        self.model_tag = ""
        self.cameras: set = set()
        self.slots_trained: list = []
        self.epochs: int = 0
        self.models_used: int = 0
        self.model_epochs_completed: dict = {}   # {label: completed_int}
        # Kept for legacy compatibility with format_utils / eks_smoother
        self.tags_used: set = set()
        # Generic fields
        self.corrupted_files_skipped: list = []
        self.failed_trials: set = set()
        self.custom_metrics: list = []

    def reset(self, step_name: str = "") -> None:
        self._reset_internal()
        self.step_name = step_name

    def mark_populated(self) -> None:
        self._populated = True

    def add_custom_metric(self, name: str, value: str) -> None:
        self.custom_metrics.append((name, value))
        self._populated = True

    def add_corrupted_file(self, filename: str, reason: str, trial_name: str = "") -> None:
        self.corrupted_files_skipped.append((filename, reason, trial_name))
        if trial_name:
            self.failed_trials.add(trial_name)

    def print_summary(self) -> None:
        if self._printed:
            return
        is_train = self.step_name in ("train", "step: train")
        has_data = (
            self._populated
            or bool(self.model_epochs_completed)
            or bool(self.corrupted_files_skipped)
        )
        if not has_data:
            return

        self._printed = True
        step_label = self.step_name if self.step_name else "pipeline"
        tag_str = f"  (tag: {self.model_tag})" if self.model_tag else ""

        print(f"\n{'=' * 72}")
        print(f"  COMPLETE — {step_label}{tag_str}")
        print("=" * 72)

        if is_train and (self.cameras or self.model_epochs_completed):
            if self.cameras:
                print(f"  Cameras:       {', '.join(sorted(self.cameras))}")
            if self.slots_trained:
                slots_str = ", ".join(self.slots_trained)
                print(f"  Slots trained: {len(self.slots_trained)}  ({slots_str})")
            if self.epochs:
                print(f"  Target epochs: {self.epochs}")
            if self.model_epochs_completed:
                print()
                print(f"  {'Camera / Slot':<32} {'Epochs':>10}  Status")
                print("  " + "─" * 56)
                target = self.epochs
                for label, completed in sorted(self.model_epochs_completed.items()):
                    epoch_str = f"{completed}/{target}" if target else str(completed)
                    if target and completed >= target:
                        status = "converged"
                    elif completed > 0:
                        status = "early stopped"
                    else:
                        status = "not started"
                    print(f"  {label:<32} {epoch_str:>10}  {status}")
        else:
            for name, val in self.custom_metrics:
                print(f"  {name + ':':<22} {val}")

        if self.corrupted_files_skipped:
            print()
            print("  SKIPPED / CORRUPTED FILES:")
            for f, reason, t in self.corrupted_files_skipped:
                t_str = f" [Trial: {t}]" if t else ""
                print(f"    - {f}{t_str}: {reason}")
            if self.failed_trials:
                print(f"  {len(self.failed_trials)} trial(s) had issues.")
        elif has_data:
            print()
            print("  All processed files were healthy.")
        print("=" * 72 + "\n")


# Global singleton for tracking state across modules during a single run
run_summary = RunSummary()
