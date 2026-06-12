import logging
from pathlib import Path

def setup_logging(log_file: Path = Path("pipeline_run.log")):
    """Configure console and file logging."""
    # Prevent adding multiple handlers if setup is called multiple times
    if logging.getLogger().hasHandlers():
        return
        
    logging.getLogger().setLevel(logging.DEBUG)
    
    # Console Handler (INFO)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
    console_handler.setFormatter(console_formatter)
    
    # File Handler (DEBUG)
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass  

    try:
        file_handler = logging.FileHandler(log_file, mode='a')
    except FileNotFoundError as e:
        import sys
        print("\n" + "="*80)
        print("CRITICAL ERROR: Could not create the log file in the current directory.")
        print(f"Error details: {e}")
        print("\nThis usually happens in WSL if your terminal is stuck in a 'ghost directory'")
        print("that was deleted, moved, or synced from the Windows side.")
        print("\nFIX: You must completely close and restart your terminal!")
        print("="*80 + "\n")
        sys.exit(1)
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    
    logging.getLogger().addHandler(console_handler)
    logging.getLogger().addHandler(file_handler)


class RunSummary:
    """Collects pipeline execution metrics and failures for a final summary report."""
    def __init__(self):
        self.corrupted_files_skipped = []
        self.models_used = 0
        self.tags_used = set()
        self.cameras = set()
        self.epochs = 0
        self.total_trials = 0
        self.failed_trials = set()
        self.step_name = ""
        self.model_epochs_completed = {}
        self.custom_metrics = []

    def add_custom_metric(self, name: str, value: str):
        self.custom_metrics.append((name, value))

    def add_corrupted_file(self, filename: str, reason: str, trial_name: str = ""):
        self.corrupted_files_skipped.append((filename, reason, trial_name))
        if trial_name:
            self.failed_trials.add(trial_name)

    def print_summary(self):
        step_title = f" (Step: {self.step_name})" if self.step_name else ""
        print("\n" + "="*72)
        print(f"  PIPELINE RUN SUMMARY{step_title}")
        print("="*72)
        print(f"Models Used:   {self.models_used}")
        print(f"Tags Used:     {', '.join(self.tags_used) if self.tags_used else 'None'}")
        print(f"Cameras:       {', '.join(self.cameras) if self.cameras else 'None'}")
        if self.epochs > 0:
            print(f"Max Epochs:    {self.epochs}")
            
        for name, val in self.custom_metrics:
            print(f"{name+':':<14} {val}")
            
        if self.model_epochs_completed:
            print("\n  Epochs Completed Per Model:")
            for m, e in self.model_epochs_completed.items():
                print(f"    - {m}: {e} epochs")
            
        if self.corrupted_files_skipped:
            print("\n  ⚠ CORRUPTED / SKIPPED FILES:")
            for f, reason, t in self.corrupted_files_skipped:
                t_str = f" [Trial: {t}]" if t else ""
                print(f"    - {f}{t_str}: {reason}")
            print(f"\n  Note: {len(self.failed_trials)} trial(s) had missing/corrupted camera predictions but other components may have succeeded.")
        else:
            print("\n  ✓ Data Integrity: All processed files were healthy.")
        print("="*72 + "\n")

# Global singleton for tracking state across modules during a single run
run_summary = RunSummary()
