import argparse
import sys
from pathlib import Path
from behavior_pipeline.core.ingest import discover_and_ingest
from behavior_pipeline.core.state import PipelineState
from behavior_pipeline.utils.log_utils import setup_logging
import logging

logger = logging.getLogger(__name__)

def prompt_checkpoint_resume() -> bool:
    """Safely prompt the user for checkpoint resumption cross-platform."""
    if not sys.stdin.isatty():
        # If running in a non-interactive environment (e.g. cron job), default to resume (safe)
        logger.info("Non-interactive terminal detected. Defaulting to resuming from checkpoint.")
        return True
        
    print("\n[Lightning Pose] Existing training state detected.")
    while True:
        choice = input("Do you want to [R]esume from the last checkpoint or [C]lear and restart? (R/C): ").strip().lower()
        if choice == 'r':
            return True
        elif choice == 'c':
            return False
        else:
            print("Invalid choice. Please enter 'R' or 'C'.")

def main():
    setup_logging()
    
    parser = argparse.ArgumentParser(description="Multicam Behavior Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Ingest Subcommand
    ingest_p = subparsers.add_parser("ingest", help="Ingest raw dropzone files.")
    ingest_p.add_argument("--dropzone", type=Path, required=True, help="Path to raw dropzone")
    ingest_p.add_argument("--output", type=Path, required=True, help="Path to structured output root")
    ingest_p.add_argument("--template", type=Path, default=Path("config_template.yml"), help="Path to config template")
    
    # Train Subcommand
    train_p = subparsers.add_parser("train", help="Run Lightning Pose training.")
    train_p.add_argument("--project", type=str, required=True, help="Lightning Pose project name")
    train_p.add_argument("--state-file", type=Path, default=Path("pipeline_state.json"), help="Path to state file")
    train_p.add_argument("--force", action="store_true", help="Force restart from scratch (clears checkpoints).")
    
    # DeepLabCut GUI Subcommands
    dlc_setup_p = subparsers.add_parser("dlc-setup", help="[Local execution only] Setup DeepLabCut project (Requires GUI/X11).")
    dlc_setup_p.add_argument("--project", type=str, required=True, help="Project name")
    
    dlc_label_p = subparsers.add_parser("dlc-label", help="[Local execution only] Launch DeepLabCut labeling GUI.")
    dlc_label_p.add_argument("--project", type=str, required=True, help="Project name")
    
    args = parser.parse_args()
    
    if args.command == "ingest":
        discover_and_ingest(args.dropzone, args.output, args.template)
        
    elif args.command == "train":
        state = PipelineState(args.state_file)
        training_info = state.get_training_info(args.project)
        
        resume = False
        if training_info.get("status") in ["in_progress", "completed"] and not args.force:
            resume = prompt_checkpoint_resume()
            
        if not resume or args.force:
            logger.info(f"Starting clean training for {args.project}...")
            # Here we would call the env_utils to launch Lightning Pose without resume flag
            # e.g., run_isolated_step("lightning-pose", "train_script.py", ["--project", args.project])
            state.update_training_status(args.project, "in_progress", 0)
        else:
            logger.info(f"Resuming training for {args.project} from checkpoint...")
            # Here we would call the env_utils to launch Lightning Pose with resume flag
            # e.g., run_isolated_step("lightning-pose", "train_script.py", ["--resume"])
            pass
            
    elif args.command == "dlc-setup":
        logger.info(f"Launching DLC setup for {args.project}. Ensure X11/GUI forwarding is active.")
        # run_isolated_step("deeplabcut", "dlc_setup.py", ["--project", args.project])
        
    elif args.command == "dlc-label":
        logger.info(f"Launching DLC labeling GUI for {args.project}. Ensure X11/GUI forwarding is active.")
        # run_isolated_step("deeplabcut", "dlc_label.py", ["--project", args.project])
            
if __name__ == "__main__":
    main()
