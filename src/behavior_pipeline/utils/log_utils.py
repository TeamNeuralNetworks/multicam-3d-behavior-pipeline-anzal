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
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    
    logging.getLogger().addHandler(console_handler)
    logging.getLogger().addHandler(file_handler)
