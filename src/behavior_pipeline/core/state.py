import json
from pathlib import Path
import logging
from typing import Dict, Any, Optional

try:
    from fasteners import InterProcessLock
except ImportError:
    # Fallback to a dummy lock if fasteners is not yet installed (e.g., during tests)
    import threading
    class InterProcessLock:
        def __init__(self, path):
            self.lock = threading.Lock()
        def __enter__(self):
            self.lock.acquire()
        def __exit__(self, exc_type, exc_val, exc_tb):
            self.lock.release()

logger = logging.getLogger(__name__)

class PipelineState:
    """
    Granular idempotency state manager.
    Provides programmatic access to track file-level conversions and epoch-level training.
    """
    def __init__(self, state_file: Path):
        self.state_file = Path(state_file).resolve()
        self.lock_file = self.state_file.with_suffix('.lock')
        self._state = self._load()
        
    def _load(self) -> Dict[str, Any]:
        """Load state from JSON. Returns empty structure if missing."""
        if self.state_file.exists():
            try:
                with self.state_file.open('r', encoding='utf-8') as f:
                    return json.load(f)
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse state file {self.state_file}: {e}")
                # Back up the corrupted state and return fresh
                corrupted = self.state_file.with_suffix('.corrupted.json')
                self.state_file.rename(corrupted)
                logger.info(f"Backed up corrupted state to {corrupted}")
                
        return {"conversions": {}, "training": {}}
        
    def save(self) -> None:
        """Atomically save state to JSON using file locking."""
        with InterProcessLock(str(self.lock_file)):
            # Write to a temporary file first for atomic replacement
            temp_file = self.state_file.with_suffix('.tmp')
            with temp_file.open('w', encoding='utf-8') as f:
                json.dump(self._state, f, indent=2)
            temp_file.replace(self.state_file)
            
    # Programmatic Status Updates
    
    def update_conversion_status(self, file_path: str, status: str) -> None:
        """Update conversion status for a specific file (e.g. 'completed', 'in_progress', 'failed')."""
        if "conversions" not in self._state:
            self._state["conversions"] = {}
        self._state["conversions"][file_path] = status
        self.save()
        logger.debug(f"Conversion state updated: {file_path} -> {status}")
        
    def get_conversion_status(self, file_path: str) -> Optional[str]:
        """Query the conversion status of a specific file."""
        return self._state.get("conversions", {}).get(file_path)
        
    def is_converted(self, file_path: str) -> bool:
        """Check if a file conversion is complete."""
        return self.get_conversion_status(file_path) == "completed"
        
    def update_training_status(self, project_name: str, status: str, completed_epochs: int = 0) -> None:
        """Update training status for a Lightning Pose project."""
        if "training" not in self._state:
            self._state["training"] = {}
            
        if project_name not in self._state["training"]:
            self._state["training"][project_name] = {}
            
        self._state["training"][project_name].update({
            "status": status,
            "completed_epochs": completed_epochs
        })
        self.save()
        logger.debug(f"Training state updated: {project_name} -> {status} (Epochs: {completed_epochs})")
        
    def get_training_info(self, project_name: str) -> Dict[str, Any]:
        """Retrieve training info (status, completed_epochs) for a project."""
        return self._state.get("training", {}).get(project_name, {})
