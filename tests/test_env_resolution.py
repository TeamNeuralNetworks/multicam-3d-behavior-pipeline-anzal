import json
import os
import sys
from pathlib import Path
from behavior_pipeline.core.env import _build_env_command

def test_build_env_command(tmp_path):
    # 1. Create a mock environment registry JSON
    dummy_python = str(tmp_path / "mock_env" / "bin" / "python")
    registry_file = tmp_path / ".behavior_pipeline_envs.json"
    
    # We are mocking that "DEEPLABCUT" maps to our dummy python
    registry_data = {
        "DEEPLABCUT": {
            "name": "DEEPLABCUT",
            "path": dummy_python
        }
    }
    
    with open(registry_file, "w") as f:
        json.dump(registry_data, f)
        
    # Ensure the dummy python "exists" so Path.resolve doesn't get completely confused (though mostly it just manipulates strings)
    os.makedirs(Path(dummy_python).parent, exist_ok=True)
    Path(dummy_python).touch()

    # 2. Call the pure function!
    # Because it is pure, it will NOT trigger os.execve, and pytest is perfectly safe!
    python_bin, cmd, env = _build_env_command(
        module_name="deeplabcut", 
        step="dlc-setup", 
        env_pkg_name="DEEPLABCUT", 
        registry_path=registry_file
    )
    
    # 3. Assertions to mathematically guarantee the logic is working
    assert python_bin == dummy_python
    
    # Ensure LD_LIBRARY_PATH was properly injected
    if os.name == "nt":
        assert str(Path(dummy_python).parent / "Library" / "bin") in env["PATH"]
    else:
        expected_lib_path = str(Path(dummy_python).parent.parent / "lib")
        assert expected_lib_path in env["LD_LIBRARY_PATH"]
    
    # Ensure PATH was properly injected
    expected_bin_path = str(Path(dummy_python).parent)
    assert expected_bin_path in env["PATH"]
    
    # Ensure the CLI command was built correctly
    assert cmd[0] == dummy_python
    assert cmd[1] == "-m"
    assert cmd[2] == "behavior_pipeline.cli"
