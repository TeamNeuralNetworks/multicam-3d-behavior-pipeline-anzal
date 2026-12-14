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


def test_enforce_supported_platform_blocks_native_win32_with_wsl2_guidance(monkeypatch, capsys):
    from behavior_pipeline.core.env import enforce_supported_platform
    import pytest

    monkeypatch.delenv("BEHAVIOR_ALLOW_NATIVE_WINDOWS", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    enforce_supported_platform()  # no-op on Linux / WSL2

    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(SystemExit) as exc:
        enforce_supported_platform()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "Ubuntu on WSL2" in err
    assert "conda-forge" in err
    assert "/mnt/c/" in err


def test_isolated_package_pythonpath_prevents_site_packages_pollution(tmp_path):
    from behavior_pipeline.core.env import _isolated_package_pythonpath

    # Editable src/ checkout returns src/ directly
    src_checkout = tmp_path / "repo" / "src"
    (src_checkout / "behavior_pipeline").mkdir(parents=True)
    assert _isolated_package_pythonpath(src_checkout) == str(src_checkout)

    # Non-editable site-packages install returns an isolated bridge exposing ONLY behavior_pipeline
    site_pkgs = tmp_path / "lib" / "python3.10" / "site-packages"
    (site_pkgs / "behavior_pipeline").mkdir(parents=True)
    (site_pkgs / "behavior_pipeline" / "__init__.py").write_text("", encoding="utf-8")
    (site_pkgs / "numpy").mkdir(parents=True)
    (site_pkgs / "numpy-1.26.4.dist-info").mkdir(parents=True)

    isolated = Path(_isolated_package_pythonpath(site_pkgs))
    assert isolated != site_pkgs
    assert (isolated / "behavior_pipeline").exists()
    assert not (isolated / "numpy").exists()


def test_fftools_conda_prefix_lookup_error_message_and_libx264_check(tmp_path, monkeypatch, caplog):
    import subprocess
    import pytest
    from behavior_pipeline.pipeline import batch_convert

    # 1. Conda prefix bin lookup when PATH lacks ffprobe
    fake_env_bin = tmp_path / "conda_env" / "bin"
    fake_env_bin.mkdir(parents=True)
    fake_py = fake_env_bin / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_ffprobe = fake_env_bin / "ffprobe"
    fake_ffprobe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_ffprobe.chmod(0o755)

    monkeypatch.setattr(batch_convert.shutil, "which", lambda _name: None)
    monkeypatch.setattr(batch_convert.sys, "executable", str(fake_py))
    monkeypatch.setenv("CONDA_PREFIX", "")
    assert batch_convert._find_tool("ffprobe") == str(fake_ffprobe)

    # 2. Missing ffprobe error message explicitly warns imageio-ffmpeg lacks ffprobe
    monkeypatch.setattr(batch_convert, "FFMPEG", str(fake_ffprobe))
    monkeypatch.setattr(batch_convert, "FFPROBE", str(tmp_path / "nonexistent_ffprobe"))
    monkeypatch.setattr(batch_convert, "_find_tool", lambda name: str(fake_ffprobe) if name == "ffmpeg" else "nonexistent_ffprobe")
    with caplog.at_level("CRITICAL"):
        with pytest.raises(SystemExit):
            batch_convert._check_fftools()
    assert "conda install -c conda-forge ffmpeg -y" in caplog.text
    assert "does NOT include ffprobe" in caplog.text

    # 3. Non-GPL ffmpeg lacking libx264 is rejected upfront
    caplog.clear()
    monkeypatch.setattr(batch_convert, "FFPROBE", str(fake_ffprobe))

    def fake_run_no_x264(cmd, **kwargs):
        if "-encoders" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="Encoders:\n V..... mpeg4\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ffmpeg version 6.0\n", stderr="")

    monkeypatch.setattr(batch_convert.subprocess, "run", fake_run_no_x264)
    with caplog.at_level("CRITICAL"):
        with pytest.raises(SystemExit):
            batch_convert._check_fftools()
    assert "libx264" in caplog.text


def test_provision_lightning_pose_on_wsl2_auto_applies_dali_patch_and_setup_envs_skip(tmp_path, monkeypatch):
    import subprocess
    from behavior_pipeline.compute import env_manager
    from behavior_pipeline.compute.env_manager import ORIGINAL_DALI_BLOCK, provision_environment
    from behavior_pipeline.utils import setup_envs

    conda_root = tmp_path / "miniforge3"
    conda_bin = conda_root / "bin" / "conda"
    conda_bin.parent.mkdir(parents=True)
    conda_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    lp_env = conda_root / "envs" / "bp_lightning-pose-eks"
    dali_py = lp_env / "lib" / "python3.10" / "site-packages" / "lightning_pose" / "data" / "dali.py"

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["create", "-n"]:
            py = lp_env / "bin" / "python"
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text("#!/bin/sh\n", encoding="utf-8")
            dali_py.parent.mkdir(parents=True, exist_ok=True)
            dali_py.write_text(f"# header\n{ORIGINAL_DALI_BLOCK}\n# footer\n", encoding="utf-8")
        if cmd[1:3] == ["env", "list"]:
            envs = [str(conda_root)] + ([str(lp_env)] if lp_env.exists() else [])
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"envs": envs}), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(env_manager, "_find_conda_executable", lambda: str(conda_bin))
    monkeypatch.setattr(env_manager.subprocess, "run", fake_run)
    monkeypatch.setattr(env_manager, "_detect_wsl2", lambda: True)

    reg_file = tmp_path / "reg.json"
    res = provision_environment("lightning-pose", registry_path=reg_file)
    assert res["ok"] is True
    assert res["dali_patch"] is not None
    assert res["dali_patch"]["ok"] is True
    assert res["dali_patch"]["patched"] is True
    assert "fn.experimental.readers.video" in dali_py.read_text(encoding="utf-8")

    # Optional DeepLabCut can be skipped cleanly with 's' in CLI setup-envs
    monkeypatch.setattr("builtins.input", lambda _prompt: "s")
    assert setup_envs.prompt_for_env("DeepLabCut", [str(conda_root)], optional=True) is None
