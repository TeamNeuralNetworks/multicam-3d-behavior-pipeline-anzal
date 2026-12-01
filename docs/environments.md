# Conda Environment Architecture and Provisioning

DeepLabCut, Lightning Pose, and Anipose impose incompatible version constraints across Python, PyTorch, CUDA, NumPy, and GUI toolkits. To prevent dependency conflicts, the pipeline uses **four isolated Conda environments** coordinated by a central environment registry.

---

## 1. Host System Prerequisites

Install FFmpeg (`ffmpeg` and `ffprobe`) and OpenGL/GLib runtime libraries at the operating-system level prior to provisioning Conda environments:

```bash
# Ubuntu / WSL2:
sudo apt update && sudo apt install ffmpeg libgl1-mesa-glx libglib2.0-0 -y
```

---

## 2. Four-Environment Architecture

| Role | Recommended Conda Name | Registry Key | Primary Packages | Steps Executed in Environment |
|---|---|---|---|---|
| **Orchestrator & Web UI (Base)** | `behavior-pipeline` | *(active shell)* | `behavior-pipeline`, `fastapi`, `uvicorn`, `websockets`, `python-multipart`, `pyyaml`, `fasteners`, `pandas`, `numpy<2.0`, `scipy`, `opencv-python`, `scikit-learn`, `tables`, `matplotlib` | `ui`, `ingest`, `adopt`, `preflight`, `dlc-setup` *(native)*, `build-secondary` *(native)*, `repath-dlc`, `extract-outliers`, `build-lp`, `eks2anipose`, `label-videos`, `visualize-3d`, `ssim-audit`, `render`, `evaluate`, `status` |
| **DeepLabCut *(Optional)*** | `bp_deeplabcut` | `DEEPLABCUT` | `deeplabcut[gui]`, `napari-deeplabcut` | Legacy Napari CLI steps (`dlc-label`, `label-<camera>`, and DLC-backed `dlc-setup` / `build-secondary`); unnecessary when using the native browser annotator in `behavior-pipeline ui` |
| **Lightning Pose + EKS** | `bp_lightning-pose-eks` | `lightning-pose` | `lightning-pose`, `ensemble-kalman-smoother` | `train`, `predict`, `eks` |
| **Anipose** | `bp_anipose` | `anipose` | `anipose`, `aniposelib`, `tables` | `calibrate`, `triangulate` |

---

## 3. Automated Mapping and Provisioning (`setup-envs` and `behavior-pipeline ui`)

Create and activate the orchestrator environment first, install the repository in editable mode, and map or provision sub-environments either interactively via `setup-envs` or from the **`System & Environments`** sheet (`System` button in the top header of `behavior-pipeline ui`):

```bash
conda create -n behavior-pipeline python=3.10 -y
conda activate behavior-pipeline
pip install -e ".[dev]"

behavior-pipeline setup-envs
```

### Selecting Local / WSL2 vs. Remote HPC Environments in `behavior-pipeline ui`

Opening **System** in `behavior-pipeline ui` exposes a segmented host selector (**`This Machine (Local / WSL)`** | **`Remote Server / HPC`**; see [`docs/07_web_ui_and_hpc_sessions.md`](07_web_ui_and_hpc_sessions.md)):
- **`This Machine (Local / WSL)`**: Automatically locates Conda installations even when `behavior-pipeline ui` is invoked directly via an environment binary without `conda` on `PATH` (checking `CONDA_EXE`, `PATH`, `sys.executable` prefix inference, and standard `~/miniconda3`, `~/miniforge3`, `~/mambaforge`, `~/anaconda3`, and `/opt/conda` `envs/*` directories), displays a `WSL2` or `Local` host badge, maps or provisions `Lightning Pose + EKS`, `Anipose 3D`, and optional `DeepLabCut`, and toggles the WSL2 NVIDIA DALI CPU video reader patch.
- **`Remote Server / HPC`**: Connects over a multiplexed SSH session (`ControlPersist=12h`), scans all Conda environments installed on the selected SSH GPU server or Slurm cluster (`GET /api/compute/profiles/{id}/environments`), and persists **Save Remote Mapping** selections for `Lightning Pose + EKS` and `Anipose 3D` atomically to the remote host's `~/.behavior_pipeline_envs.json` (`POST /api/compute/profiles/{id}/environments/map`).

### CLI Interactive Mapper (`setup-envs`)

`setup-envs` enumerates all Conda environments discovered on the machine and prompts for each of the three backend keys (`DEEPLABCUT`, `lightning-pose`, `anipose`):
- **Map an existing environment**: Enter its numeric index from the displayed list. No packages are modified.
- **Create a new environment**: Enter `n` to provision a fresh Python 3.10 Conda environment and install the required packages via `pip`.

> [!WARNING]
> Selecting `n` when an environment with the default `bp_*` name already exists instructs Conda/pip to reinstall packages into that environment. Select the numeric index whenever mapping an already-working environment.

### Underlying Mechanics of Automatic Environment Switching (`core/env.py`)

`setup-envs` writes the resolved Python interpreter paths to `~/.behavior_pipeline_envs.json`:

```json
{
  "DEEPLABCUT": {
    "name": "bp_deeplabcut",
    "path": "/home/user/miniconda3/envs/bp_deeplabcut/bin/python"
  },
  "lightning-pose": {
    "name": "bp_lightning-pose-eks",
    "path": "/home/user/miniconda3/envs/bp_lightning-pose-eks/bin/python"
  },
  "anipose": {
    "name": "bp_anipose",
    "path": "/home/user/miniconda3/envs/bp_anipose/bin/python"
  }
}
```

When an orchestrator step invokes `_require_env(module_name, step, env_pkg_name)`:
1. It attempts `__import__(module_name)` in the current interpreter.
2. On `ImportError`, it reads `~/.behavior_pipeline_envs.json`, prepends `<env_root>/bin` to `PATH`, `<env_root>/lib` to `LD_LIBRARY_PATH`, and `<repo_root>/src` to `PYTHONPATH` (so `behavior_pipeline` does not need to be `pip install`ed inside every sub-environment), and replaces the current process via `os.execve(python_bin, [python_bin, "-m", "behavior_pipeline.cli", ...], env)`.
3. If `sys.executable` already matches `python_bin` and `ImportError` still occurs, `_build_env_command()` aborts immediately with a diagnostic error to prevent infinite re-exec loops.

---

## 4. Manual Environment Specifications (Reference)

If provisioning manually on a restricted cluster without interactive prompts, create the three sub-environments as follows and then map them via `behavior-pipeline setup-envs`:

### 4.1 `bp_deeplabcut` (Local Workstation Only)
```bash
conda create -n bp_deeplabcut python=3.10 -y
conda activate bp_deeplabcut
pip install "deeplabcut[gui]"
python -c "import deeplabcut; print(deeplabcut.__version__)"
```

### 4.2 `bp_lightning-pose-eks` (Local GPU or HPC)
```bash
conda create -n bp_lightning-pose-eks python=3.10 -y
conda activate bp_lightning-pose-eks
pip install lightning-pose ensemble-kalman-smoother
python -c "import lightning_pose, eks; print('LP and EKS OK')"
```

**WSL2 GPU Requirement**: On Windows Subsystem for Linux (WSL2), apply the FFmpeg CPU DALI reader patch after installing `lightning-pose`:
```bash
conda activate bp_lightning-pose-eks
python scripts/patch_dali_wsl2.py
```

### 4.3 `bp_anipose` (Local Workstation or HPC)
```bash
conda create -n bp_anipose python=3.10 -y
conda activate bp_anipose
pip install anipose tables
anipose --version
```
