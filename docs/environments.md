# Conda Environment Architecture and Provisioning

DeepLabCut, Lightning Pose, and Anipose impose incompatible version constraints across Python, PyTorch, CUDA, NumPy, and GUI toolkits. To prevent dependency conflicts, the pipeline uses **four isolated Conda environments** coordinated by a central environment registry.

---

## 1. Host System Prerequisites (Linux & Ubuntu WSL2 Only)

`behavior-pipeline` executes exclusively on **Linux workstations, Linux HPC servers, and Ubuntu on WSL2**. Native Windows Python/Conda (`win32`) is unsupported and rejected at startup.

- **On Windows PCs:** Open Windows PowerShell **once** as Administrator to install Ubuntu if needed (`wsl --install -d Ubuntu`), then open the **Ubuntu (WSL2)** terminal (`user@pc:~$`) for every remaining command. Install a **Linux** Conda distribution (`Miniforge3-Linux-x86_64.sh` or `Miniconda3-latest-Linux-x86_64.sh`) inside Ubuntu — Windows Anaconda/Miniconda under `C:\...` cannot be reused. Verify that `which conda python ffprobe` resolves strictly to Linux paths (`/home/...`, `/opt/...`, or `/usr/bin/...`), never `/mnt/c/...`. Windows folders remain accessible at `/mnt/c/...` and `behavior-pipeline ui` opens normally in your Windows browser at `http://127.0.0.1:8765`.

Install FFmpeg (`ffmpeg` with `libx264` and `ffprobe`), SSH/rsync utilities, and OpenGL/GLib runtime libraries prior to running pipeline stages:

```bash
# Run inside Ubuntu (WSL2) or Linux terminal — NEVER Windows PowerShell / Anaconda Prompt:

# Option A - Ubuntu 24.04 / WSL2 (with sudo):
sudo apt update && sudo apt install -y git curl ffmpeg openssh-client rsync tmux libgl1 libglib2.0-0t64
# (On Ubuntu 22.04, replace libglib2.0-0t64 with libglib2.0-0)

# Option B - Rootless Linux GPU Servers & HPC Nodes (no sudo required):
conda install -n behavior-pipeline -c conda-forge ffmpeg rsync openssh tmux -y
```

> [!IMPORTANT]
> Always install Conda FFmpeg from `-c conda-forge`. Default-channel builds frequently omit GPL `libx264`, and `pip install imageio-ffmpeg` does not include `ffprobe`.

### Why OS Packages (`apt`), Conda Binaries (`conda-forge`), and Python Packages (`pip`) Are Separate

`pip` (`pip install -e .`) installs Python wheels inside a single environment's `site-packages/` and cannot supply standalone system executables (`ffprobe`, `ssh`, `rsync`, `tmux`) or OS shared C libraries (`libGL.so.1`) expected by precompiled wheels:

| Layer | Installed via | Scope | Purpose in `behavior-pipeline` |
|---|---|---|---|
| **OS Libraries & System Utilities** | `sudo apt install ...` | System-wide (`/usr/lib`, `/usr/bin`) — shared by all 4 Conda environments | **`libgl1`, `libglib2.0-0t64`**: Linux OpenGL/GLib C libraries (`libGL.so.1`, `libgthread-2.0.so.0`) required at `import cv2` time by PyPI `opencv-python` across `behavior-pipeline`, `bp_lightning-pose-eks`, and `bp_anipose`.<br>**`openssh-client` (`ssh`) & `rsync`**: Subprocess binaries for multiplexed SSH connections, 2FA sessions, and incremental dataset/model transfers.<br>**`tmux`**: Detached session persistence on non-Slurm SSH GPU hosts.<br>**`git`, `curl`**: Repository cloning and Miniforge bootstrap.<br>**`ffmpeg`**: System-wide `ffmpeg` (`libx264`) and `ffprobe` accessible across all sub-environments. |
| **User-Space Compiled Binaries** | `conda install -c conda-forge ...` | Per Conda environment (`<env>/bin`) — no `sudo` required | **`ffmpeg` (with `libx264` and `ffprobe`)**, plus optional `rsync openssh tmux` on rootless Linux/HPC servers where administrators already provide OS `libGL` libraries. |
| **Python Libraries & Extensions** | `pip install ...` (`pyproject.toml`) | Per Conda environment (`site-packages/`) | **`behavior-pipeline`, `fastapi`, `pandas`, `opencv-python`, `lightning-pose`, `anipose`** (`pip install imageio-ffmpeg` omits `ffprobe` and cannot substitute for OS or `conda-forge` FFmpeg). |

---

## 2. Four-Environment Architecture

| Role | Recommended Conda Name | Registry Key | Primary Packages | Steps Executed in Environment |
|---|---|---|---|---|
| **Orchestrator & Web UI (Base)** | `behavior-pipeline` | *(active shell)* | `behavior-pipeline`, `fastapi`, `uvicorn`, `websockets`, `python-multipart`, `pyyaml`, `fasteners`, `pandas`, `numpy<2.0`, `scipy`, `opencv-python`, `scikit-learn`, `tables`, `matplotlib` | `ui`, `ingest`, `adopt`, `preflight`, `dlc-setup` *(native)*, `build-secondary` *(native)*, `repath-dlc`, `extract-outliers`, `build-lp`, `label-videos`, `visualize-3d`, `ssim-audit`, `render`, `evaluate`, `status` |
| **DeepLabCut *(Optional)*** | `bp_deeplabcut` | `DEEPLABCUT` | `deeplabcut[gui]`, `napari-deeplabcut` | Legacy Napari CLI steps (`dlc-label`, `label-<camera>`, and DLC-backed `dlc-setup` / `build-secondary`); unnecessary when using the native browser annotator in `behavior-pipeline ui` |
| **Lightning Pose + EKS** | `bp_lightning-pose-eks` | `lightning-pose` | `lightning-pose`, `ensemble-kalman-smoother`, `tables`, `fasteners`, `pyyaml` | `train`, `predict`, `eks` |
| **Anipose** | `bp_anipose` | `anipose` | `anipose`, `aniposelib`, `tables`, `fasteners`, `pyyaml`, `opencv-python`, `scipy` | `eks2anipose`, `calibrate`, `triangulate` |

---

## 3. Automated Mapping and Provisioning (`setup-envs` and `behavior-pipeline ui`)

Create and activate the orchestrator environment first, install the repository in editable mode, and map or provision sub-environments either interactively via `setup-envs` or from the **`System & Environments`** sheet (`System` button in the top header of `behavior-pipeline ui`):

```bash
# Run inside Ubuntu (WSL2) or Linux terminal:
conda create -n behavior-pipeline -c conda-forge python=3.10 pip ffmpeg -y
conda activate behavior-pipeline
pip install -e ".[dev]"

behavior-pipeline setup-envs
```

### Selecting Local / WSL2 vs. Remote HPC Environments in `behavior-pipeline ui`

Opening **System** in `behavior-pipeline ui` exposes a segmented host selector (**`This Machine (Local / WSL)`** | **`Remote Server / HPC`**; see [`docs/07_web_ui_and_hpc_sessions.md`](07_web_ui_and_hpc_sessions.md)):
- **`This Machine (Local / WSL)`**: Automatically locates Conda installations even when `behavior-pipeline ui` is invoked directly via an environment binary without `conda` on `PATH` (checking `CONDA_EXE`, `PATH`, `sys.executable` prefix inference, and standard `~/miniconda3`, `~/miniforge3`, `~/mambaforge`, `~/anaconda3`, and `/opt/conda` `envs/*` directories), displays a `WSL2` or `Local` host badge, maps or provisions `Lightning Pose + EKS`, `Anipose 3D`, and optional `DeepLabCut`, and toggles the WSL2 NVIDIA DALI CPU video reader patch.
- **`Remote Server / HPC`**: Connects over a multiplexed SSH session (`ControlPersist=12h`), scans all Conda environments installed on the selected SSH GPU server or Slurm cluster (`GET /api/compute/profiles/{id}/environments`), and persists **Save Remote Mapping** selections for `Lightning Pose + EKS` and `Anipose 3D` atomically to the remote host's `~/.behavior_pipeline_envs.json` (`POST /api/compute/profiles/{id}/environments/map`).

### CLI Interactive Mapper (`setup-envs`)

`setup-envs` discovers Conda environments (even when `conda` is absent from `PATH`) and prompts for `Lightning-Pose-EKS`, `Anipose`, and optional `DeepLabCut`:
- **Map an existing environment**: Enter its numeric index from the displayed list. No packages are modified.
- **Create a new environment**: Enter `n` to provision a fresh Python 3.10 Conda environment and install the required packages via `pip`. On WSL2 hosts, provisioning `Lightning-Pose-EKS` automatically applies the NVIDIA DALI CPU video reader patch.
- **Skip optional DeepLabCut**: Enter `s` to skip `DeepLabCut` whenever keypoint annotation is performed in `behavior-pipeline ui`.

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
2. On `ImportError`, it reads `~/.behavior_pipeline_envs.json`, prepends `<env_root>/bin` to `PATH`, configures `LD_LIBRARY_PATH` (placing `/usr/lib/wsl/lib` ahead of `<env_root>/lib` on WSL2 so Conda CUDA stub libraries never shadow WSL2's host `libcuda.so.1`, and appending `/usr/lib/wsl/lib` to `PATH` when needed), and injects an isolated `PYTHONPATH` bridge exposing strictly `behavior_pipeline` without leaking base `site-packages`. Single-step invocations replace the process via `os.execve(...)`, whereas multi-step `phase` commands execute just the isolated step in a child subprocess (`EnvSubprocessCompleted`) so subsequent orchestrator steps continue in `behavior-pipeline`.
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
pip install lightning-pose ensemble-kalman-smoother tables fasteners pyyaml "numpy<2.0.0"
python -c "import lightning_pose, eks, tables; print('LP, EKS, and PyTables OK')"
```

**WSL2 GPU Requirement**: On Windows Subsystem for Linux (WSL2), `setup-envs`, `System & Environments`, and the `train` / `predict` launchers apply the CPU DALI video-reader patch automatically. If pre-patching an offline environment image manually:
```bash
conda activate bp_lightning-pose-eks
python scripts/patch_dali_wsl2.py
```

### 4.3 `bp_anipose` (Local Workstation or HPC)
```bash
conda create -n bp_anipose python=3.10 -y
conda activate bp_anipose
pip install anipose tables fasteners pyyaml opencv-python scipy "numpy<2.0.0"
anipose --version
```
