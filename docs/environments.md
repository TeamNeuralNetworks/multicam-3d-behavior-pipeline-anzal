# Conda Environments for the Multicam Tracking Pipeline

The tools in this pipeline have **deeply conflicting Python and CUDA dependencies**. You must use **four isolated conda environments**, one per major tool.

## System Prerequisites

Before configuring your Python environments, ensure that you have the **FFmpeg** binaries installed globally on your host machine. The pipeline relies heavily on `ffmpeg` for video transcoding, frame extraction, and 3D rendering.

**On Ubuntu / WSL:**
```bash
sudo apt update && sudo apt install ffmpeg -y
```

---

**The Easy Way:**
You no longer need to build these manually! Run the following command:
```bash
behavior-pipeline setup-envs
```
When prompted, simply type `n` and the script will automatically create the isolated Conda environments and securely install `deeplabcut`, `lightning-pose`, and `anipose` for you via pip.

---

## Manual Specifications (For Reference)

## Environment Specifications

> **Note (Linux / hpc-glogin):** The actual conda environment names differ from
> the canonical names shown below. Use these on this machine:
>
> | Canonical name | Actual name on hpc-glogin | Version |
> |---|---|---|
> | `dlc` | `DEEPLABCUT` | DLC 3.0.0rc13 |
> | `lightning_pose_env` | `bp_lightning-pose-eks` | Lightning Pose 2.1.1 + EKS |

---

### 1. `DEEPLABCUT` — DeepLabCut

```bash
conda create -n DEEPLABCUT python=3.9 -y
conda activate DEEPLABCUT
pip install deeplabcut[tf]       # GPU build; use [cpu] for CPU-only systems
# Verify:
python -c "import deeplabcut; print(deeplabcut.__version__)"
```

**Used for:** labelling frames, training DLC networks, running inference to
generate the 3-header-row output CSVs stored in `03_DLC/`.

---

### 2. `bp_lightning-pose-eks` — Lightning Pose + Ensemble Kalman Smoother

```bash
conda create -n bp_lightning-pose-eks python=3.10 -y
conda activate bp_lightning-pose-eks
pip install lightning-pose ensemble-kalman-smoother
# Verify:
python -c "import lightning_pose, eks; print('LP and EKS OK')"
```

**Used for:** training the pose estimation network with `litpose train`, running inference to generate raw CSVs, and executing the official Paninski EKS single-camera smoother to produce temporally smoothed output CSVs.

---

### 3. `anipose` — Anipose 3-D Triangulation

```bash
conda create -n anipose python=3.8 -y
conda activate anipose
pip install anipose tables
# Some systems require:
#   conda install -c conda-forge aniposelib
# Verify:
anipose --version
```

**Used for:** camera calibration (`anipose calibrate`), 3-D triangulation
(`anipose triangulate`), and 3-D angle/distance computation from the H5 files
stored in `06_Anipose/`.

---

## Switching Between Environments

```bash
# Activate the environment you need:
conda activate DEEPLABCUT               # for DLC work
conda activate bp_lightning-pose-eks    # for LP training / inference & EKS smoothing
conda activate anipose                  # for 3-D triangulation

# Return to base:
conda deactivate
```

---

## Automatic Environment Routing

The new `behavior-pipeline` CLI handles environment routing automatically. Once you have run `behavior-pipeline setup-envs` to map your environments, you no longer need to manually manage environment variables for the main pipeline steps.

The CLI will dynamically activate the correct Conda environment behind the scenes (e.g., using `lp` during training and `anipose` during 3D triangulation).
