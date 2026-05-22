# Conda Environments for the Multicam Tracking Pipeline

The tools in this pipeline have **deeply conflicting Python and CUDA dependencies**
and cannot be installed into a single environment.  You must create and maintain
**four isolated conda environments**, one per major tool.

---

## Why Separate Environments?

| Conflict source | Detail |
|---|---|
| PyTorch versions | DLC ≤ 1.13, Lightning Pose ≥ 2.0 |
| TensorFlow vs PyTorch | DLC uses TF (optional), LP is PyTorch-only |
| NumPy ABI | Pre-built wheels target different NumPy major versions |
| CUDA toolkit | EKS / Anipose may require different CUDA versions than LP |

---

## Environment Specifications

### 1. `dlc` — DeepLabCut

```bash
conda create -n dlc python=3.9 -y
conda activate dlc
pip install deeplabcut[tf]       # GPU build; use [cpu] for CPU-only systems
# Verify:
python -c "import deeplabcut; print(deeplabcut.__version__)"
```

**Used for:** labelling frames, training DLC networks, running inference to
generate the 3-header-row output CSVs stored in `03_DLC/`.

---

### 2. `lightning_pose_env` — Lightning Pose

```bash
conda create -n lightning_pose_env python=3.10 -y
conda activate lightning_pose_env
pip install lightning-pose
# Or from source for the latest multicam support:
#   git clone https://github.com/danbider/lightning-pose.git
#   cd lightning-pose && pip install -e ".[extra]"
# Verify:
python -c "import lightning_pose; print(lightning_pose.__version__)"
```

**Used for:** training the pose estimation network with `litpose train`,
and running inference to generate per-camera CSVs stored in `04_LightningPose/`.

---

### 3. `eks` — Ensemble Kalman Smoother

```bash
conda create -n eks python=3.10 -y
conda activate eks
pip install ensemble-kalman-smoother
# Or from the official multicam repo:
#   git clone https://github.com/paninski-lab/eks.git
#   cd eks && pip install -e .
# Verify:
python -c "import eks; print('EKS OK')"
```

**Used for:** running `multicam_example.py` (or equivalent EKS script) to
fuse per-camera LP predictions into a temporally smoothed output CSV stored
in `05_EKS/`.

---

### 4. `anipose` — Anipose 3-D Triangulation

```bash
conda create -n anipose python=3.8 -y
conda activate anipose
pip install anipose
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
conda activate dlc              # for DLC work
conda activate lightning_pose_env   # for LP training / inference
conda activate eks              # for EKS smoothing
conda activate anipose          # for 3-D triangulation

# Return to base:
conda deactivate
```

---

## Using `run_pipeline.py`'s `run_in_env` Helper

The `run_pipeline.py` orchestrator exposes a Python function that wraps
`conda run` for programmatic use:

```python
from run_pipeline import run_in_env

# Run a DLC analysis from within a parent script:
run_in_env("dlc", "python analyze_videos.py --config config.yaml")

# Run an EKS smoothing job:
run_in_env("eks", "python multicam_example.py --config eks_config.yaml")
```

This does **not** replace manual activation for interactive sessions —
it is intended for scripted batch runs only.
