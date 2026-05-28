# Video Conversion and Comparison Guide

## Overview

The pipeline now supports three pre-converted video sets for comparing tracking quality across different encoding parameters:

| Set | CRF | GOP | File Size | Quality | Use Case |
|-----|-----|-----|-----------|---------|----------|
| `cfr_15_4exp_converted` | 10 | 1 (all-keyframe) | ~320 MB/camera | Archive-quality | Reference / baseline |
| `cfr_15_GOP_30` | 15 | 30 | ~300 MB/camera | High quality | Training set 1 |
| `cfr_17_GOP_30` | 17 | 30 | ~150 MB/camera | Good quality | Training set 2 |

## Workflow

### Step 1: Label Frames (Raw Video)

Always perform frame extraction and labeling on **raw AVI files**. All three converted sets use the same label coordinates (pixel positions are identical across all conversions).

```bash
# Raw files are in Test_Raw_Data_4Exp/
# DLC labeling always uses raw frames:
conda activate DEEPLABCUT
python run_pipeline.py phase local  # Stops at dlc-label (interactive)
python run_pipeline.py step dlc-label
# ... label frames in DLC GUI, close window ...
python run_pipeline.py phase local  # Continues to build-lp
```

### Step 2: Switch Video Set and Train

Edit `config.yml` to change the active analysis root:

```yaml
paths:
  active_analysis_root: "cfr_15_GOP_30"  # Switch between sets here
  # analysis_roots and other settings remain the same
```

Then run the local phase again (it will skip labeling and use existing labels):

```bash
python run_pipeline.py phase local
```

Switch to `cfr_17_GOP_30` and repeat to train a second model.

### Step 3: Compare Trajectories

After training on both sets, compare the resulting EKS trajectories:

```bash
python run_pipeline.py compare-trajectories \
  --csvs \
    projects/LP_SideCam/outputs/video_preds/SideCam_eks.csv \
    projects_cfr17/LP_SideCam/outputs/video_preds/SideCam_eks.csv \
  --labels cfr15_GOP30 cfr17_GOP30 \
  --output comparisons/
```

## Creating New Video Sets

To create a new conversion with different parameters:

### Using the batch conversion script

```python
from pathlib import Path
from pipeline import batch_convert

repo_root = Path.cwd()
raw_root = repo_root / 'Test_Raw_Data_4Exp'
output_root = repo_root / 'my_new_set'

batch_convert.run_batch_ingestion(
    raw_root, 
    output_root, 
    max_workers=3, 
    crf=14,           # Adjust CRF (lower = better quality)
    gop=30,           # Adjust GOP (lower = more keyframes)
    preset="slow"     # Or "medium" for faster, larger files
)
```

### Then update config.yml

```yaml
paths:
  analysis_roots:
    cfr_15_4exp:     "..."
    cfr_15_GOP_30:   "..."
    cfr_17_GOP_30:   "..."
    my_new_set:      "/path/to/my_new_set"
  active_analysis_root: "my_new_set"
```

## Cross-Platform Deployment

### Windows → HPC (Linux)

1. **On Windows**: run labeling and create projects/
2. **Copy to HPC**:
   ```bash
   scp -r projects/ user@hpc:/work/user/projects/
   scp config.yml user@hpc:/work/user/
   ```
3. **On HPC**, edit config.yml paths:
   ```yaml
   paths:
     raw_root:        "/scratch/user/raw_avi"
     analysis_roots:
       cfr_15_GOP_30: "/scratch/user/cfr_15_GOP_30"
     projects_root:   "/work/user/projects"
   ```
4. **Run training**:
   ```bash
   python run_pipeline.py phase hpc
   ```

### Multi-OS Sync

All path handling is automatic:
- **Windows** uses `C:/...` or `\\server\...` paths
- **Linux** uses `/home/...` or `/scratch/...` paths
- **macOS** uses `/Users/...` paths
- **Python's pathlib** normalises separators and case sensitivity per OS
- **No code changes required** — just update config.yml paths

## File Organization

```
repo_root/
├── Test_Raw_Data_4Exp/              # Raw AVI recordings (labeling only)
│   └── 2026-05-08/experiment_1/09-35-24/*.avi
├── cfr_15_4exp_converted/           # Archive set (CRF 10, all-keyframe)
│   └── 2026-05-08/experiment_1/09-35-24/*.mp4
├── cfr_15_GOP_30/                   # Training set 1 (CRF 15, GOP 30)
│   └── 2026-05-08/experiment_1/09-35-24/*.mp4
├── cfr_17_GOP_30/                   # Training set 2 (CRF 17, GOP 30)
│   └── 2026-05-08/experiment_1/09-35-24/*.mp4
├── projects/                        # DLC and LP projects (shared)
│   ├── SideCam_DLC-*/
│   └── LP_SideCam/
├── config.yml                       # Main config (edit paths and active_analysis_root)
└── pipeline_state.json              # Step status (auto-generated)
```

## Troubleshooting

### "analysis_root not found in analysis_roots"

**Fix**: Ensure the key in `active_analysis_root` exactly matches a key in `analysis_roots`.

```yaml
# Correct:
analysis_roots:
  cfr_15_GOP_30: "..."
active_analysis_root: "cfr_15_GOP_30"  # Exact match

# Incorrect:
active_analysis_root: "cfr15_gop30"     # Typo!
```

### Files on different mount points

If raw AVIs are on `/mnt/storage` and conversions on `/scratch`, just update `config.yml` paths — the pipeline will handle it automatically:

```yaml
paths:
  raw_root:        "/mnt/storage/raw"
  analysis_roots:
    my_set:        "/scratch/converted"
```

### Using symlinks or network shares

Use absolute paths with forward slashes:

```yaml
# Network share on Windows:
paths:
  raw_root: "//server/data/raw"

# NFS mount on Linux:
paths:
  raw_root: "/mnt/nfs_storage/raw"

# Local symlink (works transparently):
paths:
  raw_root: "/path/to/symlink"  # Python resolves symlinks automatically
```

