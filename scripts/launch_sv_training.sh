#!/usr/bin/env bash
# Wrapper that properly activates the lp conda env then runs single-view training
# on GPU 0.

# Source conda
__conda_setup="$('/usr/local/python/Miniconda/bin/conda' 'shell.bash' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
fi
conda activate lp

export CUDA_VISIBLE_DEVICES=0
ulimit -n 65535 || true

cd /home2020/home/inci/akannamk/multicam_tracking

echo "Starting single-view training on GPU 0 at $(date)"
echo "CONDA_DEFAULT_ENV=$CONDA_DEFAULT_ENV"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

exec bash scripts/run_all_quality_sets.sh
