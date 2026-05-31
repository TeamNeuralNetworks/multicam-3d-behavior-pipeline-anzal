source /usr/local/python/Miniconda/etc/profile.d/conda.sh
conda activate lp
nohup bash scripts/run_cfr_15_4exp_pipeline.sh > run_cfr_15_4exp.log 2>&1 &
echo "Started with PID $!"
