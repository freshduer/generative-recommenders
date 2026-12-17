#!/bin/bash
#SBATCH --job-name=dm-load
#SBATCH --account=comp
#SBATCH --partition=long
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/dm_load_%j.out
#SBATCH --error=logs/dm_load_%j.out

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
echo "host=$(hostname) date=$(date)"
python -u scripts/dense_migration/load_sweep.py --workers 16 \
  --out results/paper_figures/background_motivation/dense-load-latency/data.json
python -u results/paper_figures/background_motivation/dense-load-latency/plot.py
echo "done $(date)"
