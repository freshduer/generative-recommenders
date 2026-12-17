#!/bin/bash
#SBATCH --job-name=dm-recompute
#SBATCH --account=comp
#SBATCH --partition=long
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/dm_recompute_%j.out
#SBATCH --error=logs/dm_recompute_%j.out

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
echo "host=$(hostname) date=$(date)"
python -u scripts/dense_migration/recompute_timing.py --workers 16 \
  --out results/paper_figures/eval/recompute-timing/data.json
python -u results/paper_figures/eval/recompute-timing/plot.py
echo "done $(date)"
