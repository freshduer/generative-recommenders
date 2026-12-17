#!/bin/bash
#SBATCH --job-name=dm-sim
#SBATCH --account=comp
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/dm_sim_%j.out
#SBATCH --error=logs/dm_sim_%j.out

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
echo "host=$(hostname) date=$(date)"

DIR=scripts/dense_migration
# Representative off-peak + peak hours at three loads. A full-day run is
# the same command without --quick and needs several extra hours.
python -u "$DIR/run_sim.py" --quick \
  --out results/paper_figures/eval/dense-migration-cb/data.json
python -u results/paper_figures/eval/dense-migration-cb/plot.py
echo "done $(date)"
