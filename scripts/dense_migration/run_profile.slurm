#!/bin/bash
#SBATCH --job-name=dm-profile
#SBATCH --account=comp
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/dm_profile_%j.out
#SBATCH --error=logs/dm_profile_%j.out

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders/scripts/dense_migration
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
echo "host=$(hostname) visible=${CUDA_VISIBLE_DEVICES:-} date=$(date)"
nvidia-smi -L
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
python profile_cost.py --repeats 15 --out "cost_model_${GPU}.json" "$@"
echo "done $(date)"
