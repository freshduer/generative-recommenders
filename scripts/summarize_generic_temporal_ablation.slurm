#!/bin/bash
#SBATCH --job-name=temporal-summary
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/temporal_summary_%j.out
#SBATCH --error=logs/temporal_summary_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

: "${DATASET:?DATASET is required}"
python scripts/summarize_generic_temporal_ablation.py \
  --output-dir "results/dense_timescale_ablation/multidataset/${DATASET}/online"
