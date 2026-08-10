#!/bin/bash
#SBATCH --job-name=kr-hourly-sum
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/kuairand_hourly_dense_summary_%j.out
#SBATCH --error=logs/kuairand_hourly_dense_summary_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

OUTPUT_DIR="${OUTPUT_DIR:-results/dense_timescale_ablation/kuairand_hourly_v1}"
python scripts/summarize_kuairand_hourly_dense_ablation.py \
  --output-dir "${OUTPUT_DIR}"
