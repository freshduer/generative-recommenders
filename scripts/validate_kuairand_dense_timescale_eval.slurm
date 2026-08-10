#!/bin/bash
#SBATCH --job-name=kr-dense-eval
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/kuairand_dense_eval_%j.out
#SBATCH --error=logs/kuairand_dense_eval_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/dense_timescale_ablation/eval_validation

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

python scripts/run_kuairand_dense_timescale_ablation.py \
  --output-dir results/dense_timescale_ablation/eval_validation \
  --arms freeze_all \
  --train-steps 1 \
  --eval-every 1 \
  --mech-every 0 \
  --device cuda:0
