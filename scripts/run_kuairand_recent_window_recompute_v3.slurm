#!/bin/bash
#SBATCH --job-name=kr-win-v3
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu11
#SBATCH --output=logs/kuairand_recent_window_recompute_v3_%j.out
#SBATCH --error=logs/kuairand_recent_window_recompute_v3_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_recent_window_recompute_v3/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

python scripts/run_kuairand_recent_window_recompute.py \
  --output-dir results/freshness_sidecar/kuairand_recent_window_recompute_v3 \
  --windows 5 10 20 40 80 \
  --visit-len 20 --n-visits 10 --max-seq-len 200 \
  --batch-size 32 --num-negatives 2048 \
  --burn-in-steps 1000 --gap 400 \
  --device cuda:0

echo "done $(date)"
ls -la results/freshness_sidecar/kuairand_recent_window_recompute_v3/plots/
