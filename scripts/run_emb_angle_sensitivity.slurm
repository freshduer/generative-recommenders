#!/bin/bash
#SBATCH --job-name=emb-ang-sens
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/emb_angle_sensitivity_%j.out
#SBATCH --error=logs/emb_angle_sensitivity_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/emb_angle_sensitivity/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

# Reuses emb_snapshots/E000..E006 if already present; otherwise trains emb-only.
python scripts/analyze_emb_delta_angle_sensitivity.py \
  --gin configs/ml-1m/hstu-b5-sampled-softmax-n128.gin \
  --anchor-checkpoint ckpts/ml-1m-l200/HSTU-b5-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-07-21_ep100 \
  --output-dir results/freshness_sidecar/emb_angle_sensitivity \
  --device cuda:0 \
  --emb-epochs 6 \
  --save-every 2 \
  --emb-lr 3e-4 \
  --batch-size 128 \
  --max-batches 40 \
  --seed 20260810

echo "done $(date)"
ls -la results/freshness_sidecar/emb_angle_sensitivity/
ls -la results/freshness_sidecar/emb_angle_sensitivity/plots/ || true
