#!/bin/bash
#SBATCH --job-name=fresh-sidecar
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/freshness_sidecar_%j.out
#SBATCH --error=logs/freshness_sidecar_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/b5_embonly

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

python scripts/run_freshness_sidecar_pipeline.py \
  --stage all \
  --gin configs/ml-1m/hstu-b5-sampled-softmax-n128.gin \
  --anchor-checkpoint ckpts/ml-1m-l200/HSTU-b5-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-07-21_ep100 \
  --output-dir results/freshness_sidecar/b5_embonly \
  --device cuda:0 \
  --emb-epochs 12 \
  --save-every 2 \
  --lr 3e-4 \
  --batch-size 128 \
  --max-batches 20 \
  --sidecar-epochs 8 \
  --num-negatives-eval 200

echo "done $(date)"
