#!/bin/bash
#SBATCH --job-name=attn-b5-ep20
#SBATCH --partition=debug
#SBATCH --account=comp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/attn_b5_ep20_%j.out
#SBATCH --error=logs/attn_b5_ep20_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/b5_ep20

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

CKPT=ckpts/ml-1m-l200/HSTU-b5-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-07-21_ep20
GIN=configs/ml-1m/hstu-b5-sampled-softmax-n128.gin

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
echo "checkpoint=${CKPT}"
nvidia-smi -L || true

python scripts/measure_attention_qk_sparsity.py \
  --gin "${GIN}" \
  --checkpoint "${CKPT}" \
  --output-dir results/attention_qk_heatmap/b5_ep20 \
  --max-batches 10 \
  --batch-size 16 \
  --heatmap-size 64 \
  --num-sample-heatmaps 2 \
  --min-sample-len 40 \
  --max-sample-len 80 \
  --sparsity-stride 8 \
  --max-sparsity-rows 8000 \
  --layers 0 1 2 3 4 \
  --device cuda:0

echo "done $(date)"
