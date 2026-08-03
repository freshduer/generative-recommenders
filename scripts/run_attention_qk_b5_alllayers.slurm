#!/bin/bash
#SBATCH --job-name=attn-qk-b5-all
#SBATCH --partition=debug
#SBATCH --account=comp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/attn_qk_b5_all_%j.out
#SBATCH --error=logs/attn_qk_b5_all_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/b5

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

python scripts/measure_attention_qk_sparsity.py \
  --gin configs/ml-1m/hstu-b5-sampled-softmax-n128.gin \
  --checkpoint ckpts/ml-1m-l200/HSTU-b5-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-07-21_ep100 \
  --output-dir results/attention_qk_heatmap/b5 \
  --max-batches 15 \
  --batch-size 32 \
  --heatmap-size 64 \
  --num-sample-heatmaps 2 \
  --min-sample-len 40 \
  --device cuda:0

echo "done $(date)"
