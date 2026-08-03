#!/bin/bash
#SBATCH --job-name=attn-kr-b5
#SBATCH --partition=debug
#SBATCH --account=comp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/attn_kuairand_b5_%j.out
#SBATCH --error=logs/attn_kuairand_b5_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/kuairand_b5

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

python scripts/measure_kuairand_attention_qk.py \
  --output-dir results/attention_qk_heatmap/kuairand_b5 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --max-seq-len 128 \
  --max-steps 1500 \
  --batch-size 64 \
  --num-negatives 128 \
  --n-probe 64 \
  --heatmap-size 64 \
  --num-sample-heatmaps 2 \
  --min-sample-len 40 \
  --max-sample-len 80 \
  --sparsity-stride 8 \
  --max-sparsity-rows 8000 \
  --layers 0 1 2 3 4 \
  --device cuda:0

echo "done $(date)"
ls results/attention_qk_heatmap/kuairand_b5/plots/ | head -40
