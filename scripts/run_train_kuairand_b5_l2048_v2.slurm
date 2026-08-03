#!/bin/bash
#SBATCH --job-name=kr-b5-l2048v2
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kuairand_b5_l2048_v2_%j.out
#SBATCH --error=logs/kuairand_b5_l2048_v2_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/kuairand_b5_l2048_v2/plots
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true
nvidia-smi || true

OUT=results/attention_qk_heatmap/kuairand_b5_l2048_v2
echo "L2048 v2: closer to L=200 HPs (larger batch/lr/prefixes/negs, looser early-stop)"

# v1 was: bs=2 lr=3e-4 prefixes=24 negs=2048 early_stop=8
# v2:     bs=4 lr=5e-4 prefixes=32 negs=4096 early_stop=12 (match L200 spirit)
python scripts/train_kuairand_hstu_b5_full.py \
  --output-dir "${OUT}" \
  --max-users 1000 \
  --max-seq-len 2048 \
  --max-items 80000 \
  --min-item-freq 5 \
  --prefixes-per-user 32 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 4 \
  --lr 5e-4 \
  --weight-decay 1e-4 \
  --num-negatives 4096 \
  --softmax-temperature 0.05 \
  --num-epochs 80 \
  --eval-every 5 \
  --save-every 5 \
  --early-stop-patience 12 \
  --lr-decay-every 30 \
  --lr-decay-factor 0.5 \
  --eval-sampled-negatives 999 \
  --eval-batch-size 1 \
  --n-probe 64 \
  --heatmap-size 64 \
  --num-sample-heatmaps 2 \
  --min-sample-len 64 \
  --max-sample-len 128 \
  --sparsity-stride 16 \
  --max-sparsity-rows 4000 \
  --layers 0 1 2 3 4 \
  --device cuda:0

echo "done $(date)"
ls -la "${OUT}/"
cat "${OUT}/best_summary.json" 2>/dev/null || true
