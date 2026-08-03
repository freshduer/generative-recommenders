#!/bin/bash
#SBATCH --job-name=kr-temporal-anchor
#SBATCH --partition=debug
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kuairand_temporal_anchor_%j.out
#SBATCH --error=logs/kuairand_temporal_anchor_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_temporal_anchor

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "host=$(hostname) date=$(date) cuda=$CUDA_VISIBLE_DEVICES"
free -h | head -2
nvidia-smi -L || true

# RTX4090 24GB: keep 4096 sampled negatives, shrink batch vs A100 config.
python scripts/train_kuairand_temporal_hstu.py \
  --output-dir results/freshness_sidecar/kuairand_temporal_anchor \
  --max-users 1000 \
  --max-items 80000 \
  --min-item-freq 5 \
  --max-seq-len 200 \
  --prefixes-per-user 48 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 16 \
  --lr 5e-4 \
  --weight-decay 1e-4 \
  --num-negatives 4096 \
  --softmax-temperature 0.05 \
  --num-epochs 80 \
  --eval-every 5 \
  --save-every 10 \
  --early-stop-patience 4 \
  --lr-decay-every 20 \
  --lr-decay-factor 0.5 \
  --eval-sampled-negatives 999 \
  --device cuda:0

echo "done $(date)"
