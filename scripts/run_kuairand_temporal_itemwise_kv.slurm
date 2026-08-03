#!/bin/bash
#SBATCH --job-name=kr-temporal-kv
#SBATCH --partition=debug
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kuairand_temporal_itemwise_kv_%j.out
#SBATCH --error=logs/kuairand_temporal_itemwise_kv_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_temporal_itemwise_kv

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

ANCHOR=results/freshness_sidecar/kuairand_temporal_anchor
test -f "${ANCHOR}/temporal_manifest.json"
test -f "${ANCHOR}/checkpoint_best.pt"

python scripts/run_kuairand_temporal_itemwise_kv.py \
  --manifest "${ANCHOR}/temporal_manifest.json" \
  --checkpoint "${ANCHOR}/checkpoint_best.pt" \
  --output-dir results/freshness_sidecar/kuairand_temporal_itemwise_kv \
  --prefill-len 40 \
  --max-appends 160 \
  --n-probe 40 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --online-batch-size 16 \
  --online-lr 1e-4 \
  --weight-decay 1e-4 \
  --num-negatives-train 4096 \
  --num-negatives-eval 999 \
  --softmax-temperature 0.05 \
  --periodic-rebuild-every 40 \
  --sanity-appends 5 \
  --diagnostic-every 20 \
  --device cuda:0

echo "done $(date)"
