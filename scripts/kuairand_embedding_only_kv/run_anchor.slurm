#!/bin/bash
#SBATCH --job-name=kr-emb-anchor
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=gpu27
#SBATCH --output=logs/kuairand_embedding_anchor_%j.out
#SBATCH --error=logs/kuairand_embedding_anchor_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/kuairand_embedding_only_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SEED="${SEED:-20260815}"
OUTPUT_DIR="${OUTPUT_DIR:-results/kuairand_embedding_only_kv/anchor_l1024_seed${SEED}}"

python scripts/kuairand_embedding_only_kv/train_anchor.py \
  --output-dir "${OUTPUT_DIR}" \
  --max-seq-len 1024 \
  --max-items 2000000 \
  --min-anchor-item-freq 1 \
  --seed "${SEED}" \
  --batch-size 8 \
  --prefixes-per-user 48 \
  --num-negatives 1024 \
  --num-epochs 30 \
  --device cuda:0
