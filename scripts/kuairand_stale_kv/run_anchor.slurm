#!/bin/bash
#SBATCH --job-name=kr-kv-anchor
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=gpu27
#SBATCH --output=logs/kuairand_stale_kv_anchor_%j.out
#SBATCH --error=logs/kuairand_stale_kv_anchor_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/kuairand_stale_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
SEED="${SEED:-20260814}"
OUTPUT_DIR="${OUTPUT_DIR:-results/kuairand_stale_kv/anchor_l${MAX_SEQ_LEN}_seed${SEED}}"
BATCH_SIZE="${BATCH_SIZE:-8}"
PREFIXES_PER_USER="${PREFIXES_PER_USER:-48}"
NUM_NEGATIVES="${NUM_NEGATIVES:-1024}"

python scripts/kuairand_stale_kv/train_anchor.py \
  --output-dir "${OUTPUT_DIR}" \
  --max-seq-len "${MAX_SEQ_LEN}" \
  --seed "${SEED}" \
  --batch-size "${BATCH_SIZE}" \
  --prefixes-per-user "${PREFIXES_PER_USER}" \
  --num-negatives "${NUM_NEGATIVES}" \
  --num-epochs 30 \
  --device cuda:0
