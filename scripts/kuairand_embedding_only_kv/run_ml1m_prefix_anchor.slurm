#!/bin/bash
#SBATCH --job-name=ml-prefix-anchor
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ml1m_prefix_anchor_%j.out
#SBATCH --error=logs/ml1m_prefix_anchor_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/ml1m_embedding_only_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PREFILL="${PREFILL:-64}"
OUTPUT_DIR="${OUTPUT_DIR:-results/ml1m_embedding_only_kv/anchor_prefix${PREFILL}}"

python scripts/kuairand_embedding_only_kv/train_ml1m_prefix_anchor.py \
  --prefill-len "${PREFILL}" \
  --max-seq-len 200 \
  --output-dir "${OUTPUT_DIR}" \
  --device cuda:0
