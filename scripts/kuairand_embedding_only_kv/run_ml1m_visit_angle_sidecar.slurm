#!/bin/bash
#SBATCH --job-name=ml-visit-side
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ml1m_visit_angle_sidecar_%j.out
#SBATCH --error=logs/ml1m_visit_angle_sidecar_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/ml1m_embedding_only_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

N_TRAIN="${N_TRAIN:-300}"
N_EVAL="${N_EVAL:-50}"
MAX_VISITS="${MAX_VISITS:-80}"
PREFILL="${PREFILL:-64}"
EMB_LR="${EMB_LR:-1e-4}"
CHECKPOINT="${CHECKPOINT:-results/ml1m_embedding_only_kv/anchor_prefix64/checkpoint_best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-results/ml1m_embedding_only_kv/visit_angle_sidecar_u${N_TRAIN}_e${N_EVAL}_v${MAX_VISITS}_prefix${PREFILL}_iso}"

python scripts/kuairand_embedding_only_kv/run_ml1m_visit_angle_sidecar.py \
  --n-train-users "${N_TRAIN}" \
  --n-eval-users "${N_EVAL}" \
  --max-visits "${MAX_VISITS}" \
  --prefill-len "${PREFILL}" \
  --train-visit-end 64 \
  --max-seq-len 200 \
  --emb-lr "${EMB_LR}" \
  --checkpoint "${CHECKPOINT}" \
  --output-dir "${OUTPUT_DIR}" \
  --device cuda:0
