#!/bin/bash
#SBATCH --job-name=ml-visit-u8
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ml1m_visit_angle_%j.out
#SBATCH --error=logs/ml1m_visit_angle_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/ml1m_embedding_only_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

N_USERS="${N_USERS:-8}"
MAX_VISITS="${MAX_VISITS:-80}"
PREFILL="${PREFILL:-64}"
EMB_LR="${EMB_LR:-1e-4}"
CHECKPOINT="${CHECKPOINT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-results/ml1m_embedding_only_kv/visit_angle_u${N_USERS}_v${MAX_VISITS}_iso}"

EXTRA=()
if [[ -n "${CHECKPOINT}" ]]; then
  EXTRA+=(--checkpoint "${CHECKPOINT}")
fi

python scripts/kuairand_embedding_only_kv/run_ml1m_visit_angle.py \
  --n-users "${N_USERS}" \
  --max-visits "${MAX_VISITS}" \
  --prefill-len "${PREFILL}" \
  --max-seq-len 200 \
  --emb-lr "${EMB_LR}" \
  --output-dir "${OUTPUT_DIR}" \
  --device cuda:0 \
  "${EXTRA[@]}"
