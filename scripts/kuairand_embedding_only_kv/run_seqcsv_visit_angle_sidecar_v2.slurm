#!/bin/bash
#SBATCH --job-name=seq-side-v2
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/seqcsv_visit_angle_sidecar_v2_%x_%j.out
#SBATCH --error=logs/seqcsv_visit_angle_sidecar_v2_%x_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs

DATASET="${DATASET:?set DATASET=kuairand27k|recflow|taobao|tenrec}"
N_TRAIN="${N_TRAIN:-300}"
N_EVAL="${N_EVAL:-50}"
MAX_VISITS="${MAX_VISITS:-200}"
PREFILL="${PREFILL:-128}"
EMB_LR="${EMB_LR:-1e-4}"
OUTPUT_DIR="${OUTPUT_DIR:-results/${DATASET}_embedding_only_kv/visit_angle_sidecar_v2_u${N_TRAIN}_e${N_EVAL}_v${MAX_VISITS}_shared}"

mkdir -p "$(dirname "${OUTPUT_DIR}")" "${OUTPUT_DIR}"
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "dataset=${DATASET} output=${OUTPUT_DIR} train=${N_TRAIN} eval=${N_EVAL} visits=${MAX_VISITS} prefill=${PREFILL}"

CACHE_PATH="${CACHE_PATH:-${OUTPUT_DIR}/walk_cache.pt}"
FROM_CACHE="${FROM_CACHE:-}"
WALK_ONLY="${WALK_ONLY:-}"

python scripts/kuairand_embedding_only_kv/run_seqcsv_visit_angle_sidecar_v2.py \
  --dataset "${DATASET}" \
  --n-train-users "${N_TRAIN}" \
  --n-eval-users "${N_EVAL}" \
  --max-visits "${MAX_VISITS}" \
  --prefill-len "${PREFILL}" \
  --train-visit-end 160 \
  --emb-lr "${EMB_LR}" \
  --num-negatives 512 \
  --output-dir "${OUTPUT_DIR}" \
  --cache-path "${CACHE_PATH}" \
  ${FROM_CACHE:+--from-cache "${FROM_CACHE}"} \
  ${WALK_ONLY:+--walk-only} \
  --device cuda:0
