#!/bin/bash
#SBATCH --job-name=kr-visit-side
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kuairand_visit_angle_sidecar_%j.out
#SBATCH --error=logs/kuairand_visit_angle_sidecar_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/kuairand_embedding_only_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

N_TRAIN="${N_TRAIN:-300}"
N_EVAL="${N_EVAL:-50}"
MAX_VISITS="${MAX_VISITS:-200}"
OUTPUT_DIR="${OUTPUT_DIR:-results/kuairand_embedding_only_kv/visit_angle_sidecar_u${N_TRAIN}_e${N_EVAL}_v${MAX_VISITS}}"

python scripts/kuairand_embedding_only_kv/run_visit_angle_sidecar.py \
  --n-train-users "${N_TRAIN}" \
  --n-eval-users "${N_EVAL}" \
  --max-visits "${MAX_VISITS}" \
  --prefill-len 128 \
  --train-visit-end 160 \
  --output-dir "${OUTPUT_DIR}" \
  --device cuda:0
