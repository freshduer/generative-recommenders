#!/bin/bash
#SBATCH --job-name=kr-visit-angle
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/kuairand_visit_angle_%j.out
#SBATCH --error=logs/kuairand_visit_angle_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/kuairand_embedding_only_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

N_USERS="${N_USERS:-1}"
MAX_VISITS="${MAX_VISITS:-200}"
OUTPUT_DIR="${OUTPUT_DIR:-results/kuairand_embedding_only_kv/visit_angle_u${N_USERS}_v${MAX_VISITS}}"

python scripts/kuairand_embedding_only_kv/run_visit_angle.py \
  --n-users "${N_USERS}" \
  --max-visits "${MAX_VISITS}" \
  --prefill-len 128 \
  --output-dir "${OUTPUT_DIR}" \
  --device cuda:0
