#!/bin/bash
#SBATCH --job-name=kr27k-sidecar-cost
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/serving_sidecar_v2_%x_%j.out
#SBATCH --error=logs/serving_sidecar_v2_%x_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

python scripts/kuairand_embedding_only_kv/benchmark_sidecar_v2_serving.py \
  --dataset kuairand27k \
  --from-cache results/kuairand27k_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt \
  --sidecar-checkpoint results/kuairand27k_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/attention_sidecar_v2.pt \
  --quality-jsonl results/kuairand27k_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/per_visit.jsonl \
  --output-dir results/kuairand27k_embedding_only_kv/serving_cost_sidecar_v2 \
  --benchmark-users 5 \
  --visit-points 1,50,100,160,200 \
  --repeats 30 \
  --warmup 5 \
  --append-utilization-penalty 4.0 \
  --device cuda:0
