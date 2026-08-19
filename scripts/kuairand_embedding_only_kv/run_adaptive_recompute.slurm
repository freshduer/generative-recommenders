#!/bin/bash
#SBATCH --job-name=kr27k-adaptive-recompute
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/adaptive_recompute_%x_%j.out
#SBATCH --error=logs/adaptive_recompute_%x_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

python scripts/kuairand_embedding_only_kv/analyze_adaptive_recompute.py \
  --from-cache results/kuairand27k_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt \
  --sidecar-checkpoint results/kuairand27k_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/attention_sidecar_v2.pt \
  --serving-summary results/kuairand27k_embedding_only_kv/serving_cost_sidecar_v2/summary.json \
  --output-dir results/kuairand27k_embedding_only_kv/adaptive_recompute \
  --device cuda:0
