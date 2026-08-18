#!/bin/bash
#SBATCH --job-name=kr-emb-smoke
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/kuairand_embedding_smoke_%j.out
#SBATCH --error=logs/kuairand_embedding_smoke_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/kuairand_embedding_only_kv/smoke_old_anchor
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ANCHOR=results/kuairand_stale_kv/anchor_l1024_seed20260814
python scripts/kuairand_embedding_only_kv/run_experiment.py \
  --stage calibrate \
  --manifest "${ANCHOR}/temporal_manifest.json" \
  --checkpoint "${ANCHOR}/checkpoint_best.pt" \
  --output-dir results/kuairand_embedding_only_kv/smoke_old_anchor \
  --seed 20260815 \
  --prefill-len 40 \
  --cohort-size 5 \
  --calibration-observations 4 \
  --test-observations 4 \
  --n-probe 8 \
  --candidate-count 64 \
  --update-every 256 \
  --train-batch-size 8 \
  --emb-lr 1e-4 \
  --dense-lr 0 \
  --sidecar-epochs 2 \
  --device cuda:0
