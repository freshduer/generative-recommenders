#!/bin/bash
#SBATCH --job-name=kr-emb-calib
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=gpu27
#SBATCH --output=logs/kuairand_embedding_calibrate_%j.out
#SBATCH --error=logs/kuairand_embedding_calibrate_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/kuairand_embedding_only_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SEED="${SEED:-20260815}"
ANCHOR_DIR="${ANCHOR_DIR:-results/kuairand_stale_kv/anchor_l1024_seed20260814}"
RUN_ROOT="${RUN_ROOT:-results/kuairand_embedding_only_kv/l1024_april_hstu_seed${SEED}}"

python scripts/kuairand_embedding_only_kv/run_experiment.py \
  --stage calibrate \
  --manifest "${ANCHOR_DIR}/temporal_manifest.json" \
  --checkpoint "${ANCHOR_DIR}/checkpoint_best.pt" \
  --output-dir "${RUN_ROOT}/calibration" \
  --seed "${SEED}" \
  --prefill-len 128 \
  --cohort-size 10 \
  --calibration-observations 32 \
  --test-observations 64 \
  --n-probe 128 \
  --candidate-count 1000 \
  --update-every 256 \
  --train-batch-size 8 \
  --emb-lr 1e-4 \
  --weight-decay 0 \
  --dense-lr 0 \
  --sidecar-epochs 50 \
  --device cuda:0
