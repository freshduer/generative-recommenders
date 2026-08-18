#!/bin/bash
#SBATCH --job-name=kr-kv-calib
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=gpu27
#SBATCH --output=logs/kuairand_stale_kv_calibrate_%j.out
#SBATCH --error=logs/kuairand_stale_kv_calibrate_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/kuairand_stale_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SEED="${SEED:-20260814}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
ANCHOR_DIR="${ANCHOR_DIR:-results/kuairand_stale_kv/anchor_l${MAX_SEQ_LEN}_seed${SEED}}"
if [[ ! -f "${ANCHOR_DIR}/checkpoint_best.pt" || ! -f "${ANCHOR_DIR}/temporal_manifest.json" ]]; then
  echo "missing L=${MAX_SEQ_LEN} anchor checkpoint/manifest in ${ANCHOR_DIR}" >&2
  exit 1
fi
RUN_ROOT="${RUN_ROOT:-results/kuairand_stale_kv/l${MAX_SEQ_LEN}_dual_seed${SEED}}"
PREFILL_LEN="${PREFILL_LEN:-40}"
CALIBRATION_OBSERVATIONS="${CALIBRATION_OBSERVATIONS:-4}"
TEST_OBSERVATIONS="${TEST_OBSERVATIONS:-48}"
N_PROBE="${N_PROBE:-24}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
NUM_NEGATIVES_TRAIN="${NUM_NEGATIVES_TRAIN:-512}"

python scripts/kuairand_stale_kv/run_experiment.py \
  --stage calibrate \
  --manifest "${ANCHOR_DIR}/temporal_manifest.json" \
  --checkpoint "${ANCHOR_DIR}/checkpoint_best.pt" \
  --output-dir "${RUN_ROOT}/calibration" \
  --seed "${SEED}" \
  --prefill-len "${PREFILL_LEN}" \
  --cohort-size 20 \
  --calibration-observations "${CALIBRATION_OBSERVATIONS}" \
  --test-observations "${TEST_OBSERVATIONS}" \
  --n-probe "${N_PROBE}" \
  --train-batch-size "${TRAIN_BATCH_SIZE}" \
  --num-negatives-train "${NUM_NEGATIVES_TRAIN}" \
  --update-every 256 \
  --emb-lr 1e-4 \
  --dense-lr 1e-5 \
  --sidecar-epochs 30 \
  --device cuda:0
