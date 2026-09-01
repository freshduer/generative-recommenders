#!/bin/bash
#SBATCH --job-name=temporal-all
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/temporal_all_%j.out
#SBATCH --error=logs/temporal_all_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

: "${DATASET:?DATASET is required}"
ROOT="results/dense_timescale_ablation/multidataset/${DATASET}"

case "${DATASET}" in
  # Sparse long-horizon catalogs use day micro-windows (12:1 dense ratio).
  ml-1m|ml-20m|amazon-books)
    WINDOW_MINUTES=1440
    MAX_WINDOWS=180
    ;;
  # Dense short-video traffic keeps 5-minute micro-windows.
  kuairec|recflow)
    WINDOW_MINUTES=5
    MAX_WINDOWS=864
    ;;
  *)
    echo "unknown DATASET=${DATASET}" >&2
    exit 2
    ;;
esac

# Keep Slurm's CUDA_VISIBLE_DEVICES remapping. Selecting "0"/"1" here means the
# N-th allocated GPU, not a physical host index.
IFS=',' read -r -a ALLOC_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
NUM_GPUS="${#ALLOC_GPUS[@]}"
echo "DATASET=${DATASET} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} NUM_GPUS=${NUM_GPUS}"

run_policy() {
  local POLICY="$1"
  local DEVICE="$2"
  python scripts/run_generic_temporal_update_ablation.py \
    --artifact "${ROOT}/anchor/temporal_stream.pt" \
    --checkpoint "${ROOT}/anchor/checkpoint_best.pt" \
    --output-dir "${ROOT}/online" \
    --policy "${POLICY}" \
    --window-minutes "${WINDOW_MINUTES}" \
    --dense-update-windows 12 \
    --max-windows "${MAX_WINDOWS}" \
    --train-examples-per-window 256 \
    --eval-examples-per-window 128 \
    --batch-size 64 \
    --num-negatives-train 1024 \
    --num-negatives-eval 999 \
    --device "${DEVICE}"
}

run_pair() {
  local P0="$1"
  local P1="$2"
  if [[ "${NUM_GPUS}" -ge 2 ]]; then
    run_policy "${P0}" cuda:0 &
    local PID0=$!
    run_policy "${P1}" cuda:1 &
    local PID1=$!
    wait "${PID0}"
    wait "${PID1}"
  else
    run_policy "${P0}" cuda:0
    run_policy "${P1}" cuda:0
  fi
}

# ml-20m previously OOM/Kill'd under dual-process load; run serial for safety.
if [[ "${DATASET}" == "ml-20m" || "${SERIAL:-0}" == "1" ]]; then
  for POLICY in freeze_all emb_micro emb_micro_dense_macro joint_micro; do
    run_policy "${POLICY}" cuda:0
  done
else
  run_pair freeze_all joint_micro
  run_pair emb_micro emb_micro_dense_macro
fi

python scripts/summarize_generic_temporal_ablation.py \
  --output-dir "${ROOT}/online"
