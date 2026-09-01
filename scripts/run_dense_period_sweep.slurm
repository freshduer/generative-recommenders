#!/bin/bash
#SBATCH --job-name=dense-period
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/dense_period_%x_%j.out
#SBATCH --error=logs/dense_period_%x_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
GPU_ID="${CUDA_VISIBLE_DEVICES%%,*}"
GPU_ID="${GPU_ID:-0}"
echo "host=$(hostname) date=$(date) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} assigned_gpu=${GPU_ID}"
nvidia-smi -i "${GPU_ID}" --query-gpu=index,name,memory.used,memory.total --format=csv || true
USED_MIB=$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | awk '{print int($1)}')
if [[ "${USED_MIB}" -gt 512 ]]; then
  echo "assigned GPU ${GPU_ID} already using ${USED_MIB} MiB; refusing to share" >&2
  nvidia-smi -i "${GPU_ID}" >&2
  exit 99
fi

: "${DATASET:?DATASET is required}"
ROOT="results/dense_timescale_ablation/dense_period_sweep/${DATASET}"
mkdir -p "${ROOT}" logs

case "${DATASET}" in
  kuairec|recflow)
    WINDOW_MINUTES=5
    MAX_WINDOWS=864
    # dense every K micro-windows: 5m,15m,30m,1h,2h,4h,6h,12h,24h
    DENSE_KS=(1 3 6 12 24 48 72 144 288)
    ;;
  ml-20m|ml-1m|amazon-books)
    WINDOW_MINUTES=1440
    MAX_WINDOWS=180
    # dense every K days: 1d,3d,6d,12d,24d,60d
    DENSE_KS=(1 3 6 12 24 60)
    ;;
  *)
    echo "unknown DATASET=${DATASET}" >&2
    exit 2
    ;;
esac

ARTIFACT="results/dense_timescale_ablation/multidataset/${DATASET}/anchor/temporal_stream.pt"
CKPT="results/dense_timescale_ablation/multidataset/${DATASET}/anchor/checkpoint_best.pt"
test -f "${ARTIFACT}"
test -f "${CKPT}"

run_one() {
  local RUN_NAME="$1"
  local POLICY="$2"
  local DENSE_WINDOWS="$3"
  local OUT="${ROOT}/${RUN_NAME}"
  mkdir -p "${OUT}"
  if [[ -f "${OUT}/${POLICY}/summary.json" ]]; then
    echo "=== skip ${DATASET} ${RUN_NAME} (already done) ==="
    return 0
  fi
  echo "=== ${DATASET} ${RUN_NAME} policy=${POLICY} dense_windows=${DENSE_WINDOWS} ==="
  python scripts/run_generic_temporal_update_ablation.py \
    --artifact "${ARTIFACT}" \
    --checkpoint "${CKPT}" \
    --output-dir "${OUT}" \
    --policy "${POLICY}" \
    --window-minutes "${WINDOW_MINUTES}" \
    --dense-update-windows "${DENSE_WINDOWS}" \
    --max-windows "${MAX_WINDOWS}" \
    --train-examples-per-window 256 \
    --eval-examples-per-window 128 \
    --batch-size 64 \
    --num-negatives-train 1024 \
    --num-negatives-eval 999 \
    --device cuda:0
}

run_one freeze_all freeze_all 12
run_one emb_never emb_micro 12
for K in "${DENSE_KS[@]}"; do
  printf -v RUN "dense_K%03d" "${K}"
  run_one "${RUN}" emb_micro_dense_macro "${K}"
done
run_one joint joint_micro 1

python scripts/summarize_dense_period_sweep.py --output-dir "${ROOT}"
echo "DONE dense period sweep for ${DATASET}"
