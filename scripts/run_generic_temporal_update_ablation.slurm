#!/bin/bash
#SBATCH --job-name=temporal-policy
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/temporal_policy_%A_%a.out
#SBATCH --error=logs/temporal_policy_%A_%a.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

: "${DATASET:?DATASET is required}"
ROOT="results/dense_timescale_ablation/multidataset/${DATASET}"
POLICIES=(freeze_all emb_micro emb_micro_dense_macro joint_micro)
POLICY="${POLICIES[$SLURM_ARRAY_TASK_ID]}"

case "${DATASET}" in
  ml-1m)
    WINDOW_MINUTES=1440
    MAX_WINDOWS=180
    ;;
  ml-20m|amazon-books)
    WINDOW_MINUTES=1440
    MAX_WINDOWS=180
    ;;
  kuairec)
    WINDOW_MINUTES=5
    MAX_WINDOWS=864
    ;;
  *)
    echo "unknown DATASET=${DATASET}" >&2
    exit 2
    ;;
esac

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
  --device cuda:0
