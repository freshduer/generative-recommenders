#!/bin/bash
#SBATCH --job-name=kr-hourly-dense
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/kuairand_hourly_dense_%A_%a.out
#SBATCH --error=logs/kuairand_hourly_dense_%A_%a.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

POLICIES=(freeze_all emb_5m emb_5m_dense_1h joint_5m)
POLICY="${POLICIES[$SLURM_ARRAY_TASK_ID]}"
MAX_HOURS="${MAX_HOURS:-72}"
OUTPUT_DIR="${OUTPUT_DIR:-results/dense_timescale_ablation/kuairand_hourly_v1}"

echo "host=$(hostname) policy=${POLICY} max_hours=${MAX_HOURS} date=$(date)"
nvidia-smi -L || true

python scripts/run_kuairand_hourly_dense_online_ablation.py \
  --policy "${POLICY}" \
  --max-hours "${MAX_HOURS}" \
  --output-dir "${OUTPUT_DIR}" \
  --window-minutes 5 \
  --dense-update-minutes 60 \
  --train-examples-per-window 256 \
  --eval-examples-per-window 128 \
  --batch-size 64 \
  --emb-lr 1e-4 \
  --dense-lr 1e-5 \
  --num-negatives-train 2048 \
  --num-negatives-eval 999 \
  --device cuda:0

echo "done policy=${POLICY} $(date)"
