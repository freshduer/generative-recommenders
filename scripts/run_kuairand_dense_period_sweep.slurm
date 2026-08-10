#!/bin/bash
#SBATCH --job-name=dense-kuairand
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/dense_period_kuairand_%j.out
#SBATCH --error=logs/dense_period_kuairand_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
mkdir -p logs

ROOT="results/dense_timescale_ablation/dense_period_sweep/kuairand"
MANIFEST="results/freshness_sidecar/kuairand_temporal_anchor/temporal_manifest.json"
CKPT="results/freshness_sidecar/kuairand_temporal_anchor/checkpoint_best.pt"
MAX_HOURS="${MAX_HOURS:-72}"
mkdir -p "${ROOT}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} host=$(hostname)"

run_one() {
  local RUN_NAME="$1"
  local POLICY="$2"
  local DENSE_MINUTES="$3"
  local OUT="${ROOT}/${RUN_NAME}"
  # Skip completed arms so reruns can resume.
  if [[ -f "${OUT}/${POLICY}/summary.json" ]]; then
    echo "=== skip ${RUN_NAME} (already done) ==="
    return 0
  fi
  rm -rf "${OUT}"
  mkdir -p "${OUT}"
  echo "=== kuairand ${RUN_NAME} policy=${POLICY} dense_minutes=${DENSE_MINUTES} ==="
  python scripts/run_kuairand_hourly_dense_online_ablation.py \
    --manifest "${MANIFEST}" \
    --checkpoint "${CKPT}" \
    --output-dir "${OUT}" \
    --policy "${POLICY}" \
    --window-minutes 5 \
    --dense-update-minutes "${DENSE_MINUTES}" \
    --max-hours "${MAX_HOURS}" \
    --train-examples-per-window 256 \
    --eval-examples-per-window 128 \
    --batch-size 32 \
    --num-negatives-train 1024 \
    --num-negatives-eval 999 \
    --device cuda:0
}

# Baselines + dense period sweep (serial on one large GPU):
# 5m,15m,30m,1h,2h,4h,6h,12h,24h
run_one freeze_all freeze_all 60
run_one emb_never emb_5m 60
run_one dense_M005 emb_5m_dense_1h 5
run_one dense_M015 emb_5m_dense_1h 15
run_one dense_M030 emb_5m_dense_1h 30
run_one dense_M060 emb_5m_dense_1h 60
run_one dense_M120 emb_5m_dense_1h 120
run_one dense_M240 emb_5m_dense_1h 240
run_one dense_M360 emb_5m_dense_1h 360
run_one dense_M720 emb_5m_dense_1h 720
run_one dense_M1440 emb_5m_dense_1h 1440
run_one joint joint_5m 5

python scripts/summarize_dense_period_sweep.py --output-dir "${ROOT}"
echo "DONE dense period sweep for kuairand"
