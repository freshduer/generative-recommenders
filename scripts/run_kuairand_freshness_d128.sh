#!/bin/bash
# Full KuaiRand freshness pipeline at dim=128 (HSTU 5-layer).
set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

DEVICE="${1:-cuda:0}"
BASE=(
  --n-blocks 5
  --dim 128
  --n-probe 40
  --n-train-users 400
  --max-seq-len 128
  --visit-len 40
  --max-items 40000
  --batch-size 64
  --warmup-steps 300
  --emb-lr 0.003
  --sidecar-epochs 40
  --mlp-hidden 512
  --device "$DEVICE"
)

# v2: compact f(Δe) + bottleneck MLP training
mkdir -p logs \
  results/freshness_sidecar/kuairand_user_visit_d128 \
  results/freshness_sidecar/kuairand_visit_gate_d128 \
  results/freshness_sidecar/kuairand_gate_horizon_cum_d128

echo "===== [1/3] visit MLP motivation dim=128 (compact+bottleneck) ===== $(date)"
python -u scripts/run_kuairand_user_visit_motivation.py \
  --output-dir results/freshness_sidecar/kuairand_user_visit_d128 \
  --min-visits 6 \
  --steps-between-visits 200,400 \
  "${BASE[@]}"

echo "===== [2/3] visit three-tier gate dim=128 ===== $(date)"
python -u scripts/run_kuairand_visit_gate.py \
  --output-dir results/freshness_sidecar/kuairand_visit_gate_d128 \
  --min-visits 6 \
  --gap 400 \
  "${BASE[@]}"

echo "===== [3/3] cum gate horizon dim=128 ===== $(date)"
python -u scripts/run_kuairand_gate_horizon.py \
  --output-dir results/freshness_sidecar/kuairand_gate_horizon_cum_d128 \
  --min-visits 8 \
  --gap 400 \
  "${BASE[@]}"

# redraw timing plot with stale if needed (script already includes always_stale)
echo "===== ALL DONE dim=128 ===== $(date)"
ls -la results/freshness_sidecar/kuairand_user_visit_d128/plots/ || true
ls -la results/freshness_sidecar/kuairand_visit_gate_d128/plots/ || true
ls -la results/freshness_sidecar/kuairand_gate_horizon_cum_d128/plots/ || true
