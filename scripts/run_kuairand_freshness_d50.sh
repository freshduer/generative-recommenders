#!/bin/bash
# KuaiRand freshness at dim=50 with CLASSIC sidecar recipe
# (full f(Δe) + MLPSidecar + accum pool — same as d=32 strong).
set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

DEVICE="${1:-cuda:0}"
BASE=(
  --n-blocks 5
  --dim 50
  --n-probe 40
  --n-train-users 200
  --max-seq-len 128
  --visit-len 40
  --max-items 40000
  --batch-size 64
  --warmup-steps 300
  --emb-lr 0.003
  --sidecar-epochs 20
  --mlp-hidden 256
  --device "$DEVICE"
)

mkdir -p logs \
  results/freshness_sidecar/kuairand_user_visit_d50 \
  results/freshness_sidecar/kuairand_visit_gate_d50 \
  results/freshness_sidecar/kuairand_gate_horizon_cum_d50

echo "===== [1/3] visit MLP dim=50 classic ===== $(date)"
python -u scripts/run_kuairand_user_visit_motivation.py \
  --output-dir results/freshness_sidecar/kuairand_user_visit_d50 \
  --min-visits 6 \
  --steps-between-visits 200,400 \
  "${BASE[@]}"

echo "===== [2/3] visit gate dim=50 ===== $(date)"
python -u scripts/run_kuairand_visit_gate.py \
  --output-dir results/freshness_sidecar/kuairand_visit_gate_d50 \
  --min-visits 6 \
  --gap 400 \
  "${BASE[@]}"

echo "===== [3/3] cum gate horizon dim=50 ===== $(date)"
python -u scripts/run_kuairand_gate_horizon.py \
  --output-dir results/freshness_sidecar/kuairand_gate_horizon_cum_d50 \
  --min-visits 8 \
  --gap 400 \
  "${BASE[@]}"

echo "===== ALL DONE dim=50 classic ===== $(date)"
ls -la results/freshness_sidecar/kuairand_user_visit_d50/plots/
ls -la results/freshness_sidecar/kuairand_visit_gate_d50/plots/
ls -la results/freshness_sidecar/kuairand_gate_horizon_cum_d50/plots/
