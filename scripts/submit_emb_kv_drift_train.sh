#!/bin/bash
# 训练 itemkv（不存 ckpt）+ 在线记录 emb/KV step 漂移
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs results/emb_kv_drift

JOB=$(sbatch \
    --job-name=emb_kv_drift \
    --export=ALL,VARIANT=drift_log,GIN_CONFIG=configs/ml-1m/hstu-itemkv-drift-log.gin,MASTER_PORT=12420,RUN_TAG="${RUN_TAG}",NUM_GPUS=1 \
    scripts/kv_variant_single.slurm | awk '{print $NF}')

echo "Emb/KV drift training job: ${JOB}"
echo "RUN_TAG=${RUN_TAG}"
echo "漂移 CSV: results/emb_kv_drift/live_run/<timestamp>/"
echo "训练完成后画图:"
echo "  python scripts/kv_cache/plot_emb_kv_drift_training.py results/emb_kv_drift/live_run/<timestamp>"
