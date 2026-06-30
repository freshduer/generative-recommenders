#!/bin/bash
# 对比：ep100 基础上只训 embedding vs 全量微调（并行 2 GPU）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs results/emb_kv_finetune_ab

J1=$(sbatch \
    --job-name=ft_emb_only \
    --export=ALL,VARIANT=ft_emb_only,GIN_CONFIG=configs/ml-1m/hstu-itemkv-finetune-emb-only.gin,MASTER_PORT=12430,RUN_TAG="${RUN_TAG}",NUM_GPUS=1 \
    scripts/kv_variant_single.slurm | awk '{print $NF}')

J2=$(sbatch \
    --job-name=ft_full \
    --export=ALL,VARIANT=ft_full,GIN_CONFIG=configs/ml-1m/hstu-itemkv-finetune-full.gin,MASTER_PORT=12431,RUN_TAG="${RUN_TAG}",NUM_GPUS=1 \
    scripts/kv_variant_single.slurm | awk '{print $NF}')

echo "RUN_TAG=${RUN_TAG}"
echo "emb_only job: ${J1}"
echo "full job:     ${J2}"
echo "指标: results/emb_kv_finetune_ab/{emb_only,full}_metrics.csv"
echo "漂移: results/emb_kv_finetune_ab/{emb_only,full}/<timestamp>/"
echo "对比图: python scripts/kv_cache/compare_finetune_modes.py --run-tag ${RUN_TAG}"
