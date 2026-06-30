#!/bin/bash
# 全层 itemkv 训练 + 与 baseline 推理精度对比（baseline 用已有 ep100）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs results/rcllm_ab results/kv_variants

echo "RUN_TAG=${RUN_TAG}"

JT=$(sbatch \
    --job-name=kv_alllayers \
    --export=ALL,VARIANT=rcllm_alllayers,GIN_CONFIG=configs/ml-1m/hstu-rcllm-alllayers-final.gin,MASTER_PORT=12410,RUN_TAG="${RUN_TAG}",NUM_GPUS=1 \
    scripts/kv_variant_single.slurm | awk '{print $NF}')

echo "All-layers train job: ${JT}"

JC=$(sbatch \
    --job-name=rcllm_all_cmp \
    --dependency=afterok:${JT} \
    --export=ALL,RUN_TAG="${RUN_TAG}",RCLLM_GIN=configs/ml-1m/hstu-rcllm-alllayers-final.gin,RCLLM_CKPT_HINT=itemkv-alllayers,NUM_GPUS=1 \
    scripts/kv_rcllm_infer_compare.slurm | awk '{print $NF}')

echo "Inference compare job: ${JC} (after train ${JT})"
echo "报告将写入: results/rcllm_ab/${RUN_TAG}/INFERENCE_ACCURACY_COMPARISON.md"
