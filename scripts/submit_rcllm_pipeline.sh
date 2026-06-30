#!/bin/bash
#
# 提交 RcLLM 训练 + 推理对比（依赖 baseline + rcllm 训练完成）
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs results/rcllm_ab

echo "RUN_TAG=${RUN_TAG}"

# 可选：传入已有 baseline job id（默认 48167）
BASELINE_JOB="${BASELINE_JOB:-48167}"

JR=$(sbatch \
    --job-name=kv_rcllm \
    --export=ALL,VARIANT=rcllm,GIN_CONFIG=configs/ml-1m/hstu-rcllm-final.gin,MASTER_PORT=12405,RUN_TAG="${RUN_TAG}",NUM_GPUS=1 \
    scripts/kv_variant_single.slurm | awk '{print $NF}')

echo "RcLLM train job: ${JR}"

JC=$(sbatch \
    --job-name=rcllm_cmp \
    --dependency=afterok:${BASELINE_JOB}:${JR} \
    --export=ALL,RUN_TAG="${RUN_TAG}",NUM_GPUS=1 \
    scripts/kv_rcllm_infer_compare.slurm | awk '{print $NF}')

echo "Inference compare job: ${JC} (after baseline ${BASELINE_JOB} + rcllm ${JR})"
echo "squeue -u \$USER | grep -E 'rcllm|baseline'"
