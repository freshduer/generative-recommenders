#!/bin/bash
#
# RcLLM 论文路径：RoPE 全层训练 → recompute 比例 sweep + 图
# 同时用已有 itemkv-alllayers ckpt 跑一轮对照 sweep（不依赖训练）
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs results/rcllm_recompute_sweep

echo "RUN_TAG=${RUN_TAG}"

# 1) RoPE 全层训练
JR=$(sbatch \
    --job-name=kv_rope_all \
    --export=ALL,VARIANT=rope_alllayers,GIN_CONFIG=configs/ml-1m/hstu-rope-alllayers-final.gin,MASTER_PORT=12415,RUN_TAG="${RUN_TAG}",NUM_GPUS=1 \
    scripts/kv_variant_single.slurm | awk '{print $NF}')
echo "RoPE all-layers train: ${JR}"

# 2) itemkv-alllayers 对照 sweep（已有 ckpt，立即跑）
JS_ITEMKV=$(sbatch \
    --job-name=rcllm_rcmp_ik \
    --export=ALL,RUN_TAG="${RUN_TAG}_itemkv_alllayers",RCLLM_GIN=configs/ml-1m/hstu-rcllm-alllayers-final.gin,RCLLM_CKPT_HINT=itemkv-alllayers,VARIANT_LABEL=itemkv-alllayers,RESULTS_DIR=results/rcllm_recompute_sweep/${RUN_TAG}_itemkv_alllayers \
    scripts/kv_rcllm_recompute_sweep.slurm | awk '{print $NF}')
echo "ItemKV all-layers sweep: ${JS_ITEMKV}"

# 3) RoPE sweep（训练完成后）
JS_ROPE=$(sbatch \
    --job-name=rcllm_rcmp_rope \
    --dependency=afterok:${JR} \
    --export=ALL,RUN_TAG="${RUN_TAG}_rope_alllayers",RCLLM_GIN=configs/ml-1m/hstu-rope-alllayers-final.gin,RCLLM_CKPT_HINT=rope-alllayers,VARIANT_LABEL=rope-alllayers,RESULTS_DIR=results/rcllm_recompute_sweep/${RUN_TAG}_rope_alllayers \
    scripts/kv_rcllm_recompute_sweep.slurm | awk '{print $NF}')
echo "RoPE all-layers sweep: ${JS_ROPE} (after ${JR})"

echo ""
echo "Monitor: squeue -u \$USER | grep -E 'rope_all|rcllm_rcmp'"
echo "Plots:"
echo "  results/rcllm_recompute_sweep/${RUN_TAG}_itemkv_alllayers/plots/"
echo "  results/rcllm_recompute_sweep/${RUN_TAG}_rope_alllayers/plots/"
