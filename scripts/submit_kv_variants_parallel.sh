#!/bin/bash
#
# 并行提交 5 个 KV 变体训练到不同 GPU 节点，全部完成后自动对比
#
# 用法:
#   cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
#   bash scripts/submit_kv_variants_parallel.sh
#
# 可选：取消正在跑的串行任务
#   scancel 48157
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
SINCE_TS="$(date +%s)"
mkdir -p logs results/kv_variants

echo "RUN_TAG=${RUN_TAG}  SINCE_TS=${SINCE_TS}"
echo "并行提交 5 个训练任务..."

submit_one() {
    local variant="$1"
    local gin="$2"
    local port="$3"
    sbatch \
        --job-name="kv_${variant}" \
        --export=ALL,VARIANT="${variant}",GIN_CONFIG="${gin}",MASTER_PORT="${port}",RUN_TAG="${RUN_TAG}" \
        scripts/kv_variant_single.slurm
}

J1=$(submit_one baseline    configs/ml-1m/hstu-baseline-final.gin   12400 | awk '{print $NF}')
J2=$(submit_one itemkv      configs/ml-1m/hstu-itemkv-final.gin     12401 | awk '{print $NF}')
J3=$(submit_one rope        configs/ml-1m/hstu-ropekv-final.gin      12402 | awk '{print $NF}')
J4=$(submit_one delta_k     configs/ml-1m/hstu-deltakv-final.gin    12403 | awk '{print $NF}')
J5=$(submit_one strong_bias configs/ml-1m/hstu-strongbias-final.gin  12404 | awk '{print $NF}')

echo ""
echo "训练 Jobs:"
echo "  baseline:     ${J1}"
echo "  itemkv:       ${J2}"
echo "  rope:         ${J3}"
echo "  delta_k:      ${J4}"
echo "  strong_bias:  ${J5}"

JC=$(sbatch \
    --job-name=kv_compare \
    --dependency=afterok:${J1}:${J2}:${J3}:${J4}:${J5} \
    --export=ALL,RUN_TAG="${RUN_TAG}",SINCE_TS="${SINCE_TS}" \
    scripts/kv_variants_compare.slurm | awk '{print $NF}')

echo "  compare:      ${JC} (after all 5 finish)"
echo ""
echo "查看队列: squeue -u \$USER | grep kv_"
echo "查看日志: tail -f logs/kv_variant_kv_baseline_${J1}.out"
echo "完成后:   cat results/kv_variants/ACCURACY_COMPARISON.md"
