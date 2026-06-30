#!/bin/bash
#
# 全部变体训练完成后，生成对比报告
# 通常由 submit_kv_variants_parallel.sh 以 --dependency=afterok 提交
#
#SBATCH --job-name=kv_compare
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/kv_compare_%j.out
#SBATCH --error=logs/kv_compare_%j.err

set -euo pipefail

REPO_ROOT="/home/comp/cswjyu/orion-yuwenjun/generative-recommenders"
RESULTS_DIR="${REPO_ROOT}/results/kv_variants"
CONDA_ENV="${CONDA_ENV:-hstu_py310}"
RUN_TAG="${RUN_TAG:-local}"
SINCE_TS="${SINCE_TS:-0}"

__conda_setup="$('/home/comp/cswjyu/anaconda3/bin/conda' 'shell.bash' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    . "/home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh"
fi
unset __conda_setup
conda activate "${CONDA_ENV}"

cd "${REPO_ROOT}"
python scripts/kv_cache/compare_all_variants.py \
    --results-dir "${RESULTS_DIR}" \
    --since-ts "${SINCE_TS}" \
    --job-id "parallel-${RUN_TAG}"

echo "报告: ${RESULTS_DIR}/ACCURACY_COMPARISON.md"
