#!/bin/bash
#
# 训练全部 KV 变体（101 epoch）— 串行，较慢
# 推荐并行: bash scripts/submit_kv_variants_parallel.sh
#
# 提交:
#   cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
#   sbatch scripts/kv_variants_train.slurm
#
#SBATCH --job-name=kv_variants
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kv_variants_%j.out
#SBATCH --error=logs/kv_variants_%j.err

set -euo pipefail

REPO_ROOT="/home/comp/cswjyu/orion-yuwenjun/generative-recommenders"
RESULTS_DIR="${REPO_ROOT}/results/kv_variants"
CONDA_ENV="${CONDA_ENV:-hstu_py310}"
PIPELINE_START=$(date +%s)

__conda_setup="$('/home/comp/cswjyu/anaconda3/bin/conda' 'shell.bash' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    . "/home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh"
fi
unset __conda_setup
conda activate "${CONDA_ENV}"

cd "${REPO_ROOT}"
mkdir -p logs "${RESULTS_DIR}"
exec > >(tee -a "${RESULTS_DIR}/run_${SLURM_JOB_ID:-local}.log") 2>&1

echo "============================================================"
echo " KV Variants Training — Job ${SLURM_JOB_ID:-local}"
echo " Host: $(hostname)  $(date -Iseconds)"
echo "============================================================"
bash scripts/link_data.sh

run_train() {
    local name="$1"
    local gin="$2"
    local port="$3"
    echo ""
    echo "==================== Training: ${name} ===================="
    CUDA_VISIBLE_DEVICES=0 python main.py \
        --gin_config_file="${gin}" \
        --master_port="${port}" \
        2>&1 | tee "${RESULTS_DIR}/train_${name}.log"
    echo "==================== Done: ${name} ===================="
}

# 固定 seed=42，顺序训练 5 个变体
run_train baseline  configs/ml-1m/hstu-baseline-final.gin   12400
run_train itemkv    configs/ml-1m/hstu-itemkv-final.gin     12401
run_train rope      configs/ml-1m/hstu-ropekv-final.gin      12402
run_train delta_k   configs/ml-1m/hstu-deltakv-final.gin    12403
run_train strong_bias configs/ml-1m/hstu-strongbias-final.gin 12404

echo ""
echo "==================== Comparing all variants ===================="
python scripts/kv_cache/compare_all_variants.py \
    --results-dir "${RESULTS_DIR}" \
    --since-ts "${PIPELINE_START}" \
    --job-id "${SLURM_JOB_ID:-local}"

echo "完成: cat ${RESULTS_DIR}/ACCURACY_COMPARISON.md"
