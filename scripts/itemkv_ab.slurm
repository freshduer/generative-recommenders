#!/bin/bash
#
# ItemKV Phase A/B: Baseline vs Content-KV HSTU smoke + independence verify
#
# 提交:
#   cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
#   sbatch scripts/itemkv_ab.slurm
#
#SBATCH --job-name=itemkv_ab
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/itemkv_ab_%j.out
#SBATCH --error=logs/itemkv_ab_%j.err

set -euo pipefail

REPO_ROOT="/home/comp/cswjyu/orion-yuwenjun/generative-recommenders"
RESULTS_DIR="${REPO_ROOT}/results/itemkv_ab"
CONDA_ENV="${CONDA_ENV:-hstu_py310}"
MASTER_PORT="${MASTER_PORT:-12346}"
PIPELINE_START=$(date +%s)

__conda_setup="$('/home/comp/cswjyu/anaconda3/bin/conda' 'shell.bash' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    . "/home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh"
fi
unset __conda_setup

export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8
conda activate "${CONDA_ENV}"

cd "${REPO_ROOT}"
mkdir -p logs "${RESULTS_DIR}"

RUN_LOG="${RESULTS_DIR}/run_${SLURM_JOB_ID:-local}.log"
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "============================================================"
echo " ItemKV A/B — Job ${SLURM_JOB_ID:-local}"
echo " Host: $(hostname)  Time: $(date -Iseconds)"
echo "============================================================"
nvidia-smi --query-gpu=index,name --format=csv,noheader || true

bash scripts/link_data.sh

# ── Phase A: independence verify (untrained weights, architecture check) ──
echo ""
echo "==================== Phase A: verify_itemkv_independence ===================="
python scripts/kv_cache/verify_itemkv_independence.py \
    --output "${RESULTS_DIR}/itemkv_independence.json"

# ── Phase B1: Baseline smoke ──────────────────────────────────
echo ""
echo "==================== Phase B1: Baseline smoke ===================="
CUDA_VISIBLE_DEVICES=0 python main.py \
    --gin_config_file=configs/ml-1m/hstu-smoke.gin \
    --master_port="${MASTER_PORT}" \
    2>&1 | tee "${RESULTS_DIR}/baseline_smoke.log"

# ── Phase B2: ItemKV smoke ────────────────────────────────────
echo ""
echo "==================== Phase B2: ItemKV smoke ===================="
CUDA_VISIBLE_DEVICES=0 python main.py \
    --gin_config_file=configs/ml-1m/hstu-itemkv-smoke.gin \
    --master_port="$((MASTER_PORT + 1))" \
    2>&1 | tee "${RESULTS_DIR}/itemkv_smoke.log"

# ── Compare + Go/No-Go ────────────────────────────────────────
echo ""
echo "==================== Accuracy comparison ===================="
python scripts/kv_cache/compare_itemkv_accuracy.py \
    --results-dir "${RESULTS_DIR}" \
    --since-ts "${PIPELINE_START}" \
    --job-id "${SLURM_JOB_ID:-local}" \
    --independence-json "${RESULTS_DIR}/itemkv_independence.json" \
    --output "${RESULTS_DIR}/ACCURACY_COMPARISON.md"

echo ""
echo "完成。查看: cat ${RESULTS_DIR}/ACCURACY_COMPARISON.md"
